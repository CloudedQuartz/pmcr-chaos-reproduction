"""Reconstructed prototype correlation matching (PCM) module for PMCR.

This is an independent reconstruction of the prototype-level correlation branch of
"Prototype Correlation Matching and Class-Relation Reasoning for Few-Shot Medical
Image Segmentation" (arXiv:2406.05054, Eqs. 1-9), written for the CHAOS T2SPIR
baseline.  It is *not* a line-by-line author port; the departures below are
deliberate and are required by the surrounding reconstruction contract:

* The paper runs PCM inside a 32x32 latent map from a heavy COCO encoder.  Here the
  module operates on whatever feature map it is handed and derives its representative
  prototypes by an explicit, recorded SVD of the unit-cosine pixel affinity matrix
  (Eqs. 1-2).
* ``numerics='rms_cosine'`` (default) is an explicit reconstruction departure: the
  prototypes, context tokens and joint attention inputs are RMS-normalised to norm
  ``sqrt(C)`` before the sigmoid attention of Eqs. 3-5, and the cosine matrices of
  Eqs. 6/9 use L2-unit vectors.  This normalises the meaningful representations
  without a tiny encoder or an approximate content-attention kernel.  It is *not*
  the exact paper attention.
* The SVD bases ``U``/``Vh`` are computed on CPU (float32) and detached, so the
  ``torch.linalg.svd`` call never relies on an implicit XPU fallback and no gradient
  flows through the bases.  Gradients still flow to the CNN through the live raw
  projections ``Ps = Vh @ Fs_raw^T`` / ``Pq = U^T @ Fq_raw^T`` (Eq. 2).  This basis
  detachment is a declared reconstruction choice, not author-faithful.
* The Entropic optimal-transport objective is written with the convex, standard
  sign convention ``min_T <T, C> + epsilon * sum_ij T_ij log T_ij`` (Eq. 6 sign
  correction), which is solved differentiably in the log domain.
* ``numerics='raw'`` is a diagnostic-only mode that preserves the raw affinity,
  projections and attention (no RMS, no L2 anywhere).  It is allowed to be unstable
  and to fail. Its raw-dot softmax marginals are retained in log form so
  underflowed probabilities do not create ``log(0)`` backward operations. A
  detached global cost offset is removed inside that log solve only; the original
  unshifted similarity still enters Eq. 9. Neither operation rescales the loss,
  temperature, attention or reference, and neither establishes safe raw updates.
* ``numerics='raw_cosine_marginals'`` is a diagnostic-only variant of ``raw``: the
  affinity, projections, attention, ``Mb`` and ``Ref`` stay raw and unchanged, and
  only the transport marginals ``N`` are replaced by live log-softmax cosine
  marginals (L2-normalised prototype/pixel dots averaged over pixels, eps 1e-6).
  It reproduces the archived solver-substitution counterfactual, which is a
  conditioning probe, not a production recipe.

The loss returned is Eq. 9 summed over the ``K`` support shots (not averaged):
``loss_be = sum_i || Mb_i * T_i - Ref_i ||_F^2`` where ``Mb`` is the enhanced
prototype similarity and ``Ref`` is the live (not detached) initial-prototype
similarity.  ``Mb`` and ``Ref`` follow Eq. 9 with ``Ref = F_i^{bs}(F^{bq})^T``.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["RealPCM"]

_NUMERICS = ("rms_cosine", "raw", "raw_cosine_marginals", "paper")
_NORM_EPS = 1e-6
_LOG_FLOOR = -80.0


def _l1_marginal(similarity: torch.Tensor) -> torch.Tensor:
    """Eq. 7 ``u = N(F^bs F^s)``: per-prototype similarity scaled to unit mass.

    The paper defines ``N`` only as a normalisation that makes the marginals sum to
    one, so this is the plain L1 reading of "normalized similarity distribution":
    mean similarity of each prototype to the support/query pixels, divided by its
    total.  Non-positive means are floored at zero before normalising.
    """
    weights = similarity.mean(dim=1).clamp_min(0.0)
    total = weights.sum()
    if not bool(torch.isfinite(total)) or float(total.detach()) <= 0.0:
        raise RuntimeError("Eq. 7 marginals have zero mass; no transport plan exists")
    marginal = (weights / total).clamp_min(_NORM_EPS)
    return marginal / marginal.sum()


class RealPCM(nn.Module):
    """Prototype correlation matching branch (Eqs. 1-9).

    Args:
        channels: feature dimension ``C`` of support/query maps.
        prototypes: maximum number of representative prototypes (paper's ``S`` cap).
        numerics: ``'rms_cosine'`` (default, reconstructed), ``'raw'`` (diagnostic),
            or ``'raw_cosine_marginals'`` (diagnostic; raw loss with cosine marginals).
        epsilon: entropy weight of the Sinkhorn transport problem (paper's ``mu``).
        sinkhorn_iterations: number of log-domain Sinkhorn iterations.
        tolerance: strict L1 row/column marginal residual bound for the solver.
    """

    def __init__(
        self,
        channels: int = 256,
        prototypes: int = 16,
        numerics: str = "rms_cosine",
        epsilon: float = 0.1,
        sinkhorn_iterations: int = 100,
        tolerance: float = 1e-3,
    ):
        super().__init__()
        if numerics not in _NUMERICS:
            raise ValueError(
                f"numerics must be one of {_NUMERICS}, got {numerics!r}"
            )
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels!r}")
        if prototypes <= 0:
            raise ValueError(f"prototypes must be positive, got {prototypes!r}")
        if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
            raise ValueError(f"epsilon must be finite and positive, got {epsilon!r}")
        if int(sinkhorn_iterations) <= 0:
            raise ValueError(
                f"sinkhorn_iterations must be positive, got {sinkhorn_iterations!r}"
            )
        if not math.isfinite(float(tolerance)) or float(tolerance) <= 0.0:
            raise ValueError(f"tolerance must be finite and positive, got {tolerance!r}")

        self.channels = int(channels)
        self.prototypes = int(prototypes)
        self.numerics = numerics
        self.epsilon = float(epsilon)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.tolerance = float(tolerance)

        # Full dense single-head projections (Eqs. 3-5), torch default init.
        self.q_support = nn.Linear(self.channels, self.channels, bias=False)
        self.k_support = nn.Linear(self.channels, self.channels, bias=False)
        self.v_support = nn.Linear(self.channels, self.channels, bias=False)
        self.q_query = nn.Linear(self.channels, self.channels, bias=False)
        self.k_query = nn.Linear(self.channels, self.channels, bias=False)
        self.v_query = nn.Linear(self.channels, self.channels, bias=False)
        self.q_joint = nn.Linear(self.channels, self.channels, bias=False)
        self.k_joint = nn.Linear(self.channels, self.channels, bias=False)
        self.v_joint = nn.Linear(self.channels, self.channels, bias=False)

    # ------------------------------------------------------------------ init policy
    def initialize_value_fanin_(self, grid_tokens: int = 1024) -> dict:
        """Scale the three value projections once, in place, for a fresh module.

        ``raw_cosine_marginals`` only.  The support and query value projections are
        scaled by ``1/sqrt(grid_tokens)`` and the joint value projection by
        ``1/sqrt(2 * prototypes)``, matching the archived counterfactual fan-in.
        This is *not* idempotent: it must be called exactly once on a freshly
        loaded module before any update.  The training controller owns that
        freshness contract; this method keeps no repeat guard.

        Returns JSON-safe metadata naming the policy, token counts and multipliers.
        """
        if self.numerics != "raw_cosine_marginals":
            raise ValueError(
                "initialize_value_fanin_ requires numerics='raw_cosine_marginals', "
                f"got {self.numerics!r}"
            )
        if isinstance(grid_tokens, bool) or not isinstance(grid_tokens, int) or grid_tokens <= 0:
            raise ValueError(
                f"grid_tokens must be a positive integer, got {grid_tokens!r}"
            )
        joint_tokens = 2 * self.prototypes
        multipliers = {
            "v_support.weight": 1.0 / math.sqrt(grid_tokens),
            "v_query.weight": 1.0 / math.sqrt(grid_tokens),
            "v_joint.weight": 1.0 / math.sqrt(joint_tokens),
        }
        with torch.no_grad():
            self.v_support.weight.mul_(multipliers["v_support.weight"])
            self.v_query.weight.mul_(multipliers["v_query.weight"])
            self.v_joint.weight.mul_(multipliers["v_joint.weight"])
        return {
            "policy": "context-fanin-v1",
            "grid_tokens": grid_tokens,
            "joint_tokens": joint_tokens,
            "multipliers": multipliers,
        }

    # ------------------------------------------------------------------ normalisers
    @staticmethod
    def _rms_norm(x: torch.Tensor) -> torch.Tensor:
        """Scale each last-dim vector to unit RMS, i.e. L2 norm ``sqrt(C)``."""
        mean_square = x.pow(2).mean(dim=-1, keepdim=True)
        return x / (mean_square + _NORM_EPS).sqrt()

    @staticmethod
    def _foreground_mask(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Pool a binary support mask to feature resolution and flatten to ``[N]``."""
        binary = (mask > 0).to(torch.float32).unsqueeze(0).unsqueeze(0)
        pooled = F.adaptive_avg_pool2d(binary, size)[0, 0]
        return (pooled > 0).reshape(-1)

    # ------------------------------------------------------------------ attention
    def _attention(
        self,
        prototypes: torch.Tensor,
        tokens: torch.Tensor,
        lin_q: nn.Linear,
        lin_k: nn.Linear,
        lin_v: nn.Linear,
    ) -> torch.Tensor:
        """Sigmoid attention of Eqs. 3-5 with a raw (never count-normalised) sum.

        ``paper`` numerics apply Eqs. 3-5 exactly: the paper normalises no input, so
        no input normalisation happens here.  ``rms_cosine`` is a local, disclosed
        departure kept only so earlier artifacts stay reproducible.
        """
        if self.numerics == "rms_cosine":
            prototypes = self._rms_norm(prototypes)
            tokens = self._rms_norm(tokens)
        query = lin_q(prototypes)
        key = lin_k(tokens)
        value = lin_v(tokens)
        weights = torch.sigmoid(
            (query @ key.transpose(0, 1)) / math.sqrt(self.channels)
        )
        return weights @ value

    # ------------------------------------------------------------------ SVD helpers
    def _pixel_bases(
        self, affinity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Explicit CPU float32 detached SVD with canonical sign flip."""
        cpu = affinity.detach().to(device="cpu", dtype=torch.float32)
        u, singular_values, vh = torch.linalg.svd(cpu, full_matrices=False)
        # Canonical sign: make the largest-magnitude entry of every U column positive.
        for column in range(u.shape[1]):
            pivot = int(u[:, column].abs().argmax())
            if bool(u[pivot, column] < 0):
                u[:, column] = -u[:, column]
                vh[column, :] = -vh[column, :]
        u = u.to(device=affinity.device, dtype=affinity.dtype).detach()
        singular_values = singular_values.to(device=affinity.device).detach()
        vh = vh.to(device=affinity.device, dtype=affinity.dtype).detach()
        return u, singular_values, vh

    def _effective_rank(
        self,
        singular_values: torch.Tensor,
        affinity_shape: tuple[int, int],
        n_fg: int,
        n_query: int,
    ) -> tuple[int, int]:
        if singular_values.numel() == 0:
            raise RuntimeError("SVD produced no singular values")
        largest = float(singular_values[0].detach())
        if not math.isfinite(largest) or largest <= 0.0:
            raise RuntimeError(
                "pixel affinity has zero/rank-0 spectrum; PCM cannot form prototypes"
            )
        threshold = (
            max(affinity_shape)
            * torch.finfo(torch.float32).eps
            * largest
        )
        rank = int((singular_values.detach() > threshold).sum())
        effective = min(self.prototypes, n_fg, n_query, rank)
        if effective <= 0:
            raise RuntimeError(
                "effective prototype rank is zero; PCM cannot form prototypes"
            )
        return effective, rank

    # ------------------------------------------------------------------ transport
    def _sinkhorn(
        self,
        cost: torch.Tensor,
        row_marginal: torch.Tensor,
        col_marginal: torch.Tensor,
        *,
        log_marginals: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Differentiable OT; optional live logs avoid log-of-underflowed-softmax.

        Probability-only callers require strictly positive marginals. Supplied
        logs must describe the same normalized marginals, on the cost's working
        dtype/device. No probability floor or marginal renormalization is used.
        The global cost offset in the log-input path is an OT gauge change only;
        it never replaces the unshifted similarity used by Eq. 9.
        """
        work = cost
        if work.dtype not in (torch.float32, torch.float64):
            work = work.to(torch.float32)
        row = row_marginal.to(work.dtype)
        col = col_marginal.to(work.dtype)
        if (work.ndim != 2 or row.shape != (work.shape[0],)
                or col.shape != (work.shape[1],)):
            raise ValueError("Sinkhorn marginal shapes do not match the cost")
        if row.device != work.device or col.device != work.device:
            raise ValueError("Sinkhorn cost and marginals must share a device")
        if not bool(torch.isfinite(work).all()):
            raise RuntimeError("Sinkhorn cost is non-finite")
        if log_marginals is None:
            if any(not bool(torch.isfinite(value).all() and (value > 0).all())
                   for value in (row, col)):
                raise ValueError("probability-only Sinkhorn requires finite positive marginals; supply live logs for underflow")
            # Preserve the existing RMS/cosine arithmetic exactly.
            log_kernel = -work / self.epsilon
            log_row = torch.log(row)
            log_col = torch.log(col)
        else:
            log_row, log_col = log_marginals
            for value, probability in ((log_row, row), (log_col, col)):
                if (value.shape != probability.shape or value.dtype != work.dtype
                        or value.device != work.device):
                    raise ValueError("Sinkhorn log marginal shape/dtype/device mismatch")
                if not bool(torch.isfinite(value).all()):
                    raise RuntimeError("Sinkhorn log marginals are non-finite")
                if not torch.allclose(torch.logsumexp(value, dim=0), value.new_zeros(()),
                                      atol=1e-6, rtol=0):
                    raise ValueError("Sinkhorn log marginals must have unit mass")
                if not torch.allclose(value.exp(), probability, atol=1e-7, rtol=1e-5):
                    raise ValueError("Sinkhorn log/probability marginals disagree")
            log_kernel = -(work - work.detach().min()) / self.epsilon
            log_kernel = log_kernel.clamp_min(_LOG_FLOOR)
        alpha = torch.zeros_like(row)
        beta = torch.zeros_like(col)
        for _ in range(self.sinkhorn_iterations):
            alpha = log_row - torch.logsumexp(log_kernel + beta.unsqueeze(0), dim=1)
            beta = log_col - torch.logsumexp(log_kernel + alpha.unsqueeze(1), dim=0)
        transport = torch.exp(log_kernel + alpha.unsqueeze(1) + beta.unsqueeze(0))
        row_residual = (transport.sum(dim=1) - row).abs().sum()
        col_residual = (transport.sum(dim=0) - col).abs().sum()
        if not bool(torch.isfinite(transport).all()):
            raise RuntimeError("Sinkhorn transport is non-finite; PCM cannot converge")
        if not (torch.isfinite(row_residual) and torch.isfinite(col_residual)):
            raise RuntimeError("Sinkhorn marginal residual is non-finite")
        if float((row_residual + col_residual).detach()) > self.tolerance:
            raise RuntimeError(
                "Sinkhorn failed to converge: "
                f"row L1 residual={float(row_residual.detach()):.3e}, "
                f"col L1 residual={float(col_residual.detach()):.3e}, "
                f"combined L1={float((row_residual + col_residual).detach()):.3e} "
                f"(tolerance={self.tolerance:g}, iters={self.sinkhorn_iterations})"
            )
        return transport

    # ------------------------------------------------------------------ per shot
    def _forward_shot(
        self, support: torch.Tensor, query: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        channels, height, width = support.shape
        n_pixels = height * width
        foreground = self._foreground_mask(mask, (height, width))
        n_fg = int(foreground.sum())
        if n_fg == 0:
            raise ValueError("support mask selects no foreground at feature resolution")

        support_raw = support.reshape(channels, n_pixels)[:, foreground]
        query_raw = query.reshape(channels, n_pixels)
        n_query = query_raw.shape[1]

        if self.numerics == "rms_cosine":
            support_unit = F.normalize(support_raw, dim=0, eps=_NORM_EPS)
            query_unit = F.normalize(query_raw, dim=0, eps=_NORM_EPS)
        else:
            support_unit = support_raw
            query_unit = query_raw

        affinity = query_unit.transpose(0, 1) @ support_unit
        u, singular_values, vh = self._pixel_bases(affinity)
        effective, rank = self._effective_rank(
            singular_values, (int(affinity.shape[0]), int(affinity.shape[1])), n_fg, n_query
        )
        u = u[:, :effective]
        vh = vh[:effective, :]

        # Eq. 2 live raw projections (bases detached, CNN gradients retained).
        support_proto = vh @ support_raw.transpose(0, 1)
        query_proto = u.transpose(0, 1) @ query_raw.transpose(0, 1)

        support_tokens = support_raw.transpose(0, 1)
        query_tokens = query_raw.transpose(0, 1)

        attention_support_raw = self._attention(
            support_proto, support_tokens, self.q_support, self.k_support, self.v_support
        )
        attention_query_raw = self._attention(
            query_proto, query_tokens, self.q_query, self.k_query, self.v_query
        )
        if self.numerics == "rms_cosine":
            attention_support = self._rms_norm(attention_support_raw)
            attention_query = self._rms_norm(attention_query_raw)
        else:
            attention_support = attention_support_raw
            attention_query = attention_query_raw

        joint = torch.cat((attention_support, attention_query), dim=0)
        attention_joint_raw = self._attention(
            joint, joint, self.q_joint, self.k_joint, self.v_joint
        )
        enhanced_support = attention_joint_raw[:effective]
        enhanced_query = attention_joint_raw[effective:]

        log_marginals = None
        if self.numerics == "paper":
            # Eqs. 8-9 exactly: raw similarities, no cosine/RMS rescaling anywhere.
            mb = enhanced_support @ enhanced_query.transpose(0, 1)
            reference = support_proto @ query_proto.transpose(0, 1)
            row_marginal = _l1_marginal(support_proto @ support_raw)
            col_marginal = _l1_marginal(query_proto @ query_raw)
            log_marginals = (torch.log(row_marginal), torch.log(col_marginal))
        elif self.numerics == "rms_cosine":
            mb = F.normalize(enhanced_support, dim=-1, eps=_NORM_EPS) @ F.normalize(
                enhanced_query, dim=-1, eps=_NORM_EPS
            ).transpose(0, 1)
            reference = F.normalize(support_proto, dim=-1, eps=_NORM_EPS) @ F.normalize(
                query_proto, dim=-1, eps=_NORM_EPS
            ).transpose(0, 1)
            support_unit_fg = F.normalize(support_raw, dim=0, eps=_NORM_EPS)
            query_unit_all = F.normalize(query_raw, dim=0, eps=_NORM_EPS)
            row_marginal = torch.softmax(
                (F.normalize(support_proto, dim=-1, eps=_NORM_EPS) @ support_unit_fg).mean(
                    dim=1
                ),
                dim=0,
            )
            col_marginal = torch.softmax(
                (F.normalize(query_proto, dim=-1, eps=_NORM_EPS) @ query_unit_all).mean(
                    dim=1
                ),
                dim=0,
            )
        else:
            mb = enhanced_support @ enhanced_query.transpose(0, 1)
            reference = support_proto @ query_proto.transpose(0, 1)
            if self.numerics == "raw_cosine_marginals":
                # N only: live log cosine marginals, raw Mb/Ref/attention unchanged.
                log_row = F.log_softmax(
                    (F.normalize(support_proto, dim=-1, eps=_NORM_EPS)
                     @ F.normalize(support_raw, dim=0, eps=_NORM_EPS)).mean(dim=1),
                    dim=0,
                )
                log_col = F.log_softmax(
                    (F.normalize(query_proto, dim=-1, eps=_NORM_EPS)
                     @ F.normalize(query_raw, dim=0, eps=_NORM_EPS)).mean(dim=1),
                    dim=0,
                )
            else:
                log_row = F.log_softmax((support_proto @ support_raw).mean(dim=1), dim=0)
                log_col = F.log_softmax((query_proto @ query_raw).mean(dim=1), dim=0)
            row_marginal, col_marginal = log_row.exp(), log_col.exp()
            log_marginals = (log_row, log_col)

        cost = 1.0 - mb
        if log_marginals is None:
            transport = self._sinkhorn(cost, row_marginal, col_marginal)
        else:
            transport = self._sinkhorn(cost, row_marginal, col_marginal,
                                       log_marginals=log_marginals)
        weighted = mb * transport
        loss = (weighted - reference).pow(2).sum()

        diagnostics = {
            "effective_s": effective,
            "rank": rank,
            "fg_count": n_fg,
            "residual": float(((transport.sum(dim=1) - row_marginal).abs().sum()
                               + (transport.sum(dim=0) - col_marginal).abs().sum()).detach()),
            "mb_min": float(mb.detach().min()),
            "mb_max": float(mb.detach().max()),
            "attention_raw_norm_support": float(attention_support_raw.detach().norm()),
            "attention_raw_norm_query": float(attention_query_raw.detach().norm()),
            "attention_raw_norm_joint": float(attention_joint_raw.detach().norm()),
            "svd_bases_requires_grad": bool(u.requires_grad or vh.requires_grad),
        }
        return loss, diagnostics

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        support_features: torch.Tensor,
        query_features: torch.Tensor,
        support_masks: torch.Tensor,
    ) -> dict:
        if support_features.dim() != 4:
            raise ValueError(
                f"support_features must be [K, C, h, w], got {tuple(support_features.shape)}"
            )
        n_shots, channels, height, width = support_features.shape
        if n_shots < 1:
            raise ValueError("support_features must contain at least one shot")
        if channels != self.channels:
            raise ValueError(
                f"support_features has {channels} channels, module expects {self.channels}"
            )
        if query_features.dim() != 4 or query_features.shape != (1, channels, height, width):
            raise ValueError(
                "query_features must be [1, C, h, w] matching support, got "
                f"{tuple(query_features.shape)}"
            )
        if support_masks.dim() != 3 or support_masks.shape[0] != n_shots:
            raise ValueError(
                f"support_masks must be [K, H, W] with K={n_shots}, got "
                f"{tuple(support_masks.shape)}"
            )
        if support_features.device != query_features.device:
            raise ValueError("support and query features must share a device")
        if support_masks.device != support_features.device:
            raise ValueError("support masks and features must share a device")
        if not bool(((support_masks == 0) | (support_masks == 1)).all()):
            raise ValueError("support masks must contain only binary 0/1 values")
        if support_features.dtype != query_features.dtype:
            raise ValueError("support and query features must share a dtype")
        if self.numerics == "rms_cosine" and (
            not bool(torch.isfinite(support_features).all())
            or not bool(torch.isfinite(query_features).all())
        ):
            raise ValueError("rms_cosine PCM rejects non-finite input features")

        losses: list[torch.Tensor] = []
        fields: dict[str, list] = {
            "effective_s": [],
            "rank": [],
            "fg_count": [],
            "residual": [],
            "mb_min": [],
            "mb_max": [],
            "attention_raw_norm_support": [],
            "attention_raw_norm_query": [],
            "attention_raw_norm_joint": [],
            "svd_bases_requires_grad": [],
        }
        for shot in range(n_shots):
            loss, shot_diagnostics = self._forward_shot(
                support_features[shot], query_features[0], support_masks[shot]
            )
            losses.append(loss)
            for key in fields:
                fields[key].append(shot_diagnostics[key])

        loss_be = torch.stack(losses).sum()
        diagnostics = {
            "numerics": self.numerics,
            "num_shots": n_shots,
            "loss_be": float(loss_be.detach()),
        }
        diagnostics.update(fields)
        return {"loss_be": loss_be, "diagnostics": diagnostics}
