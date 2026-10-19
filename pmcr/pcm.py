"""Prototype Correlation Matching (PCM) — a training-only auxiliary branch.

Paper: "Prototype Correlation Matching and Class-Relation Reasoning for
Few-Shot Medical Image Segmentation" (IEEE TMI 2024), Section III-B,
Eqs. (1)-(9).

Scope: PCM runs as an auxiliary branch computed in parallel with the
Class-Relation Reasoning (CRR) module over the same encoder features.  It is
never fed into CRR — nothing it produces (prototypes, transport, refined
features) is consumed downstream; its only product is the prototype
enhancement loss ``loss_be`` plus per-pair diagnostics returned for tests.

Paper-mandated structure (Eqs. 1-9)
-----------------------------------
Eq. 1   SVD of the query/support pixel affinity to get orthogonal bases.
Eq. 2   prototypes = bases-transposed applied to the features.
Eqs. 3-4  sigmoid attention of support/query prototypes over their pixels,
        separate QKV for support and query, concatenated along features.
Eq. 5   joint sigmoid self-attention over the concatenated support+query
        prototypes ("task information propagation").
Eqs. 6-7  cost ``1 - Mb`` with prototype marginals; Sinkhorn transport.
Eq. 8   ``W* = Mb (elementwise) T``.
Eq. 9   ``loss_be = sum_i ||W*_i - Wr_i||_F^2`` where ``Wr`` compares the
        support/query prototypes.

Implementation choices (deliberate deviations / clarifications)
---------------------------------------------------------------
- **Affinity (Eq. 1)**: ``Fq^T Fs_fg`` over **L2-normalized raw pixel
  vectors** (cosine affinity) for SVD conditioning; query uses all ``Nq = h*w``
  pixels, support uses only the mask's foreground pixels ``Nfg`` (as in the
  paper: ``W_i`` is ``[H_l*W_l, N_i]``).
- **SVD approximation**: ``torch.linalg.svd(..., full_matrices=False)`` runs on
  the **detached** affinity and the bases are detached afterwards.  Gradient
  does not flow through the SVD — a deliberate approximation that avoids the
  unstable/vanishing gradients produced by repeated (or nearly repeated)
  singular values.  Gradients still reach the encoder because the Eq. 2
  projection is applied to the **raw encoder features**, not to detached
  copies, and because attention/marginals also read raw features.
- **Rank**: ``min(prototypes, Nq, Nfg, C)``; singular directions with
  ``S_k <= S_0 * max(Nq, Nfg) * finfo(dtype).eps`` (the usual numerical-rank
  threshold) are dropped as negligible.  If *every* direction is negligible
  (e.g. an all-zero affinity), a deterministic rank-1 fallback basis
  (first standard basis vector on each side) is used so the module stays
  deterministic and differentiable; that degenerate case is flagged in the
  returned match (``degenerate_basis``).
- **Sign canonicalization**: each paired ``(U[:, k], Vh[k, :])`` is flipped by
  the sign of the largest-magnitude entry of ``U[:, k]`` (first argmax),
  resolving paired sign ambiguity, but not rotation ambiguity within a
  degenerate singular subspace or cross-platform determinism.
- **Projection vs normalization**: the projection uses raw encoder features to
  retain gradients; the projected prototypes are L2-normalized afterwards and
  only then used as cosine similarity targets (``Wr``) and for the marginal
  reduction (an explicit stabilization).
- **Attention (Eqs. 3-5)**: **sigmoid** elementwise (the paper's ``sigma``) —
  never softmax.  Separate support and query QKV projections (Eqs. 3-4) are
  followed by a joint QKV self-attention on the concatenation (Eq. 5).  Same
  ``heads`` everywhere; concatenated heads output ``channels``.  The attended
  output is divided by the **exact context-token count** ``N`` (a mean over the
  context axis) in *all three* attention stages; this is a deliberate
  numerical-prototype deviation from the paper's printed sum equations, needed
  to stop the joint-stage sigmoid from saturating and zeroing QKV gradients at
  realistic feature resolutions.  Only the output is scaled by ``1/N``: the
  weights stay elementwise sigmoid and are **not** normalized to a softmax, and
  a context duplicated ``m`` times reproduces the same mean.  No layer norm and
  no residual connection are added — the paper defines neither, so none is
  inserted silently.  Linears use ``bias=False`` because the paper writes pure
  projection matrices.
- **Refined prototypes**: L2-normalized **only** for the cosine ``Mb``.
- **Target ``Wr``**: cosine similarity of the **pre-attention** (post-SVD)
  prototypes, per paper Eq. 9.
- **Marginals (Eq. 7)**: ``softmax(mean_over_pixels(normalized prototype @
  normalized pixel features))`` computed from the pre-attention prototypes,
  for both sides; softmax makes them strictly positive (a clamp guard keeps
  them strictly positive in floating point) and they sum to 1 by
  construction.
- **Transport**: standard log-domain Sinkhorn (``pmcr.transport``), which
  fixes the sign inconsistency of the paper's printed objective (standard
  ``+ epsilon * sum T (log T - 1)``).  ``W* = Mb ⊙ T`` (Eq. 8).
- **Loss (Eq. 9)**: **sum** over the ``K`` support pairs of the **squared**
  Frobenius norm ``||W*_i - Wr_i||_F^2`` — squared, and not a mean.

Loss semantics warning: the transport plan ``T`` has unit total mass while
``Wr`` is a dense cosine-similarity matrix, so identity matching need not have
zero loss (rank-one identity matching can).  Mathematically, zero loss means
``W* == Wr`` for every support pair, not necessarily correct semantic matching;
floating-point rounding/underflow also limits this interpretation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from pmcr.transport import log_sinkhorn

__all__ = ["PrototypeCorrelationMatching"]


def _normalize_cosine(vectors: Tensor) -> Tensor:
    """Overflow-safe L2 normalization with F.normalize's default eps semantics.

    Scale before taking a norm, but retain the original 1e-12 norm floor so
    zero and small vectors behave like division by max(norm, 1e-12).
    """
    if not bool(torch.isfinite(vectors).all()):
        raise ValueError("cosine normalization received non-finite vectors")
    scale = vectors.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scaled = vectors / scale
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    normalized = scaled / torch.maximum(norm, 1e-12 / scale)
    if not bool(torch.isfinite(normalized).all()):
        raise ValueError("cosine normalization produced non-finite vectors")
    return normalized


def _strict_softmax(logits: Tensor) -> Tensor:
    """Softmax guaranteed strictly positive in floating point.

    Choice: entries that underflow to exactly 0 are clamped to the dtype's
    smallest positive normal and the vector is renormalized, so the result is
    still a probability vector (sums to 1) that satisfies the strict
    positivity required by the Sinkhorn solver.
    """
    probs = torch.softmax(logits, dim=-1)
    probs = probs.clamp_min(torch.finfo(probs.dtype).tiny)
    return probs / probs.sum()


class PrototypeCorrelationMatching(nn.Module):
    """Implements paper Eqs. 1-9 as a training auxiliary branch (see module docstring)."""

    def __init__(
        self,
        channels: int,
        prototypes: int = 16,
        heads: int = 1,
        epsilon: float = 0.1,
        sinkhorn_iterations: int = 100,
    ) -> None:
        super().__init__()
        if not isinstance(channels, int) or channels < 1:
            raise ValueError(f"channels must be an int >= 1, got {channels!r}")
        if not isinstance(prototypes, int) or prototypes < 1:
            raise ValueError(f"prototypes must be an int >= 1, got {prototypes!r}")
        if not isinstance(heads, int) or heads < 1:
            raise ValueError(f"heads must be an int >= 1, got {heads!r}")
        if channels % heads != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by heads ({heads})"
            )
        try:
            eps = float(epsilon)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"epsilon must be a finite positive number, got {epsilon!r}"
            ) from exc
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"epsilon must be finite and > 0, got {epsilon!r}")
        if not isinstance(sinkhorn_iterations, int) or sinkhorn_iterations < 1:
            raise ValueError(
                f"sinkhorn_iterations must be an int >= 1, got {sinkhorn_iterations!r}"
            )

        self.channels = channels
        self.prototypes = prototypes
        self.heads = heads
        self.head_dim = channels // heads
        self.epsilon = eps
        self.sinkhorn_iterations = sinkhorn_iterations

        # Eqs. 3-4: separate support/query QKV.  Eq. 5: joint QKV.
        # bias=False: the paper defines pure projection matrices; no norm or
        # residual layers are added anywhere (the paper defines neither).
        self.support_q = nn.Linear(channels, channels, bias=False)
        self.support_k = nn.Linear(channels, channels, bias=False)
        self.support_v = nn.Linear(channels, channels, bias=False)
        self.query_q = nn.Linear(channels, channels, bias=False)
        self.query_k = nn.Linear(channels, channels, bias=False)
        self.query_v = nn.Linear(channels, channels, bias=False)
        self.joint_q = nn.Linear(channels, channels, bias=False)
        self.joint_k = nn.Linear(channels, channels, bias=False)
        self.joint_v = nn.Linear(channels, channels, bias=False)

    # ------------------------------------------------------------------ #
    # helpers                                                            #
    # ------------------------------------------------------------------ #

    def _check_inputs(
        self, support_features: Tensor, query_features: Tensor, support_masks: Tensor
    ) -> tuple[int, int, int, int]:
        for name, tensor in (
            ("support_features", support_features),
            ("query_features", query_features),
        ):
            if not isinstance(tensor, Tensor):
                raise ValueError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.dim() != 4:
                raise ValueError(
                    f"{name} must have shape [B, C, h, w], got {tuple(tensor.shape)}"
                )
            if not torch.is_floating_point(tensor):
                raise ValueError(f"{name} must be a floating point tensor")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} contains non-finite values")
        if query_features.shape[0] != 1:
            raise ValueError(
                "query_features must have shape [1, C, h, w], got "
                f"{tuple(query_features.shape)}"
            )
        num_supports, channels, height, width = support_features.shape
        if num_supports < 1:
            raise ValueError("at least one support sample is required")
        if channels != self.channels:
            raise ValueError(
                f"support_features has {channels} channels, expected {self.channels}"
            )
        if query_features.shape[1] != self.channels:
            raise ValueError(
                f"query_features has {query_features.shape[1]} channels, "
                f"expected {self.channels}"
            )
        if height < 1 or width < 1:
            raise ValueError(
                f"feature map must be non-empty, got h={height}, w={width}"
            )
        query_height, query_width = query_features.shape[2:]
        if query_height < 1 or query_width < 1:
            raise ValueError(
                "query feature map must be non-empty, "
                f"got h={query_height}, w={query_width}"
            )
        if not isinstance(support_masks, Tensor):
            raise ValueError(
                f"support_masks must be a torch.Tensor, got {type(support_masks).__name__}"
            )
        if support_masks.dim() != 3 or tuple(support_masks.shape) != (
            num_supports,
            height,
            width,
        ):
            raise ValueError(
                "support_masks must have shape "
                f"[{num_supports}, {height}, {width}], got {tuple(support_masks.shape)}"
            )
        if support_masks.dtype != torch.bool and not bool(
            ((support_masks == 0) | (support_masks == 1)).all()
        ):
            raise ValueError("support_masks must be binary (values 0 or 1)")
        return num_supports, channels, height, width

    def _select_bases(
        self, left: Tensor, singular: Tensor, right: Tensor,
        num_query_pixels: int, num_fg_pixels: int,
    ) -> tuple[int, Tensor, Tensor, bool]:
        """Keep the numerically significant singular directions (<= prototypes).

        Returns ``(rank, U[:, :r], Vh[:r, :], degenerate)`` with the paired
        bases sign-canonicalized by the largest-magnitude entry of each left
        basis vector.  ``degenerate=True`` marks the documented all-negligible
        fallback (deterministic rank-1 bases).
        """
        cap = min(
            self.prototypes, num_query_pixels, num_fg_pixels, self.channels
        )
        threshold = singular[0] * max(num_query_pixels, num_fg_pixels)
        threshold = threshold * torch.finfo(singular.dtype).eps
        keep = min(cap, int((singular > threshold).sum().item()))
        if keep == 0:
            # Deterministic rank-1 fallback: the affinity carries no
            # numerically resolvable direction (e.g. all-zero features).
            left_k = torch.zeros(
                num_query_pixels, 1, dtype=left.dtype, device=left.device
            )
            left_k[0, 0] = 1.0
            right_k = torch.zeros(
                1, num_fg_pixels, dtype=right.dtype, device=right.device
            )
            right_k[0, 0] = 1.0
            return 1, left_k, right_k, True
        left_k = left[:, :keep]
        right_k = right[:keep, :]
        rows = torch.arange(keep, device=left_k.device)
        pivot = left_k.abs().argmax(dim=0)
        signs = torch.sign(left_k[pivot, rows])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        left_k = left_k * signs.unsqueeze(0)
        right_k = right_k * signs.unsqueeze(1)
        return keep, left_k, right_k, False

    def _sigmoid_attention(
        self,
        prototypes: Tensor,
        pixels: Tensor,
        q_lin: nn.Linear,
        k_lin: nn.Linear,
        v_lin: nn.Linear,
    ) -> Tensor:
        """Eqs. 3/4/5 attention: sigmoid (never softmax) over the pixel axis.

        ``prototypes [r, C]`` are the queries; ``pixels [n, C]`` supply keys
        and values.  Heads split ``channels`` evenly; per-head logits are
        scaled by ``sqrt(head_dim)`` and concatenated back to ``channels``.
        The attended value sum is divided by the exact context-token count
        ``n`` (a mean over the context axis) — a deliberate prototype
        deviation from the printed sum equations, applied identically in all
        three attention stages.  The sigmoid weights remain elementwise and are
        never renormalized to a softmax.  No residual is applied.
        """
        num_tokens, num_context = prototypes.shape[0], pixels.shape[0]
        query = q_lin(prototypes).reshape(
            num_tokens, self.heads, self.head_dim
        ).transpose(0, 1)
        key = k_lin(pixels).reshape(
            num_context, self.heads, self.head_dim
        ).transpose(0, 1)
        value = v_lin(pixels).reshape(
            num_context, self.heads, self.head_dim
        ).transpose(0, 1)
        logits = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        # Sigmoid would hide infinite logits as finite saturation values.
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("attention produced non-finite logits")
        # Context mean: divide the attended sum by the exact context-token
        # count.  Applied identically in all three attention stages so the
        # joint stage stays O(1) and its sigmoid derivative does not vanish.
        attended = (torch.sigmoid(logits) @ value) / num_context
        if not bool(torch.isfinite(attended).all()):
            raise ValueError("attention produced non-finite output")
        return attended.transpose(0, 1).reshape(num_tokens, self.channels)

    # ------------------------------------------------------------------ #
    # forward                                                            #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        support_features: Tensor,
        query_features: Tensor,
        support_masks: Tensor,
    ) -> dict:
        """Run PCM over the support/query encoder features.

        Args:
            support_features: ``[K, C, h, w]`` raw encoder features.
            query_features: ``[1, C, h, w]`` raw encoder features.
            support_masks: ``[K, h, w]`` binary masks at feature resolution.

        Returns:
            ``{"loss_be": scalar tensor, "matches": [per-support dict]}`` where
            each match carries the SVD bases/singular values, raw and refined
            prototypes, attention outputs, ``Mb``/``Wr``/``cost``, marginals,
            ``transport``, ``W_star`` and ``pair_loss`` — enough
            intermediates to verify the target, the attention semantics and
            the transport independently.

        Raises:
            ValueError: on shape/dtype/finiteness violations, non-binary or
                mismatched masks, a support sample with empty foreground, or
                nonfinite numerical intermediates.
            RuntimeError: if Sinkhorn fails its marginal convergence tolerance.
        """
        num_supports, channels, height, width = self._check_inputs(
            support_features, query_features, support_masks
        )
        query_pixels = query_features[0].reshape(channels, -1).transpose(0, 1)
        query_pixels_norm = _normalize_cosine(query_pixels)
        num_query_pixels = query_pixels.shape[0]

        pair_losses: list[Tensor] = []
        matches: list[dict] = []
        for index in range(num_supports):
            flat_mask = support_masks[index].reshape(-1)
            foreground = flat_mask.to(torch.bool)
            num_fg_pixels = int(foreground.sum().item())
            if num_fg_pixels == 0:
                raise ValueError(
                    f"support sample {index} has an empty foreground mask "
                    "(no positive pixels at feature resolution)"
                )
            support_pixels = support_features[index].reshape(
                channels, -1
            ).transpose(0, 1)
            support_fg = support_pixels[foreground]
            support_fg_norm = _normalize_cosine(support_fg)

            # Eq. 1: affinity of normalized raw pixels; compact SVD on the
            # detached affinity (bases detached — see module docstring).
            affinity = query_pixels_norm @ support_fg_norm.transpose(0, 1)
            left, singular, right = torch.linalg.svd(
                affinity.detach(), full_matrices=False
            )
            rank, basis_query, basis_support, degenerate = self._select_bases(
                left, singular, right, num_query_pixels, num_fg_pixels
            )

            # Eq. 2: projection of RAW encoder features on the (detached)
            # bases, so the encoder keeps its gradient.
            prototypes_query = basis_query.transpose(0, 1) @ query_pixels
            prototypes_support = basis_support @ support_fg
            prototypes_query_norm = _normalize_cosine(prototypes_query)
            prototypes_support_norm = _normalize_cosine(prototypes_support)

            # Eq. 9 target: cosine of the PRE-attention prototypes.
            reference = prototypes_support_norm @ prototypes_query_norm.transpose(0, 1)

            # Eq. 7 marginals: pixel-mean similarity of the normalized
            # pre-attention prototypes with normalized pixels, softmaxed.
            row_marginal = _strict_softmax(
                (prototypes_support_norm @ support_fg_norm.transpose(0, 1)).mean(dim=1)
            )
            col_marginal = _strict_softmax(
                (prototypes_query_norm @ query_pixels_norm.transpose(0, 1)).mean(dim=1)
            )

            # Eqs. 3-4: separate sigmoid attention over the respective pixels.
            attention_support = self._sigmoid_attention(
                prototypes_support, support_fg,
                self.support_q, self.support_k, self.support_v,
            )
            attention_query = self._sigmoid_attention(
                prototypes_query, query_pixels,
                self.query_q, self.query_k, self.query_v,
            )

            # Eq. 5: joint sigmoid self-attention over the concatenation.
            joint = torch.cat([attention_support, attention_query], dim=0)
            joint_refined = self._sigmoid_attention(
                joint, joint, self.joint_q, self.joint_k, self.joint_v
            )
            refined_support = joint_refined[:rank]
            refined_query = joint_refined[rank:]

            # Eqs. 6-8: cosine Mb from the refined prototypes (normalized
            # only here), cost = 1 - Mb, Sinkhorn transport, W* = Mb (x) T.
            similarity = _normalize_cosine(refined_support) @ _normalize_cosine(
                refined_query
            ).transpose(0, 1)
            cost = 1.0 - similarity
            transport = log_sinkhorn(
                cost, row_marginal, col_marginal,
                epsilon=self.epsilon, iterations=self.sinkhorn_iterations,
            )
            transported = similarity * transport
            pair_loss = ((transported - reference) ** 2).sum()
            pair_losses.append(pair_loss)
            matches.append({
                "index": index,
                "rank": rank,
                "degenerate_basis": degenerate,
                "num_query_pixels": num_query_pixels,
                "num_fg_pixels": num_fg_pixels,
                "singular_values": singular,
                "bases_query": basis_query,
                "bases_support": basis_support,
                "prototypes_query": prototypes_query,
                "prototypes_support": prototypes_support,
                "attention_query": attention_query,
                "attention_support": attention_support,
                "refined_query": refined_query,
                "refined_support": refined_support,
                "Mb": similarity,
                "Wr": reference,
                "cost": cost,
                "row_marginal": row_marginal,
                "col_marginal": col_marginal,
                "transport": transport,
                "W_star": transported,
                "pair_loss": pair_loss,
            })

        # Eq. 9 prints a sum over the K support pairs (squared Frobenius).
        loss_be = torch.stack(pair_losses).sum()
        return {"loss_be": loss_be, "matches": matches}
