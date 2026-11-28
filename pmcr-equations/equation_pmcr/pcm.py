"""Literal PMCR prototype-correlation equations (paper Eqs. 1-9).

This is a clean, equation-literal foundation.  Every non-paper choice is an
explicit, constructor-supplied hook:

* ``normalizer``         Eq. 7: raw ``S x N`` prototype-pixel scores -> unit mass ``S``.
* ``head_initializer``   called on each of the nine bias-free QKV weights.
* ``svd_fn``             Eq. 1: live economy SVD returning paired ``(U, S, Vh)``.
* ``transport_solver``   Eq. 6: ``(cost, row, col, mu) -> plan``.
* ``transport_for_loss`` identity or fixed-detach plan for Eq. 8/9.

There is deliberately no hidden L2 normalization, attention mean, loss mean,
or marginal renormalization.  The attention equations use the paper's
elementwise sigmoid and a sum over context pixels.  Eq. 8 is the Hadamard
product ``Mb * T``; it is not a transport plan and is never renormalized.

The module processes one support/query pair at a time and requires
``support``/``query`` as ``C x H x W`` and a bool support mask ``H x W`` on the
exact support grid.  It never resizes the mask.  The query grid may differ from
the support grid because the affinity is ``(query pixels) x (support fg)``;
no resizing is performed either way.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor, nn

__all__ = [
    "PaperPCM",
    "equation_1",
    "equation_2",
    "equation_3_attention",
    "equation_4_attention",
    "equation_5_attention",
    "equation_7",
    "equation_8",
    "equation_9",
    "native_svd",
    "canonical_paired_svd",
    "torch_default_head_initializer",
    "xavier_uniform_head_initializer",
    "softmax_dot_mean",
    "l1_dot_mean",
    "squared_score_energy",
    "validate_unit_mass",
]

Normalizer = Callable[[Tensor], Tensor]
HeadInitializer = Callable[[Tensor], None]
SVDFn = Callable[..., tuple[Tensor, Tensor, Tensor]]
TransportSolver = Callable[[Tensor, Tensor, Tensor, float], Tensor]
TransportForLoss = Callable[[Tensor], Tensor]


# --------------------------------------------------------------------------- #
# Validation and explicit hook implementations                                #
# --------------------------------------------------------------------------- #


def _check_2d(name: str, tensor: Tensor) -> None:
    if not isinstance(tensor, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dim() != 2 or tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D tensor, got {tuple(tensor.shape)}")
    if not torch.is_floating_point(tensor):
        raise ValueError(f"{name} must be floating point")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values")


def _check_raw_scores(raw: Tensor) -> None:
    _check_2d("raw prototype-pixel scores", raw)


def validate_unit_mass(
    vector: Tensor,
    *,
    expected_length: int | None = None,
    name: str = "normalizer output",
    sum_atol: float | None = None,
) -> Tensor:
    """Validate a finite, non-negative, unit-mass vector; return it unchanged.

    This enforces the Eq. 7 contract on hook output: reject non-finite values,
    negative entries, the wrong length, and a sum that is not 1 (absolute
    tolerance ``sum_atol``).  Strict positivity is intentionally not required
    here; the transport solver enforces its own strict-positive marginals.
    """
    if not isinstance(vector, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(vector).__name__}")
    if vector.dim() != 1:
        raise ValueError(f"{name} must be 1-D, got shape {tuple(vector.shape)}")
    if expected_length is not None and vector.shape[0] != expected_length:
        raise ValueError(
            f"{name} must have length {expected_length}, got {vector.shape[0]}"
        )
    if vector.shape[0] == 0:
        raise ValueError(f"{name} must be non-empty")
    if not torch.is_floating_point(vector):
        raise ValueError(f"{name} must be floating point")
    if not bool(torch.isfinite(vector).all()):
        raise ValueError(f"{name} contains non-finite values")
    if bool((vector < 0).any()):
        raise ValueError(f"{name} contains negative values")
    total = vector.detach().to(torch.float64).sum().item()
    if sum_atol is None:
        if vector.dtype == torch.float64:
            sum_atol = 1e-8
        elif vector.dtype == torch.float32:
            sum_atol = 1e-6
        else:
            sum_atol = 1e-3
    if abs(total - 1.0) > sum_atol:
        raise ValueError(f"{name} must sum to 1, got {total!r}")
    return vector


def native_svd(matrix: Tensor, *, full_matrices: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Live native economy SVD, without detaching, caching, or rank truncation."""
    _check_2d("svd input", matrix)
    return torch.linalg.svd(matrix, full_matrices=full_matrices)


def canonical_paired_svd(
    matrix: Tensor, *, full_matrices: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """Live SVD with deterministic paired sign canonicalization.

    For each singular triplet the sign is chosen so that the largest-magnitude
    entry of the left singular vector is non-negative.  The same sign is
    applied to the corresponding right singular vector, preserving the
    ``(U_k, Vh_k)`` pairing.  This only resolves the paired sign ambiguity; it
    does not resolve rotations inside a repeated-singular-value subspace.
    """
    U, S, Vh = native_svd(matrix, full_matrices=full_matrices)
    paired_rank = min(U.shape[1], Vh.shape[0], S.numel())
    if paired_rank == 0:
        return U, S, Vh
    U_paired = U[:, :paired_rank]
    Vh_paired = Vh[:paired_rank, :]
    pivot = U_paired[
        U_paired.abs().argmax(dim=0),
        torch.arange(paired_rank, device=U.device),
    ]
    signs = torch.where(
        pivot < 0,
        -torch.ones_like(pivot),
        torch.ones_like(pivot),
    )
    U = torch.cat((U_paired * signs.unsqueeze(0), U[:, paired_rank:]), dim=1)
    Vh = torch.cat((Vh_paired * signs.unsqueeze(1), Vh[paired_rank:, :]), dim=0)
    return U, S, Vh


def torch_default_head_initializer(weight: Tensor) -> None:
    """Keep PyTorch's constructor initialization (explicit no-op hook)."""
    if not isinstance(weight, Tensor) or weight.dim() != 2:
        raise ValueError("head initializer expects a 2-D weight tensor")
    return None


def xavier_uniform_head_initializer(weight: Tensor) -> None:
    """Apply ``nn.init.xavier_uniform_`` in place to one QKV weight."""
    if not isinstance(weight, Tensor) or weight.dim() != 2:
        raise ValueError("head initializer expects a 2-D weight tensor")
    nn.init.xavier_uniform_(weight)


def softmax_dot_mean(raw: Tensor) -> Tensor:
    """Eq. 7 candidate: ``softmax(mean_pixels(raw))`` (strictly positive)."""
    _check_raw_scores(raw)
    scores = raw.mean(dim=1)
    return validate_unit_mass(
        torch.softmax(scores, dim=0), expected_length=raw.shape[0], name="softmax-dot-mean"
    )


def l1_dot_mean(raw: Tensor) -> Tensor:
    """Eq. 7 candidate: positive L1 normalization of ``mean_pixels(raw)``.

    Negative mean scores are rejected explicitly; the mean must have positive
    total mass.  Zero mean entries are allowed by this hook, but the transport
    solver will then reject the non-strict marginal.
    """
    _check_raw_scores(raw)
    scores = raw.mean(dim=1)
    if bool((scores < 0).any()):
        raise ValueError("l1-dot-mean rejects negative mean scores")
    total = scores.sum()
    if not bool(torch.isfinite(total)) or float(total.detach().item()) <= 0.0:
        raise ValueError("l1-dot-mean requires positive finite total mass")
    return validate_unit_mass(
        scores / total, expected_length=raw.shape[0], name="l1-dot-mean"
    )


def squared_score_energy(raw: Tensor) -> Tensor:
    """Local completion candidate: L1-normalized ``mean_pixels(raw**2)``.

    This is not a paper-prescribed Eq. 7 normalizer; it is a local completion
    exposed as an explicit choice.
    """
    _check_raw_scores(raw)
    energy = raw.square().mean(dim=1)
    total = energy.sum()
    if not bool(torch.isfinite(total)) or float(total.detach().item()) <= 0.0:
        raise ValueError("squared-score-energy requires positive finite total mass")
    return validate_unit_mass(
        energy / total, expected_length=raw.shape[0], name="squared-score-energy"
    )


# --------------------------------------------------------------------------- #
# Named equation functions                                                    #
# --------------------------------------------------------------------------- #


def equation_1(
    affinity: Tensor, *, svd_fn: SVDFn = native_svd
) -> tuple[Tensor, Tensor, Tensor]:
    """Eq. 1: economy SVD of the query-pixel x support-foreground affinity.

    Returns paired ``(U, S, Vh)`` with ``U`` of shape ``[query_pixels, r]``,
    ``S`` of shape ``[r]``, and ``Vh`` of shape ``[r, support_fg]`` where
    ``r = min(query_pixels, support_fg)``.  No epsilon rank threshold is
    applied and no detach is introduced.
    """
    _check_2d("affinity", affinity)
    if not callable(svd_fn):
        raise TypeError("svd_fn must be callable")
    result = svd_fn(affinity, full_matrices=False)
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise ValueError("svd_fn must return a (U, S, Vh) triple")
    U, S, Vh = result
    for name, tensor in (("U", U), ("S", S), ("Vh", Vh)):
        if not isinstance(tensor, Tensor):
            raise ValueError(f"svd_fn returned non-tensor {name}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"svd_fn returned non-finite {name}")
    expected_rank = min(affinity.shape)
    if S.dim() != 1 or S.numel() != expected_rank:
        raise ValueError(
            f"svd_fn S must have length {expected_rank}, got {tuple(S.shape)}"
        )
    if U.dim() != 2 or tuple(U.shape) != (affinity.shape[0], expected_rank):
        raise ValueError(
            f"svd_fn U must have shape {(affinity.shape[0], expected_rank)}, "
            f"got {tuple(U.shape)}"
        )
    if Vh.dim() != 2 or tuple(Vh.shape) != (expected_rank, affinity.shape[1]):
        raise ValueError(
            f"svd_fn Vh must have shape {(expected_rank, affinity.shape[1])}, "
            f"got {tuple(Vh.shape)}"
        )
    return U, S, Vh


def equation_2(
    query_pixels: Tensor,
    support_pixels: Tensor,
    U: Tensor,
    Vh: Tensor,
    rank: int,
) -> tuple[Tensor, Tensor]:
    """Eq. 2: paired prototype construction ``F_bq = U^T F_q^T``, ``F_bs = Vh F_s^T``.

    Inputs are ``C x Nq`` query pixels and ``C x Ns`` support foreground
    pixels.  The paired bases are taken from the same SVD; using ``U`` for the
    query and ``Vh`` for the support is required for the reference to reduce to
    the retained singular-value diagonal.
    """
    _check_2d("query_pixels", query_pixels)
    _check_2d("support_pixels", support_pixels)
    if query_pixels.shape[0] != support_pixels.shape[0]:
        raise ValueError("query_pixels and support_pixels must share channels")
    for name, tensor in (("U", U), ("Vh", Vh)):
        if not isinstance(tensor, Tensor) or tensor.dim() != 2:
            raise ValueError(f"{name} must be a 2-D tensor")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains non-finite values")
    if U.shape[0] != query_pixels.shape[1]:
        raise ValueError(
            f"U has {U.shape[0]} query rows, expected {query_pixels.shape[1]}"
        )
    if Vh.shape[1] != support_pixels.shape[1]:
        raise ValueError(
            f"Vh has {Vh.shape[1]} support columns, expected {support_pixels.shape[1]}"
        )
    if U.shape[1] != Vh.shape[0]:
        raise ValueError("U and Vh are not a paired SVD: column/row ranks differ")
    if not isinstance(rank, int) or isinstance(rank, bool) or not 1 <= rank <= U.shape[1]:
        raise ValueError(f"rank must be an int in [1, {U.shape[1]}], got {rank!r}")
    f_bq = U[:, :rank].transpose(0, 1) @ query_pixels.transpose(0, 1)
    f_bs = Vh[:rank, :] @ support_pixels.transpose(0, 1)
    return f_bq, f_bs


def _projected(
    name: str, projection: Callable[[Tensor], Tensor], tokens: Tensor, channels: int
) -> Tensor:
    if not callable(projection):
        raise TypeError(f"{name} projection must be callable")
    projected = projection(tokens)
    if not isinstance(projected, Tensor):
        raise ValueError(f"{name} projection must return a tensor")
    if tuple(projected.shape) != (tokens.shape[0], channels):
        raise ValueError(
            f"{name} projection must return shape {(tokens.shape[0], channels)}, "
            f"got {tuple(projected.shape)}"
        )
    if not bool(torch.isfinite(projected).all()):
        raise ValueError(f"{name} projection returned non-finite values")
    return projected


def _sigmoid_attention(
    tokens: Tensor,
    context: Tensor,
    *,
    q_proj: Callable[[Tensor], Tensor],
    k_proj: Callable[[Tensor], Tensor],
    v_proj: Callable[[Tensor], Tensor],
    heads: int,
) -> Tensor:
    _check_2d("attention tokens", tokens)
    _check_2d("attention context", context)
    channels = tokens.shape[1]
    if context.shape[1] != channels:
        raise ValueError("attention tokens and context must share channels")
    if not isinstance(heads, int) or isinstance(heads, bool) or heads < 1:
        raise ValueError(f"heads must be an int >= 1, got {heads!r}")
    if channels % heads != 0:
        raise ValueError(f"channels ({channels}) must be divisible by heads ({heads})")
    head_dim = channels // heads

    q = _projected("q", q_proj, tokens, channels)
    k = _projected("k", k_proj, context, channels)
    v = _projected("v", v_proj, context, channels)

    token_count = tokens.shape[0]
    context_count = context.shape[0]
    q = q.reshape(token_count, heads, head_dim).transpose(0, 1)
    k = k.reshape(context_count, heads, head_dim).transpose(0, 1)
    v = v.reshape(context_count, heads, head_dim).transpose(0, 1)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
    weights = torch.sigmoid(scores)
    attended = torch.matmul(weights, v)
    return attended.transpose(0, 1).reshape(token_count, channels)


def equation_3_attention(
    prototypes: Tensor,
    pixels: Tensor,
    *,
    q_proj: Callable[[Tensor], Tensor],
    k_proj: Callable[[Tensor], Tensor],
    v_proj: Callable[[Tensor], Tensor],
    heads: int = 1,
) -> Tensor:
    """Eq. 3: support attention ``sigmoid(QK^T/sqrt(d)) V``, summed over pixels."""
    return _sigmoid_attention(
        prototypes, pixels, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, heads=heads
    )


def equation_4_attention(
    prototypes: Tensor,
    pixels: Tensor,
    *,
    q_proj: Callable[[Tensor], Tensor],
    k_proj: Callable[[Tensor], Tensor],
    v_proj: Callable[[Tensor], Tensor],
    heads: int = 1,
) -> Tensor:
    """Eq. 4: query attention, identical literal form to Eq. 3."""
    return _sigmoid_attention(
        prototypes, pixels, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, heads=heads
    )


def equation_5_attention(
    prototypes: Tensor,
    *,
    q_proj: Callable[[Tensor], Tensor],
    k_proj: Callable[[Tensor], Tensor],
    v_proj: Callable[[Tensor], Tensor],
    heads: int = 1,
) -> Tensor:
    """Eq. 5: joint self-attention on concatenated support/query prototypes."""
    return _sigmoid_attention(
        prototypes,
        prototypes,
        q_proj=q_proj,
        k_proj=k_proj,
        v_proj=v_proj,
        heads=heads,
    )


def equation_7(
    prototypes: Tensor, pixels: Tensor, normalizer: Normalizer
) -> Tensor:
    """Eq. 7: normalize the raw ``S x N`` prototype-pixel similarity to mass 1."""
    _check_2d("prototypes", prototypes)
    _check_2d("pixels", pixels)
    if prototypes.shape[1] != pixels.shape[0]:
        raise ValueError("prototypes and pixels must share channels")
    if not callable(normalizer):
        raise TypeError("normalizer must be callable")
    raw = prototypes @ pixels
    unit = normalizer(raw)
    unit = validate_unit_mass(
        unit,
        expected_length=prototypes.shape[0],
        name="normalizer output",
    )
    if unit.dtype != raw.dtype or unit.device != raw.device:
        raise ValueError("normalizer output must match the raw score dtype and device")
    return unit


def equation_8(
    prototypes_s: Tensor,
    prototypes_q: Tensor,
    transport: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Eq. 8: raw ``Mb = F_bs F_bq^T``, ``cost = 1 - Mb``, ``W* = Mb * T``.

    The Hadamard product is the literal equation.  ``W*`` is not a coupling
    and is never renormalized to unit mass.
    """
    _check_2d("support prototypes", prototypes_s)
    _check_2d("query prototypes", prototypes_q)
    if prototypes_s.shape != prototypes_q.shape:
        raise ValueError(
            f"support/query prototype shapes differ: "
            f"{tuple(prototypes_s.shape)} vs {tuple(prototypes_q.shape)}"
        )
    mb = prototypes_s @ prototypes_q.transpose(0, 1)
    cost = 1.0 - mb
    if transport is None:
        return mb, cost, None
    if not isinstance(transport, Tensor) or transport.shape != mb.shape:
        raise ValueError(
            f"transport must have shape {tuple(mb.shape)}, got "
            f"{None if not isinstance(transport, Tensor) else tuple(transport.shape)}"
        )
    if not bool(torch.isfinite(transport).all()) or bool((transport < 0).any()):
        raise ValueError("transport must be finite and non-negative")
    return mb, cost, mb * transport


def equation_9(matched: Tensor, reference: Tensor) -> Tensor:
    """Eq. 9: SUM of squared Frobenius differences (not a mean)."""
    if not isinstance(matched, Tensor) or not isinstance(reference, Tensor):
        raise ValueError("matched and reference must be tensors")
    if matched.shape != reference.shape:
        raise ValueError(
            f"matched/reference shapes differ: "
            f"{tuple(matched.shape)} vs {tuple(reference.shape)}"
        )
    if not bool(torch.isfinite(matched).all()) or not bool(torch.isfinite(reference).all()):
        raise ValueError("matched/reference contain non-finite values")
    return (matched - reference).square().sum()


# --------------------------------------------------------------------------- #
# Module                                                                      #
# --------------------------------------------------------------------------- #


class PaperPCM(nn.Module):
    """One-pair PMCR prototype-correlation branch implementing Eqs. 1-9.

    Args:
        channels: feature channels ``C`` (default 256).
        prototypes: requested prototype count ``S`` (default 16), truncated to
            the live SVD rank ``min(S, query_pixels, support_fg)``.
        heads: attention heads (default 1); ``channels`` must be divisible.
        mu: Eq. 6 entropy strength (default 0.1), passed unchanged to the solver.
        normalizer: required Eq. 7 hook ``S x N -> S`` unit-mass vector.
        head_initializer: required hook called once per QKV weight with the
            weight tensor (may initialize in place or return a same-shaped
            tensor).
        svd_fn: required live SVD hook, called as ``svd_fn(affinity,
            full_matrices=False)``.
        transport_solver: required Eq. 6 hook ``(cost, row, col, mu) -> plan``.
        transport_for_loss: required loss-side hook, e.g. identity or fixed
            detach.

    There are no default hooks: every modelling choice is explicit.
    """

    def __init__(
        self,
        channels: int = 256,
        prototypes: int = 16,
        heads: int = 1,
        mu: float = 0.1,
        *,
        normalizer: Normalizer,
        head_initializer: HeadInitializer,
        svd_fn: SVDFn,
        transport_solver: TransportSolver,
        transport_for_loss: TransportForLoss,
    ) -> None:
        super().__init__()
        if not isinstance(channels, int) or isinstance(channels, bool) or channels < 1:
            raise ValueError(f"channels must be an int >= 1, got {channels!r}")
        if not isinstance(prototypes, int) or isinstance(prototypes, bool) or prototypes < 1:
            raise ValueError(f"prototypes must be an int >= 1, got {prototypes!r}")
        if not isinstance(heads, int) or isinstance(heads, bool) or heads < 1:
            raise ValueError(f"heads must be an int >= 1, got {heads!r}")
        if channels % heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by heads ({heads})")
        try:
            mu_value = float(mu)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"mu must be a finite positive number, got {mu!r}") from exc
        if not math.isfinite(mu_value) or mu_value <= 0.0:
            raise ValueError(f"mu must be finite and > 0, got {mu!r}")
        for name, hook in (
            ("normalizer", normalizer),
            ("head_initializer", head_initializer),
            ("svd_fn", svd_fn),
            ("transport_solver", transport_solver),
            ("transport_for_loss", transport_for_loss),
        ):
            if not callable(hook):
                raise TypeError(f"{name} must be callable")

        self.channels = channels
        self.prototypes = prototypes
        self.heads = heads
        self.head_dim = channels // heads
        self.mu = mu_value
        self.normalizer = normalizer
        self.head_initializer = head_initializer
        self.svd_fn = svd_fn
        self.transport_solver = transport_solver
        self.transport_for_loss = transport_for_loss

        # Nine independent, bias-free Linear projections: 3 QKV sets x 3 stages.
        self.support_q = nn.Linear(channels, channels, bias=False)
        self.support_k = nn.Linear(channels, channels, bias=False)
        self.support_v = nn.Linear(channels, channels, bias=False)
        self.query_q = nn.Linear(channels, channels, bias=False)
        self.query_k = nn.Linear(channels, channels, bias=False)
        self.query_v = nn.Linear(channels, channels, bias=False)
        self.joint_q = nn.Linear(channels, channels, bias=False)
        self.joint_k = nn.Linear(channels, channels, bias=False)
        self.joint_v = nn.Linear(channels, channels, bias=False)

        for linear in self._linear_heads():
            result = self.head_initializer(linear.weight)
            if result is not None:
                if not isinstance(result, Tensor) or result.shape != linear.weight.shape:
                    raise ValueError(
                        "head_initializer must return None or a same-shaped tensor"
                    )
                with torch.no_grad():
                    linear.weight.copy_(result)
            if not bool(torch.isfinite(linear.weight).all()):
                raise ValueError("head_initializer produced non-finite weights")

    def _linear_heads(self) -> tuple[nn.Linear, ...]:
        return (
            self.support_q,
            self.support_k,
            self.support_v,
            self.query_q,
            self.query_k,
            self.query_v,
            self.joint_q,
            self.joint_k,
            self.joint_v,
        )

    @staticmethod
    def _check_feature(name: str, tensor: Tensor) -> None:
        if not isinstance(tensor, Tensor):
            raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dim() != 3:
            raise ValueError(f"{name} must be C x H x W, got {tuple(tensor.shape)}")
        if tensor.shape[0] == 0 or tensor.shape[1] == 0 or tensor.shape[2] == 0:
            raise ValueError(f"{name} must have non-empty C, H, W")
        if not torch.is_floating_point(tensor):
            raise ValueError(f"{name} must be floating point")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains non-finite values")

    def forward(self, support: Tensor, query: Tensor, mask: Tensor) -> dict:
        """Compute Eqs. 1-9 for one support/query pair.

        Returns a dict with ``loss_be``, raw ``mb``, raw ``reference``, the
        solver ``transport`` plan, and ``diagnostics``.  The mask must be a
        bool tensor exactly on the support grid; it is never resized.
        """
        self._check_feature("support", support)
        self._check_feature("query", query)
        if support.shape[0] != self.channels:
            raise ValueError(
                f"support has {support.shape[0]} channels, expected {self.channels}"
            )
        if query.shape[0] != self.channels:
            raise ValueError(
                f"query has {query.shape[0]} channels, expected {self.channels}"
            )
        if support.dtype != query.dtype or support.device != query.device:
            raise ValueError("support and query must share dtype and device")
        if not isinstance(mask, Tensor):
            raise ValueError(f"mask must be a torch.Tensor, got {type(mask).__name__}")
        if mask.dtype != torch.bool:
            raise ValueError(f"mask must be bool, got {mask.dtype}")
        if mask.dim() != 2 or tuple(mask.shape) != tuple(support.shape[1:]):
            raise ValueError(
                f"mask must have the exact support grid {tuple(support.shape[1:])}, "
                f"got {tuple(mask.shape)}"
            )
        if mask.device != support.device:
            raise ValueError("mask must share the support device")
        flat_mask = mask.reshape(-1)
        if not bool(flat_mask.any()):
            raise ValueError("mask contains no foreground pixels")

        support_pixels = support.reshape(self.channels, -1)
        query_pixels = query.reshape(self.channels, -1)
        support_fg = support_pixels[:, flat_mask]
        if support_fg.shape[1] == 0:
            raise ValueError("mask selected no support foreground features")

        # Eq. 1: live affinity over all query pixels x selected support pixels.
        affinity = query_pixels.transpose(0, 1) @ support_fg
        U, singular, Vh = equation_1(affinity, svd_fn=self.svd_fn)
        rank = min(self.prototypes, U.shape[1], Vh.shape[0])
        if rank < 1:
            raise ValueError("SVD produced no usable prototype dimension")

        # Eq. 2: paired prototypes, S x C each.
        f_bq, f_bs = equation_2(query_pixels, support_fg, U, Vh, rank)

        # Eqs. 3-5: sigmoid attention sums, then joint concatenated attention.
        a_s = equation_3_attention(
            f_bs,
            support_fg.transpose(0, 1),
            q_proj=self.support_q,
            k_proj=self.support_k,
            v_proj=self.support_v,
            heads=self.heads,
        )
        a_q = equation_4_attention(
            f_bq,
            query_pixels.transpose(0, 1),
            q_proj=self.query_q,
            k_proj=self.query_k,
            v_proj=self.query_v,
            heads=self.heads,
        )
        f_b = torch.cat((a_s, a_q), dim=0)
        f_tilde = equation_5_attention(
            f_b,
            q_proj=self.joint_q,
            k_proj=self.joint_k,
            v_proj=self.joint_v,
            heads=self.heads,
        )
        f_tilde_s = f_tilde[:rank]
        f_tilde_q = f_tilde[rank:]

        # Eq. 7: marginals from the pre-attention prototypes, raw scores.
        row = equation_7(f_bs, support_fg, self.normalizer)
        col = equation_7(f_bq, query_pixels, self.normalizer)

        # Eq. 8: raw Mb and cost = 1 - Mb.
        mb, cost, _ = equation_8(f_tilde_s, f_tilde_q)
        transport = self.transport_solver(cost, row, col, self.mu)
        if not isinstance(transport, Tensor):
            raise ValueError("transport_solver must return a tensor")
        if transport.shape != cost.shape:
            raise ValueError(
                f"transport_solver returned shape {tuple(transport.shape)}, "
                f"expected {tuple(cost.shape)}"
            )
        if not torch.is_floating_point(transport):
            raise ValueError("transport_solver must return a floating plan")
        if not bool(torch.isfinite(transport).all()):
            raise ValueError("transport_solver returned non-finite values")
        if bool((transport < 0).any()):
            raise ValueError("transport_solver returned negative values")

        transport_loss = self.transport_for_loss(transport)
        if not isinstance(transport_loss, Tensor) or transport_loss.shape != transport.shape:
            raise ValueError("transport_for_loss must return a same-shaped tensor")
        if not bool(torch.isfinite(transport_loss).all()):
            raise ValueError("transport_for_loss returned non-finite values")
        if bool((transport_loss < 0).any()):
            raise ValueError("transport_for_loss returned negative values")

        # Eq. 8: W* = Mb * T.  This is NOT a marginal/coupling and is never
        # renormalized.  Eq. 9: sum of squared differences against the raw
        # pre-attention prototype dot-product reference.
        matched = mb * transport_loss
        reference = f_bs @ f_bq.transpose(0, 1)
        loss_be = equation_9(matched, reference)

        with torch.no_grad():
            row_l1 = (
                transport.detach().to(torch.float64).sum(dim=1)
                - row.detach().to(torch.float64)
            ).abs().sum().item()
            col_l1 = (
                transport.detach().to(torch.float64).sum(dim=0)
                - col.detach().to(torch.float64)
            ).abs().sum().item()

        diagnostics = {
            "rank": rank,
            "requested_prototypes": self.prototypes,
            "channels": self.channels,
            "heads": self.heads,
            "head_dim": self.head_dim,
            "mu": self.mu,
            "support_grid": tuple(support.shape[1:]),
            "query_grid": tuple(query.shape[1:]),
            "support_pixels": int(support_pixels.shape[1]),
            "query_pixels": int(query_pixels.shape[1]),
            "support_foreground_pixels": int(support_fg.shape[1]),
            "singular_values": singular.detach().clone(),
            "row_marginal": row.detach().clone(),
            "col_marginal": col.detach().clone(),
            "transport_loss": transport_loss,
            "matched": matched.detach().clone(),
            "transport_row_l1": row_l1,
            "transport_col_l1": col_l1,
            "normalizer_name": getattr(self.normalizer, "__name__", repr(self.normalizer)),
            "svd_fn_name": getattr(self.svd_fn, "__name__", repr(self.svd_fn)),
            "transport_solver_name": getattr(
                self.transport_solver, "__name__", repr(self.transport_solver)
            ),
            "transport_for_loss_name": getattr(
                self.transport_for_loss, "__name__", repr(self.transport_for_loss)
            ),
        }
        return {
            "loss_be": loss_be,
            "mb": mb,
            "reference": reference,
            "transport": transport,
            "diagnostics": diagnostics,
        }
