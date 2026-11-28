"""Paper-defined Prototype Correlation Matching (PCM), Eqs. 1-9.

This module is a fresh reconstruction that contains **only** what the paper states,
plus explicitly declared knobs for what it does not.  Rescaling, ranking, detaching,
clipping and normalisation happen only through the named knobs below (including the
log-floor solver guard).

Specified by the paper (content fixed; the Eq. 6 solver convention is explicit)
------------------------------------------------------------------------------
Eq. 1  ``W_i = U Σ_s V`` : truncated SVD of the support/query pixel affinity,
       keeping the largest ``S`` singular values.
Eq. 2  ``F^bq = U^T F^q``, ``F^bs_i = V F^s_i``.
Eq. 3  ``A_s^h = σ(F^bs W^s_q ((F̃s)^T W^s_k)^T / √d) (F̃s)^T W^s_v``, sigmoid.
Eq. 4  same as Eq. 3 for the query side.
Eq. 5  ``A_b^h = σ(F_b W^b_q (F_b W^b_k)^T / √d) F_b W^b_v`` over the concatenated
       ``2S`` prototypes; heads are concatenated along the feature dimension.
Eq. 6  ``min_T Tr(T^T (1 - Mb)) + µ φ(T)``, ``φ(T) = -Σ T log T``, ``µ = 0.1``.
       This printed objective is concave in ``T``, so it is not the convex
       entropic OT problem that Sinkhorn solves.  Neither selectable kernel is
       a literal minimizer of Eq. 6; ``transport_convention`` names the chosen
       kernel and the default preserves the historical one.  ``kernel_shift``
       selects a detached global or per-row cost minimum.  The row form only adds
       a per-row constant to the log kernel, which the first row scaling absorbs;
       it is an exact numerical gauge, not a changed transport method.
Eq. 7  ``T1 = u``, ``T^T1 = v``, ``Σu = Σv = 1`` (unit mass).
Eq. 8  ``W*_i = Mb ⊙ T*``.
Eq. 9  ``L_be = Σ_i ‖W*_i - W^r_i‖²_F``, ``W^r_i = F^bs_i (F^bq)^T``.

Not specified by the paper (each one is a config field or callable)
-------------------------------------------------------------------
The functional form of normalisation ``N`` in Eq. 7, the SVD backend, and the
Sinkhorn iteration budget/tolerance are unspecified. Page 9 does specify ``S=16``,
``H=1``, and ``Dl=d=256``. Feature transforms and non-default similarities are
explicit departures when they alter the printed matrix products. The defaults
preserve the historical kernel and unit-mass marginals; these compatibility
defaults do not identify an author-faithful executable configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "PaperPCM",
    "PaperPCMConfig",
    "identity_features",
    "softmax_cosine_mean",
    "softmax_dot_mean",
    "log_softmax_cosine_mean",
    "log_softmax_dot_mean",
    "l1_cosine_mean",
    "l1_dot_mean",
    "squared_frobenius_sum",
    "squared_frobenius_mean_over_s",
    "squared_frobenius_mean_over_s2",
    "gpu_svd",
    "cpu64_svd",
    "cpu_detached_svd",
    "dot_similarity",
    "cosine_similarity",
    "unit_rms_features",
    "noop_head_initializer",
    "identity_transport",
    "fixed_transport_plan",
]

_EPS = 1e-12


class _ColumnRootFailure(RuntimeError):
    """LIVE column-root guard failure carrying the stats completed so far."""

    def __init__(self, reason: str, stats: dict) -> None:
        super().__init__(reason)
        self.stats = stats


class _ColumnBlockRefusal(RuntimeError):
    """Control-only residual-block properness refusal carrying its stats."""

    def __init__(self, reason: str, stats: dict) -> None:
        super().__init__(reason)
        self.stats = stats


def _callable_name(fn) -> str:
    return getattr(fn, "__name__", type(fn).__name__)


# ---------------------------------------------------------------------------
# Eq. 7 : the normalisation N  (NOT specified by the paper)
# ---------------------------------------------------------------------------


class MarginalFn(Protocol):
    """Eq. 7 ``u = N(F^bs F^s)``: prototypes and pixels -> a marginal summing to 1.

    Each implementation owns both the pixel reduction and the prototype normalisation,
    because the paper fixes neither. Signed inputs require an explicit choice of
    mapping to nonnegative marginals; numerical admissibility does not identify
    the authors' choice.
    """

    __name__: str

    def __call__(self, prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor: ...


def _unit_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(_EPS)


def _unit_cols(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=0, keepdim=True).clamp_min(_EPS)


def softmax_cosine_mean(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Softmax over prototypes of the mean cosine similarity to the pixels.

    A bounded-input local completion of the unspecified normalizer. This is not
    prescribed by Eq. 7, and its numerical behavior does not establish fidelity.
    """
    block = _unit_rows(prototypes) @ _unit_cols(pixels)
    return torch.softmax(block.mean(dim=1), dim=0)


def softmax_dot_mean(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Softmax of the mean raw inner product (literal similarity, unstable scale)."""
    return torch.softmax((prototypes @ pixels).mean(dim=1), dim=0)


def l1_cosine_mean(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """L1 normalisation of the mean cosine similarity, zero-clamped."""
    block = _unit_rows(prototypes) @ _unit_cols(pixels)
    weights = block.mean(dim=1).clamp_min(0.0)
    total = weights.sum()
    if not bool(torch.isfinite(total)) or float(total.detach()) <= 0.0:
        raise RuntimeError("Eq. 7 marginal has zero mass; no transport plan exists")
    marginal = weights / total
    if bool((marginal <= 0).any()):
        raise RuntimeError(
            "L1 marginals leave zero-mass prototypes; use softmax_cosine_mean instead"
        )
    return marginal


def l1_dot_mean(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """L1 normalisation of the mean raw inner product (literal, signed)."""
    weights = (prototypes @ pixels).mean(dim=1).clamp_min(0.0)
    total = weights.sum()
    if not bool(torch.isfinite(total)) or float(total.detach()) <= 0.0:
        raise RuntimeError("Eq. 7 marginal has zero mass; no transport plan exists")
    marginal = weights / total
    if bool((marginal <= 0).any()):
        raise RuntimeError(
            "L1 marginals over signed similarities leave zero-mass prototypes"
        )
    return marginal


class LogMarginalFn(Protocol):
    """Optional logarithmic Eq. 7 marginal: ``log N(F^bs F^s)``.

    The returned vector must be finite and normalized (``logsumexp == 0``).  It is
    consumed directly by the log-space solver, avoiding an ``exp``/``log`` roundtrip
    that underflows for strongly peaked softmax marginals.
    """

    __name__: str

    def __call__(self, prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor: ...


def log_softmax_dot_mean(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Log of :func:`softmax_dot_mean`: same unscaled mean raw inner product."""
    return torch.log_softmax((prototypes @ pixels).mean(dim=1), dim=0)


def log_softmax_cosine_mean(prototypes: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Log of :func:`softmax_cosine_mean`: same mean cosine similarity scores."""
    block = _unit_rows(prototypes) @ _unit_cols(pixels)
    return torch.log_softmax(block.mean(dim=1), dim=0)


class SimilarityFn(Protocol):
    """How two prototype sets are compared for Mb (Eq. 8) and W^r (Eq. 9)."""

    __name__: str

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor: ...


def dot_similarity(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Literal reading of ``Mb = F̃s_b (F̃q_b)^T``: a plain inner product."""
    return left @ right.transpose(0, 1)


def cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Unit-norm prototypes before the inner product.

    Not stated in the paper, but Eq. 6 (``µ = 0.1``) and the reported ``λ₁ = 0.5``
    are only meaningful when ``Mb`` is O(1): with a plain inner product the cost
    ``1 - Mb`` is thousands and the entropic transport degenerates into ``u vᵀ``.
    """
    unit_left = left / left.norm(dim=-1, keepdim=True).clamp_min(_EPS)
    unit_right = right / right.norm(dim=-1, keepdim=True).clamp_min(_EPS)
    return unit_left @ unit_right.transpose(0, 1)


class ReductionFn(Protocol):
    """How Eq. 9's per-shot Frobenius term is reduced."""

    __name__: str

    def __call__(self, difference: torch.Tensor) -> torch.Tensor: ...


def squared_frobenius_sum(difference: torch.Tensor) -> torch.Tensor:
    """Literal Eq. 9: ``‖·‖²_F``, summed over both matrix axes, no divisor."""
    return difference.pow(2).sum()


def squared_frobenius_mean_over_s(difference: torch.Tensor) -> torch.Tensor:
    """Hypothesis only: divide by ``S``."""
    return difference.pow(2).sum() / difference.shape[0]


def squared_frobenius_mean_over_s2(difference: torch.Tensor) -> torch.Tensor:
    """Hypothesis only: divide by ``S²`` (what ``F.mse_loss`` would do)."""
    return difference.pow(2).mean()


# ---------------------------------------------------------------------------
# initialisation and Eq. 8 gradient hooks (NOT specified by the paper)
# ---------------------------------------------------------------------------


class HeadInitializerFn(Protocol):
    """Called once per Eq. 3-5 projection map, in construction order."""

    __name__: str

    def __call__(self, layer: nn.Linear, role: str) -> None: ...


def noop_head_initializer(layer: nn.Linear, role: str) -> None:
    """Default: leave the constructor's ``reset_parameters`` values untouched.

    No RNG is drawn, so construction keeps the historical module weights and
    global RNG state exactly.  A supplied callback may change values in place but
    must leave the full trainable, bias-free weight map in place.
    """
    return None


class TransportForLossFn(Protocol):
    """Selects the gradient path received by Eq. 8's ``W*_i = Mb ⊙ T*``."""

    __name__: str

    def __call__(self, transport: torch.Tensor) -> torch.Tensor: ...


def identity_transport(transport: torch.Tensor) -> torch.Tensor:
    """Default (unrolled): use the solved ``T`` unchanged, gradients included."""
    return transport


def fixed_transport_plan(transport: torch.Tensor) -> torch.Tensor:
    """Use the solved ``T`` values while detaching only its Eq. 8 gradient path.

    Constraints, cost, convergence checks and diagnostics keep the original
    solved ``T``; only the ``W*`` junction of Eq. 9 sees the detached plan.
    """
    return transport.detach()


# ---------------------------------------------------------------------------
# Eq. 1 backend and feature transform (NOT specified by the paper)
# ---------------------------------------------------------------------------


class SvdFn(Protocol):
    __name__: str

    def __call__(self, affinity: torch.Tensor, prototypes: int) -> tuple[torch.Tensor, torch.Tensor]: ...


def gpu_svd(affinity: torch.Tensor, prototypes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable truncated SVD on the working device (paper: "on a GPU")."""
    u, _sigma, vh = torch.linalg.svd(affinity, full_matrices=False)
    keep = min(int(prototypes), int(u.shape[1]))
    return u[:, :keep], vh[:keep, :]


def cpu64_svd(affinity: torch.Tensor, prototypes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable truncated SVD promoted live to float64 on the CPU.

    This is an opt-in numerical helper, not the paper's unspecified Eq. 1 backend.
    ``affinity`` must be a floating, non-complex real matrix.  The matrix is cast
    live to float64 on the CPU, ``torch.linalg.svd(..., full_matrices=False)`` is
    applied there, and the leading ``min(prototypes, columns)`` bases are cast
    back to the input device and dtype.  Autograd stays live across both casts:
    nothing is detached, rank-filtered, sign-canonicalised, rescaled by the
    singular values, or normalised.  The sign convention is whatever the native
    float64 CPU SVD returns (uncanonicalised, possibly differing between LAPACK
    versions); the paired ``u``/``vh`` are returned as computed.
    """
    if not isinstance(affinity, torch.Tensor) or not affinity.is_floating_point():
        raise TypeError(
            "cpu64_svd requires a floating, non-complex matrix, got "
            f"{type(affinity).__name__ if not isinstance(affinity, torch.Tensor) else affinity.dtype}"
        )
    device, dtype = affinity.device, affinity.dtype
    work = affinity.to(device="cpu", dtype=torch.float64)
    u, _sigma, vh = torch.linalg.svd(work, full_matrices=False)
    keep = min(int(prototypes), int(u.shape[1]))
    return (
        u[:, :keep].to(device=device, dtype=dtype),
        vh[:keep, :].to(device=device, dtype=dtype),
    )


def cpu_detached_svd(affinity: torch.Tensor, prototypes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU float32 SVD with detached bases (a fallback, not the paper's method)."""
    cpu = affinity.detach().to(device="cpu", dtype=torch.float32)
    u, _sigma, vh = torch.linalg.svd(cpu, full_matrices=False)
    keep = min(int(prototypes), int(u.shape[1]))
    u = u[:, :keep].to(device=affinity.device, dtype=affinity.dtype).detach()
    vh = vh[:keep, :].to(device=affinity.device, dtype=affinity.dtype).detach()
    return u, vh


class FeatureFn(Protocol):
    __name__: str

    def __call__(self, features: torch.Tensor) -> torch.Tensor: ...


def identity_features(features: torch.Tensor) -> torch.Tensor:
    """Literal default: the paper applies no transform between encoder and Eqs. 1-5."""
    return features


def unit_rms_features(features: torch.Tensor) -> torch.Tensor:
    """Rescale each channel vector to unit RMS (a departure, kept selectable only)."""
    mean_square = features.pow(2).mean(dim=0, keepdim=True)
    return features / (mean_square + _EPS).sqrt()


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperPCMConfig:
    """Equations fixed, unspecified choices explicit."""

    channels: int = 256                       # Dl -- specified on p. 9
    prototypes: int = 16                      # S  -- specified on p. 9
    heads: int = 1                            # H  -- specified on p. 9
    mu: float = 0.1                           # Eq. 6 -- specified
    marginal: MarginalFn = l1_dot_mean         # Eq. 7 N -- unspecified local completion;
                                              # retained for compatibility, not prescribed.
                                              # It can fail on signed inputs.
    log_marginal: LogMarginalFn | None = None  # Optional logarithmic form of N.  When set it
                                              # is used instead of ``marginal``; the
                                              # probability path is unchanged.
    reduction: ReductionFn = squared_frobenius_sum  # Eq. 9 -- printed as a plain sum
    svd: SvdFn = gpu_svd                      # Eq. 1 -- unspecified backend
    similarity: SimilarityFn = dot_similarity  # Eqs. 8–9 print raw matrix products;
                                              # cosine is a selectable departure.
    features: FeatureFn = identity_features   # pre-Eq. 1 -- unspecified
    iterations: int = 100                     # "several" -- unspecified
    tolerance: float = 1e-4
    log_floor: float | None = -80.0            # exp() underflow guard.  When active it
                                              # modifies the kernel, so the run is a guarded
                                              # solver, not the exact selected convention;
                                              # diagnostics expose ``log_floor_active``.
                                              # ``None`` disables every clamp.
    marginal_mass: float = 1.0                # Eq. 7 -- unit probability mass (literal).
                                              # Any other value scales both marginals and
                                              # the coupling mass; it does not match Eq. 9's
                                              # reference mass.  A labelled departure.
    normalize_operands: bool = False          # Eq. 9 -- literal compares raw matrices.
                                              # Normalising divides each operand by its live
                                              # absolute L1 sum (no epsilon floor).  A
                                              # labelled, scale-free departure.
    transport_convention: str = "legacy_positive_cost"
                                              # Historical kernel (default) vs standard
                                              # convex entropic OT.  Neither solves the
                                              # printed concave Eq. 6 objective; the default
                                              # preserves the prior kernel behavior.
    kernel_shift: str = "global"              # Numerical gauge for the Eq. 6 cost before
                                              # the sign and 1/mu: a detached global
                                              # minimum (historical default) or one
                                              # detached minimum per row.  The row form
                                              # only adds a per-row log-kernel constant,
                                              # absorbed by the first Sinkhorn row
                                              # scaling, so T, Mb, Eq. 9 and gradients
                                              # are mathematically unchanged.
    head_initializer: HeadInitializerFn = noop_head_initializer
                                              # Paper silent.  Invoked once per Eq. 3-5
                                              # map after construction, under no_grad.
                                              # The default draws no RNG and keeps the
                                              # existing ``reset_parameters`` weights.
    transport_for_loss: TransportForLossFn = identity_transport
                                              # Paper silent.  Applied only at Eq. 8's
                                              # ``W* = Mb ⊙ T`` junction; the default
                                              # unrolls the solved T.  The named
                                              # fixed_transport_plan detaches only that
                                              # loss gradient path.
    transport_backend: str = "native"         # Explicit numerical backend: the historical
                                              # native tensor path or an opt-in float64
                                              # CPU solve whose result is cast back.
    adaptive_sinkhorn: bool = False           # Stop early only when the existing
                                              # convergence gates pass at a check point.
    sinkhorn_check_interval: int = 25         # Iterations between adaptive gate checks.
    epsilon_scaling: bool = False             # Opt-in epsilon-scaling homotopy for the
                                              # Eq. 6 solver.  Requires adaptive gates
                                              # and no log-floor clamp; ``iterations``
                                              # is the global cap across every stage.
    column_preconditioner: bool = False        # Opt-in LIVE column-potential correction
                                              # inside the cpu64 homotopy.  Requires
                                              # ``transport_backend='cpu64'``,
                                              # epsilon scaling, adaptive gates and no
                                              # log-floor clamp.
    column_policy: str = "single-column-once"  # Opt-in correction schedule inside the
                                              # column-mode homotopy: one scalar column
                                              # root per stage (historical default) or a
                                              # verified residual-block line search after
                                              # every failed 25-round check.

    def __post_init__(self) -> None:
        if self.channels <= 0:
            raise ValueError("channels must be positive")
        if not 0 < self.prototypes <= self.channels:
            raise ValueError("prototypes (S) must be in 1..channels")
        if self.heads <= 0 or self.channels % self.heads != 0:
            raise ValueError("heads (H) must divide channels so that d = Dl / H")
        if not math.isfinite(self.mu) or self.mu <= 0.0:
            raise ValueError("mu must be finite and positive")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive")
        if self.transport_convention not in ("legacy_positive_cost", "standard_convex"):
            raise ValueError(
                "transport_convention must be 'legacy_positive_cost' or 'standard_convex'"
            )
        if self.kernel_shift not in ("global", "row"):
            raise ValueError("kernel_shift must be 'global' or 'row'")
        if self.log_marginal is not None and not callable(self.log_marginal):
            raise ValueError("log_marginal must be callable or None")
        if not callable(self.head_initializer):
            raise ValueError("head_initializer must be callable")
        if not callable(self.transport_for_loss):
            raise ValueError("transport_for_loss must be callable")
        if self.transport_backend not in ("native", "cpu64"):
            raise ValueError("transport_backend must be 'native' or 'cpu64'")
        if not isinstance(self.adaptive_sinkhorn, bool):
            raise ValueError("adaptive_sinkhorn must be a bool")
        if (isinstance(self.sinkhorn_check_interval, bool)
                or not isinstance(self.sinkhorn_check_interval, int)
                or self.sinkhorn_check_interval <= 0):
            raise ValueError("sinkhorn_check_interval must be a positive integer")
        if not isinstance(self.epsilon_scaling, bool):
            raise ValueError("epsilon_scaling must be a bool")
        if self.epsilon_scaling:
            if not self.adaptive_sinkhorn:
                raise ValueError(
                    "epsilon_scaling requires adaptive_sinkhorn=True"
                )
            if self.log_floor is not None:
                raise ValueError("epsilon_scaling requires log_floor=None")
        if not isinstance(self.column_preconditioner, bool):
            raise ValueError("column_preconditioner must be a bool")
        if self.column_preconditioner:
            if self.sinkhorn_check_interval != 25:
                raise ValueError(
                    "column_preconditioner requires sinkhorn_check_interval=25 "
                    "(the column-mode cadence is fixed)")
            if self.transport_backend != "cpu64":
                raise ValueError(
                    "column_preconditioner requires transport_backend='cpu64'"
                )
            if not self.epsilon_scaling:
                raise ValueError("column_preconditioner requires epsilon_scaling=True")
            if not self.adaptive_sinkhorn:
                raise ValueError(
                    "column_preconditioner requires adaptive_sinkhorn=True"
                )
            if self.log_floor is not None:
                raise ValueError("column_preconditioner requires log_floor=None")
        if self.column_policy not in (
                "single-column-once", "residual-block-per-check"):
            raise ValueError(
                "column_policy must be 'single-column-once' or "
                "'residual-block-per-check'")
        if (self.column_policy == "residual-block-per-check"
                and not self.column_preconditioner):
            raise ValueError(
                "column_policy='residual-block-per-check' requires "
                "column_preconditioner=True")


# ---------------------------------------------------------------------------
# the module
# ---------------------------------------------------------------------------


class PaperPCM(nn.Module):
    """Eqs. 1-9, multi-shot, with every unspecified choice injected via config."""

    def __init__(self, config: PaperPCMConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else PaperPCMConfig()
        channels = self.config.channels
        # Eq. 3-5 project Dl -> d per head; a full Dl -> Dl map holds all H heads.
        # Creation order is part of the construction contract; the optional
        # initializer is called once per map, immediately after creation.
        self.w_s_q = self._make_head(channels, "w_s_q")
        self.w_s_k = self._make_head(channels, "w_s_k")
        self.w_s_v = self._make_head(channels, "w_s_v")
        self.w_q_q = self._make_head(channels, "w_q_q")
        self.w_q_k = self._make_head(channels, "w_q_k")
        self.w_q_v = self._make_head(channels, "w_q_v")
        self.w_b_q = self._make_head(channels, "w_b_q")
        self.w_b_k = self._make_head(channels, "w_b_k")
        self.w_b_v = self._make_head(channels, "w_b_v")
        weights = tuple(self.parameters())
        storages = {(weight.device, weight.untyped_storage().data_ptr())
                    for weight in weights}
        if len(weights) != 9 or len(storages) != 9:
            raise ValueError("head_initializer must preserve nine independent weight storages")

    def _make_head(self, channels: int, role: str) -> nn.Linear:
        """Create one bias-free map and apply the configured initializer once."""
        layer = nn.Linear(channels, channels, bias=False)
        weight = layer.weight
        with torch.no_grad():
            self.config.head_initializer(layer, role)
        current = getattr(layer, "weight", None)
        if getattr(layer, "bias", None) is not None:
            raise ValueError(f"head_initializer must leave {role} bias-free")
        if current is not weight:
            raise ValueError(
                f"head_initializer must not replace or share the {role} weight Parameter"
            )
        if not isinstance(current, nn.Parameter):
            raise ValueError(f"head_initializer must leave {role} weight a Parameter")
        if tuple(current.shape) != (channels, channels):
            raise ValueError(
                f"head_initializer must preserve the {role} weight shape "
                f"({channels}, {channels}), got {tuple(current.shape)}"
            )
        if not current.requires_grad:
            raise ValueError(f"head_initializer must leave {role} trainable")
        return layer

    # -- heads ---------------------------------------------------------
    def _split_heads(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[N, Dl] -> [H, N, d]`` with ``d = Dl / H``."""
        heads = self.config.heads
        return tokens.reshape(tokens.shape[0], heads, -1).transpose(0, 1)

    def _merge_heads(self, per_head: torch.Tensor) -> torch.Tensor:
        """``[H, N, d] -> [N, Dl]`` by concatenating along the feature dimension."""
        return per_head.transpose(0, 1).reshape(per_head.shape[1], -1)

    # -- Eqs. 3-5 ------------------------------------------------------
    def _attend(
        self,
        prototypes: torch.Tensor,
        tokens: torch.Tensor,
        lin_q: nn.Linear,
        lin_k: nn.Linear,
        lin_v: nn.Linear,
    ) -> tuple[torch.Tensor, dict]:
        """``σ(Q K^T / √d) V`` with sigmoid and one √d per head dimension.

        Returns the attention output plus the statistics needed to see whether the
        sigmoid is still in its uniform regime (logits ≈ 0 forces every prototype to
        the same weighted average, which is what collapses Eqs. 3-5 at initialisation).
        """
        query = self._split_heads(lin_q(prototypes))
        key = self._split_heads(lin_k(tokens))
        value = self._split_heads(lin_v(tokens))
        scale = math.sqrt(query.shape[-1])
        logits = query @ key.transpose(-1, -2) / scale
        weights = torch.sigmoid(logits)
        stats = {
            "std_correction": 0,
            "logit_std": float(logits.detach().std(correction=0)),
            "weight_mean": float(weights.detach().mean()),
            "weight_std_across_prototypes": float(
                weights.detach().std(dim=1, correction=0).mean()),
        }
        return self._merge_heads(weights @ value), stats

    # -- Eq. 6 ---------------------------------------------------------
    def _sinkhorn(
        self, cost: torch.Tensor, row: torch.Tensor, col: torch.Tensor, *,
        residuals: dict | None = None,
    ) -> torch.Tensor:
        """Log-space Sinkhorn with probability marginals (legacy path).

        The marginals are used as supplied.  The printed Eq. 6 objective is
        concave, so this is not its literal minimizer: the legacy branch keeps
        the historical ``+cost`` sign convention and the standard branch uses
        the usual shifted ``-cost`` kernel.
        """
        if cost.ndim != 2 or row.shape != (cost.shape[0],) or col.shape != (cost.shape[1],):
            raise ValueError("Eq. 6 cost and marginal shapes disagree")
        if not bool(torch.isfinite(cost).all()):
            raise RuntimeError("Eq. 6 cost is non-finite")
        for name, marginal in (("u", row), ("v", col)):
            if not bool(torch.isfinite(marginal).all()) or bool((marginal <= 0).any()):
                raise ValueError(f"Eq. 7 marginal {name} must be finite and positive")
            expected = float(self.config.marginal_mass)
            if abs(float(marginal.detach().sum()) - expected) > 1e-5 * max(1.0, abs(expected)):
                raise ValueError(
                    f"Eq. 7 marginal {name} must sum to {expected:g} "
                    f"(marginal_mass), got {float(marginal.detach().sum()):g}"
                )
        transport, _, _ = self._solve_transport(
            cost, torch.log(row), torch.log(col), check_log=False, row=row, col=col,
            residuals=residuals,
        )
        return transport

    def _sinkhorn_log(
        self, cost: torch.Tensor, log_row: torch.Tensor, log_col: torch.Tensor,
        *, residuals: dict | None = None,
    ) -> tuple[torch.Tensor, float, bool]:
        """Log-space Sinkhorn consuming finite normalized log-marginals directly.

        No ``exp``/``log`` roundtrip is applied to the supplied marginals.  The
        convergence gate is metric-consistent with absolute marginal mass: the
        usual L1 mass residual plus that same L1 recomputed stably in log space.
        The unweighted sum of log-marginal errors is returned in ``residuals`` as
        a diagnostic only; it has different units and must not gate convergence.
        """
        if (cost.ndim != 2 or log_row.shape != (cost.shape[0],)
                or log_col.shape != (cost.shape[1],)):
            raise ValueError("Eq. 6 cost and log-marginal shapes disagree")
        if not bool(torch.isfinite(cost).all()):
            raise RuntimeError("Eq. 6 cost is non-finite")
        mass = float(self.config.marginal_mass)
        if not math.isfinite(mass) or mass <= 0.0:
            raise ValueError("marginal_mass must be finite and positive in log mode")
        log_mass = math.log(mass)
        for name, values in (("u", log_row), ("v", log_col)):
            if not isinstance(values, torch.Tensor) or not values.is_floating_point():
                raise ValueError(f"Eq. 7 log-marginal {name} must be a floating tensor")
            if not bool(torch.isfinite(values).all()):
                raise ValueError(f"Eq. 7 log-marginal {name} must be finite")
            actual = float(torch.logsumexp(values, dim=0).detach())
            if abs(actual - log_mass) > 1e-5 * max(1.0, abs(log_mass)):
                raise ValueError(
                    f"Eq. 7 log-marginal {name} must have logsumexp {log_mass:g} "
                    f"(marginal_mass), got {actual:g}"
                )
        transport, log_l1, floor_active = self._solve_transport(
            cost, log_row, log_col, check_log=True, residuals=residuals)
        if log_l1 is None:
            raise RuntimeError("Eq. 6 log-domain residual was not produced")
        return transport, float(log_l1), floor_active

    def _validated_log_marginal(self, name: str, values, size: int) -> torch.Tensor:
        """Validate one callable-provided logarithmic marginal before use."""
        if not isinstance(values, torch.Tensor) or values.ndim != 1 or values.shape != (size,):
            raise ValueError(
                f"Eq. 7 log-marginal {name} must be a tensor with shape ({size},)"
            )
        if not values.is_floating_point() or not bool(torch.isfinite(values).all()):
            raise ValueError(f"Eq. 7 log-marginal {name} must be finite and floating")
        actual = float(torch.logsumexp(values, dim=0).detach())
        if abs(actual) > 1e-5:
            raise ValueError(
                f"Eq. 7 log-marginal {name} must be normalized (logsumexp 0), got {actual:g}"
            )
        return values

    def _solve_transport(
        self, cost: torch.Tensor, log_u: torch.Tensor, log_v: torch.Tensor, *,
        check_log: bool, row: torch.Tensor | None = None,
        col: torch.Tensor | None = None, residuals: dict | None = None,
    ) -> tuple[torch.Tensor, float | None, bool]:
        """Select the transport backend; ``native`` keeps the historical graph."""
        if self.config.transport_backend == "native":
            return self._solve_transport_impl(
                cost, log_u, log_v, check_log=check_log, row=row, col=col,
                residuals=residuals)
        device, dtype = cost.device, cost.dtype
        cpu_cost = cost.to(device="cpu", dtype=torch.float64)
        cpu_log_u = log_u.to(device="cpu", dtype=torch.float64)
        cpu_log_v = log_v.to(device="cpu", dtype=torch.float64)
        cpu_row = None if row is None else row.to(device="cpu", dtype=torch.float64)
        cpu_col = None if col is None else col.to(device="cpu", dtype=torch.float64)
        if self.config.column_preconditioner:
            if not check_log:
                raise RuntimeError(
                    "column_preconditioner supports only check_log=True from "
                    "the log-marginal driver; the probability path is "
                    "unsupported")
            if row is not None or col is not None:
                raise RuntimeError(
                    "column_preconditioner accepts only the log-marginal "
                    "driver (row=None, col=None); caller-supplied probability "
                    "marginals are unsupported")
            transport, log_l1, floor_active = (
                self._solve_transport_column_homotopy(
                    cpu_cost, cpu_log_u, cpu_log_v, check_log=True,
                    original_dtype=cost.dtype, residuals=residuals))
        else:
            transport, log_l1, floor_active = self._solve_transport_impl(
                cpu_cost, cpu_log_u, cpu_log_v, check_log=check_log,
                row=cpu_row, col=cpu_col, residuals=residuals)
        returned = transport.to(device=device, dtype=dtype)
        target_row = torch.exp(log_u) if row is None else row
        target_col = torch.exp(log_v) if col is None else col
        with torch.no_grad():
            returned_mass_l1 = float(
                ((returned.sum(dim=1) - target_row).abs().sum()
                 + (returned.sum(dim=0) - target_col).abs().sum()).detach()
            )
        if residuals is not None:
            residuals["returned_mass_l1"] = returned_mass_l1
        if not math.isfinite(returned_mass_l1):
            raise RuntimeError("cpu64 transport returned non-finite marginal mass")
        if returned_mass_l1 > self.config.tolerance:
            raise RuntimeError(
                "cpu64 transport cast changed solved marginal mass: "
                f"returned L1 residual={returned_mass_l1:.3e} "
                f"(tolerance={self.config.tolerance:g})"
            )
        return returned, log_l1, floor_active

    def _solve_transport_impl(
        self, cost: torch.Tensor, log_u: torch.Tensor, log_v: torch.Tensor, *,
        check_log: bool, row: torch.Tensor | None = None,
        col: torch.Tensor | None = None, residuals: dict | None = None,
    ) -> tuple[torch.Tensor, float | None, bool]:
        """Shared log-space solver; probability mode supplies its original row/col."""
        if self.config.epsilon_scaling:
            return self._solve_transport_homotopy(
                cost, log_u, log_v, check_log=check_log, row=row, col=col,
                residuals=residuals)
        raw_kernel = self._kernel_logits(cost)
        floor = self.config.log_floor
        if floor is None:
            log_kernel = raw_kernel
            floor_active = False
        else:
            log_kernel = raw_kernel.clamp_min(floor)
            floor_active = bool((raw_kernel < floor).any().detach())
        alpha = torch.zeros_like(log_u)
        beta = torch.zeros_like(log_v)
        adaptive = bool(self.config.adaptive_sinkhorn)
        interval = self.config.sinkhorn_check_interval
        used_iterations = 0
        for _ in range(self.config.iterations):
            alpha = log_u - torch.logsumexp(log_kernel + beta.unsqueeze(0), dim=1)
            beta = log_v - torch.logsumexp(log_kernel + alpha.unsqueeze(1), dim=0)
            used_iterations += 1
            if adaptive and (used_iterations % interval == 0
                             or used_iterations == self.config.iterations):
                row_target = torch.exp(log_u) if row is None else row
                col_target = torch.exp(log_v) if col is None else col
                with torch.no_grad():
                    check_log_transport = (
                        log_kernel + alpha.unsqueeze(1) + beta.unsqueeze(0))
                    check_transport = torch.exp(check_log_transport)
                    check_mass = float(
                        ((check_transport.sum(dim=1) - row_target).abs().sum()
                         + (check_transport.sum(dim=0) - col_target).abs().sum()
                        ).detach())
                    passed = (math.isfinite(check_mass)
                              and check_mass <= self.config.tolerance)
                    if passed and check_log:
                        check_log_l1 = float(torch.logsumexp(torch.cat((
                            self._log_abs_error(
                                torch.logsumexp(check_log_transport, dim=1), log_u),
                            self._log_abs_error(
                                torch.logsumexp(check_log_transport, dim=0), log_v),
                        )), dim=0).detach())
                        passed = (not math.isnan(check_log_l1)
                                  and check_log_l1 != math.inf
                                  and check_log_l1 <= math.log(self.config.tolerance))
                if passed:
                    break
        log_transport = log_kernel + alpha.unsqueeze(1) + beta.unsqueeze(0)
        transport = torch.exp(log_transport)
        if row is None:
            row = torch.exp(log_u)
        if col is None:
            col = torch.exp(log_v)
        residual = float(
            ((transport.sum(dim=1) - row).abs().sum()
             + (transport.sum(dim=0) - col).abs().sum()).detach()
        )
        if residuals is not None:
            residuals["iterations_used"] = used_iterations
        if not math.isfinite(residual):
            raise RuntimeError("Eq. 6 transport residual is non-finite")
        if not check_log:
            if residual > self.config.tolerance:
                raise RuntimeError(
                    f"Sinkhorn did not converge: L1 residual={residual:.3e} "
                    f"(tolerance={self.config.tolerance:g}, iterations={self.config.iterations})"
                )
            return transport, None, floor_active
        row_log_marginal = torch.logsumexp(log_transport, dim=1)
        col_log_marginal = torch.logsumexp(log_transport, dim=0)
        with torch.no_grad():
            sum_log_residual = float(
                ((row_log_marginal - log_u).abs().sum()
                 + (col_log_marginal - log_v).abs().sum()).detach()
            )
            log_l1_value = float(torch.logsumexp(torch.cat((
                self._log_abs_error(row_log_marginal, log_u),
                self._log_abs_error(col_log_marginal, log_v),
            )), dim=0).detach())
        if math.isnan(sum_log_residual) or math.isinf(sum_log_residual):
            raise RuntimeError("Eq. 6 sum-log diagnostic residual is non-finite")
        if math.isnan(log_l1_value) or log_l1_value == math.inf:
            raise RuntimeError("Eq. 6 log-domain L1 residual is non-finite")
        if residuals is not None:
            residuals.update({
                "mass_l1": residual,
                "log_l1": log_l1_value,
                "sum_log": sum_log_residual,
            })
        if residual > self.config.tolerance or log_l1_value > math.log(self.config.tolerance):
            failed = []
            if residual > self.config.tolerance:
                failed.append("absolute marginal-mass residual")
            if log_l1_value > math.log(self.config.tolerance):
                failed.append("log-domain L1 residual")
            raise RuntimeError(
                "Sinkhorn did not converge: "
                f"absolute L1 residual={residual:.3e}, "
                f"log-domain L1 residual={log_l1_value:.3e} "
                f"(log gate {math.log(self.config.tolerance):.3e}), "
                f"sum-log diagnostic={sum_log_residual:.3e} (not gated) "
                f"(tolerance={self.config.tolerance:g}, iterations={self.config.iterations}); "
                f"failing: {', '.join(failed)}"
            )
        return transport, log_l1_value, floor_active

    @staticmethod
    def _log_abs_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``log|exp(predicted) - exp(target)|``, ``-inf`` for an exact zero.

        Uses ``max(a,b) + log(-expm1(-|a-b|))`` so tiny targets that underflow in
        probability space still have a finite log-domain error.  No epsilon is
        added: an exactly equal pair is a genuine ``-inf`` (zero mass error).
        """
        equal = predicted == target
        peak = torch.maximum(predicted, target)
        gap = (predicted - target).abs()
        log_error = peak + torch.log(-torch.expm1(-gap))
        return torch.where(equal, torch.full_like(log_error, -math.inf), log_error)

    def _solve_transport_homotopy(
        self, cost: torch.Tensor, log_u: torch.Tensor, log_v: torch.Tensor, *,
        check_log: bool, row: torch.Tensor | None = None,
        col: torch.Tensor | None = None, residuals: dict | None = None,
    ) -> tuple[torch.Tensor, float | None, bool]:
        """Epsilon-scaling continuation for the Eq. 6 solver.

        The original target kernel is solved through geometrically halved
        temperatures until ``scale`` is exactly 1.0.  Across a stage transition
        the dual potentials are carried out of place as
        ``alpha_new = alpha_old * scale_old / scale_new``; because the stage
        temperature is ``mu * scale`` this preserves the physical potential.
        Only the solver schedule changes: the returned plan is the original
        ``mu`` target.  No fixed-trajectory equivalence is claimed, and the
        caller-supplied log-marginals are never rescaled or modified.
        """
        target_kernel = self._kernel_logits(cost)
        kernel_max_abs = float(target_kernel.detach().abs().max())
        start_scale = max(1.0, kernel_max_abs)
        scales = []
        scale = start_scale
        while True:
            scales.append(scale)
            if scale <= 1.0:
                break
            scale = max(1.0, scale * 0.5)

        alpha = torch.zeros_like(log_u)
        beta = torch.zeros_like(log_v)
        total_updates = 0
        stage_records: list[dict] = []
        previous_scale = None
        last_gate: dict | None = None
        cap = self.config.iterations
        interval = self.config.sinkhorn_check_interval
        tolerance = self.config.tolerance
        log_gate = math.log(tolerance)
        row_target = torch.exp(log_u) if row is None else row
        col_target = torch.exp(log_v) if col is None else col

        def evaluate(log_t: torch.Tensor) -> dict:
            with torch.no_grad():
                transport = torch.exp(log_t)
                log_row_marginal = torch.logsumexp(log_t, dim=1)
                log_col_marginal = torch.logsumexp(log_t, dim=0)
                mass_l1 = float(
                    ((transport.sum(dim=1) - row_target).abs().sum()
                     + (transport.sum(dim=0) - col_target).abs().sum()).detach()
                )
                sum_log = float(
                    ((log_row_marginal - log_u).abs().sum()
                     + (log_col_marginal - log_v).abs().sum()).detach()
                )
                if check_log:
                    log_l1 = float(torch.logsumexp(torch.cat((
                        self._log_abs_error(log_row_marginal, log_u),
                        self._log_abs_error(log_col_marginal, log_v),
                    )), dim=0).detach())
                    passed = (math.isfinite(mass_l1)
                              and not math.isnan(log_l1)
                              and log_l1 != math.inf
                              and mass_l1 <= tolerance
                              and log_l1 <= log_gate)
                else:
                    log_l1 = None
                    passed = math.isfinite(mass_l1) and mass_l1 <= tolerance
            return {
                "passed": bool(passed),
                "mass_l1": mass_l1,
                "log_l1": log_l1,
                "sum_log": sum_log,
            }

        def record(scale_value: float, stage_updates: int,
                   alpha_entry: torch.Tensor, beta_entry: torch.Tensor,
                   gate_result: dict) -> dict:
            gates = {
                "mass_l1": gate_result["mass_l1"],
                "tolerance": tolerance,
                "log_gate": log_gate,
                "passed": bool(gate_result["passed"]),
            }
            if check_log:
                log_l1 = gate_result["log_l1"]
                exact_zero = log_l1 == -math.inf
                gates["log_l1"] = None if exact_zero else log_l1
                gates["log_l1_exact_zero"] = exact_zero
            return {
                "scale": float(scale_value),
                "mu": float(self.config.mu * scale_value),
                "stage_iterations": int(stage_updates),
                "cumulative_iterations": int(total_updates),
                "gates": gates,
                "alpha_entry": alpha_entry.detach().tolist(),
                "beta_entry": beta_entry.detach().tolist(),
                "alpha": alpha.detach().tolist(),
                "beta": beta.detach().tolist(),
            }

        def fill_failure(gate_result: dict | None) -> None:
            if residuals is None:
                return
            residuals["iterations_used"] = total_updates
            if gate_result is not None:
                residuals["mass_l1"] = gate_result["mass_l1"]
                if check_log:
                    residuals["log_l1"] = gate_result["log_l1"]
                residuals["sum_log"] = gate_result["sum_log"]
            residuals["homotopy_stages"] = stage_records

        def cap_message(scale_value: float) -> str:
            return (
                "Sinkhorn did not converge: global homotopy update cap "
                f"exhausted before any further update at scale={scale_value:g} "
                f"(mu={float(self.config.mu * scale_value):g}); used "
                f"{total_updates}/{cap} global iterations; a converged final target plan at scale "
                f"1.0 (mu={self.config.mu:g}) was not reached"
            )

        for scale in scales:
            if previous_scale is not None:
                ratio = previous_scale / scale
                alpha = alpha * ratio
                beta = beta * ratio
            alpha_entry = alpha
            beta_entry = beta
            kernel = target_kernel / scale
            stage_updates = 0
            while True:
                if total_updates >= cap:
                    fill_failure(last_gate)
                    raise RuntimeError(cap_message(scale))
                alpha = log_u - torch.logsumexp(kernel + beta.unsqueeze(0), dim=1)
                beta = log_v - torch.logsumexp(kernel + alpha.unsqueeze(1), dim=0)
                total_updates += 1
                stage_updates += 1
                if total_updates % interval == 0 or total_updates >= cap:
                    log_t = kernel + alpha.unsqueeze(1) + beta.unsqueeze(0)
                    gate_result = evaluate(log_t)
                    last_gate = gate_result
                    if gate_result["passed"]:
                        stage_records.append(record(
                            scale, stage_updates, alpha_entry, beta_entry,
                            gate_result))
                        previous_scale = scale
                        break
                    if total_updates >= cap:
                        stage_records.append(record(
                            scale, stage_updates, alpha_entry, beta_entry,
                            gate_result))
                        fill_failure(gate_result)
                        log_detail = ""
                        if check_log:
                            log_detail = (
                                ", log-domain L1 residual="
                                f"{gate_result['log_l1']:.3e} "
                                f"(log gate {log_gate:.3e})"
                            )
                        raise RuntimeError(
                            "Sinkhorn did not converge: global homotopy update "
                            f"cap exhausted at scale={scale:g} "
                            f"(mu={float(self.config.mu * scale):g}) after "
                            f"{total_updates}/{cap} global iterations; "
                            f"absolute L1 residual={gate_result['mass_l1']:.3e}"
                            f"{log_detail}; a converged final target plan at scale 1.0 "
                            f"(mu={self.config.mu:g}) was not reached"
                        )
            if scale == 1.0:
                final_log_t = kernel + alpha.unsqueeze(1) + beta.unsqueeze(0)
                final_gate = evaluate(final_log_t)
                if not final_gate["passed"]:
                    fill_failure(final_gate)
                    raise RuntimeError(
                        "Sinkhorn did not converge: homotopy final scale-1 "
                        "gates did not pass; no target-temperature plan "
                        "was returned"
                    )
                sum_log = final_gate["sum_log"]
                if math.isnan(sum_log) or math.isinf(sum_log):
                    fill_failure(final_gate)
                    raise RuntimeError(
                        "Eq. 6 sum-log diagnostic residual is non-finite"
                    )
                log_l1 = final_gate["log_l1"]
                if check_log and (
                        log_l1 is None or math.isnan(log_l1)
                        or log_l1 == math.inf):
                    fill_failure(final_gate)
                    raise RuntimeError(
                        "Eq. 6 log-domain L1 residual is non-finite"
                    )
                if residuals is not None:
                    residuals.update({
                        "iterations_used": total_updates,
                        "mass_l1": final_gate["mass_l1"],
                        "sum_log": sum_log,
                        "homotopy_stages": stage_records,
                    })
                    if check_log:
                        residuals["log_l1"] = log_l1
                return (
                    torch.exp(final_log_t),
                    None if log_l1 is None else float(log_l1),
                    False,
                )
        raise AssertionError(
            "homotopy stage loop exited without a scale-1 result"
        )

    def _select_column(
        self, K: torch.Tensor, log_u: torch.Tensor, log_v: torch.Tensor
    ) -> tuple[int, dict]:
        """Control-only worst-column selection for the column preconditioner.

        The column masses are those of the row-normalized working kernel with a
        zero column potential, compared against the target ``exp(log_v)``.  The
        decision is detached; nothing on the live numerical path is.
        """
        with torch.no_grad():
            beta = torch.zeros_like(log_v)
            rows = torch.exp(log_u)[:, None] * torch.softmax(
                K + beta.unsqueeze(0), dim=1)
            column_mass = rows.sum(dim=0)
            target = torch.exp(log_v)
            discrepancy = (column_mass - target).abs()
            j = int(torch.argmax(discrepancy).item())
            if discrepancy.numel() > 1:
                ordered = torch.sort(discrepancy, descending=True).values
                margin = float(ordered[0] - ordered[1])
            else:
                margin = None
            stats = {
                "chosen_column": j,
                "selected_target_mass": float(target[j]),
                "selected_initial_mass": float(column_mass[j]),
                "selected_absolute_discrepancy": float(discrepancy[j]),
                "max_absolute_discrepancy": float(discrepancy.max()),
                "argmax_margin": margin,
            }
        return j, stats

    def _column_root(
        self, K: torch.Tensor, log_u: torch.Tensor, log_v: torch.Tensor,
        j: int, *, tolerance: float | None = None,
    ) -> dict:
        """LIVE semi-dual column-potential root before Sinkhorn.

        ``beta`` starts at zero and ``alpha`` is eliminated, so the selected
        column mass is ``F(delta) = sum_i exp(log_u_i) sigmoid(z_i + delta)``
        with ``z_i = K_ij + beta_j - logsumexp_{l != j}(K_il + beta_l)``.  The
        52 bisection branch decisions are control-only; the selected endpoints,
        the single Newton step and the returned beta/alpha stay LIVE.  The
        finite Newton step must stay inside the initial verified bracket; the
        final floating bisection interval is diagnostic only.  No floor is
        applied to the stabilised derivative.  ``tolerance=None`` resolves to
        the configured tolerance at the call site.
        """
        if tolerance is None:
            tolerance = self.config.tolerance
        stats: dict = {"bisection_updates": 0, "newton_updates": 0}
        ncols = int(K.shape[1])
        if ncols <= 1:
            raise _ColumnRootFailure(
                "column root requires at least two columns", stats)
        if not (0 <= j < ncols):
            raise _ColumnRootFailure("column index out of range", stats)
        u = torch.exp(log_u)
        v = torch.exp(log_v)
        u_total = u.sum()
        target = v[j]
        stats.update({
            "chosen_column": int(j),
            "u_total": float(u_total.detach()),
            "v_total": float(v.sum().detach()),
            "selected_target_mass": float(target.detach()),
            "tolerance": tolerance,
            "coordinate_residual_limit": tolerance / (2.0 * ncols),
        })
        if not bool(torch.isfinite(target)) or float(target.detach()) <= 0.0:
            raise _ColumnRootFailure(
                "selected exp(log_v_j) must be positive and finite", stats)
        remaining_mass = u_total - target
        if (not bool(torch.isfinite(remaining_mass))
                or float(remaining_mass.detach()) <= 0.0):
            raise _ColumnRootFailure(
                "selected mass must satisfy 0 < v_j < U", stats)

        beta0 = torch.zeros_like(log_v)
        mask = torch.ones(ncols, dtype=torch.bool, device=K.device)
        mask[j] = False
        lse_except = torch.logsumexp(
            K[:, mask] + beta0[mask].unsqueeze(0), dim=1)
        z = K[:, j] + beta0[j] - lse_except
        if not bool(torch.isfinite(z).all()):
            raise _ColumnRootFailure("z contains a non-finite value", stats)
        z_max = z.max()
        z_min = z.min()
        zeta = torch.log(target) - torch.log(remaining_mass)
        if not bool(torch.isfinite(zeta)):
            raise _ColumnRootFailure("zeta is non-finite", stats)
        lo = zeta - z_max
        hi = zeta - z_min
        stats.update({
            "zeta": float(zeta.detach()),
            "z_min": float(z_min.detach()),
            "z_max": float(z_max.detach()),
            "bracket_lo_initial": float(lo.detach()),
            "bracket_hi_initial": float(hi.detach()),
            "bracket_width_initial": float((hi - lo).detach()),
        })
        if not bool(torch.isfinite(lo)) or not bool(torch.isfinite(hi)):
            raise _ColumnRootFailure(
                "initial bracket endpoint is non-finite", stats)
        if not bool(hi >= lo):
            raise _ColumnRootFailure("initial bracket is not ordered", stats)

        def F(delta: torch.Tensor) -> torch.Tensor:
            return (u * torch.sigmoid(z + delta)).sum()

        def Fprime(delta: torch.Tensor) -> torch.Tensor:
            x = z + delta
            return (u * torch.sigmoid(x) * torch.sigmoid(-x)).sum()

        f_lo = F(lo)
        f_hi = F(hi)
        stats["F_lo"] = float(f_lo.detach())
        stats["F_hi"] = float(f_hi.detach())
        bracket_ok = (
            math.isfinite(float(f_lo.detach()))
            and math.isfinite(float(f_hi.detach()))
            and float(f_lo.detach()) <= float(target.detach()) <= float(f_hi.detach())
        )
        stats["bracket_check_passed"] = bool(bracket_ok)
        stats["diagnostic_F_evaluations"] = 2
        if not bracket_ok:
            raise _ColumnRootFailure(
                "bracket verification failed: F(lo) <= v_j <= F(hi) is false",
                stats)

        bisection_updates = 52
        for step in range(bisection_updates):
            mid = (lo + hi) / 2.0
            f_mid = F(mid)
            f_mid_value = float(f_mid.detach())
            target_value = float(target.detach())
            if not math.isfinite(f_mid_value):
                raise _ColumnRootFailure(
                    f"bisection F(mid) is non-finite at update {step + 1}", stats)
            if f_mid_value < target_value:
                lo = mid
            else:
                hi = mid
            stats["bisection_updates"] = step + 1
        stats["bisection_F_evaluations"] = bisection_updates

        delta_mid = (lo + hi) / 2.0
        f_mid = F(delta_mid)
        f_prime = Fprime(delta_mid)
        f_mid_value = float(f_mid.detach())
        f_prime_value = float(f_prime.detach())
        stats.update({
            "bracket_lo_final": float(lo.detach()),
            "bracket_hi_final": float(hi.detach()),
            "bracket_width_final": float((hi - lo).detach()),
            "delta_mid": float(delta_mid.detach()),
            "F_mid": f_mid_value,
            "F_prime": f_prime_value,
            "F_prime_positive_finite": bool(
                math.isfinite(f_prime_value) and f_prime_value > 0.0),
        })
        if not (math.isfinite(f_prime_value) and f_prime_value > 0.0):
            raise _ColumnRootFailure(
                "stable Fprime is not positive and finite; no floor is applied",
                stats)
        delta_new = delta_mid - (f_mid - target) / f_prime
        stats["delta_new"] = float(delta_new.detach())
        stats["newton_updates"] = 1
        stats["diagnostic_F_evaluations"] += 2
        if not bool(torch.isfinite(delta_new)):
            raise _ColumnRootFailure("Newton delta is non-finite", stats)
        final_lo = float(lo.detach())
        final_hi = float(hi.detach())
        delta_value = float(delta_new.detach())
        stats["newton_inside_final_bracket"] = bool(
            final_lo <= delta_value <= final_hi)
        inside_initial = (
            stats["bracket_lo_initial"] <= delta_value
            <= stats["bracket_hi_initial"])
        stats["newton_inside_initial_bracket"] = bool(inside_initial)
        stats["newton_safety_policy"] = (
            "initial valid bracket plus unchanged coordinate-residual check; "
            "final floating bisection interval is diagnostic only; no clipping")
        if not inside_initial:
            raise _ColumnRootFailure(
                "Newton delta is outside the initial valid bracket", stats)
        f_new = F(delta_new)
        residual = abs(float(f_new.detach()) - float(target.detach()))
        stats["coordinate_mass_residual"] = residual
        stats["coordinate_check_passed"] = bool(
            math.isfinite(residual) and residual <= tolerance / (2.0 * ncols))
        if not stats["coordinate_check_passed"]:
            raise _ColumnRootFailure(
                "coordinate mass residual exceeds tolerance/(2*ncols)", stats)
        stats["init_updates"] = 1
        stats["diagnostic_F_checks_not_updates"] = 4
        stats["detach_used_only_for_control_checks"] = True

        onehot = torch.nn.functional.one_hot(
            torch.tensor([j], device=K.device, dtype=torch.long), ncols
        ).to(dtype=K.dtype).reshape(ncols)
        beta = onehot * delta_new
        alpha = log_u - torch.logsumexp(K + beta.unsqueeze(0), dim=1)
        stats["alpha_min"] = float(alpha.min().detach())
        stats["alpha_max"] = float(alpha.max().detach())
        stats["beta_jump"] = float(delta_new.detach())
        return {"alpha": alpha, "beta": beta, "delta": delta_new, "stats": stats}

    def _column_block_root(
        self, K: torch.Tensor, log_u: torch.Tensor, log_v: torch.Tensor,
        beta: torch.Tensor, *, tolerance: float,
        mask: torch.Tensor | None = None,
    ) -> dict:
        """LIVE residual-block line search after one row elimination.

        The positive-residual mask is control-only.  Two group logits per row
        aggregate the selected block and its complement exactly, the unchanged
        column-root primitive solves the resulting 1-D problem, and the full
        row/column plan is updated.  The mask never selects a marginal, changes
        the plan shape, or detaches a live dual; only the properness and
        progress checks are detached.  A properness failure is a refusal, not a
        fallback.
        """
        ncols = int(K.shape[1])
        manual_mask = mask is not None
        stats: dict = {"manual_mask": bool(manual_mask)}
        with torch.no_grad():
            u = torch.exp(log_u.detach())
            v = torch.exp(log_v.detach())
            work = K.detach() + beta.detach().unsqueeze(0)
            rows = u[:, None] * torch.softmax(work, dim=1)
            r = rows.sum(dim=0) - v
            if mask is None:
                mask = r > 0
            else:
                mask = mask.to(device=K.device, dtype=torch.bool)
            selected = torch.nonzero(mask).reshape(-1)
            complement = torch.nonzero(~mask).reshape(-1)
            u_total = float(u.sum())
            block_target = float(v[mask].sum())
            stats.update({
                "r": [float(x) for x in r],
                "selected": [int(i) for i in selected],
                "complement": [int(i) for i in complement],
                "mask": [bool(x) for x in mask],
                "targets_selected": [float(x) for x in v[mask]],
                "targets_complement": [float(x) for x in v[~mask]],
                "group_gradient_sum": float(r[mask].sum()),
                "complement_gradient_sum": float(r[~mask].sum()),
                "u_total": u_total,
                "v_total": float(v.sum()),
                "block_target_mass": block_target,
                "min_abs_r": float(r.abs().min()) if r.numel() else None,
                "original_ncols": ncols,
                "internal_ncols": 2,
                "root_tolerance": float(tolerance * 2.0 / ncols),
                "block_target_proper": bool(0.0 < block_target < u_total),
            })
        if manual_mask and (
                not bool(mask.any()) or not bool((~mask).any())):
            raise _ColumnBlockRefusal(
                "manual block must be proper and nonempty", stats)
        if not bool(mask.any()):
            raise _ColumnBlockRefusal(
                "positive-residual block is empty", stats)
        if not bool((~mask).any()):
            raise _ColumnBlockRefusal(
                "positive-residual block lacks a nonempty complement", stats)
        if not (0.0 < block_target < u_total):
            raise _ColumnBlockRefusal(
                "block preconditioner requires 0 < VG < U", stats)

        comp = ~mask
        work_live = K + beta.unsqueeze(0)
        lse_selected = torch.logsumexp(work_live[:, mask], dim=1)
        lse_complement = torch.logsumexp(work_live[:, comp], dim=1)
        group_kernel = torch.stack((lse_selected, lse_complement), dim=1)
        group_log_v = torch.stack((
            torch.logsumexp(log_v[mask], dim=0),
            torch.logsumexp(log_v[comp], dim=0),
        ))
        with torch.no_grad():
            u_det = torch.exp(log_u.detach())
            v_det = torch.exp(log_v.detach())
            beta_before = beta.detach()
            phi_before = float(
                (u_det * torch.logsumexp(
                    K.detach() + beta_before.unsqueeze(0), dim=1)).sum()
                - (v_det * beta_before).sum())
        try:
            root = self._column_root(
                group_kernel, log_u, group_log_v, 0,
                tolerance=tolerance * 2.0 / ncols)
        except _ColumnRootFailure as exc:
            merged = dict(stats)
            merged.update(exc.stats)
            exc.stats = merged
            raise
        delta = root["delta"]
        new_beta = beta + delta * mask.to(dtype=beta.dtype)
        new_alpha = log_u - torch.logsumexp(
            K + new_beta.unsqueeze(0), dim=1)
        with torch.no_grad():
            phi_after = float(
                (u_det * torch.logsumexp(
                    K.detach() + new_beta.detach().unsqueeze(0), dim=1)).sum()
                - (v_det * new_beta.detach()).sum())
            ulp = max(math.ulp(phi_before), math.ulp(phi_after), 1e-300)
            root_stats = root["stats"]
            stats["root_tolerance"] = root_stats.get("tolerance")
            stats["coordinate_residual_limit"] = root_stats.get(
                "coordinate_residual_limit")
            record = dict(stats)
            record.update({
                "z": [float(x) for x in (
                    lse_selected.detach() - lse_complement.detach())],
                "delta": float(delta.detach()),
                "phi_before": phi_before,
                "phi_after": phi_after,
                "phi_delta": phi_after - phi_before,
                "phi_ulp": ulp,
                "phi_delta_ulps": (phi_after - phi_before) / ulp,
                "phi_nonincreasing": bool(
                    phi_after - phi_before <= 4.0 * ulp),
                "root_stats": {key: root_stats.get(key) for key in (
                    "delta_new", "F_prime", "coordinate_mass_residual",
                    "coordinate_check_passed",
                    "newton_inside_initial_bracket",
                    "newton_inside_final_bracket",
                    "bisection_updates", "newton_updates",
                    "bracket_width_initial", "bracket_width_final",
                    "F_lo", "F_hi", "coordinate_residual_limit",
                    "tolerance")},
                "plan_shape": list(K.shape),
                "original_shape": list(K.shape),
            })
        return {"alpha": new_alpha, "beta": new_beta, "delta": delta,
                "record": record}

    def _solve_transport_column_homotopy(
        self, cost: torch.Tensor, log_u: torch.Tensor, log_v: torch.Tensor, *,
        check_log: bool, original_dtype: torch.dtype,
        residuals: dict | None = None,
    ) -> tuple[torch.Tensor, float | None, bool]:
        """Homotopy with the LIVE column preconditioner (cpu64 wrapper only).

        This is a numerical port of the frozen prototype solve schedule.  Each
        stage runs ordinary alpha-then-beta rounds (one global unit each) and
        checks every 25 ordinary rounds within the stage or at the global cap.
        After the first failed check it may spend one row re-elimination (one
        unit, same gates) and, if that also fails, one scalar column root (53
        units: 52 bisections plus one live Newton step).  All ordinary rounds,
        row checks and root updates share the ``iterations`` cap.  Every
        returned dual and the plan are LIVE; only control decisions are
        detached.  Failure always raises; a warm or unconverged plan is never
        returned.  Only the measured log-marginal driver is supported.
        """
        if not check_log:
            raise RuntimeError(
                "column_preconditioner supports only check_log=True from the "
                "log-marginal driver; the probability path is unsupported")
        if not (cost.is_floating_point() and cost.dtype == torch.float64):
            raise RuntimeError(
                "column_preconditioner requires a float64 target kernel, got "
                f"{cost.dtype}")
        if not (isinstance(original_dtype, torch.dtype)
                and original_dtype.is_floating_point):
            raise ValueError(
                "column_preconditioner original_dtype must be a floating dtype")
        tolerance = self.config.tolerance
        log_gate = math.log(tolerance)
        cap = self.config.iterations
        if residuals is not None:
            residuals["column_preconditioner"] = True
            residuals["column_preconditioner_original_dtype"] = str(original_dtype)

        target_kernel = self._kernel_logits(cost)
        if not bool(torch.isfinite(target_kernel).all()):
            raise RuntimeError(
                "column-preconditioned homotopy target kernel is non-finite")
        start_scale = max(1.0, float(target_kernel.detach().abs().max()))
        max_stages = int(math.ceil(math.log2(start_scale))) + 1
        scales = []
        scale = start_scale
        while True:
            scales.append(scale)
            if scale <= 1.0:
                break
            scale = max(1.0, scale * 0.5)
        if scales[-1] != 1.0 or len(scales) > max_stages:
            raise RuntimeError(
                "column-preconditioned homotopy scale schedule did not end at "
                f"exactly 1.0 (start={start_scale:g}, stages={len(scales)}, "
                f"bound={max_stages})")

        def gate(kernel: torch.Tensor, alpha: torch.Tensor,
                 beta: torch.Tensor) -> dict:
            with torch.no_grad():
                log_t = kernel + alpha.unsqueeze(1) + beta.unsqueeze(0)
                transport = torch.exp(log_t)
                u = torch.exp(log_u)
                v = torch.exp(log_v)
                row_mass_l1 = (transport.sum(dim=1) - u).abs().sum()
                col_mass_l1 = (transport.sum(dim=0) - v).abs().sum()
                mass_l1 = row_mass_l1 + col_mass_l1
                row_log = torch.logsumexp(log_t, dim=1)
                col_log = torch.logsumexp(log_t, dim=0)
                log_l1_t = torch.logsumexp(torch.cat((
                    self._log_abs_error(row_log, log_u),
                    self._log_abs_error(col_log, log_v),
                )), dim=0)
                mass_value = float(mass_l1)
                log_value = float(log_l1_t)
                exact_zero = log_value == -math.inf
                mass_nonfinite = not math.isfinite(mass_value)
                log_nonfinite = not (math.isfinite(log_value) or exact_zero)
                passed_64 = (
                    (not mass_nonfinite)
                    and mass_value <= tolerance
                    and (exact_zero
                         or (not log_nonfinite and log_value <= log_gate))
                )
                cast_t = transport.to(original_dtype)
                cast_u = torch.exp(log_u.to(original_dtype))
                cast_v = torch.exp(log_v.to(original_dtype))
                cast_mass = float(
                    (cast_t.sum(dim=1) - cast_u).abs().sum()
                    + (cast_t.sum(dim=0) - cast_v).abs().sum())
                cast_nonfinite = not math.isfinite(cast_mass)
                cast_passed = (not cast_nonfinite) and cast_mass <= tolerance
                sum_log = float(
                    (row_log - log_u).abs().sum()
                    + (col_log - log_v).abs().sum())
            return {
                "mass_l1": None if mass_nonfinite else mass_value,
                "row_mass_l1": (None if not math.isfinite(float(row_mass_l1))
                                else float(row_mass_l1)),
                "col_mass_l1": (None if not math.isfinite(float(col_mass_l1))
                                else float(col_mass_l1)),
                "log_l1": (None if exact_zero or log_nonfinite else log_value),
                "log_l1_exact_zero": bool(exact_zero),
                "log_l1_nonfinite": bool(log_nonfinite),
                "cast_mass_l1": None if cast_nonfinite else cast_mass,
                "cast_dtype": str(original_dtype),
                "sum_log": sum_log,
                "passed_float64": bool(passed_64),
                "cast_passed": bool(cast_passed),
                "passed": bool(passed_64 and cast_passed),
            }

        alpha = torch.zeros_like(log_u)
        beta = torch.zeros_like(log_v)
        total = 0
        stage_records: list[dict] = []
        events: list[dict] = []
        previous_scale = None
        failure: dict | None = None
        last_gate: dict | None = None
        ncols = int(target_kernel.shape[1])

        def fill_failure(gate_result: dict | None) -> None:
            if residuals is None:
                return
            residuals.update({
                "iterations_used": total,
                "homotopy_stages": stage_records,
                "column_preconditioner_events": events,
                "homotopy_start_scale": start_scale,
                "homotopy_max_stages": max_stages,
            })
            if gate_result is not None:
                residuals["mass_l1"] = gate_result["mass_l1"]
                residuals["log_l1"] = gate_result["log_l1"]
                residuals["log_l1_exact_zero"] = gate_result["log_l1_exact_zero"]
                residuals["sum_log"] = gate_result["sum_log"]
                residuals["column_preconditioner_cast_mass_l1"] = (
                    gate_result["cast_mass_l1"])

        def failure_message(reason: dict) -> str:
            kind = reason.get("reason")
            if kind == "budget":
                return (
                    "column-preconditioned homotopy stopped before the column "
                    f"preconditioner: {reason['needed']} units required, "
                    f"{reason['remaining']} remain (global cap {cap})")
            if kind == "root_error":
                return (
                    "column-preconditioned homotopy column root failed: "
                    f"{reason['error']['reason']}")
            return (
                "column-preconditioned homotopy did not converge at scale "
                f"{reason.get('scale')}: {kind} (used {total}/{cap} global "
                "units); no unconverged plan is returned")

        for si, scale_value in enumerate(scales):
            if previous_scale is not None:
                ratio = previous_scale / scale_value
                alpha = alpha * ratio
                beta = beta * ratio
            previous_scale = scale_value
            kernel = target_kernel / scale_value
            stage = {
                "index": si,
                "scale": float(scale_value),
                "mu": float(self.config.mu * scale_value),
                "entry_units": total,
                "rounds": 0,
                "gates": None,
                "preconditioner": None,
                "accepted": False,
                "units_end": None,
            }
            stage_records.append(stage)
            used = False
            fatal = False
            while True:
                if total >= cap:
                    failure = {
                        "stage": si, "scale": float(scale_value),
                        "reason": "cap_before_update", "total_units": total,
                    }
                    fatal = True
                    break
                alpha = log_u - torch.logsumexp(
                    kernel + beta.unsqueeze(0), dim=1)
                beta = log_v - torch.logsumexp(
                    kernel + alpha.unsqueeze(1), dim=0)
                total += 1
                stage["rounds"] += 1
                if not (stage["rounds"] % 25 == 0 or total == cap):
                    continue
                gate_result = gate(kernel, alpha, beta)
                stage["gates"] = gate_result
                last_gate = gate_result
                if gate_result["passed"]:
                    stage["accepted"] = True
                    break
                if used and self.config.column_policy == "single-column-once":
                    if total >= cap:
                        failure = {
                            "stage": si, "scale": float(scale_value),
                            "reason": "cap_after_failed_check",
                            "total_units": total,
                        }
                        fatal = True
                        break
                    continue
                used = True
                remaining = cap - total
                if remaining < 54:
                    event = {
                        "attempted": False, "reason": "budget",
                        "needed": 54, "remaining": remaining,
                        "before_rowelim": gate_result,
                    }
                    stage["preconditioner"] = event
                    events.append(event)
                    failure = {
                        "stage": si, "scale": float(scale_value),
                        "reason": "budget", "needed": 54,
                        "remaining": remaining, "total_units": total,
                    }
                    fatal = True
                    break
                alpha = log_u - torch.logsumexp(
                    kernel + beta.unsqueeze(0), dim=1)
                total += 1
                after_row = gate(kernel, alpha, beta)
                stage["gates"] = after_row
                last_gate = after_row
                event = {
                    "attempted": True,
                    "remaining_before": remaining,
                    "row_elim_units": 1,
                    "before_rowelim": gate_result,
                    "after_rowelim": after_row,
                    "accepted_by_rowelim": bool(after_row["passed"]),
                }
                stage["preconditioner"] = event
                events.append(event)
                if after_row["passed"]:
                    stage["accepted"] = True
                    break
                if (ncols == 1
                        and self.config.column_policy == "single-column-once"):
                    event["root"] = {
                        "skipped": "one column: ordinary row/column solver only"}
                    continue
                if self.config.column_policy == "residual-block-per-check":
                    try:
                        block = self._column_block_root(
                            kernel, log_u, log_v, beta, tolerance=tolerance)
                    except _ColumnRootFailure as exc:
                        bisections = int(
                            exc.stats.get("bisection_updates") or 0)
                        newtons = int(exc.stats.get("newton_updates") or 0)
                        completed = bisections + newtons
                        charged = min(53, completed)
                        total += charged
                        event.update({
                            "mode": "residual-block-per-check",
                            "root_units_actual": completed,
                            "root_units_charged": charged,
                            "root_units_reserved": 53,
                        })
                        event["root_error"] = {
                            "type": type(exc).__name__,
                            "reason": str(exc),
                            "accepted_state": "after_rowelim",
                            "root_attempt_stats": exc.stats,
                            "bisection_updates": bisections,
                            "newton_updates": newtons,
                            "root_units_actual": completed,
                            "root_units_charged": charged,
                            "root_units_reserved": 53,
                            "diagnostic_F_evaluations": exc.stats.get(
                                "diagnostic_F_evaluations"),
                        }
                        failure = {
                            "stage": si, "scale": float(scale_value),
                            "reason": "root_error",
                            "error": event["root_error"],
                            "total_units": total,
                        }
                        fatal = True
                        break
                    except _ColumnBlockRefusal as exc:
                        event["block_refused"] = {
                            "reason": str(exc), "stats": exc.stats}
                        failure = {
                            "stage": si, "scale": float(scale_value),
                            "reason": "block_refusal",
                            "detail": str(exc), "total_units": total,
                        }
                        fatal = True
                        break
                    except Exception as exc:  # noqa: BLE001
                        total += 53
                        event.update({
                            "mode": "residual-block-per-check",
                            "root_units_actual": None,
                            "root_units_charged": 53,
                            "root_units_reserved": 53,
                        })
                        event["root_error"] = {
                            "type": type(exc).__name__,
                            "reason": str(exc),
                            "accepted_state": "after_rowelim",
                            "root_attempt_stats": None,
                            "root_units_actual": None,
                            "root_units_charged": 53,
                            "root_units_reserved": 53,
                            "budget": "conservatively_reserved_not_actual",
                        }
                        failure = {
                            "stage": si, "scale": float(scale_value),
                            "reason": "root_error",
                            "error": event["root_error"],
                            "total_units": total,
                        }
                        fatal = True
                        break
                    total += 53
                    alpha = block["alpha"]
                    beta = block["beta"]
                    after_block = gate(kernel, alpha, beta)
                    stage["gates"] = after_block
                    last_gate = after_block
                    record = block["record"]
                    root_stats = record.get("root_stats") or {}
                    derivative = root_stats.get("F_prime")
                    event.update({
                        "mode": "residual-block-per-check",
                        "block_units": 54,
                        "root_units": 53,
                        "block": record,
                        "delta": record.get("delta"),
                        "derivative": derivative,
                        "root_guard": {
                            "newton_inside_initial_bracket": root_stats.get(
                                "newton_inside_initial_bracket"),
                            "newton_inside_final_bracket": root_stats.get(
                                "newton_inside_final_bracket"),
                            "coordinate_check_passed": root_stats.get(
                                "coordinate_check_passed"),
                            "coordinate_mass_residual": root_stats.get(
                                "coordinate_mass_residual"),
                            "F_prime_positive_finite": bool(
                                derivative is not None
                                and math.isfinite(float(derivative))
                                and float(derivative) > 0.0),
                            "bisection_updates": root_stats.get(
                                "bisection_updates"),
                            "newton_updates": root_stats.get(
                                "newton_updates"),
                        },
                        "root_stats": root_stats,
                        "after_block": after_block,
                        "accepted_by_block": bool(after_block["passed"]),
                        "row_mass_l1_before": after_row["row_mass_l1"],
                        "col_mass_l1_before": after_row["col_mass_l1"],
                        "row_mass_l1_after": after_block["row_mass_l1"],
                        "col_mass_l1_after": after_block["col_mass_l1"],
                    })
                    stage.setdefault("preconditioners", []).append(event)
                    if after_block["passed"]:
                        stage["accepted"] = True
                        break
                    if total >= cap:
                        failure = {
                            "stage": si, "scale": float(scale_value),
                            "reason": "cap_after_block",
                            "total_units": total,
                        }
                        fatal = True
                        break
                    continue
                working = kernel + beta.unsqueeze(0)
                j, selection = self._select_column(working, log_u, log_v)
                u_sum = float(torch.exp(log_u.detach()).sum())
                v_sum = float(torch.exp(log_v.detach()).sum())
                pre_col_l1 = after_row["col_mass_l1"]
                selected_error_share = None
                if pre_col_l1 is not None and pre_col_l1 > 0.0:
                    selected_error_share = (
                        selection["selected_absolute_discrepancy"] / pre_col_l1)
                event["selection"] = {
                    **selection,
                    "selected_target_share": (
                        selection["selected_target_mass"] / v_sum
                        if v_sum else None),
                    "selected_initial_share": (
                        selection["selected_initial_mass"] / u_sum
                        if u_sum else None),
                    "pre_root_column_l1": pre_col_l1,
                    "selected_error_share": selected_error_share,
                }
                try:
                    root = self._column_root(
                        working, log_u, log_v, j)
                except _ColumnRootFailure as exc:
                    bisections = int(exc.stats.get("bisection_updates") or 0)
                    newtons = int(exc.stats.get("newton_updates") or 0)
                    completed = bisections + newtons
                    charged = min(53, completed)
                    total += charged
                    event.update({
                        "root_units_actual": completed,
                        "root_units_charged": charged,
                        "root_units_reserved": 53,
                    })
                    event["root_error"] = {
                        "type": type(exc).__name__,
                        "reason": str(exc),
                        "accepted_state": "after_rowelim",
                        "root_attempt_stats": exc.stats,
                        "bisection_updates": bisections,
                        "newton_updates": newtons,
                        "root_units_actual": completed,
                        "root_units_charged": charged,
                        "root_units_reserved": 53,
                        "diagnostic_F_evaluations": exc.stats.get(
                            "diagnostic_F_evaluations"),
                    }
                    failure = {
                        "stage": si, "scale": float(scale_value),
                        "reason": "root_error", "error": event["root_error"],
                        "total_units": total,
                    }
                    fatal = True
                    break
                except Exception as exc:  # noqa: BLE001
                    total += 53
                    event.update({
                        "root_units_actual": None,
                        "root_units_charged": 53,
                        "root_units_reserved": 53,
                    })
                    event["root_error"] = {
                        "type": type(exc).__name__,
                        "reason": str(exc),
                        "accepted_state": "after_rowelim",
                        "root_attempt_stats": None,
                        "root_units_actual": None,
                        "root_units_charged": 53,
                        "root_units_reserved": 53,
                        "budget": "conservatively_reserved_not_actual",
                    }
                    failure = {
                        "stage": si, "scale": float(scale_value),
                        "reason": "root_error", "error": event["root_error"],
                        "total_units": total,
                    }
                    fatal = True
                    break
                total += 53
                alpha = root["alpha"]
                beta = beta + root["beta"]
                after_root = gate(kernel, alpha, beta)
                stage["gates"] = after_root
                last_gate = after_root
                stats = root["stats"]
                event.update({
                    "root_units": 53,
                    "j": int(j),
                    "delta": stats.get("delta_new"),
                    "derivative": stats.get("F_prime"),
                    "root_guard": {
                        "newton_inside_initial_bracket": stats.get(
                            "newton_inside_initial_bracket"),
                        "newton_inside_final_bracket": stats.get(
                            "newton_inside_final_bracket"),
                        "coordinate_check_passed": stats.get(
                            "coordinate_check_passed"),
                        "coordinate_mass_residual": stats.get(
                            "coordinate_mass_residual"),
                        "F_prime_positive_finite": stats.get(
                            "F_prime_positive_finite"),
                        "bisection_updates": stats.get("bisection_updates"),
                        "newton_updates": stats.get("newton_updates"),
                    },
                    "root_stats": stats,
                    "after_root": after_root,
                    "accepted_by_root": bool(after_root["passed"]),
                })
                if after_root["passed"]:
                    stage["accepted"] = True
                    break
                if total >= cap:
                    failure = {
                        "stage": si, "scale": float(scale_value),
                        "reason": "cap_after_root", "total_units": total,
                    }
                    fatal = True
                    break
            stage["units_end"] = total
            if fatal:
                break

        if failure is None and (
                not stage_records
                or stage_records[-1]["scale"] != 1.0
                or not stage_records[-1]["accepted"]):
            failure = {"reason": "stage_loop_incomplete", "total_units": total}
        if failure is not None:
            fill_failure(last_gate)
            raise RuntimeError(failure_message(failure))

        final_gate = gate(target_kernel, alpha, beta)
        if not final_gate["passed"]:
            fill_failure(final_gate)
            raise RuntimeError(
                "column-preconditioned homotopy final scale-1 gates did not "
                "pass; no target-temperature plan was returned")
        log_l1_value = (
            -math.inf if final_gate["log_l1_exact_zero"]
            else final_gate["log_l1"])
        if residuals is not None:
            residuals.update({
                "iterations_used": total,
                "mass_l1": final_gate["mass_l1"],
                "log_l1": final_gate["log_l1"],
                "log_l1_exact_zero": final_gate["log_l1_exact_zero"],
                "sum_log": final_gate["sum_log"],
                "homotopy_stages": stage_records,
                "homotopy_final_gate": final_gate,
                "column_preconditioner_events": events,
                "column_preconditioner": True,
                "column_preconditioner_original_dtype": str(original_dtype),
                "column_preconditioner_cast_mass_l1": final_gate["cast_mass_l1"],
                "homotopy_start_scale": start_scale,
                "homotopy_max_stages": max_stages,
            })
        return torch.exp(
            target_kernel + alpha.unsqueeze(1) + beta.unsqueeze(0)
        ), None if log_l1_value is None else float(log_l1_value), False

    def _kernel_logits(self, cost: torch.Tensor) -> torch.Tensor:
        """Unclamped log kernel for the selected convention and cost gauge.

        Neither branch is a literal minimizer of the printed concave Eq. 6:
        ``legacy_positive_cost`` keeps the prior ``+cost`` sign convention,
        while ``standard_convex`` is the usual shifted ``-cost`` entropic-OT
        kernel.  The shift is a detached constant.  ``kernel_shift='row'``
        subtracts one detached minimum per row instead of the global minimum;
        that adds a constant to each row of the log kernel, which the first
        Sinkhorn row scaling absorbs, leaving T, Mb and Eq. 9 unchanged.
        """
        if self.config.kernel_shift == "row":
            reference = cost.detach().amin(dim=1, keepdim=True)
        else:
            reference = cost.detach().min()
        if self.config.transport_convention == "legacy_positive_cost":
            return -(reference - cost) / self.config.mu
        return -(cost - reference) / self.config.mu

    # -- one shot ------------------------------------------------------
    def _validated_loss_transport(self, transport: torch.Tensor) -> torch.Tensor:
        """Apply a non-default Eq. 8 hook and verify it only changes gradients."""
        result = self.config.transport_for_loss(transport)
        if not isinstance(result, torch.Tensor):
            raise ValueError("transport_for_loss must return a tensor")
        if (result.shape != transport.shape or result.device != transport.device
                or result.dtype != transport.dtype):
            raise ValueError(
                "transport_for_loss must preserve transport shape, device and dtype"
            )
        if not torch.equal(result.detach(), transport.detach()):
            raise ValueError("transport_for_loss must preserve solved transport values")
        return result

    def _shot(
        self, support: torch.Tensor, query: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        channels = self.config.channels
        transport_residuals: dict[str, float] = {}
        height, width = support.shape[1], support.shape[2]
        foreground = self._foreground_index(mask, (height, width))
        f_s = support.reshape(channels, -1)[:, foreground]     # Dl x Ni
        f_q = query.reshape(channels, -1)                      # Dl x HlWl

        # Eq. 1: W_i = U Σ_s V over the support/query pixel affinity.
        affinity = f_q.transpose(0, 1) @ f_s                   # HlWl x Ni
        u, vh = self.config.svd(affinity, self.config.prototypes)
        prototypes = int(u.shape[1])

        # Eq. 2: F^bq = U^T F^q, F^bs = V F^s.
        f_bs = vh @ f_s.transpose(0, 1)                        # S x Dl
        f_bq = u.transpose(0, 1) @ f_q.transpose(0, 1)         # S x Dl

        # Eqs. 3-4: task information propagation.
        a_s, stats_s = self._attend(f_bs, f_s.transpose(0, 1), self.w_s_q, self.w_s_k, self.w_s_v)
        a_q, stats_q = self._attend(f_bq, f_q.transpose(0, 1), self.w_q_q, self.w_q_k, self.w_q_v)

        # Eq. 5: joint attention over the concatenated 2S prototypes.
        f_b = torch.cat((a_s, a_q), dim=0)                     # 2S x Dl
        attention, stats_b = self._attend(f_b, f_b, self.w_b_q, self.w_b_k, self.w_b_v)
        f_bs_tilde = attention[:prototypes]
        f_bq_tilde = attention[prototypes:]

        # Eq. 8 input: Mb = F̃s_b (F̃q_b)^T.
        mb = self.config.similarity(f_bs_tilde, f_bq_tilde)    # S x S

        # Eq. 7: u = N(F^bs F^s), v = N(F^bq F^q).
        mass = float(self.config.marginal_mass)
        cost = 1.0 - mb
        log_fn = self.config.log_marginal
        log_mode = log_fn is not None
        log_name = None
        log_l1: float | None = None
        if log_fn is not None:
            log_name = getattr(log_fn, "__name__", "log_marginal")
            log_row = self._validated_log_marginal(
                "u", log_fn(f_bs, f_s), prototypes)
            log_col = self._validated_log_marginal(
                "v", log_fn(f_bq, f_q), prototypes)
            if mass != 1.0:
                if not math.isfinite(mass) or mass <= 0.0:
                    raise ValueError("marginal_mass must be finite and positive in log mode")
                log_mass = math.log(mass)
                log_row = log_row + log_mass
                log_col = log_col + log_mass
            transport, log_l1, floor_active = self._sinkhorn_log(
                cost, log_row, log_col, residuals=transport_residuals)
            row = torch.exp(log_row)
            col = torch.exp(log_col)
            entropy = float(-(torch.exp(log_row) * log_row).detach().sum())
        else:
            row = self.config.marginal(f_bs, f_s)              # S
            col = self.config.marginal(f_bq, f_q)              # S
            if mass != 1.0:
                # Departure: scale both marginals to a chosen total coupling mass.
                # This is not the Eq. 9 reference mass; it is only a labelled mass
                # convention for the coupling.
                row = row * mass
                col = col * mass
            if self.config.adaptive_sinkhorn:
                transport = self._sinkhorn(
                    cost, row, col, residuals=transport_residuals)
            else:
                # Keep the historical positional override contract for fixed loops.
                transport = self._sinkhorn(cost, row, col)
                transport_residuals["iterations_used"] = self.config.iterations
            entropy = float(-(row * torch.log(row)).detach().sum())

        # Eq. 6 printed cost (1 - Mb).  The kernel convention is configured and
        # is not a literal solver for the printed concave objective.
        raw_kernel = self._kernel_logits(cost)
        floor = self.config.log_floor
        if floor is None:
            log_floor_active = False
        else:
            log_floor_active = bool((raw_kernel < floor).any().detach())

        # Eq. 8: W*_i = Mb ⊙ T*.  The hook changes only this loss junction;
        # constraints, cost, convergence checks and diagnostics keep solved T.
        loss_transport = (
            transport if self.config.transport_for_loss is identity_transport
            else self._validated_loss_transport(transport)
        )
        w_star = mb * loss_transport

        # Eq. 9: L_be = Σ_i ||W*_i - W^r_i||²_F, W^r_i = F^bs_i (F^bq)^T.
        w_reference = self.config.similarity(f_bs, f_bq)
        if self.config.normalize_operands:
            # Departure: compare the two matrices at equal mass.  The divisors are
            # the live absolute L1 sums, so the denominator gradient is part of
            # Eq. 9; only the zero test detaches.  There is no epsilon floor.
            left_mass = w_star.abs().sum()
            right_mass = w_reference.abs().sum()
            left_zero = bool((left_mass == 0.0).detach())
            right_zero = bool((right_mass == 0.0).detach())
            if left_zero or right_zero:
                zero_operands = []
                if left_zero:
                    zero_operands.append("W_star")
                if right_zero:
                    zero_operands.append("W_reference")
                raise RuntimeError(
                    "Eq. 9 cannot normalize exactly-zero operand(s): "
                    f"{', '.join(zero_operands)}; absolute masses "
                    f"W_star={float(left_mass.detach()):g}, "
                    f"W_reference={float(right_mass.detach()):g}"
                )
            compared = w_star / left_mass - w_reference / right_mass
        else:
            compared = w_star - w_reference
        loss = self.config.reduction(compared)

        diagnostics = {
            "prototypes": prototypes,
            "shots": 1,
            "loss_be": float(loss.detach()),
            "mb_mean": float(mb.detach().mean()),
            "mb_std": float(mb.detach().std(correction=0)),
            "std_correction": 0,
            "mb_min": float(mb.detach().min()),
            "mb_max": float(mb.detach().max()),
            "reference_mean": float(w_reference.detach().mean()),
            "w_star_mass": float(w_star.detach().sum()),
            "reference_mass": float(w_reference.detach().sum()),
            "marginal_mass": mass,
            "normalize_operands": bool(self.config.normalize_operands),
            "operand_denominator": (
                "live_abs_l1" if self.config.normalize_operands else "raw"
            ),
            "transport_convention": self.config.transport_convention,
            "transport_backend": self.config.transport_backend,
            "adaptive_sinkhorn": bool(self.config.adaptive_sinkhorn),
            "sinkhorn_check_interval": self.config.sinkhorn_check_interval,
            "epsilon_scaling": bool(self.config.epsilon_scaling),
            "column_preconditioner": bool(self.config.column_preconditioner),
            "target_mu": float(self.config.mu),
            "homotopy_stages": transport_residuals.get("homotopy_stages"),
            "transport_iterations_used": int(transport_residuals["iterations_used"]),
            "transport_iterations_budget": self.config.iterations,
            "returned_mass_l1": transport_residuals.get("returned_mass_l1"),
            "transport_for_loss": _callable_name(self.config.transport_for_loss),
            "kernel_shift": self.config.kernel_shift,
            "log_floor": self.config.log_floor,
            "log_floor_active": log_floor_active,
            "transport_sum": float(transport.detach().sum()),
            "transport_residual": float(
                ((transport.sum(dim=1) - row).abs().sum()
                 + (transport.sum(dim=0) - col).abs().sum()).detach()
            ),
            "row_marginal_entropy": entropy,
            "attention_support": stats_s,
            "attention_query": stats_q,
            "attention_joint": stats_b,
        }
        if log_mode:
            if log_name is None or log_l1 is None:
                raise RuntimeError("log marginal diagnostics missing")
            log_l1_value = float(log_l1)
            diagnostics.update({
                "marginal_representation": "log",
                "log_marginal": log_name,
                "log_marginal_residual": (
                    None if log_l1_value == -math.inf else log_l1_value),
                "log_marginal_exact_zero": log_l1_value == -math.inf,
                "stable_mass_l1_residual": (
                    0.0 if log_l1_value == -math.inf else math.exp(log_l1_value)),
                "log_marginal_residual_note": (
                    "natural-log L1; None means exact zero (stable mass 0)"),
                "log_marginal_sum_log_residual": transport_residuals["sum_log"],
                "log_marginal_gate": "absolute mass L1 and stable log-space L1",
                "log_marginal_tolerance": float(self.config.tolerance),
            })
        return loss, diagnostics

    @staticmethod
    def _foreground_index(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Pool the binary support mask to feature resolution, flattened to indices."""
        binary = (mask > 0).to(torch.float32).unsqueeze(0).unsqueeze(0)
        pooled = F.adaptive_avg_pool2d(binary, size)[0, 0]
        index = (pooled > 0).reshape(-1)
        if not bool(index.any()):
            raise ValueError("support mask selects no foreground at feature resolution")
        return index

    # -- multi-shot ----------------------------------------------------
    def forward(
        self,
        support_features: torch.Tensor,
        query_features: torch.Tensor,
        support_masks: torch.Tensor,
    ) -> dict:
        if support_features.dim() != 4:
            raise ValueError(
                f"support_features must be [K, Dl, h, w], got {tuple(support_features.shape)}"
            )
        shots, channels = support_features.shape[0], support_features.shape[1]
        if channels != self.config.channels:
            raise ValueError(f"expects {self.config.channels} channels, got {channels}")
        if query_features.shape != (1, channels) + support_features.shape[2:]:
            raise ValueError(
                "query_features must be [1, Dl, h, w] matching the support grid, got "
                f"{tuple(query_features.shape)}"
            )
        if support_masks.shape[0] != shots:
            raise ValueError("support_masks must hold one mask per shot")
        if not bool(((support_masks == 0) | (support_masks == 1)).all()):
            raise ValueError("support masks must be binary")

        query = self.config.features(query_features[0])
        losses: list[torch.Tensor] = []
        per_shot: list[dict] = []
        for shot in range(shots):
            support = self.config.features(support_features[shot])
            loss, diagnostics = self._shot(support, query, support_masks[shot])
            losses.append(loss)
            per_shot.append(diagnostics)
        total = torch.stack(losses).sum()
        return {
            "loss_be": total,
            "diagnostics": {
                "config": {
                    "channels": self.config.channels,
                    "prototypes": self.config.prototypes,
                    "heads": self.config.heads,
                    "mu": self.config.mu,
                    "marginal": self.config.marginal.__name__,
                    "reduction": self.config.reduction.__name__,
                    "svd": self.config.svd.__name__,
                    "similarity": self.config.similarity.__name__,
                    "features": self.config.features.__name__,
                    "iterations": self.config.iterations,
                    "transport_backend": self.config.transport_backend,
                    "adaptive_sinkhorn": bool(self.config.adaptive_sinkhorn),
                    "sinkhorn_check_interval": self.config.sinkhorn_check_interval,
                    "epsilon_scaling": bool(self.config.epsilon_scaling),
                    "column_preconditioner": bool(self.config.column_preconditioner),
                    "tolerance": self.config.tolerance,
                    "transport_convention": self.config.transport_convention,
                    "kernel_shift": self.config.kernel_shift,
                    "log_floor": self.config.log_floor,
                    "marginal_mass": float(self.config.marginal_mass),
                    "normalize_operands": bool(self.config.normalize_operands),
                    "head_initializer": _callable_name(self.config.head_initializer),
                    "head_initializer_nondefault": (
                        self.config.head_initializer is not noop_head_initializer
                    ),
                    "transport_for_loss": _callable_name(self.config.transport_for_loss),
                },
                "shots": per_shot,
                "loss_be": float(total.detach()),
            },
        }
