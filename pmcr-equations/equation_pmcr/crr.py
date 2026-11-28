"""Class-Relation Reasoning (CRR), equations 10--14 of PMCR.

Primary source: https://arxiv.org/html/2406.05054v1 (also arXiv:2406.05054v1
LaTeX source).  The equations implemented here are the printed ones:

Eq.10  Z[p, f] = exp(-||F[p] - S[f]||_F^2)
Eq.11  S_new[f] = (sum_p Z[p, f] F[p]) / (sum_p Z[p, f])
Eq.12  E = (Ws1 B^a)^T (Ws2 B^a)
Eq.13  B~^n = B^a + softmax((E (B^a)^T Wg)^T) * B^a
Eq.14  A[a, b, c, d] = softmax(M1[a, c, d] + M2[b, c, d]);  Q~ = A * Q
       F~^q = conv(F^q, Q~)

The paper fixes N_s = min(floor(N_i / 80), 10) (appendix), five SLIC
iterations, 256-dimensional features, and nu = 5 memory centroids per class.
It does not specify N_q (the "16" in the paper is S, the PCM singular-value
count, not N_q), D_s, the kernel size/padding, either softmax axis, the seed
selection rule, the base-kernel initialization, or the memory update rule.
Those choices are required constructor arguments or explicit hooks here; no
silent fallback is used.

The resolution at which ``foreground_area`` is measured is a bridge/registry
configuration, not established by the paper.  The paper's N_i is the
foreground count of ``F~^s``; callers must pass the chosen count explicitly.
If ``foreground_area`` is None, the feature-mask count is used only as an
explicit convenience fallback, not as a claim about the paper.  When the computed count is zero the initializer hook is still
called and is responsible for refusing or returning an empty set.  The
built-in initializers refuse (raise) at count 0; there is no hidden minimum
of one.  If the initializer returns an empty set, the module continues with
no current centroids.

This module deliberately performs no feature normalization, temperature, or
epsilon repair.  Eq.10's standalone ``pixel_affinity`` returns the printed
raw ``exp(-squared_distance)``.  Eq.11 uses the algebraically identical
``softmax(-squared_distance)`` reduction over pixels, so it remains finite
when the raw exponentials underflow; this is a numeric policy, not a change
to Z/sum(Z).  Non-finite distances (NaN/overflow) raise rather than being
silently repaired.  Eq.14's softmax is the only attention normalization, and
its axis is supplied by the mandatory hook.  Memory is a buffer-only module:
it is not updated by ``forward``; call ``update_bank`` explicitly after a
training step.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "CENTROID_INITIALIZERS",
    "CRR",
    "equation_12",
    "equation_13",
    "equation_14",
    "prefix_node_projection",
    "torch_default_linear_init",
    "xavier_linear_init",
    "CentroidMemory",
    "PAPER_MEMORY_SLOTS",
    "SEED_POLICY_PROVENANCE",
    "apply_base_kernel_init",
    "make_crr_softmax_hook",
    "make_uniform_random_masked",
    "make_uniform_spatial_masked",
    "make_softmax_axis_hook",
    "pixel_affinity",
    "register_centroid_initializer",
    "resolve_centroid_initializer",
    "slic_centroids",
    "softmax_over_axes",
]


# ---------------------------------------------------------------------------
# Softmax axis hook (Eqs.13 and 14 are silent about the axis)
# ---------------------------------------------------------------------------

_EQ13_AXES = {
    "nodes": -1,       # shape (C, Na): each channel over nodes
    "channels": 0,     # shape (C, Na): each node over channels
}
_EQ14_AXES: dict[str, int | tuple[int, ...]] = {
    "input_channels": 1,       # (Du, Dl, n1, n2): per output channel/location
    "spatial_per_pair": (2, 3),  # main registry: normalize over kernel spatial axes
    "per_pair": (2, 3),
    "output_channels": 0,      # per input channel/location
    "pair_global": (0, 1),     # output/input channels at each kernel location
    "all_entries": (0, 1, 2, 3),  # main registry: one distribution over everything
    "all": (0, 1, 2, 3),
}
_SOFTMAX_CHOICES = {
    "eq13": tuple(_EQ13_AXES),
    "eq14": tuple(_EQ14_AXES),
}


def _normalize_axes(axes: int | tuple[int, ...] | list[int], ndim: int) -> tuple[int, ...]:
    if isinstance(axes, int) and not isinstance(axes, bool):
        axes = (axes,)
    if not isinstance(axes, (tuple, list)) or not axes:
        raise TypeError("softmax axes must be a non-empty int, tuple, or list")
    if any(not isinstance(a, int) or isinstance(a, bool) or a < -ndim or a >= ndim for a in axes):
        raise ValueError('softmax axis is outside the actual tensor rank')
    normalized = tuple(sorted({int(a) % ndim for a in axes}))
    if len(normalized) != len(axes):
        raise ValueError("softmax axes contain duplicates after normalization")
    return normalized


def softmax_over_axes(x: Tensor, axes: int | tuple[int, ...] | list[int]) -> Tensor:
    """Softmax over one axis or several jointly flattened axes.

    Tuple axes are flattened before the softmax, then restored.  This is used
    for the explicit ``pair_global`` Eq.14 choice (output and input channels
    share one distribution at each kernel location).
    """

    dims = _normalize_axes(axes, x.dim())
    if len(dims) == 1:
        return torch.softmax(x, dim=dims[0])
    remaining = [d for d in range(x.dim()) if d not in dims]
    permutation = remaining + list(dims)
    inverse = [0] * x.dim()
    for position, dim in enumerate(permutation):
        inverse[dim] = position
    moved = x.permute(permutation)
    shape = moved.shape
    flat = moved.reshape(*shape[: len(remaining)], -1)
    flat = torch.softmax(flat, dim=-1)
    return flat.reshape(shape).permute(inverse)


def make_softmax_axis_hook(
    *,
    eq13: str | int | tuple[int, ...] | list[int],
    eq14: str | int | tuple[int, ...] | list[int],
) -> Callable[[str, Tensor], int | tuple[int, ...]]:
    """Build the mandatory Eq.13/Eq.14 softmax-axis hook.

    Named choices are the complete finite set exposed by this module:
    Eq.13 ``nodes`` or ``channels``; Eq.14 ``input_channels``,
    ``output_channels`` or ``pair_global``.  Raw axes are also accepted for
    experiments.  The paper does not select among these.
    """

    def resolve(
        choice: str | int | tuple[int, ...] | list[int],
        choices: dict[Any, Any],
        site: str,
    ) -> int | tuple[int, ...]:
        if isinstance(choice, str):
            key = choice.strip().lower()
            if key not in choices:
                raise ValueError(f"unknown {site} softmax choice {choice!r}; known: {tuple(choices)}")
            return choices[key]
        if isinstance(choice, (tuple, list)):
            if not choice or any(not isinstance(a, int) or isinstance(a, bool) for a in choice):
                raise TypeError(f"{site} softmax axes must be a non-empty tuple of ints")
            return tuple(choice)
        if not isinstance(choice, int) or isinstance(choice, bool):
            raise TypeError(f"{site} softmax axis must be an int, tuple, list, or named choice")
        return choice

    eq13_axis: int | tuple[int, ...] = resolve(eq13, _EQ13_AXES, "eq13")
    eq14_axis: int | tuple[int, ...] = resolve(eq14, _EQ14_AXES, "eq14")

    def hook(site: str, tensor: Tensor) -> int | tuple[int, ...]:
        key = str(site).strip().lower()
        axis: int | tuple[int, ...]
        if key == "eq13":
            axis = eq13_axis
        elif key == "eq14":
            axis = eq14_axis
        else:
            raise ValueError(f"unknown softmax site {site!r}; expected 'eq13' or 'eq14'")
        # Validate against the actual tensor rank now, not at construction.
        _normalize_axes(axis if isinstance(axis, (tuple, list)) else (axis,), tensor.dim())
        return axis

    return hook


def make_crr_softmax_hook(
    *,
    eq13: str | int | tuple[int, ...] | list[int],
    eq14: str | int | tuple[int, ...] | list[int],
) -> Callable[[str, Tensor], int | tuple[int, ...]]:
    """Named factory for the mandatory, separate Eq.13/Eq.14 softmax hook.

    Eq.13 choices: ``nodes`` / ``channels``.  Eq.14 choices include the
    main-registry names ``spatial_per_pair`` and ``all_entries``.  The two
    sites are deliberately separate; no axis is inferred from the other.
    """

    return make_softmax_axis_hook(eq13=eq13, eq14=eq14)


# ---------------------------------------------------------------------------
# Eq.10/11: foreground SLIC
# ---------------------------------------------------------------------------

def _squared_distances(fg: Tensor, centroids: Tensor) -> Tensor:
    """Squared Euclidean distances N x Ns, with no normalization."""

    if fg.dim() != 2 or centroids.dim() != 2:
        raise ValueError("fg and centroids must both be 2-D (C x N)")
    if fg.shape[0] != centroids.shape[0]:
        raise ValueError("fg and centroids must have the same channel dimension")
    difference = fg.transpose(0, 1).unsqueeze(1) - centroids.transpose(0, 1).unsqueeze(0)
    return (difference * difference).sum(dim=-1)


def pixel_affinity(fg: Tensor, centroids: Tensor) -> Tensor:
    """Eq.10 raw oracle: ``exp(-squared_euclidean)``, no epsilon or scaling.

    Raw exponentials may underflow to zero; Eq.11 does not use this value
    directly (it uses the stable equivalent reduction below).
    """

    return torch.exp(-_squared_distances(fg, centroids))


def slic_centroids(fg: Tensor, initial_centroids: Tensor, iterations: int = 5) -> Tensor:
    """Eq.11 iterated ``iterations`` times from the supplied seeds.

    For every centroid column, Eq.11's weights are ``Z[:, f] / sum_p Z[p, f]``.
    Since ``Z = exp(-squared_distance)``, this is exactly
    ``softmax(-squared_distance, dim=pixels)`` in real arithmetic.  The
    softmax form avoids raw-exponential underflow without an epsilon,
    temperature, or feature rescaling.  Non-finite squared distances are
    rejected; no silent repair is attempted.
    """

    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError("iterations must be a non-negative integer")
    if fg.dim() != 2 or initial_centroids.dim() != 2:
        raise ValueError("fg and initial_centroids must be 2-D")
    if fg.shape[0] != initial_centroids.shape[0]:
        raise ValueError("fg and initial_centroids must have the same channels")
    centroids = initial_centroids
    for _ in range(iterations):
        squared = _squared_distances(fg, centroids)
        if not bool(torch.isfinite(squared).all()):
            raise FloatingPointError(
                "Eq.11 squared distances are NaN or infinite; no temperature, "
                "feature scaling, or epsilon is defined"
            )
        if squared.shape[0] == 0 and centroids.shape[1] > 0:
            raise FloatingPointError("Eq.11 has no foreground pixels to normalize over")
        weights = torch.softmax(-squared, dim=0)  # Eq.11 Z / sum_p Z, stable
        centroids = fg @ weights
    return centroids


def _check_initializer_inputs(fg: Tensor, count: int) -> None:
    if fg.dim() != 2:
        raise ValueError("initializer fg must be C x Ni")
    if not isinstance(count, int) or isinstance(count, bool):
        raise TypeError("initializer count must be an int")
    if count < 0:
        raise ValueError("initializer count must be non-negative")
    if count == 0:
        raise ValueError(
            "centroid initializer refused count=0: the computed Ns is zero. "
            "There is no hidden minimum of one; supply a custom initializer if "
            "an empty centroid set is intended."
        )
    if count > fg.shape[1]:
        raise ValueError(
            f"centroid initializer cannot choose {count} distinct seeds from "
            f"{fg.shape[1]} foreground descriptors; no duplicates are invented"
        )


def _init_first(fg: Tensor, count: int) -> Tensor:
    _check_initializer_inputs(fg, count)
    return fg[:, :count]


def _init_even_index(fg: Tensor, count: int) -> Tensor:
    _check_initializer_inputs(fg, count)
    total = fg.shape[1]
    if count == 1:
        indices = torch.zeros(1, dtype=torch.long, device=fg.device)
    else:
        indices = torch.linspace(0, total - 1, count, device=fg.device).round().to(torch.long)
    return fg.index_select(1, indices)


def _init_farthest(fg: Tensor, count: int) -> Tensor:
    """Deterministic farthest-point seeding, starting at index 0.

    Ties are resolved by the first index returned by ``argmax``.  Selected
    indices are excluded from later choices; duplicate feature values may still
    yield distinct indices.
    """

    _check_initializer_inputs(fg, count)
    if count == 1:
        return fg[:, :1]
    selected = [0]
    difference = fg - fg[:, :1]
    distance = (difference * difference).sum(dim=0)
    for _ in range(count - 1):
        distance[selected] = -1.0
        index = int(torch.argmax(distance).item())
        selected.append(index)
        difference = fg - fg[:, index : index + 1]
        distance = torch.minimum(distance, (difference * difference).sum(dim=0))
    indices = torch.tensor(selected, dtype=torch.long, device=fg.device)
    return fg.index_select(1, indices)


PAPER_MEMORY_SLOTS = 5


def _init_uniform_random_masked(
    fg: Tensor, count: int, coords: Tensor | None = None
) -> Tensor:
    """Paper-stated uniform random selection within the masked foreground.

    The paper states uniform initialization within masked foregrounds
    (MaskSLIC) but does not report the exact procedure.  This is a named
    random interpretation of that statement, not a claim of the author code.
    ``coords`` is accepted for the common hook protocol but is unnecessary;
    the mask has already restricted the descriptors.  Use the seeded factory
    ``make_uniform_random_masked(seed)`` for reproducibility.
    """

    _check_initializer_inputs(fg, count)
    indices = torch.randperm(fg.shape[1], device=fg.device)[:count]
    return fg.index_select(1, indices)


def make_uniform_random_masked(seed: int | None = None) -> Callable[..., Tensor]:
    """Factory for a reproducible uniform-random masked seed policy."""

    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise TypeError("seed must be an int or None")

    def initializer(fg: Tensor, count: int, coords: Tensor | None = None) -> Tensor:
        _check_initializer_inputs(fg, count)
        generator = torch.Generator(device=fg.device)
        if seed is not None:
            generator.manual_seed(seed)
        indices = torch.randperm(
            fg.shape[1], generator=generator, device=fg.device
        )[:count]
        return fg.index_select(1, indices)

    return initializer


def _init_uniform_spatial_masked(
    fg: Tensor, count: int, coords: Tensor | None = None
) -> Tensor:
    """Deterministic farthest-coverage seeding in mask coordinates.

    ``coords`` is 2 x Ni in the same order as the foreground descriptors.
    This is an adaptation of the paper's stated MaskSLIC uniform seeding, not
    an author-reported deterministic rule.
    """

    _check_initializer_inputs(fg, count)
    if coords is None:
        raise ValueError(
            "uniform_spatial_masked needs foreground coordinates; use it through "
            "CRR.forward or supply coords explicitly"
        )
    if coords.dim() != 2 or coords.shape != (2, fg.shape[1]):
        raise ValueError("coords must be 2 x Ni matching the foreground descriptors")
    coords = coords.to(device=fg.device, dtype=torch.float32)
    selected = [0]
    distance = ((coords - coords[:, :1]) ** 2).sum(dim=0)
    for _ in range(count - 1):
        distance[selected] = -1.0
        index = int(torch.argmax(distance).item())
        selected.append(index)
        distance = torch.minimum(
            distance, ((coords - coords[:, index : index + 1]) ** 2).sum(dim=0)
        )
    indices = torch.tensor(selected, dtype=torch.long, device=fg.device)
    return fg.index_select(1, indices)


def make_uniform_spatial_masked() -> Callable[..., Tensor]:
    """Factory for deterministic coordinate-coverage masked seeding."""

    return _init_uniform_spatial_masked


CENTROID_INITIALIZERS: dict[str, Callable[..., Tensor]] = {
    "first": _init_first,
    "even": _init_even_index,
    "even_index": _init_even_index,
    "farthest": _init_farthest,
    "farthest_feature": _init_farthest,  # adaptation, not a paper reading
    "uniform_random_masked": _init_uniform_random_masked,
    "uniform_spatial_masked": _init_uniform_spatial_masked,
}

SEED_POLICY_PROVENANCE = {
    "uniform_random_masked": "paper states uniform masked seeding; exact procedure unreported; this is a named random interpretation",
    "uniform_spatial_masked": "adaptation: deterministic farthest-coordinate coverage in the mask",
    "even_index": "adaptation: feature-index spacing, not a paper reading",
    "farthest_feature": "adaptation: feature-space farthest point, not a paper reading",
    "first": "adaptation: first foreground descriptors, not a paper reading",
}


def _call_centroid_initializer(
    function: Callable[..., Tensor], fg: Tensor, count: int, coords: Tensor
) -> Tensor:
    """Call a legacy 2-arg hook or a coordinate-aware 3-arg hook."""

    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return function(fg, count)
    positional = [
        p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if any(p.kind == p.VAR_POSITIONAL for p in parameters) or len(positional) >= 3:
        return function(fg, count, coords)
    return function(fg, count)


def register_centroid_initializer(
    name: str, function: Callable[[Tensor, int], Tensor]
) -> None:
    """Register an additional deterministic seed policy for later agents.

    Registration is explicit and refuses to silently replace an existing name.
    The callable receives foreground descriptors C x Ni and the requested
    count (including count=0), and returns C x count.  It is responsible for
    refusing unsupported counts.
    """

    key = str(name).strip().lower()
    if not key:
        raise ValueError("initializer name must be non-empty")
    if key in CENTROID_INITIALIZERS:
        raise ValueError(f"centroid initializer {key!r} is already registered")
    if not callable(function):
        raise TypeError("initializer must be callable")
    CENTROID_INITIALIZERS[key] = function


def resolve_centroid_initializer(
    spec: str | Callable[[Tensor, int], Tensor],
) -> Callable[[Tensor, int], Tensor]:
    if callable(spec):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in CENTROID_INITIALIZERS:
            return CENTROID_INITIALIZERS[key]
        raise ValueError(
            f"unknown centroid initializer {spec!r}; known: {tuple(CENTROID_INITIALIZERS)}"
        )
    raise TypeError("centroid_initializer must be a registered name or callable")


# ---------------------------------------------------------------------------
# Trainable base kernel Q_k: initialization is a hook, the kernel is learned
# ---------------------------------------------------------------------------

def apply_base_kernel_init(
    weight: Tensor,
    spec: str | Tensor | Callable[[Tensor], Tensor | None],
) -> None:
    """Initialize ``Q_k`` (Du x Dl x n1 x n2).

    ``Q_k`` is always an ``nn.Parameter`` (trainable); only its initial value
    is selected here.  ``torch_default`` matches PyTorch Conv2d's Kaiming
    uniform initialization.  ``identity`` requires square channel dimensions
    and an odd kernel.  A tensor or in-place callable can supply a learned
    initialization.  The paper does not specify this choice.
    """

    if not isinstance(weight, Tensor) or weight.dim() != 4:
        raise ValueError("base kernel weight must be a 4-D tensor")
    if isinstance(spec, Tensor):
        if spec.shape != weight.shape:
            raise ValueError(f"base kernel init tensor shape {tuple(spec.shape)} != {tuple(weight.shape)}")
        with torch.no_grad():
            weight.copy_(spec.to(device=weight.device, dtype=weight.dtype))
        return
    if callable(spec):
        with torch.no_grad():
            result = spec(weight)
            if result is not None:
                if not isinstance(result, Tensor) or result.shape != weight.shape:
                    raise ValueError("base kernel init callable must return None or a matching tensor")
                weight.copy_(result.to(device=weight.device, dtype=weight.dtype))
        return
    if isinstance(spec, str):
        key = spec.strip().lower().replace("-", "_")
        if key in {"torch_default", "torchdefault", "default"}:
            with torch.no_grad():
                nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
            return
        if key in {"identity", "dirac"}:
            out_channels, in_channels, kh, kw = weight.shape
            if out_channels != in_channels:
                raise ValueError("identity base-kernel init requires equal output/input channels")
            if kh % 2 == 0 or kw % 2 == 0:
                raise ValueError("identity base-kernel init requires odd kernel dimensions")
            with torch.no_grad():
                weight.zero_()
                center_h, center_w = kh // 2, kw // 2
                for channel in range(out_channels):
                    weight[channel, channel, center_h, center_w] = 1.0
            return
        raise ValueError(
            f"unknown base_kernel_init {spec!r}; use 'torch_default', 'identity', a tensor, or a callable"
        )
    raise TypeError("base_kernel_init must be a name, tensor, or callable")


# ---------------------------------------------------------------------------
# Memory (class-stable, organ id - 1; no SSL memory)
# ---------------------------------------------------------------------------

class CentroidMemory(nn.Module):
    """Fixed-slot centroid memory, indexed by ``class_id - 1``.

    ``class_id`` is an organ id (1-based).  Background/SSL ids are not stored.
    ``bank`` and ``valid`` are registered buffers, so ``state_dict`` contains
    the values and the validity mask.  The paper reports nu=5; ``CRR`` defaults
    ``bank_slots`` to ``PAPER_MEMORY_SLOTS=5``.  Direct ``CentroidMemory``
    construction still requires the caller to state the capacity explicitly.
    ``forward`` never writes to memory.  ``update_bank`` is a separate,
    explicit operation to call after a training step.
    """

    bank: Tensor
    valid: Tensor

    def __init__(self, feature_dim: int, num_classes: int, bank_slots: int) -> None:
        super().__init__()
        for name, value in (
            ("feature_dim", feature_dim),
            ("num_classes", num_classes),
            ("bank_slots", bank_slots),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.bank_slots = bank_slots
        self.register_buffer("bank", torch.zeros(num_classes, bank_slots, feature_dim))
        self.register_buffer("valid", torch.zeros(num_classes, bank_slots, dtype=torch.bool))

    def _row(self, class_id: int) -> int:
        if not isinstance(class_id, int) or isinstance(class_id, bool):
            raise TypeError("class_id must be an int organ id")
        if class_id < 1 or class_id > self.num_classes:
            raise ValueError(
                f"class_id must be an organ id in [1, {self.num_classes}] (row = class_id - 1); "
                f"got {class_id}"
            )
        return class_id - 1

    @torch.no_grad()
    def update_bank(
        self,
        class_id: int,
        centroids: Tensor,
        *,
        indices: Tensor | None = None,
    ) -> None:
        """Replace the class row with selected centroids (never called by forward).

        Selection defaults to deterministic evenly spaced indices when more
        than ``bank_slots`` centroids are supplied.  The paper says "randomly
        select"; randomness is not silently introduced here.  Pass explicit
        ``indices`` or a different policy if required.
        """

        row = self._row(class_id)
        if not isinstance(centroids, Tensor) or centroids.dim() != 2:
            raise ValueError("centroids must be C x N")
        if centroids.shape[0] != self.feature_dim:
            raise ValueError(f"centroids must have {self.feature_dim} channels")
        count = centroids.shape[1]
        if count == 0:
            raise ValueError("cannot update a class row with zero centroids")
        if indices is None:
            if count > self.bank_slots:
                indices = torch.linspace(
                    0, count - 1, self.bank_slots, device=centroids.device
                ).round().to(torch.long)
            else:
                indices = torch.arange(count, device=centroids.device)
        else:
            if not isinstance(indices, Tensor) or indices.dim() != 1:
                raise ValueError("indices must be a 1-D tensor")
            indices = indices.to(device=centroids.device, dtype=torch.long)
            if indices.numel() == 0 or indices.numel() > self.bank_slots:
                raise ValueError("indices length must be in [1, bank_slots]")
            if bool(torch.any(indices < 0)) or bool(torch.any(indices >= count)):
                raise ValueError("indices out of range")
        selected = centroids.detach().index_select(1, indices)
        selected = selected.to(device=self.bank.device, dtype=self.bank.dtype)
        self.bank[row].zero_()
        self.valid[row].zero_()
        slots = selected.shape[1]
        self.bank[row, :slots] = selected.transpose(0, 1)
        self.valid[row, :slots] = True

    def retrieve(self, class_id: int) -> Tensor:
        """Return valid centroids from all *other* classes, stably ordered.

        Rows are visited in ascending class-id order and slots in ascending
        slot order.  The current organ is excluded because its current
        centroids are always supplied directly by ``CRR.forward``.  An empty
        bank (or no valid other class) returns C x 0.
        """

        row = self._row(class_id)
        valid = self.valid.clone()
        valid[row] = False
        rows, slots = valid.nonzero(as_tuple=True)
        if rows.numel() == 0:
            return self.bank.new_zeros((self.feature_dim, 0))
        return self.bank[rows, slots].transpose(0, 1).detach().contiguous()

    @torch.no_grad()
    def clear_bank(self, class_id: int) -> None:
        row = self._row(class_id)
        self.bank[row].zero_()
        self.valid[row].zero_()

    def snapshot(self) -> dict[str, Tensor]:
        """Detached copy of both buffers (the state_dict already includes them)."""

        return {
            "bank": self.bank.detach().clone(),
            "valid": self.valid.detach().clone(),
        }

    @torch.no_grad()
    def load_snapshot(self, snapshot: dict[str, Tensor]) -> None:
        if set(snapshot) != {"bank", "valid"}:
            raise ValueError("snapshot must contain exactly 'bank' and 'valid'")
        bank, valid = snapshot["bank"], snapshot["valid"]
        if bank.shape != self.bank.shape or valid.shape != self.valid.shape:
            raise ValueError("snapshot buffer shapes do not match this memory")
        self.bank.copy_(bank.to(device=self.bank.device, dtype=self.bank.dtype))
        self.valid.copy_(valid.to(device=self.valid.device, dtype=self.valid.dtype))


# ---------------------------------------------------------------------------
# CRR module
# ---------------------------------------------------------------------------

def torch_default_linear_init(weight: Tensor, fan_in: int) -> None:
    bound = 1.0 / math.sqrt(fan_in)
    with torch.no_grad():
        nn.init.uniform_(weight, -bound, bound)


def xavier_linear_init(weight: Tensor, fan_in: int) -> None:
    """Explicit alternative for the unreported CRR projection initialization."""
    del fan_in
    with torch.no_grad():
        nn.init.xavier_uniform_(weight)


def prefix_node_projection(bag: Tensor, capacity_weights: Tensor) -> Tensor:
    """Explicit variable-Na completion: use the first Na learned weight rows.

    The paper specifies an Na-by-k² matrix but not parameter sharing when Na
    changes. This is a replaceable local helper, not a paper-prescribed policy.
    """
    nodes = bag.shape[1]
    if nodes > capacity_weights.shape[0]:
        raise ValueError('Bag exceeds the declared node-projection capacity')
    return bag @ capacity_weights[:nodes]


def equation_12(bag: Tensor, ws1: Tensor, ws2: Tensor) -> Tensor:
    """Raw relation graph: (Ws1 Ba)^T (Ws2 Ba)."""
    return (ws1 @ bag).transpose(0, 1) @ (ws2 @ bag)


def equation_13(bag: Tensor, edges: Tensor, wg: Tensor, *, softmax_axis_hook) -> tuple[Tensor, Tensor]:
    """Graph-gated residual exactly as printed; return bag and attention."""
    logits = (edges @ bag.transpose(0, 1) @ wg).transpose(0, 1)
    attention = softmax_over_axes(logits, softmax_axis_hook('eq13', logits))
    return bag + attention * bag, attention


def equation_14(m1: Tensor, m2: Tensor, base_kernel: Tensor, *, softmax_axis_hook) -> tuple[Tensor, Tensor]:
    """Broadcast branch logits, softmax, and Hadamard base-kernel modulation."""
    logits = m1.unsqueeze(1) + m2.unsqueeze(0)
    attention = softmax_over_axes(logits, softmax_axis_hook('eq14', logits))
    return attention, attention * base_kernel


class CRR(nn.Module):
    """Equations 10--14 with every silent paper choice made explicit.

    Parameters are named after the paper: ``Ws1``, ``Ws2``, ``Wg``, ``Wc``,
    ``Wc1``, ``Wc2``, ``Wq`` and ``Qk``.  ``Wc1``/``Wc2`` are allocated up to
    the maximum node count implied by the constructor arguments
    (``max_centroids + bank_slots * (num_classes - 1) + num_query_descriptors``)
    and sliced to the actual N_a on each call.  The paper writes them with
    exactly N_a rows; N_a varies here with Ns and retrieved memory, so a fixed
    capacity is the explicit implementation choice.  Exceeding it raises.

    The paper fixes D_l = 256 and D_u = D_l = 256; ``feature_dim`` is that
    dimension.  ``N_q`` is required because the paper never reports it (the
    reported S=16 belongs to PCM's SVD prototypes).  ``relation_dim`` is D_s,
    also unreported.  ``query_spatial_size`` is required because ``Wq`` is
    indexed by H_l x W_l.  ``kernel_size`` and ``padding`` are exposed because
    n1/n2/padding are not reported.
    """

    def __init__(
        self,
        feature_dim: int,
        *,
        num_classes: int,
        bank_slots: int = PAPER_MEMORY_SLOTS,
        num_query_descriptors: int,
        relation_dim: int,
        query_spatial_size: tuple[int, int] | list[int],
        kernel_size: int,
        centroid_initializer: str | Callable[[Tensor, int], Tensor],
        softmax_axis_hook: Callable[[str, Tensor], int | tuple[int, ...]],
        base_kernel_init: str | Tensor | Callable[[Tensor], Tensor | None],
        slic_iterations: int = 5,
        pixels_per_superpixel: int = 80,
        max_centroids: int = 10,
        padding: int | None = None,
        max_relation_nodes: int | None = None,
        foreground_area_resolution: str = "unspecified",
        node_projection: Callable[[Tensor, Tensor], Tensor] = prefix_node_projection,
        linear_initializer: Callable[[Tensor, int], None] = torch_default_linear_init,
    ) -> None:
        super().__init__()
        for name, value in (
            ("feature_dim", feature_dim),
            ("num_classes", num_classes),
            ("bank_slots", bank_slots),
            ("num_query_descriptors", num_query_descriptors),
            ("relation_dim", relation_dim),
            ("kernel_size", kernel_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(slic_iterations, int) or isinstance(slic_iterations, bool) or slic_iterations < 0:
            raise ValueError("slic_iterations must be a non-negative integer")
        if not isinstance(pixels_per_superpixel, int) or isinstance(pixels_per_superpixel, bool) or pixels_per_superpixel < 1:
            raise ValueError("pixels_per_superpixel must be a positive integer")
        if not isinstance(max_centroids, int) or isinstance(max_centroids, bool) or max_centroids < 0:
            raise ValueError("max_centroids must be a non-negative integer")
        if not callable(softmax_axis_hook):
            raise TypeError("softmax_axis_hook is mandatory and must be callable")

        spatial = tuple(query_spatial_size)
        if len(spatial) != 2 or any(
            not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in spatial
        ):
            raise ValueError("query_spatial_size must be a pair of positive integers")
        self.query_spatial_size = (int(spatial[0]), int(spatial[1]))
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.bank_slots = bank_slots
        self.num_query_descriptors = num_query_descriptors
        self.relation_dim = relation_dim
        self.kernel_size = kernel_size
        self.slic_iterations = slic_iterations
        self.pixels_per_superpixel = pixels_per_superpixel
        self.max_centroids = max_centroids
        self.centroid_initializer = resolve_centroid_initializer(centroid_initializer)
        self.softmax_axis_hook = softmax_axis_hook
        if not callable(node_projection):
            raise TypeError('node_projection must be a callable')
        self.node_projection = node_projection
        if not callable(linear_initializer):
            raise TypeError('linear_initializer must be a callable')
        self.linear_initializer = linear_initializer

        if padding is None:
            if kernel_size % 2 == 0:
                raise ValueError(
                    "even kernel_size needs an explicit padding; the paper does not "
                    "define a padding convention"
                )
            padding = kernel_size // 2
        if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
            raise ValueError("padding must be a non-negative integer")
        self.padding = padding
        resolution = str(foreground_area_resolution).strip().lower()
        if resolution not in {"unspecified", "input", "latent", "feature"}:
            raise ValueError(
                "foreground_area_resolution must be 'unspecified', 'input', 'latent', or 'feature'"
            )
        self.foreground_area_resolution = resolution

        derived_capacity = (
            max_centroids + bank_slots * (num_classes - 1) + num_query_descriptors
        )
        if max_relation_nodes is None:
            self.max_relation_nodes = derived_capacity
        else:
            if (
                not isinstance(max_relation_nodes, int)
                or isinstance(max_relation_nodes, bool)
                or max_relation_nodes < derived_capacity
            ):
                raise ValueError(
                    "max_relation_nodes must be an int >= the capacity implied by "
                    f"the constructor arguments ({derived_capacity})"
                )
            self.max_relation_nodes = max_relation_nodes

        # Eq.12 projections (D_s x D_l), Eq.13 graph convolution (D_l x D_l),
        # and Eq.14 channel projection (D_u x D_l).  D_u is D_l in the paper.
        self.Ws1 = nn.Parameter(torch.empty(relation_dim, feature_dim))
        self.Ws2 = nn.Parameter(torch.empty(relation_dim, feature_dim))
        self.Wg = nn.Parameter(torch.empty(feature_dim, feature_dim))
        self.Wc = nn.Parameter(torch.empty(feature_dim, feature_dim))
        # Eq.14 node-indexed spatial projections, allocated to capacity and
        # sliced to actual N_a.
        self.Wc1 = nn.Parameter(torch.empty(self.max_relation_nodes, kernel_size * kernel_size))
        self.Wc2 = nn.Parameter(torch.empty(self.max_relation_nodes, kernel_size * kernel_size))
        # B^q = F^q W^q, W^q is indexed by H_l x W_l and N_q.
        self.Wq = nn.Parameter(torch.empty(self.query_spatial_size[0] * self.query_spatial_size[1], num_query_descriptors))
        # Eq.14 trainable base convolution kernel Q_k.
        self.Qk = nn.Parameter(torch.empty(feature_dim, feature_dim, kernel_size, kernel_size))

        for parameter, fan_in in (
            (self.Ws1, feature_dim),
            (self.Ws2, feature_dim),
            (self.Wg, feature_dim),
            (self.Wc, feature_dim),
            (self.Wc1, self.max_relation_nodes),
            (self.Wc2, self.max_relation_nodes),
            (self.Wq, self.query_spatial_size[0] * self.query_spatial_size[1]),
        ):
            self.linear_initializer(parameter, fan_in)
        apply_base_kernel_init(self.Qk, base_kernel_init)

        self.memory = CentroidMemory(feature_dim, num_classes, bank_slots)

    # -- validation ---------------------------------------------------------

    def _validate_features(self, tensor: Tensor, name: str) -> None:
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dim() != 3:
            raise ValueError(f"{name} must be C x h x w")
        if tensor.shape[0] != self.feature_dim:
            raise ValueError(f"{name} must have {self.feature_dim} channels")
        if tuple(tensor.shape[1:]) != self.query_spatial_size:
            raise ValueError(
                f"{name} spatial size {tuple(tensor.shape[1:])} != configured "
                f"query_spatial_size {self.query_spatial_size}"
            )
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must be floating point")
        if tensor.dtype != self.Ws1.dtype or tensor.device != self.Ws1.device:
            raise ValueError(
                f"{name} dtype/device must match the module ({self.Ws1.dtype}/{self.Ws1.device})"
            )

    # -- explicit memory update (never called by forward) -------------------

    def update_bank(
        self,
        class_id: int,
        centroids: Tensor,
        *,
        indices: Tensor | None = None,
    ) -> None:
        """Explicitly update class memory after an optimizer step."""

        self.memory.update_bank(class_id, centroids, indices=indices)

    # -- Eq.10--14 ----------------------------------------------------------

    def forward(
        self,
        support_features: Tensor,
        query_features: Tensor,
        mask: Tensor,
        *,
        class_id: int,
        foreground_area: int | None = None,
    ) -> dict[str, Any]:
        """Run Eqs.10--14 once; memory is read but never written.

        ``foreground_area`` is the caller's explicit N_i count; the declared
        resolution is recorded in ``foreground_area_resolution``. If None,
        the number of foreground positions in the feature mask is used.  The initializer hook is invoked even when
        the computed count is zero.
        """

        self._validate_features(support_features, "support_features")
        self._validate_features(query_features, "query_features")
        if not isinstance(mask, Tensor):
            raise TypeError("mask must be a torch.Tensor")
        if tuple(mask.shape) != self.query_spatial_size:
            raise ValueError(
                f"mask spatial size {tuple(mask.shape)} != {self.query_spatial_size}"
            )
        if mask.device != support_features.device:
            raise ValueError("mask must be on the same device as the features")

        # Validate class_id before the expensive clustering.
        retrieved = self.memory.retrieve(class_id)

        mask_bool = mask.bool()
        if foreground_area is None:
            area = int(mask_bool.sum().item())
        else:
            if isinstance(foreground_area, bool) or not isinstance(foreground_area, int):
                raise TypeError("foreground_area must be an int or None")
            if foreground_area < 0:
                raise ValueError("foreground_area must be non-negative")
            area = foreground_area
        count = min(area // self.pixels_per_superpixel, self.max_centroids)

        foreground = support_features[:, mask_bool]  # C x Ni_feature
        coords = mask_bool.nonzero(as_tuple=False).to(
            device=support_features.device, dtype=support_features.dtype
        ).transpose(0, 1)
        initial = _call_centroid_initializer(
            self.centroid_initializer, foreground, count, coords
        )
        if not isinstance(initial, Tensor):
            raise TypeError("centroid_initializer must return a tensor")
        if initial.dim() != 2 or tuple(initial.shape) != (self.feature_dim, count):
            raise ValueError(
                f"centroid_initializer returned {tuple(initial.shape) if isinstance(initial, Tensor) else type(initial)}; "
                f"expected {(self.feature_dim, count)}"
            )
        if initial.dtype != foreground.dtype or initial.device != foreground.device:
            raise ValueError("centroid_initializer must preserve dtype and device")

        centroids = slic_centroids(foreground, initial, self.slic_iterations)

        support_bag = torch.cat((centroids, retrieved), dim=1)  # C x (Ns + V)
        query_bag = query_features.reshape(self.feature_dim, -1) @ self.Wq  # C x Nq
        bag = torch.cat((support_bag, query_bag), dim=1)  # B^a, C x Na
        num_nodes = bag.shape[1]
        if num_nodes > self.max_relation_nodes:
            raise RuntimeError(
                f"actual N_a={num_nodes} exceeds allocated max_relation_nodes="
                f"{self.max_relation_nodes}"
            )

        # Eq.12, raw dot-product relation graph; no scaling or normalization.
        edges = equation_12(bag, self.Ws1, self.Ws2)

        # Eq.13. Wg is exactly the paper's right-hand C x C multiplier.
        refined_bag, graph_attention = equation_13(
            bag, edges, self.Wg, softmax_axis_hook=self.softmax_axis_hook
        )

        # Eq.14.
        projected_channels = self.Wc @ refined_bag  # F^n, C x Na
        m1 = self.node_projection(projected_channels, self.Wc1).reshape(
            self.feature_dim, self.kernel_size, self.kernel_size
        )
        m2 = self.node_projection(refined_bag, self.Wc2).reshape(
            self.feature_dim, self.kernel_size, self.kernel_size
        )
        kernel_attention, refined_kernel = equation_14(
            m1, m2, self.Qk, softmax_axis_hook=self.softmax_axis_hook
        )
        refined_query = F.conv2d(
            query_features.unsqueeze(0), refined_kernel, padding=self.padding
        ).squeeze(0)

        return {
            "refined_query": refined_query,
            "centroids": centroids,
            "retrieved_centroids": retrieved,
            "support_bag": support_bag,
            "query_bag": query_bag,
            "relation_bag": bag,
            "relation_edges": edges,
            "graph_attention": graph_attention,
            "refined_bag": refined_bag,
            "kernel_attention": kernel_attention,
            "refined_kernel": refined_kernel,
            "num_centroids": count,
            "foreground_area": area,
            "num_relation_nodes": num_nodes,
            "relation_node_capacity": self.max_relation_nodes,
            "foreground_area_resolution": self.foreground_area_resolution,
            "seed_policy": getattr(
                self.centroid_initializer, "__name__", repr(self.centroid_initializer)
            ),
        }
