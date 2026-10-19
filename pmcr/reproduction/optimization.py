"""Experimental SGD stabilization primitives for the approved PMCR continuation.

Two focused, device-generic functions sit between the existing finite-gradient
scan and ``optimizer.step`` in :mod:`pmcr.reproduction.fit`:

``clip_global_gradients``
    Global active-gradient L2 clipping (``max_norm=1.0`` in the frozen recipe).
    Every non-finite gradient is rejected before any mutation; the global norm
    is computed max-scaled on the gradients' own device (so float32 squaring
    cannot overflow), and clipping divides by the global maximum magnitude
    before multiplying by ``max_norm / scaled_l2`` so the effective coefficient
    cannot underflow to zero.  Only the intended ``.grad`` tensors are changed.

``guard_sgd_step``
    Read-only preview of the exact proposed SGD delta (weight decay and existing
    momentum buffers included) with a relative per-group/per-head update cap
    (``0.1`` in the frozen recipe).  It mutates nothing (parameter values,
    gradients, optimizer state, ``_version`` counters and ``.grad`` pointers are
    untouched) and fails closed on a zero parameter norm or a relative update
    above the cap, before ``optimizer.step`` is allowed to run.

Both functions return plain, tensor-free, Python-float metadata; ``guard_sgd_step``
raises :class:`ProposedStepError` carrying the same metadata under ``report`` on
failure.  No CPU fallback, no automatic rescaling/retry/LR change.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

__all__ = ["ProposedStepError", "clip_global_gradients", "guard_sgd_step"]

_ALL = "all"
_ENCODER = "encoder"
_PCM_HEADS = "pcm_heads"
_CRR_HEADS = "crr_heads"
_NO_ACTIVE = "<no-active-gradients>"


class ProposedStepError(RuntimeError):
    """Raised before ``optimizer.step`` when the previewed relative update is unsafe.

    ``report`` is the same plain metadata that a successful call would return,
    with ``passed=False`` and the offending group names under ``offenders``.
    """

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _finite_real(value: Any, label: str, function: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{function}: {label} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{function}: {label} must be finite, got {value!r}")
    return result


def _positive_finite(value: Any, label: str, function: str) -> float:
    result = _finite_real(value, label, function)
    if result <= 0.0:
        raise ValueError(f"{function}: {label} must be positive, got {value!r}")
    return result


def _require_dense_floating(tensor: torch.Tensor, label: str, function: str) -> None:
    if tensor.layout != torch.strided:
        raise ValueError(f"{function}: {label} must be a dense (strided) tensor")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{function}: {label} requires float32 or float64, got {tensor.dtype}")


def _stable_l2(tensor: torch.Tensor) -> float:
    """Max-scaled L2 norm as a Python float; ``inf`` for non-finite input."""
    if tensor.numel() == 0:
        return 0.0
    magnitude = float(tensor.detach().abs().max().item())
    if magnitude == 0.0:
        return 0.0
    if not math.isfinite(magnitude):
        return math.inf
    scaled_sq = (tensor.detach() / magnitude).square().sum()
    norm = magnitude * math.sqrt(float(scaled_sq.item()))
    return norm if math.isfinite(norm) else math.inf


class _ScaledL2:
    """Streaming max-scaled L2 aggregate over per-tensor norms (Python doubles)."""

    __slots__ = ("_max", "_scaled")

    def __init__(self) -> None:
        self._max = 0.0
        self._scaled = 0.0

    def add(self, value: float) -> None:
        if value == 0.0:
            return
        if self._max == 0.0:
            self._max = value
            self._scaled = 1.0
        elif value == self._max:
            self._scaled += 1.0
        elif value > self._max:
            ratio = self._max / value
            self._scaled = self._scaled * ratio * ratio + 1.0
            self._max = value
        else:
            ratio = value / self._max
            self._scaled += ratio * ratio

    def value(self) -> float:
        if self._max == 0.0:
            return 0.0
        return self._max * math.sqrt(self._scaled)


def _parameter_prefix(name: str) -> str | None:
    """Aggregate group for a parameter name; unknown names only join ``all``."""
    if name == "encoder" or name.startswith("encoder."):
        return _ENCODER
    if name == "pcm" or name.startswith("pcm."):
        return _PCM_HEADS
    if name == "crr" or name.startswith("crr."):
        return _CRR_HEADS
    return None


# ---------------------------------------------------------------------------
# API 1: global active-gradient clipping
# ---------------------------------------------------------------------------


def clip_global_gradients(
    parameters: Iterable[torch.Tensor], max_norm: float = 1.0
) -> dict[str, Any]:
    """Clip the global active-gradient L2 norm in place; return plain metadata.

    Only parameters with ``requires_grad`` and a non-``None`` ``.grad`` are
    considered.  All gradients are validated and checked for finiteness before
    anything is mutated.  The global norm is computed on the gradients' device
    as ``sqrt(sum((g / global_max)**2)) * global_max`` and reported as a Python
    float.  When it exceeds ``max_norm`` each gradient is scaled in place by
    ``(1 / global_max) * (max_norm / scaled_l2)`` under ``torch.no_grad``.

    Returns ``raw_norm``, ``applied_norm``, ``clip_factor``, ``clipped``,
    ``nonzero_gradient_tensors`` and ``gradient_tensors`` as Python scalars.
    """
    function = "clip_global_gradients"
    limit = _positive_finite(max_norm, "max_norm", function)

    gradients: list[torch.Tensor] = []
    seen_parameters: set[int] = set()
    seen_gradient_storage: set[tuple[str, int]] = set()
    for index, parameter in enumerate(parameters):
        if not isinstance(parameter, torch.Tensor):
            raise TypeError(f"{function}: parameters[{index}] is not a torch.Tensor")
        if id(parameter) in seen_parameters:
            raise ValueError(f"{function}: duplicate parameter object")
        seen_parameters.add(id(parameter))
        if not parameter.requires_grad or parameter.grad is None:
            continue
        gradient = parameter.grad
        if gradient.numel():
            storage = (str(gradient.device), gradient.untyped_storage().data_ptr())
            if storage in seen_gradient_storage:
                raise ValueError(f"{function}: shared gradient storage is unsupported")
            seen_gradient_storage.add(storage)
        _require_dense_floating(parameter, f"parameters[{index}]", function)
        _require_dense_floating(gradient, f"parameters[{index}].grad", function)
        if gradient.device != parameter.device or gradient.dtype != parameter.dtype:
            raise ValueError(
                f"{function}: parameters[{index}].grad must share the parameter's device "
                f"({parameter.device}) and dtype ({parameter.dtype})"
            )
        if not bool(torch.isfinite(gradient.detach()).all()):
            raise ValueError(
                f"{function}: parameters[{index}].grad is non-finite; no gradient was modified"
            )
        gradients.append(gradient)

    if not gradients:
        return {
            "raw_norm": 0.0,
            "applied_norm": 0.0,
            "clip_factor": 1.0,
            "clipped": False,
            "nonzero_gradient_tensors": 0,
            "gradient_tensors": 0,
        }

    device = gradients[0].device
    dtype = gradients[0].dtype
    for index, gradient in enumerate(gradients[1:], start=1):
        if gradient.device != device or gradient.dtype != dtype:
            raise ValueError(
                f"{function}: active gradients must share one device and dtype; "
                f"gradient {index} is {gradient.dtype} on {gradient.device}"
            )

    with torch.no_grad():
        global_max = torch.zeros((), dtype=dtype, device=device)
        for gradient in gradients:
            if gradient.numel() == 0:
                continue
            global_max = torch.maximum(global_max, gradient.detach().abs().max())
        maximum = float(global_max.item())

        if maximum == 0.0:
            return {
                "raw_norm": 0.0,
                "applied_norm": 0.0,
                "clip_factor": 1.0,
                "clipped": False,
                "nonzero_gradient_tensors": 0,
                "gradient_tensors": len(gradients),
            }

        scaled_sq = torch.zeros((), dtype=dtype, device=device)
        for gradient in gradients:
            if gradient.numel() == 0:
                continue
            scaled_sq = scaled_sq + (gradient.detach() / global_max).square().sum()
        scaled_l2 = scaled_sq.sqrt()
        raw_norm = maximum * float(scaled_l2.item())
        if not math.isfinite(raw_norm):
            raise ValueError(f"{function}: gradient norm exceeds finite scalar range; no gradient was modified")
        clipped = raw_norm > limit

        if clipped:
            multiplier = limit / scaled_l2
            for gradient in gradients:
                gradient.div_(global_max).mul_(multiplier)
            for gradient in gradients:
                if not bool(torch.isfinite(gradient).all()):
                    raise RuntimeError(
                        f"{function}: clipping produced a non-finite gradient"
                    )

    nonzero = 0
    for gradient in gradients:
        if gradient.numel() > 0 and bool(gradient.any().item()):
            nonzero += 1
    measured = _ScaledL2()
    for gradient in gradients:
        measured.add(_stable_l2(gradient))
    applied_norm = measured.value()
    if not math.isfinite(applied_norm) or (clipped and applied_norm > limit*(1+1e-6)):
        raise RuntimeError(f"{function}: measured clipped norm exceeds its numerical bound")
    return {
        "raw_norm": raw_norm,
        "applied_norm": applied_norm,
        "clip_factor": (limit / raw_norm) if clipped else 1.0,
        "clipped": clipped,
        "nonzero_gradient_tensors": nonzero,
        "gradient_tensors": len(gradients),
    }


# ---------------------------------------------------------------------------
# API 2: read-only proposed SGD step guard
# ---------------------------------------------------------------------------


def _group_settings(group: dict[str, Any], index: int) -> tuple[float, float, float]:
    function = "guard_sgd_step"
    label = f"optimizer.param_groups[{index}]"
    lr = _finite_real(group.get("lr"), f"{label}['lr']", function)
    if lr < 0.0:
        raise ValueError(f"{function}: {label}['lr'] must be non-negative, got {lr!r}")
    momentum = _finite_real(group.get("momentum", 0.0), f"{label}['momentum']", function)
    if momentum < 0.0:
        raise ValueError(f"{function}: {label}['momentum'] must be non-negative, got {momentum!r}")
    weight_decay = _finite_real(
        group.get("weight_decay", 0.0), f"{label}['weight_decay']", function
    )
    dampening = _finite_real(group.get("dampening", 0.0), f"{label}['dampening']", function)
    if dampening != 0.0:
        raise ValueError(f"{function}: {label} dampening != 0 is unsupported")
    if bool(group.get("nesterov", False)):
        raise ValueError(f"{function}: {label} nesterov momentum is unsupported")
    if bool(group.get("maximize", False)):
        raise ValueError(f"{function}: {label} maximize is unsupported")
    return lr, momentum, weight_decay


def guard_sgd_step(
    optimizer: torch.optim.Optimizer,
    named_parameters: Iterable[tuple[str, torch.Tensor]],
    max_relative_update: float = 0.1,
) -> dict[str, Any]:
    """Preview the exact SGD delta without mutating state; enforce a relative cap.

    ``named_parameters`` must cover the whole model (frozen parameters included)
    and be exactly associated with the optimizer: every optimizer parameter is a
    distinct named parameter, and every named ``requires_grad`` parameter is in
    the optimizer. Frozen parameters may be present in the optimizer only with
    no gradient; they are skipped exactly as SGD skips them.  Supported groups are ``all`` (all active
    parameters), ``encoder``, ``pcm_heads`` (all ``pcm.*`` parameters),
    ``crr_heads`` (all ``crr.*`` parameters) and one group per active ``pcm.*`` /
    ``crr.*`` tensor, keyed by its full parameter name.  A group is only reported
    when it contains at least one non-``None`` gradient; group norms still count
    every ``requires_grad`` parameter in that group, with a zero delta for a
    missing gradient.

    Each group reports ``parameter_l2``, ``proposed_update_l2``,
    ``relative_update`` and ``passed``.  A zero parameter norm or a relative
    update above ``max_relative_update`` raises :class:`ProposedStepError` with
    the report attached; nothing is rescaled, retried or otherwise changed.
    """
    function = "guard_sgd_step"
    limit = _positive_finite(max_relative_update, "max_relative_update", function)

    if not isinstance(optimizer, torch.optim.SGD):
        raise TypeError(f"{function}: optimizer must be torch.optim.SGD")

    named: list[tuple[str, torch.Tensor]] = []
    seen_names: set[str] = set()
    seen_ids: set[int] = set()
    seen_parameter_storage: set[tuple[str, int]] = set()
    seen_gradient_storage: set[tuple[str, int]] = set()
    for entry in named_parameters:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(f"{function}: named_parameters must yield (name, parameter) pairs")
        name, parameter = entry
        if not isinstance(name, str) or not name:
            raise ValueError(f"{function}: parameter names must be non-empty strings")
        if not isinstance(parameter, torch.Tensor):
            raise TypeError(f"{function}: parameter {name!r} is not a torch.Tensor")
        if name in seen_names:
            raise ValueError(f"{function}: duplicate parameter name {name!r}")
        if id(parameter) in seen_ids:
            raise ValueError(f"{function}: duplicate parameter object at {name!r}")
        _require_dense_floating(parameter, f"parameter {name!r}", function)
        if parameter.numel():
            storage = (str(parameter.device), parameter.untyped_storage().data_ptr())
            if storage in seen_parameter_storage:
                raise ValueError(f"{function}: shared parameter storage is unsupported")
            seen_parameter_storage.add(storage)
        if parameter.grad is not None and parameter.grad.numel():
            storage = (str(parameter.grad.device), parameter.grad.untyped_storage().data_ptr())
            if storage in seen_gradient_storage:
                raise ValueError(f"{function}: shared gradient storage is unsupported")
            seen_gradient_storage.add(storage)
        if not bool(torch.isfinite(parameter.detach()).all()):
            raise ValueError(f"{function}: non-finite parameter {name!r}")
        if not parameter.requires_grad and parameter.grad is not None:
            raise ValueError(f"{function}: frozen parameter {name!r} has a gradient")
        seen_names.add(name)
        seen_ids.add(id(parameter))
        named.append((name, parameter))
    if not named:
        raise ValueError(f"{function}: named_parameters must not be empty")

    settings: dict[int, tuple[float, float, float]] = {}
    for index, group in enumerate(optimizer.param_groups):
        lr, momentum, weight_decay = _group_settings(group, index)
        for parameter in group["params"]:
            if id(parameter) in settings:
                raise ValueError(
                    f"{function}: parameter appears in more than one optimizer group"
                )
            settings[id(parameter)] = (lr, momentum, weight_decay)

    by_id = {id(parameter): (name, parameter) for name, parameter in named}
    for parameter in (p for group in optimizer.param_groups for p in group["params"]):
        if id(parameter) not in by_id:
            raise ValueError(f"{function}: optimizer parameter is missing from named_parameters")
    for name, parameter in named:
        if parameter.requires_grad and id(parameter) not in settings:
            raise ValueError(f"{function}: active parameter {name!r} is missing from the optimizer")

    prefixes = {name: _parameter_prefix(name) for name, _ in named}
    active_groups = {_ENCODER: False, _PCM_HEADS: False, _CRR_HEADS: False}
    active_any = False
    for name, parameter in named:
        if parameter.requires_grad and parameter.grad is not None:
            active_any = True
            prefix = prefixes[name]
            if prefix is not None:
                active_groups[prefix] = True
    if not active_any:
        report: dict[str, Any] = {
            "max_relative_update": limit,
            "passed": False,
            "groups": {},
            "offenders": [_NO_ACTIVE],
        }
        raise ProposedStepError(
            f"{function}: no active gradients; refusing a silent pass", report
        )

    parameter_acc: dict[str, _ScaledL2] = {_ALL: _ScaledL2()}
    update_acc: dict[str, _ScaledL2] = {_ALL: _ScaledL2()}
    for key, present in ((_ENCODER, active_groups[_ENCODER]),
                         (_PCM_HEADS, active_groups[_PCM_HEADS]),
                         (_CRR_HEADS, active_groups[_CRR_HEADS])):
        if present:
            parameter_acc[key] = _ScaledL2()
            update_acc[key] = _ScaledL2()

    with torch.no_grad():
        for name, parameter in named:
            if not parameter.requires_grad:
                continue
            prefix = prefixes[name]
            gradient = parameter.grad
            lr, momentum, weight_decay = settings[id(parameter)]

            state = optimizer.state.get(parameter, {})
            buffer = state.get("momentum_buffer")
            if buffer is not None:
                _require_dense_floating(buffer, f"momentum buffer for {name!r}", function)
                if buffer.device != parameter.device or buffer.dtype != parameter.dtype:
                    raise ValueError(
                        f"{function}: momentum buffer for {name!r} must share the "
                        "parameter's device and dtype"
                    )
                if not bool(torch.isfinite(buffer.detach()).all()):
                    raise ValueError(f"{function}: non-finite momentum buffer for {name!r}")

            if gradient is not None:
                _require_dense_floating(gradient, f"gradient for {name!r}", function)
                if gradient.device != parameter.device or gradient.dtype != parameter.dtype:
                    raise ValueError(
                        f"{function}: gradient for {name!r} must share the parameter's "
                        "device and dtype"
                    )
                if not bool(torch.isfinite(gradient.detach()).all()):
                    raise ValueError(f"{function}: non-finite gradient for {name!r}")

                delta = gradient + weight_decay * parameter
                if momentum != 0.0 and buffer is not None:
                    delta = buffer * momentum + delta
                delta = delta * (-lr)
            else:
                delta = None

            parameter_norm = _stable_l2(parameter)
            update_norm = 0.0 if delta is None else _stable_l2(delta)

            keys = [_ALL]
            if prefix is not None and active_groups[prefix]:
                keys.append(prefix)
            if gradient is not None and prefix in (_PCM_HEADS, _CRR_HEADS):
                keys.append(name)
            for key in keys:
                parameter_acc.setdefault(key, _ScaledL2()).add(parameter_norm)
                update_acc.setdefault(key, _ScaledL2()).add(update_norm)

    groups: dict[str, dict[str, Any]] = {}
    offenders: list[str] = []
    zero_norm: list[str] = []
    over_cap: list[str] = []
    for key in parameter_acc:
        parameter_l2 = parameter_acc[key].value()
        update_l2 = update_acc[key].value()
        if parameter_l2 <= 0.0:
            relative = None
            passed = False
            zero_norm.append(key)
            offenders.append(key)
        else:
            relative = update_l2 / parameter_l2
            passed = relative <= limit
            if not passed:
                over_cap.append(key)
                offenders.append(key)
        groups[key] = {
            "parameter_l2": parameter_l2,
            "proposed_update_l2": update_l2,
            "relative_update": relative,
            "passed": passed,
        }

    report = {
        "max_relative_update": limit,
        "passed": not offenders,
        "groups": groups,
        "offenders": offenders,
    }
    if offenders:
        details: list[str] = []
        if zero_norm:
            details.append("zero parameter norm for " + ", ".join(sorted(zero_norm)))
        if over_cap:
            details.append(
                f"relative update above {limit} for " + ", ".join(sorted(over_cap))
            )
        raise ProposedStepError(
            f"{function}: refusing proposed SGD step ({'; '.join(details)})", report
        )
    return report
