"""CPU-verified canonical weighted/ignored binary categorical objective.

Independent operator candidate for a future self-supervised stage.  This module
imports no project code, changes no production loss, and performs no training.

The objective is the mean over valid targets of the selected-class negative
log-probability::

    -sum(w[target] * log_softmax(logits, dim=1)[target]) / D

where ``D`` is the sum of the selected target weights over valid targets when
``weight`` is given, and the number of valid targets otherwise.  A target of
``0`` selects background and ``1`` selects foreground.  An explicit
``ignore_index=255`` removes matching pixels from both the numerator and the
denominator.  Per-example scaling, the outer stage coefficients and the
separate logging call site stay with the caller.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

__all__ = ["composite_binary_cross_entropy"]

_SUPPORTED_DTYPES = (torch.float32, torch.float64)
_IGNORE_INDEX = 255


def _validate_logits(logits: object) -> None:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if not torch.is_floating_point(logits):
        raise TypeError(f"logits must be floating point, got {logits.dtype}")
    try:
        autocast_enabled = torch.is_autocast_enabled(logits.device.type)
    except RuntimeError:
        # Device types without an autocast dispatcher are treated as disabled.
        autocast_enabled = False
    if autocast_enabled:
        raise ValueError("composite CE is not valid under autocast on the logits device")
    if logits.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"composite CE supports float32/float64 only, got {logits.dtype}")
    if logits.ndim != 4:
        raise ValueError(f"logits must be [N,2,H,W], got shape {tuple(logits.shape)}")
    if logits.shape[1] != 2:
        raise ValueError(f"binary composite CE requires C=2, got C={logits.shape[1]}")
    if logits.numel() == 0:
        raise ValueError("composite CE rejects empty logits")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits contains non-finite values")


def _validate_ignore_index(ignore_index: object) -> None:
    if ignore_index is None:
        return
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise TypeError("ignore_index must be an int or None")
    if ignore_index != _IGNORE_INDEX:
        raise ValueError(f"only ignore_index={_IGNORE_INDEX} is supported")


def _validate_target(target: object, logits: torch.Tensor, ignore_index: int | None) -> torch.Tensor:
    if not isinstance(target, torch.Tensor):
        raise TypeError(f"target must be a torch.Tensor, got {type(target).__name__}")
    if target.dtype != torch.long:
        raise TypeError(f"target must be int64, got {target.dtype}")
    if target.ndim != 3:
        raise ValueError(f"target must be [N,H,W], got shape {tuple(target.shape)}")
    expected = (logits.shape[0], logits.shape[2], logits.shape[3])
    if tuple(target.shape) != expected:
        raise ValueError(f"target shape {tuple(target.shape)} does not match logits {expected}")
    if target.device != logits.device:
        raise ValueError("composite CE logits and target must share a device")
    if ignore_index is None:
        if not bool(((target == 0) | (target == 1)).all()):
            raise ValueError("target must contain only 0/1 when ignore_index is None")
        return torch.ones_like(target, dtype=torch.bool)
    if not bool(((target == 0) | (target == 1) | (target == ignore_index)).all()):
        raise ValueError(f"target must contain only 0/1/{ignore_index}")
    valid = target != ignore_index
    if not bool(valid.any()):
        raise ValueError("composite CE rejects an all-ignored target")
    return valid


def _validate_weight(weight: object, logits: torch.Tensor) -> torch.Tensor | None:
    if weight is None:
        return None
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a torch.Tensor or None, got {type(weight).__name__}")
    if weight.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"weight supports float32/float64 only, got {weight.dtype}")
    if weight.dtype != logits.dtype:
        raise TypeError("weight dtype must match the logits dtype")
    if weight.ndim != 1 or weight.numel() != 2:
        raise ValueError(f"weight must be a two-element 1D tensor, got shape {tuple(weight.shape)}")
    if weight.device != logits.device:
        raise ValueError("composite CE logits and weight must share a device")
    if weight.requires_grad:
        raise ValueError("weight must be a constant tensor that does not require grad")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("weight must be finite")
    if not bool((weight > 0).all()):
        raise ValueError("weight must be strictly positive")
    return weight


def composite_binary_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                                   weight: torch.Tensor | None = None,
                                   ignore_index: int | None = None) -> torch.Tensor:
    """Return the canonical mean categorical objective for two-class segmentation.

    ``logits`` is ``[N,2,H,W]`` float32/float64, ``target`` is ``[N,H,W]`` int64
    on the same device and contains ``0``/``1`` plus, only when
    ``ignore_index=255`` is explicit, ``255``.  ``weight`` is an optional
    two-element constant tensor with the logits dtype and device; both entries
    must be finite and strictly positive.  Ignored pixels contribute exactly
    zero to the value and exactly zero gradient, and at least one valid target
    is required (an all-ignored target is rejected instead of returning zero or
    NaN).
    """
    _validate_logits(logits)
    _validate_ignore_index(ignore_index)
    valid = _validate_target(target, logits, ignore_index)
    weight = _validate_weight(weight, logits)

    log_probabilities = F.log_softmax(logits, dim=1)
    selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
    zero = log_probabilities.new_zeros(())
    selected = torch.where(valid, selected, zero)

    if weight is None:
        denominator = valid.sum().to(logits.dtype)
        if not bool(denominator > 0):
            raise ValueError("composite CE denominator must be positive")
        return -selected.sum() / denominator

    selected_weights = torch.where(target == 0, weight[0], weight[1])
    selected_weights = torch.where(valid, selected_weights, selected_weights.new_zeros(()))
    denominator = selected_weights.sum()
    if not bool(denominator > 0):
        raise ValueError("composite CE denominator must be positive")
    return -(selected * selected_weights).sum() / denominator
