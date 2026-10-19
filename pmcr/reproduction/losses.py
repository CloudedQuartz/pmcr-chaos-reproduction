"""Ablation segmentation losses: plain categorical CE, global soft Dice, and PCM.

Objectives (PCM / DCL ablation, ground-truth fine-stage):

* Segmentation (Eq. 15): the exact categorical cross-entropy, mean over pixels and
  batch divided by the number of classes ``C = 2`` -- i.e.
  ``F.cross_entropy(logits, target, reduction='mean') / 2`` with **no class weights**
  (the reference SSL-ALP weighted CE is deliberately not reused here).
* Dice (Eq. 16): the *global* soft multiclass Dice, summed over every batch element,
  class and pixel, ``1 - 2 * sum(p * g) / (sum(p) + sum(g))``, with
  ``p = softmax(logits)`` and ``g`` the one-hot target.  No epsilon is needed because
  ``sum(p) = N * H * W > 0``; the per-class (macro) Dice is intentionally *not* used.
* PCM: the scalar ``loss_be`` produced by the model's prototype-correlation branch.  It
  is only read when ``pcm_enabled``; a missing or non-scalar value is an error, never a
  silent zero.

``total = segmentation + pcm_weight * pcm + dice_weight * dice``.  Both auxiliary terms
are gated by their flag (defaults off), so the ablation baseline is exactly the plain
CE/2.  Weights must be finite and non-negative.  Any ``alignment_loss`` present in
``outputs`` is ignored: this module defines the new objective and never consumes the
prototype-alignment branch.

The module keeps no state: hyper-weights are explicit arguments (the run config pins
them later), and every returned entry is a tensor on the logits' device.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F

from .execution import COMPOSITE_CE

__all__ = ["ablation_loss", "full_pmcr_loss"]

_MISSING = object()


def _field(outputs: Any, key: str, default: Any = _MISSING) -> Any:
    """Read ``key`` from a mapping or an attribute-style model output."""
    if isinstance(outputs, Mapping):
        return outputs.get(key, default)
    return getattr(outputs, key, default)


def _check_flag(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _check_weight(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    weight = float(value)
    if not math.isfinite(weight):
        raise ValueError(f"{name} must be finite, got {weight!r}")
    if weight < 0.0:
        raise ValueError(f"{name} must be non-negative, got {weight!r}")
    return weight


def _validate_logits(logits: Any) -> None:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if not torch.is_floating_point(logits):
        raise TypeError(f"logits must be a floating tensor, got {logits.dtype}")
    if logits.ndim != 4:
        raise ValueError(f"logits must be [N,C,H,W], got shape {tuple(logits.shape)}")
    if logits.shape[1] != 2:
        raise ValueError(
            f"binary segmentation needs C=2 logits, got C={logits.shape[1]}"
        )
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits contains non-finite values")


def _validate_target(query_mask: Any, logits: torch.Tensor) -> None:
    if not isinstance(query_mask, torch.Tensor):
        raise TypeError(f"query_mask must be a torch.Tensor, got {type(query_mask).__name__}")
    if query_mask.dtype != torch.int64:
        raise TypeError(f"query_mask must be int64, got {query_mask.dtype}")
    if query_mask.ndim != 3:
        raise ValueError(f"query_mask must be [N,H,W], got shape {tuple(query_mask.shape)}")
    expected = (logits.shape[0], logits.shape[2], logits.shape[3])
    if tuple(query_mask.shape) != expected:
        raise ValueError(
            f"query_mask shape {tuple(query_mask.shape)} does not match logits {expected}"
        )
    if not bool(((query_mask == 0) | (query_mask == 1)).all()):
        raise ValueError("query_mask must be binary 0/1")


def _validate_loss_be(loss_be: Any) -> None:
    if not isinstance(loss_be, torch.Tensor):
        raise TypeError(f"loss_be must be a torch.Tensor, got {type(loss_be).__name__}")
    if loss_be.ndim != 0:
        raise ValueError(f"loss_be must be a scalar tensor, got shape {tuple(loss_be.shape)}")
    if not torch.is_floating_point(loss_be):
        raise TypeError(f"loss_be must be a floating tensor, got {loss_be.dtype}")
    if not bool(torch.isfinite(loss_be)):
        raise ValueError("loss_be contains non-finite values")


def _global_soft_dice(logits: torch.Tensor, query_mask: torch.Tensor) -> torch.Tensor:
    """Eq. 16 global soft multiclass Dice loss (sum over batch, classes and pixels)."""
    probabilities = F.softmax(logits, dim=1)
    onehot = F.one_hot(query_mask, num_classes=logits.shape[1])
    onehot = onehot.permute(0, 3, 1, 2).to(probabilities.dtype)
    numerator = 2.0 * (probabilities * onehot).sum()
    denominator = probabilities.sum() + onehot.sum()
    return 1.0 - numerator / denominator


def _categorical_cross_entropy(logits, target, implementation):
    if implementation == "native":
        return F.cross_entropy(logits, target)
    if implementation != COMPOSITE_CE:
        raise ValueError(f"unsupported categorical CE implementation {implementation!r}")
    if logits.dtype not in (torch.float32, torch.float64):
        raise ValueError("composite CE is verified only for float32/float64")
    if logits.device != target.device:
        raise ValueError("composite CE input and target must share a device")
    if logits.numel() == 0:
        raise ValueError("composite CE rejects empty batches/spatial dimensions")
    if torch.is_autocast_enabled(logits.device.type):
        raise ValueError("composite CE validation contract excludes autocast")
    # Same unweighted categorical mean; the outer CE/C is applied once below.
    log_probabilities = F.log_softmax(logits, dim=1)
    selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
    return -selected.mean()


def ablation_loss(
    outputs: Any,
    query_mask: torch.Tensor,
    *,
    pcm_enabled: bool = False,
    dice_enabled: bool = False,
    pcm_weight: float = 0.5,
    dice_weight: float = 1.0,
    ce_implementation: str = "native",
) -> dict[str, torch.Tensor]:
    """Combined ablation objective for binary ground-truth episodes.

    ``outputs`` is the model output (a mapping with ``"logits"`` and, when PCM is on,
    ``"loss_be"``; attribute-style outputs are accepted too).  Returns the tensor dict
    ``{'total', 'segmentation', 'pcm', 'dice'}``; disabled ``pcm``/``dice`` entries are
    detached zeros on the logits' device.  ``outputs['alignment_loss']`` is ignored.
    """
    pcm_on = _check_flag(pcm_enabled, "pcm_enabled")
    dice_on = _check_flag(dice_enabled, "dice_enabled")
    pcm_scale = _check_weight(pcm_weight, "pcm_weight")
    dice_scale = _check_weight(dice_weight, "dice_weight")

    logits = _field(outputs, "logits", _MISSING)
    if logits is _MISSING:
        raise ValueError("outputs must contain 'logits'")
    _validate_logits(logits)
    _validate_target(query_mask, logits)

    segmentation = _categorical_cross_entropy(logits, query_mask, ce_implementation) / logits.shape[1]

    if pcm_on:
        loss_be = _field(outputs, "loss_be", _MISSING)
        if loss_be is _MISSING or loss_be is None:
            raise ValueError("pcm_enabled=True requires a scalar 'loss_be' in outputs")
        _validate_loss_be(loss_be)
        pcm = loss_be
    else:
        pcm = logits.new_zeros(())

    dice = _global_soft_dice(logits, query_mask) if dice_on else logits.new_zeros(())

    total = segmentation + pcm_scale * pcm + dice_scale * dice
    return {"total": total, "segmentation": segmentation, "pcm": pcm, "dice": dice}


def full_pmcr_loss(outputs: Any, query_mask: torch.Tensor, *,
                   ce_implementation: str = "native") -> dict[str, torch.Tensor]:
    """Full Eq. 17 objective: CE/C + 0.5 L_be + 1.0 global soft Dice.

    Neither proposed auxiliary objective can be silently disabled in this entry
    point. Ablation runs must explicitly use ``ablation_loss`` instead.
    """
    return ablation_loss(outputs, query_mask, pcm_enabled=True, dice_enabled=True,
                         pcm_weight=0.5, dice_weight=1.0,
                         ce_implementation=ce_implementation)
