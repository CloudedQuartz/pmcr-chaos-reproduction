"""PMCR losses: Eq.9, Eq.15, Eq.16, Eq.17, plus the separate SSL objective.

Primary source: https://arxiv.org/html/2406.05054v1 (LaTeX confirms the same
printed formulas).  Eqs.15--17 are implemented literally:

Eq.15  L_se = -(1/(Ho Wo C)) sum G log P
Eq.16  L_dc = 1 - 2 sum(P G) / (sum P + sum G)
Eq.17  L_all = L_se + lambda_1 L_be + lambda_2 L_dc, lambda_1=0.5, lambda_2=1.0

Eq.15 is a categorical spatial mean cross-entropy divided by the number of
classes.  It is not a binary-CE/2 shortcut in general; when C=2 the formula
coincides with CE/2, but the general denominator is C.  Eq.16 sums over ALL
classes and all spatial positions (not foreground-only) and has no epsilon: a
zero denominator is rejected.  Eq.9 is the raw squared-Frobenius sum over K, not a mean.  Eq.17 is
a pure function whose target is a class-index map converted to one-hot here;
it rejects ignore/SSL labels (255) so supervised GT cannot smuggle in the
alignment/SSL branch.

The SSL objective is separate from Eq.17.  It follows the upstream SSL-ALPNet
training protocol: weighted query cross-entropy plus the upstream prototype
alignment scalar.  This module does not reimplement ALPNet's cls_unit/alignLoss
network; the caller supplies the upstream alignment term.  SSL/alignment
targets must go through ``ssl_objective``, never through ``pmcr_objective``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "PMCRLossTerms",
    "categorical_mean_ce",
    "dice_loss",
    "one_hot_target",
    "pmcr_objective",
    "prototype_enhancement_loss",
    "ssl_objective",
    "weighted_cross_entropy",
]


def _as_batched(probabilities: Tensor, target_onehot: Tensor) -> tuple[Tensor, Tensor]:
    if not isinstance(probabilities, Tensor) or not isinstance(target_onehot, Tensor):
        raise TypeError("probabilities and target_onehot must be tensors")
    if probabilities.dim() == 3:
        probabilities = probabilities.unsqueeze(0)
        target_onehot = target_onehot.unsqueeze(0)
    elif probabilities.dim() != 4:
        raise ValueError("probabilities must be H x W x C or N x H x W x C")
    if target_onehot.shape != probabilities.shape:
        raise ValueError(
            f"target_onehot shape {tuple(target_onehot.shape)} != probabilities "
            f"shape {tuple(probabilities.shape)}"
        )
    return probabilities, target_onehot


def _validate_one_hot(target_onehot: Tensor) -> None:
    if not bool(torch.all((target_onehot == 0) | (target_onehot == 1))):
        raise ValueError("target_onehot must contain only 0 and 1")
    if not bool(torch.all(target_onehot.sum(dim=-1) == 1)):
        raise ValueError("target_onehot must sum to one over the class axis")


def one_hot_target(
    target_index: Tensor,
    num_classes: int,
    *,
    ignore_index: int | None = 255,
) -> Tensor:
    """Convert a class-index map to one-hot, refusing ignore/SSL labels."""

    if not isinstance(target_index, Tensor):
        raise TypeError("target_index must be a tensor")
    if target_index.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError("target_index must have an integer dtype")
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    if target_index.numel() == 0:
        raise ValueError("target_index must be non-empty")
    if ignore_index is not None and bool(torch.any(target_index == ignore_index)):
        raise ValueError(
            f"target contains ignore/SSL label {ignore_index}; supervised GT must "
            "contain segmentation class indices only"
        )
    if bool(torch.any(target_index < 0)) or bool(torch.any(target_index >= num_classes)):
        raise ValueError(f"target indices must be in [0, {num_classes - 1}]")
    return F.one_hot(target_index.long(), num_classes)


def categorical_mean_ce(
    probabilities: Tensor, target_onehot: Tensor, *, validate_one_hot: bool = True
) -> Tensor:
    """Eq.15 exactly: spatial mean categorical CE divided by C.

    ``xlogy`` gives the exact 0*log(0)=0 convention for non-target entries; no
    epsilon is added, so a zero probability on a target class is still -inf.
    For a batch, the per-sample Eq.15 value is averaged over the batch.
    """

    probabilities, target_onehot = _as_batched(probabilities, target_onehot)
    if validate_one_hot:
        _validate_one_hot(target_onehot)
    if probabilities.requires_grad or target_onehot.requires_grad:
        # torch.special.xlogy is differentiable in both arguments.
        pass
    n, height, width, classes = probabilities.shape
    per_sample = -torch.special.xlogy(target_onehot, probabilities).sum(
        dim=(1, 2, 3)
    ) / (height * width * classes)
    return per_sample.mean()


def dice_loss(
    probabilities: Tensor, target_onehot: Tensor, *, validate_one_hot: bool = True
) -> Tensor:
    """Eq.16 exactly: all-class global soft Dice, no epsilon.

    The sum runs over every class and spatial position.  A zero denominator is
    rejected rather than smoothed.  For a batch, the global sums cover the
    whole batch (Eq.16 is defined for one query map).
    """

    probabilities, target_onehot = _as_batched(probabilities, target_onehot)
    if validate_one_hot:
        _validate_one_hot(target_onehot)
    numerator = 2.0 * (probabilities * target_onehot).sum()
    denominator = probabilities.sum() + target_onehot.sum()
    if bool(denominator == 0):
        raise ValueError("Eq.16 denominator is zero; no epsilon is defined")
    return 1.0 - numerator / denominator


def prototype_enhancement_loss(w_star: Tensor, w_r: Tensor) -> Tensor:
    """Eq.9: raw squared-Frobenius sum over all matching matrices, not a mean."""

    if not isinstance(w_star, Tensor) or not isinstance(w_r, Tensor):
        raise TypeError("w_star and w_r must be tensors")
    if w_star.shape != w_r.shape:
        raise ValueError(f"shape mismatch: {tuple(w_star.shape)} vs {tuple(w_r.shape)}")
    difference = w_star - w_r
    return (difference * difference).sum()


@dataclass(frozen=True)
class PMCRLossTerms:
    total: Tensor
    segmentation: Tensor
    prototype_enhancement: Tensor
    dice: Tensor

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "segmentation": self.segmentation,
            "prototype_enhancement": self.prototype_enhancement,
            "dice": self.dice,
        }


def pmcr_objective(
    probabilities: Tensor,
    target_index: Tensor,
    prototype_enhancement: Tensor,
    *,
    lambda_be: float = 0.5,
    lambda_dice: float = 1.0,
) -> PMCRLossTerms:
    """Eq.17 pure function: CE/C + 0.5*L_be + 1.0*L_dc.

    ``target_index`` is converted to one-hot internally and must not contain
    alignment/SSL labels (255 is rejected).  ``prototype_enhancement`` is
    Eq.9's L_be supplied by the PCM branch.
    """

    if probabilities.dim() not in (3, 4):
        raise ValueError("probabilities must be H x W x C or N x H x W x C")
    target_onehot = one_hot_target(
        target_index, probabilities.shape[-1], ignore_index=255
    )
    segmentation = categorical_mean_ce(probabilities, target_onehot)
    dice = dice_loss(probabilities, target_onehot)
    total = segmentation + float(lambda_be) * prototype_enhancement + float(lambda_dice) * dice
    return PMCRLossTerms(
        total=total,
        segmentation=segmentation,
        prototype_enhancement=prototype_enhancement,
        dice=dice,
    )


def weighted_cross_entropy(
    logits: Tensor,
    target_index: Tensor,
    class_weights: Tensor,
    *,
    ignore_index: int = 255,
) -> Tensor:
    """Upstream weighted CE (``nn.CrossEntropyLoss(weight=...)`` semantics)."""

    if not isinstance(logits, Tensor) or not isinstance(target_index, Tensor):
        raise TypeError("logits and target_index must be tensors")
    if logits.dim() < 2:
        raise ValueError("logits must have at least two dimensions")
    # Upstream SSL-ALPNet uses NCHW logits (classes at dim 1); also accept the
    # (..., C) form used elsewhere in this module.
    class_count = logits.shape[1] if logits.dim() == 4 else logits.shape[-1]
    if class_weights.dim() != 1 or class_weights.numel() != class_count:
        raise ValueError(
            f"class_weights must have one value per class ({class_count})"
        )
    return F.cross_entropy(
        logits,
        target_index.long(),
        weight=class_weights,
        ignore_index=ignore_index,
        reduction="mean",
    )


def ssl_objective(
    logits: Tensor,
    target_index: Tensor,
    class_weights: Tensor,
    upstream_alignment_loss: Tensor,
    *,
    alignment_weight: float = 1.0,
    ignore_index: int = 255,
) -> Tensor:
    """Separate SSL training objective: weighted CE + upstream alignment.

    ``upstream_alignment_loss`` is the scalar from SSL-ALPNet's prototype
    alignment branch (its ``alignLoss``/``cls_unit``); this equation module
    does not counterfeit that network.  The result is not part of Eq.17.
    """

    if not isinstance(upstream_alignment_loss, Tensor):
        raise TypeError("upstream_alignment_loss must be a tensor")
    return weighted_cross_entropy(
        logits,
        target_index,
        class_weights,
        ignore_index=ignore_index,
    ) + float(alignment_weight) * upstream_alignment_loss
