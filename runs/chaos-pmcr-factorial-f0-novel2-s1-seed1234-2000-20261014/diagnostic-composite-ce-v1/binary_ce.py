"""Canonical unweighted binary categorical CE without the XPU NLL kernel.

Operator-validation candidate only; production losses are NOT changed. This is
mean categorical CE, not BCE applied to either raw logit. The production outer
CE / C division is deliberately not applied here. No weights, ignore index,
label smoothing, empty batches, or low-precision/autocast contract is supported.
"""
import torch
from torch.nn import functional as F

from pmcr.reproduction.losses import _validate_logits, _validate_target


def composite_binary_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    _validate_logits(logits)
    _validate_target(target, logits)
    if logits.dtype not in (torch.float32, torch.float64):
        raise ValueError('composite CE is verified only for float32/float64')
    if logits.device != target.device:
        raise ValueError('composite CE input and target must share a device')
    if logits.numel() == 0:
        raise ValueError('composite CE rejects empty batches/spatial dimensions')
    if torch.is_autocast_enabled(logits.device.type):
        raise ValueError('composite CE validation contract excludes autocast')
    log_probabilities = F.log_softmax(logits, dim=1)
    selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
    return -selected.mean()
