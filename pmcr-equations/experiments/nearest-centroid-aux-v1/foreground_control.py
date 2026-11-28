"""Geometry-free foreground emphasis control for binary ALP segmentation."""

import torch


def foreground_mean_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """An additional FG-only CE/C term; the full primary loss stays in place."""
    if logits.ndim != 4 or logits.shape[1] != 2 or target.shape != logits[:, 1].shape:
        raise ValueError('expected binary NCHW logits and aligned NHW target')
    if not ((target == 0) | (target == 1)).all():
        raise ValueError('target must use binary labels')
    foreground = target == 1
    if not foreground.any():
        raise ValueError('foreground CE control requires at least one foreground pixel')
    return -(logits.log_softmax(dim=1)[:, 1][foreground]).mean() / logits.shape[1]
