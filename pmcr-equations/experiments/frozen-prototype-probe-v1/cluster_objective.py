"""Training-only geometry; independent of ALP's prediction head."""

import math

import torch

from geometry import unit_rows


def discrimination_terms(query, target, background, foreground, *, margin):
    """Class-balanced compactness and hard-negative hinge, with fixed centers.

    All rows must be feature-grid aligned. Missing classes are explicit failures,
    not zero-gradient updates. Both terms use the same class reducer.
    """
    if not math.isfinite(margin) or not 0 <= margin <= 2:
        raise ValueError('cosine margin must be finite and in [0, 2]')
    if target.dtype != torch.bool or target.shape != (len(query),):
        raise ValueError('target must be a boolean class per query row')
    if not target.any() or target.all():
        raise ValueError('class-balanced objective requires foreground and background query rows')
    normalized = unit_rows(query)
    bg = (normalized @ unit_rows(background.detach()).T).max(dim=1).values
    fg = (normalized @ unit_rows(foreground.detach()).T).max(dim=1).values
    correct = torch.where(target, fg, bg)
    incorrect = torch.where(target, bg, fg)
    compactness = 1 - correct
    violation = (margin + incorrect - correct).relu()
    return {
        'compactness': (compactness[target].mean() + compactness[~target].mean()) / 2,
        'wrong_class_margin': (violation[target].mean() + violation[~target].mean()) / 2,
    }
