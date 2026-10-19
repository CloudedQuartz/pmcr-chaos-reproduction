"""Independently authored adaptive local/global prototype classifier.

Recipe follows the ALPNet reference implementation (repository identified in
project research), not copied source. Training uses an 8x8 pooling grid;
evaluation uses 2x2 windows. Empty local background uses global prototypes.
"""

import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveLocalPrototypeClassifier(nn.Module):
    def __init__(self, train_grid=8, eval_window=2, threshold=0.95, scale=20.0):
        super().__init__()
        if train_grid < 1 or eval_window < 1:
            raise ValueError("pooling sizes must be positive")
        self.train_grid = train_grid
        self.eval_window = eval_window
        self.threshold = threshold
        self.scale = scale

    def prototype_score(self, prototypes, query_features):
        """Softmax-weighted scaled cosine scores over candidate prototypes."""
        similarity = torch.einsum(
            "pc,bchw->bphw", F.normalize(prototypes, dim=1),
            F.normalize(query_features, dim=1),
        ) * self.scale
        return (similarity.softmax(dim=1) * similarity).sum(dim=1)

    def forward(self, support_features, query_features, support_masks):
        height, width = support_features.shape[-2:]
        window = (
            (max(1, height // self.train_grid), max(1, width // self.train_grid))
            if self.training else
            (min(height, self.eval_window), min(width, self.eval_window))
        )
        masks = support_masks.to(support_features.dtype).unsqueeze(1)
        if masks.shape[-2:] != (height, width):
            masks = F.interpolate(masks, size=(height, width), mode="bilinear", align_corners=False)
        pooled_features = F.avg_pool2d(support_features, window)
        local_features = pooled_features.permute(0, 2, 3, 1).reshape(-1, support_features.shape[1])
        scores = []
        for foreground in (False, True):
            mask = masks if foreground else 1 - masks
            global_prototypes = (support_features * mask).sum((-2, -1)) / (mask.sum((-2, -1)) + 1e-6)
            selected = F.avg_pool2d(mask, window).reshape(-1) > self.threshold
            local_prototypes = local_features[selected]
            if foreground:
                check_window = (min(4, height), min(4, width))
                has_region = F.avg_pool2d(mask, check_window).max() >= self.threshold
                prototypes = (
                    torch.cat((local_prototypes, global_prototypes), dim=0)
                    if bool(has_region) else global_prototypes.mean(dim=0, keepdim=True)
                )
            else:
                prototypes = local_prototypes if len(local_prototypes) else global_prototypes.mean(dim=0, keepdim=True)
            scores.append(self.prototype_score(prototypes, query_features))
        return torch.stack(scores, dim=1)


def segmentation_loss(logits, query_mask, loss_be, lambda_be=0.5, lambda_dice=1.0):
    """Pixel-mean CE / 2 plus aggregate two-class soft Dice plus auxiliary BE.

    query_mask is binary [1,H,W] or [H,W]. Dice is the all-channel aggregate
    (paper Eq. 16): 1 - 2*(P*G).sum() / ((P+G).sum()), summed over both
    channels and all pixels -- not a mean of per-class Dice values.
    """
    if query_mask.ndim == 2:
        query_mask = query_mask.unsqueeze(0)
    if logits.ndim != 4 or logits.shape[:2] != (1, 2) or query_mask.shape != (1, *logits.shape[-2:]):
        raise ValueError("expected logits [1,2,H,W] and mask [1,H,W] or [H,W]")
    if not bool(((query_mask == 0) | (query_mask == 1)).all()):
        raise ValueError("query_mask must be binary")
    target = query_mask.long()
    ce = F.cross_entropy(logits, target) / 2
    probability = logits.softmax(dim=1)
    truth = F.one_hot(target, 2).permute(0, 3, 1, 2).to(logits.dtype)
    intersection = (probability * truth).sum()
    denominator = (probability + truth).sum()
    dice = 1 - 2 * intersection / denominator.clamp_min(1e-6)
    total = ce + lambda_dice * dice + lambda_be * loss_be
    return {"total": total, "ce": ce, "dice": dice, "be": loss_be}


def foreground_dice(logits, query_mask):
    """Hard foreground Dice; two empty masks score one."""
    predicted = logits.argmax(dim=1).bool()
    truth = query_mask.bool().reshape_as(predicted)
    denominator = predicted.sum() + truth.sum()
    return 1.0 if denominator.item() == 0 else (2 * (predicted & truth).sum() / denominator).item()
