"""Parallel PCM auxiliary and CRR segmentation branches for one-way episodes."""

import torch
from torch import nn
from torch.nn import functional as F

from pmcr.crr import ClassRelationReasoning
from pmcr.decoder import AdaptiveLocalPrototypeClassifier
from pmcr.encoder import TinyEncoder
from pmcr.pcm import PrototypeCorrelationMatching


class PMCR(nn.Module):
    def __init__(self, channels=32, num_classes=1, max_shots=1,
                 pcm_enabled=True, crr_enabled=True, encoder=None, prototypes=16):
        super().__init__()
        for name, value in (("channels", channels), ("num_classes", num_classes), ("max_shots", max_shots)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.channels = channels
        self.num_classes = num_classes
        self.max_shots = max_shots
        self.encoder = TinyEncoder(channels) if encoder is None else encoder
        self.pcm = PrototypeCorrelationMatching(channels, prototypes=prototypes) if pcm_enabled else None
        self.crr = ClassRelationReasoning(channels, num_classes, max_shots=max_shots) if crr_enabled else None
        self.decoder = AdaptiveLocalPrototypeClassifier()

    def _validate(self, support_images, support_masks, query_image, class_id):
        if not isinstance(support_masks, torch.Tensor):
            raise ValueError("support_masks must be a torch.Tensor")
        if isinstance(class_id, bool) or not isinstance(class_id, int) or not 0 <= class_id < self.num_classes:
            raise ValueError("class_id must index a configured class")
        for name, images in (("support_images", support_images), ("query_image", query_image)):
            if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
                raise ValueError(f"{name} must have shape [B,3,H,W]")
            if not images.is_floating_point() or not torch.isfinite(images).all():
                raise ValueError(f"{name} must be finite floating point")
        shots, _, height, width = support_images.shape
        if not 1 <= shots <= self.max_shots or min(height, width) < 8:
            raise ValueError("invalid shot count or image dimensions (minimum 8)")
        if query_image.shape != (1, 3, height, width):
            raise ValueError("query_image must match support spatial dimensions")
        if support_masks.shape != (shots, height, width) or not ((support_masks == 0) | (support_masks == 1)).all():
            raise ValueError("support_masks must be binary [K,H,W]")
        counts = support_masks.reshape(shots, -1).sum(1)
        if ((counts == 0) | (counts == height * width)).any():
            raise ValueError("every support shot must contain foreground and background")
        if support_images.device != query_image.device or support_images.device != support_masks.device:
            raise ValueError("episode tensors must share a device")
        if support_images.dtype != query_image.dtype:
            raise ValueError("support and query images must share a dtype")

    def forward(self, support_images, support_masks, query_image, class_id=0, compute_auxiliary=True):
        self._validate(support_images, support_masks, query_image, class_id)
        shots = support_images.shape[0]
        features = self.encoder(torch.cat((support_images, query_image), dim=0))
        if (not isinstance(features, torch.Tensor) or features.ndim != 4
                or features.shape[:2] != (shots + 1, self.channels)
                or min(features.shape[-2:]) < 1 or not features.is_floating_point()
                or not torch.isfinite(features).all()):
            raise ValueError("encoder must return finite [K+1,C,h,w] features with configured C")
        support_features, query_features = features[:shots], features[shots:]
        size = features.shape[-2:]
        masks = support_masks.to(features.dtype).unsqueeze(1)
        binary_masks = F.interpolate(masks, size=size, mode="nearest").squeeze(1).bool()
        # Explicit repair: max pooling preserves tiny positive regions lost by
        # nearest downsampling; applied only to shots that became empty.
        empty = ~binary_masks.flatten(1).any(1)
        if empty.any():
            repaired = F.adaptive_max_pool2d(masks, size).squeeze(1).bool()
            binary_masks = torch.where(empty[:, None, None], repaired, binary_masks)
        soft_masks = F.interpolate(masks, size=size, mode="bilinear", align_corners=False).squeeze(1)
        # Bilinear downsampling can wash out a subpixel foreground entirely;
        # fall back to the (repaired) binary mask only for shots whose soft
        # mask sums to exactly zero, so foreground evidence never vanishes.
        empty_soft = soft_masks.flatten(1).sum(1) == 0
        if bool(empty_soft.any()):
            soft_masks = torch.where(
                empty_soft[:, None, None], binary_masks.to(soft_masks.dtype), soft_masks
            )
        loss_be = features.sum() * 0
        if self.pcm is not None and compute_auxiliary:
            loss_be = self.pcm(support_features, query_features, binary_masks)["loss_be"]
        crr_output = None
        if self.crr is not None:
            crr_output = self.crr(support_features, query_features, binary_masks, class_id)
            query_features = crr_output["query_features"]
        logits = self.decoder(support_features, query_features, soft_masks)
        logits = F.interpolate(logits, size=query_image.shape[-2:], mode="bilinear", align_corners=False)
        return {"logits": logits, "loss_be": loss_be, "crr": crr_output}

    def update_memory(self, class_id, outputs, generator=None):
        """Explicit training-only update, using support centroids and no query labels."""
        if not self.training:
            raise RuntimeError("memory updates require training mode")
        if self.crr is not None:
            stats = outputs["crr"]
            if stats is None:
                raise ValueError("outputs lack CRR statistics")
            self.crr.update_memory(class_id, stats["centroids"], stats["centroid_valid"], generator=generator)
