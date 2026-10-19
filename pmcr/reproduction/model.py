"""Real SSL-ALPNet baseline: COCO DeepLabV3-ResNet101 encoder + adaptive local prototypes.

This module is an independent re-implementation of the published algorithm, not a
copy of the reference source.  Only the algorithm and its constants are reproduced.

Reference (pinned commit ``a3029d82768678982a57b3b09158f3ce3ded6b51``):

* ``models/grid_proto_fewshot.py`` -- episode assembly, prototype modes
  (``gridconv`` background, ``gridconv+`` foreground, ``mask`` fallback), the
  ``0.95`` pooling threshold and the prototype-alignment branch.
  https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/blob/a3029d82768678982a57b3b09158f3ce3ded6b51/models/grid_proto_fewshot.py
* ``models/alpmodule.py`` -- local prototype pooling / scaled-cosine scoring.
  https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/blob/a3029d82768678982a57b3b09158f3ce3ded6b51/models/alpmodule.py
* ``models/backbone/torchvision_backbones.py`` -- torchvision DeepLabV3-ResNet101
  backbone plus the 1x1 ``2048 -> 256`` projection.
  https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/blob/a3029d82768678982a57b3b09158f3ce3ded6b51/models/backbone/torchvision_backbones.py
* ``training.py`` -- weighted cross-entropy plus prototype-alignment loss.
  https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/blob/a3029d82768678982a57b3b09158f3ce3ded6b51/training.py

Contract notes recorded from that source (and the dataset it feeds from):

* The reference backbone returns the ResNet ``layer4`` output (2048 channels, output
  stride 8) and applies a bias-free 1x1 convolution to 256 channels.  The COCO
  checkpoint does not contain this projection; it is randomly initialised upstream.
* Background support masks in the reference dataset are the *complement* of the
  target organ (``label != class_id``, with the episode's other classes zeroed), so
  ``support_background_masks=None`` here means ``1 - foreground``.  Real evaluation
  may instead pass an explicit raw ``label == 0`` background mask.
* Similarity is scaled cosine (scale 20).  Foreground prototypes are local+global
  when the 4x4 pooled foreground support mask reaches 0.95, otherwise global only.
  Background prototypes are local only, repaired with the global prototype when the
  local selection is empty.
* The prototype-alignment branch re-uses the *predicted* query mask at feature
  resolution as a prototype mask, classifies the support features against the query
  features, and supervises with the support ground truth (``1`` foreground, ``0``
  background, ``255`` ignored).  It never sees query ground truth.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .ssl_execution import (
    SSL_COMPOSITE_CE,
    STRICT_SSL_EXECUTION_POLICY,
    require_ssl_execution_policy,
    ssl_cross_entropy,
)

try:  # optional: the unit tests inject mock encoders and must not need torchvision
    import torchvision
except ImportError:  # pragma: no cover - exercised only without torchvision
    torchvision = None

__all__ = [
    "AdaptiveLocalPrototypeModule",
    "COCOResNet101Encoder",
    "SSLALPNet",
    "ssl_loss",
]

#: Class weights of the reference SSL query cross-entropy (background, foreground).
DEFAULT_CLASS_WEIGHTS = (0.05, 1.0)


def _sha256(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError as error:
        raise OSError(f"could not read COCO checkpoint {path} for hashing: {error}") from error
    return digest.hexdigest()


def _unwrap_state_dict(state, path):
    """Return the plain parameter mapping from a checkpoint payload."""
    if not isinstance(state, dict):
        raise ValueError(f"COCO checkpoint {path} is not a state dict")
    for key in ("state_dict", "model_state_dict", "model"):
        inner = state.get(key)
        if isinstance(inner, dict) and any(torch.is_tensor(value) for value in inner.values()):
            return inner
    return state


class COCOResNet101Encoder(nn.Module):
    """DeepLabV3-ResNet101 backbone with a 1x1 ``2048 -> channels`` projection.

    The network is built with ``weights=None`` and ``weights_backbone=None`` so no
    ImageNet weights are ever downloaded; the approved full COCO state dict is then
    loaded from ``weights_path`` on the CPU with ``weights_only=True`` and strict
    key checking.

    Passing ``weights_path=None`` selects an architecture-only instance (random
    initialisation, ``coco_sha256`` unset).  That mode exists so a training CLI can
    wire the encoder and a learner can :meth:`load_state_dict` a saved full state;
    evaluation must always restore such a saved state and never relies on the
    original COCO file or on any download.
    """

    #: ResNet layer4 runs at output stride 8 in torchvision's DeepLabV3 backbone.
    output_stride = 8
    #: ResNet layer4 channel count.
    feature_channels = 2048

    backbone: nn.Module
    local_conv: nn.Conv2d
    channels: int
    weights_path: Path | None
    coco_sha256: str | None
    load_report: dict

    def __init__(self, weights_path=None, channels=256):
        super().__init__()
        if torchvision is None:
            raise ImportError("COCOResNet101Encoder requires torchvision")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")

        network = torchvision.models.segmentation.deeplabv3_resnet101(
            weights=None,
            weights_backbone=None,
            aux_loss=True,
            num_classes=21,
        )
        if weights_path is None:
            # Architecture-only mode; restore a saved full state via load_state_dict.
            self.backbone = network.backbone
            self.local_conv = nn.Conv2d(self.feature_channels, channels, kernel_size=1, bias=False)
            self.channels = channels
            self.weights_path = None
            self.coco_sha256 = None
            self.load_report = {"mode": "architecture-only"}
            return

        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"COCO checkpoint not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = _unwrap_state_dict(state, path)
        # The approved checkpoint is a full COCO state (aux_loss=True), so require
        # an exact key match rather than speculating about missing keys.
        network.load_state_dict(state)

        self.backbone = network.backbone
        self.local_conv = nn.Conv2d(self.feature_channels, channels, kernel_size=1, bias=False)
        self.channels = channels
        self.weights_path = path
        self.coco_sha256 = _sha256(path)
        self.load_report = {"mode": "coco"}

    def forward(self, images):
        features = self.backbone(images)
        if isinstance(features, dict):
            features = features["out"]
        return self.local_conv(features)


class AdaptiveLocalPrototypeModule(nn.Module):
    """Adaptive local/global prototype scorer with explicit foreground/background masks.

    The audited :class:`pmcr.decoder.AdaptiveLocalPrototypeClassifier` derives the
    background mask as ``1 - foreground`` and therefore cannot express the explicit
    raw ``label == 0`` background used by the evaluation protocol, nor the separate
    foreground/background masks the alignment branch needs.  This module keeps the
    reference scoring rules but takes both masks explicitly.
    """

    def __init__(self, train_grid=8, eval_window=2, threshold=0.95, scale=20.0):
        super().__init__()
        if isinstance(train_grid, bool) or not isinstance(train_grid, int) or train_grid < 1:
            raise ValueError("train_grid must be a positive integer")
        if isinstance(eval_window, bool) or not isinstance(eval_window, int) or eval_window < 1:
            raise ValueError("eval_window must be a positive integer")
        if not 0.0 < float(threshold) <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if float(scale) <= 0.0:
            raise ValueError("scale must be positive")
        self.train_grid = train_grid
        self.eval_window = eval_window
        self.threshold = float(threshold)
        self.scale = float(scale)

    def _pool_kernel(self, features):
        height, width = features.shape[-2:]
        if self.training:
            # Reference adaptive pooling grid (8x8 at 32x32 features => kernel 4).
            return (max(1, height // self.train_grid), max(1, width // self.train_grid))
        return (min(height, self.eval_window), min(width, self.eval_window))

    def _prototype_score(self, prototypes, query_features):
        similarity = torch.einsum(
            "pc,bchw->bphw",
            F.normalize(prototypes, dim=1, eps=1e-4),
            F.normalize(query_features, dim=1, eps=1e-4),
        ) * self.scale
        return (similarity.softmax(dim=1) * similarity).sum(dim=1, keepdim=True)

    def _global_prototypes(self, features, masks):
        weights = masks.unsqueeze(1)
        return (features * weights).sum((-2, -1)) / (weights.sum((-2, -1)) + 1e-5)

    def _local_prototypes(self, features, masks, kernel):
        local = F.avg_pool2d(features, kernel).permute(0, 2, 3, 1)
        local = local.reshape(-1, features.shape[1])
        selected = F.avg_pool2d(masks.unsqueeze(1), kernel).reshape(-1) > self.threshold
        return local[selected]

    def _foreground_score(self, support_features, query_features, masks, kernel):
        kernel_height = min(4, support_features.shape[-2])
        kernel_width = min(4, support_features.shape[-1])
        area = F.avg_pool2d(masks.unsqueeze(1), (kernel_height, kernel_width)).max()
        if bool(area >= self.threshold):
            prototypes = torch.cat(
                (self._local_prototypes(support_features, masks, kernel),
                 self._global_prototypes(support_features, masks)),
                dim=0,
            )
        else:
            prototypes = self._global_prototypes(support_features, masks).mean(dim=0, keepdim=True)
        return self._prototype_score(prototypes, query_features)

    def _background_score(self, support_features, query_features, masks, kernel):
        prototypes = self._local_prototypes(support_features, masks, kernel)
        if prototypes.shape[0] == 0:
            # Documented repair: no pooled background window clears the threshold,
            # fall back to the mean global background prototype instead of an empty set.
            prototypes = self._global_prototypes(support_features, masks).mean(dim=0, keepdim=True)
        return self._prototype_score(prototypes, query_features)

    def forward(self, support_features, query_features, support_foreground_masks,
                support_background_masks=None):
        if not isinstance(support_features, torch.Tensor) or not isinstance(query_features, torch.Tensor):
            raise ValueError("features must be torch tensors")
        if support_features.ndim != 4 or query_features.ndim != 4:
            raise ValueError("features must be [B,C,H,W]")
        if query_features.shape[1] != support_features.shape[1]:
            raise ValueError("support and query features must share a channel count")
        expected = (support_features.shape[0], *support_features.shape[-2:])
        if tuple(support_foreground_masks.shape) != expected:
            raise ValueError(f"foreground masks must have shape {expected}")
        if support_background_masks is None:
            background = 1 - support_foreground_masks
        else:
            if tuple(support_background_masks.shape) != expected:
                raise ValueError(f"background masks must have shape {expected}")
            background = support_background_masks
        kernel = self._pool_kernel(support_features)
        background_score = self._background_score(support_features, query_features, background, kernel)
        foreground_score = self._foreground_score(support_features, query_features,
                                                  support_foreground_masks, kernel)
        # Reference order: background class first, foreground class second.
        return torch.cat((background_score, foreground_score), dim=1)


class SSLALPNet(nn.Module):
    """Self-supervised ALPNet baseline around an injected encoder.

    Args:
        encoder: any module mapping ``[B,3,H,W]`` to finite ``[B,channels,H/8,W/8]``
            features (e.g. :class:`COCOResNet101Encoder`).
        channels: expected encoder feature channel count.
        threshold, scale, train_grid, eval_window: reference prototype constants.
    """

    encoder: nn.Module
    channels: int
    classifier: AdaptiveLocalPrototypeModule

    def __init__(self, encoder, channels=256, threshold=0.95, scale=20.0,
                 train_grid=8, eval_window=2):
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise ValueError("encoder must be a torch nn.Module")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        self.encoder = encoder
        self.channels = channels
        # Non-parameter execution attribute: defaults to the native legacy call sites
        # and is explicitly configured by `ssl_execution.configure_ssl_model`.
        self.ssl_ce_implementation = "native"
        self.classifier = AdaptiveLocalPrototypeModule(
            train_grid=train_grid,
            eval_window=eval_window,
            threshold=threshold,
            scale=scale,
        )

    def _validate(self, support_images, support_masks, query_image, support_background_masks):
        for name, images in (("support_images", support_images), ("query_image", query_image)):
            if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
                raise ValueError(f"{name} must have shape [B,3,H,W]")
            if not images.is_floating_point() or not torch.isfinite(images).all():
                raise ValueError(f"{name} must be finite floating point")
        if not isinstance(support_masks, torch.Tensor):
            raise ValueError("support_masks must be a torch.Tensor")
        shots, _, height, width = support_images.shape
        if shots < 1 or min(height, width) < 8:
            raise ValueError("invalid shot count or image dimensions (minimum 8)")
        if query_image.shape != (1, 3, height, width):
            raise ValueError("query_image must match support spatial dimensions")
        if support_masks.shape != (shots, height, width):
            raise ValueError("support_masks must be [K,H,W]")
        if not bool(((support_masks == 0) | (support_masks == 1)).all()):
            raise ValueError("support_masks must be binary")
        for name, masks in (("support_masks", support_masks),
                            ("support_background_masks", support_background_masks)):
            if masks is None:
                continue
            if masks.shape != (shots, height, width):
                raise ValueError(f"{name} must be [K,H,W]")
            if not bool(torch.isfinite(masks).all()) or bool(((masks < 0) | (masks > 1)).any()):
                raise ValueError(f"{name} must lie in [0, 1]")
        if support_images.device != query_image.device or support_images.device != support_masks.device:
            raise ValueError("episode tensors must share a device")
        if support_images.dtype != query_image.dtype:
            raise ValueError("support and query images must share a dtype")
        if support_background_masks is not None and support_background_masks.device != support_images.device:
            raise ValueError("support background masks must share the episode device")

    def _features(self, images, shots):
        features = self.encoder(images)
        if (not isinstance(features, torch.Tensor) or features.ndim != 4
                or features.shape[0] != shots + 1 or features.shape[1] != self.channels
                or min(features.shape[-2:]) < 1 or not features.is_floating_point()
                or not torch.isfinite(features).all()):
            raise ValueError("encoder must return finite [K+1,C,h,w] features with configured C")
        return features

    def _require_strict_forward(self, images):
        """Fail closed before the encoder when strict SSL execution is configured.

        Keyed on the non-parameter ``ssl_ce_implementation`` attribute, so default
        and legacy forwards are untouched.  Verifies the runtime flags on the
        model's *actual* parameter device (falling back to the query device for
        parameter-free test encoders) and rejects parameters other than
        float32/float64 before any encoder computation.
        """
        if self.ssl_ce_implementation != SSL_COMPOSITE_CE:
            return
        parameters = list(self.parameters())
        device = parameters[0].device if parameters else images.device
        require_ssl_execution_policy(STRICT_SSL_EXECUTION_POLICY, device)
        for parameter in parameters:
            if parameter.dtype not in (torch.float32, torch.float64):
                raise RuntimeError(
                    "strict SSL execution supports only float32/float64 parameters"
                )

    def alignment_loss(self, support_features, query_features, feature_logits,
                       support_masks, support_background_masks=None):
        """Reference prototype-alignment loss; skips shots without a predicted foreground.

        The predicted query mask lives at *feature* resolution and is used as a
        prototype mask against the query features to classify each support shot.
        The supervision is the support ground truth (foreground 1, background 0,
        everything else 255 / ignored).  No query ground truth is used.
        """
        shots = support_features.shape[0]
        dtype = support_features.dtype
        device = support_features.device
        predicted = feature_logits.argmax(dim=1)  # [1,h,w]
        if support_background_masks is None:
            background = (1 - support_masks)
        else:
            background = support_background_masks
        losses = []
        for shot in range(shots):
            predicted_foreground = (predicted == 1).to(dtype)
            if float(predicted_foreground.sum()) == 0.0:
                # Spec-mandated deviation from the reference's ``skip_ways = []``
                # FIXME: never fabricate a prototype mask for an empty prediction.
                continue
            predicted_background = (predicted == 0).to(dtype)
            scores = self.classifier(
                query_features,
                support_features[shot:shot + 1],
                predicted_foreground,
                predicted_background,
            )
            scores = F.interpolate(scores, size=support_masks.shape[-2:], mode="bilinear",
                                   align_corners=False)
            target = support_masks.new_full(support_masks.shape[-2:], 255, dtype=torch.long)
            target[support_masks[shot] == 1] = 1
            target[background[shot] == 1] = 0
            losses.append(
                ssl_cross_entropy(scores, target.unsqueeze(0),
                                  implementation=self.ssl_ce_implementation,
                                  ignore_index=255) / shots
            )
        if not losses:
            return torch.zeros((), dtype=dtype, device=device)
        return torch.sum(torch.stack(losses))

    def forward(self, support_images, support_masks, query_image,
                support_background_masks=None, compute_alignment=True):
        self._require_strict_forward(query_image)
        self._validate(support_images, support_masks, query_image, support_background_masks)
        shots = support_images.shape[0]
        features = self._features(torch.cat((support_images, query_image), dim=0), shots)
        support_features = features[:shots]
        query_features = features[shots:]
        size = features.shape[-2:]

        foreground = F.interpolate(
            support_masks.to(features.dtype).unsqueeze(1), size=size,
            mode="bilinear", align_corners=False,
        )[:, 0]
        if support_background_masks is None:
            background = 1 - foreground
        else:
            background = F.interpolate(
                support_background_masks.to(features.dtype).unsqueeze(1), size=size,
                mode="bilinear", align_corners=False,
            )[:, 0]

        feature_logits = self.classifier(support_features, query_features, foreground, background)
        logits = F.interpolate(feature_logits, size=query_image.shape[-2:], mode="bilinear",
                               align_corners=False)
        alignment = None
        # Reference computes the alignment branch only while training.
        if compute_alignment and self.training:
            alignment = self.alignment_loss(support_features, query_features, feature_logits,
                                            support_masks, support_background_masks)
        return {
            "logits": logits,
            "query_features": query_features,
            "support_features": support_features,
            "alignment_loss": alignment,
        }


def ssl_loss(outputs, query_mask, class_weights=DEFAULT_CLASS_WEIGHTS,
             ce_implementation="native"):
    """Reference SSL objective: weighted query cross-entropy + prototype alignment.

    Returns the scalar sum (no Dice term during self-supervised training); the
    reference optimises exactly ``query_loss + align_loss``.  Tensors stay in
    float32 (no autocast/AMP).  ``ce_implementation`` selects the implementation
    of the weighted query CE only; the alignment term routes through the model's
    own ``ssl_ce_implementation`` attribute.
    """
    logits = outputs["logits"]
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError("outputs['logits'] must be [1,2,H,W]")
    mask = query_mask
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.shape[0] != 1:
        raise ValueError("query_mask must be [1,H,W] or [H,W]")
    if tuple(mask.shape[-2:]) != tuple(logits.shape[-2:]):
        raise ValueError("query_mask must match the logits spatial size")
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("query_mask must be binary")
    weight = torch.as_tensor(class_weights, dtype=logits.dtype, device=logits.device)
    query_loss = ssl_cross_entropy(logits, mask.long(), implementation=ce_implementation,
                                   weight=weight)
    alignment = outputs.get("alignment_loss")
    if alignment is None:
        alignment = torch.zeros((), dtype=logits.dtype, device=logits.device)
    return query_loss + alignment
