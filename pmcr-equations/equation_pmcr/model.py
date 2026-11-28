"""PMCR integration around the unmodified author FewShotSeg classifier/alignment.

The author ``FewShotSeg`` owns the classifier (``MultiProtoAsConv``) and its
alignment loss.  This module only replaces its ``encoder`` submodule with
:class:`EncoderEquationBridge`, which wraps the author encoder, encodes the
author's concatenated ``[support, query]`` batch once, captures pre-CRR features,
optionally computes the PCM training loss and optionally refines the query with a
CRR callable, then returns the same two-batch feature tensor expected by the
author forward.  ``FewShotSeg.forward`` and its classifier/alignment code are
never rewritten or monkeypatched.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .upstream import _upstream_baseline

__all__ = [
    "EncoderEquationBridge",
    "PMCR",
    "PMCRModel",
    "nearest_mask_projector",
]


def nearest_mask_projector(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Default ``mask_projector``: nearest-neighbour foreground pixel mask."""
    if not isinstance(mask, torch.Tensor):
        raise TypeError("support mask must be a tensor")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError(f"support mask must be [B,H,W], got {tuple(mask.shape)}")
    projected = F.interpolate(
        mask.to(torch.float32).unsqueeze(1), size=tuple(size), mode="nearest"
    )[:, 0]
    return projected > 0.5


def _validate_mask(mask: torch.Tensor, name: str = "support_mask") -> None:
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if mask.ndim != 3 or mask.shape[0] != 1:
        raise ValueError(f"{name} must have shape [1,H,W], got {tuple(mask.shape)}")
    if mask.is_floating_point() and not bool(torch.isfinite(mask).all()):
        raise ValueError(f"{name} must be finite")
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError(f"{name} must be binary (0/1)")


def _scalar_loss(value: Any, reference: torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(value, dict):
        for key in ("loss_be", "loss"):
            if key in value:
                return _scalar_loss(value[key], reference, f"{name}.{key}")
        raise TypeError(f"{name} result has no 'loss_be' or 'loss' scalar")
    if isinstance(value, (tuple, list)):
        if not value:
            raise TypeError(f"{name} returned an empty sequence")
        return _scalar_loss(value[0], reference, f"{name}[0]")
    if not isinstance(value, torch.Tensor):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = reference.new_tensor(float(value))
        else:
            raise TypeError(f"{name} must return a scalar tensor or loss mapping")
    if value.ndim != 0:
        raise ValueError(f"{name} loss must be scalar, got {tuple(value.shape)}")
    if not value.is_floating_point() or not bool(torch.isfinite(value)):
        raise ValueError(f"{name} loss must be finite and floating")
    return value


def _refined_query(value: Any, fallback: torch.Tensor, name: str) -> torch.Tensor:
    """Extract one unbatched CRR-refined query map and unsqueeze it once."""
    if isinstance(value, dict):
        for key in ("features", "query_features", "query", "refined_query", "feature"):
            if key in value:
                return _refined_query(value[key], fallback, f"{name}.{key}")
        raise TypeError(f"{name} result has no refined query feature entry")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must return a refined query tensor")
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if value.ndim != 4 or value.shape[0] != 1 or value.shape[1:] != fallback.shape:
        raise ValueError(
            f"{name} refined query shape {tuple(value.shape)} != [1,{tuple(fallback.shape)}]"
        )
    return value


def _class_id_from(value: Any, num_classes: int | None, name: str) -> int:
    if value is None or isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer organ index")
    if num_classes is not None and not 1 <= value <= num_classes:
        raise ValueError(
            f"{name}={value} must be a semantic organ id in [1,{num_classes}]"
        )
    return value


class EncoderEquationBridge(nn.Module):
    """Author-encoder wrapper with one encode, PCM loss capture and CRR refinement.

    ``pcm`` (if given) is called only while training as
    ``pcm(support[C,h,w], query[C,h,w], latent_mask[h,w])``.  Its scalar loss is
    exposed to :class:`PMCR`; it cannot modify features.  ``crr`` (if given) is
    called as ``crr(support[1,C,h,w], query[1,C,h,w], support_mask[1,H,W],
    class_id)`` and must return a mapping containing refined query features
    (``features`` or an equivalent query key).  It never replaces the author
    classifier or alignment code.
    """

    def __init__(
        self,
        encoder: nn.Module,
        *,
        pcm: Callable[..., Any] | None = None,
        crr: Callable[..., Any] | None = None,
        mask_projector: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor] | None = None,
        num_classes: int | None = None,
        ssl: bool = False,
    ):
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be an nn.Module")
        self.encoder = encoder
        self.pcm = pcm
        self.crr = crr
        self.ssl = bool(ssl)
        self.mask_projector = mask_projector or nearest_mask_projector
        self.mask_projector_name = (
            "nearest" if mask_projector is None else getattr(mask_projector, "__name__", type(mask_projector).__name__)
        )
        self.num_classes = num_classes
        self._context: dict[str, Any] | None = None
        self.last_result: dict[str, Any] | None = None

    @property
    def compatibility(self) -> dict[str, Any]:
        return {
            "mask_projector": self.mask_projector_name,
            "mask_projector_mode": "nearest" if self.mask_projector_name == "nearest" else "custom",
            "pcm": "training-only-unbatched-C-h-w",
            "crr": "optional-unbatched-callable-keyword-class_id-foreground_area",
            "crr_centroid_space": "owned-and-must-be-explicit-in-the-CRR-constructor",
            "encoder_calls_per_author_forward": 1,
        }

    def begin_episode(self, support_mask: torch.Tensor, class_id: int | None = None) -> None:
        if self._context is not None:
            raise RuntimeError("EncoderEquationBridge episode is not reentrant")
        _validate_mask(support_mask)
        if class_id is not None:
            if self.ssl and class_id == 0:
                pass  # SSL pseudo-class is outside the semantic organ range
            else:
                class_id = _class_id_from(class_id, self.num_classes, "class_id")
        if self.crr is not None and class_id is None and not self.ssl:
            raise ValueError("class_id is required when CRR is configured")
        self._context = {
            "support_mask": support_mask,
            "class_id": class_id,
            "encoded": False,
        }
        self.last_result = None

    def end_episode(self) -> None:
        self._context = None
        self.last_result = None

    def pop_result(self) -> dict[str, Any] | None:
        result = self.last_result
        self.last_result = None
        return result

    def forward(self, x: torch.Tensor, low_level: bool = False):
        context = self._context
        if context is None:
            raise RuntimeError("begin_episode must be called before the author forward")
        if context["encoded"]:
            raise RuntimeError("author encoder would be called more than once in one episode")
        if low_level:
            raise ValueError("the author FewShotSeg path uses low_level=False")
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[0] != 2:
            raise ValueError(
                "bridge expects the author [support,query] batch of shape [2,3,H,W]"
            )
        if context["support_mask"].device != x.device:
            raise ValueError("support_mask and input images must share a device")

        context["encoded"] = True
        features = self.encoder(x, low_level=False)
        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise RuntimeError("author encoder did not return [B,C,h,w] features")
        support_features = features[:1]
        query_features = features[1:]
        if support_features.shape[0] != 1 or query_features.shape[0] != 1:
            raise RuntimeError("bridge requires exactly one support and one query feature")

        feature_spatial: tuple[int, int] = (
            int(features.shape[-2]),
            int(features.shape[-1]),
        )
        latent_mask = self.mask_projector(context["support_mask"], feature_spatial)
        if not isinstance(latent_mask, torch.Tensor):
            raise TypeError("mask_projector must return a tensor")
        if latent_mask.ndim != 3 or latent_mask.shape[0] != 1:
            raise ValueError(
                f"mask_projector must return [1,h,w], got {tuple(latent_mask.shape)}"
            )
        if tuple(latent_mask.shape[-2:]) != tuple(features.shape[-2:]):
            raise ValueError("mask_projector returned the wrong spatial size")
        latent_mask = latent_mask.to(device=features.device).bool()

        pcm_result = None
        loss_be = features.new_zeros(())
        if self.pcm is not None and self.training:
            pcm_result = self.pcm(
                support_features[0], query_features[0], latent_mask[0]
            )
            loss_be = _scalar_loss(pcm_result, features, "pcm")

        crr_result = None
        refined_query = query_features
        foreground_area = None
        if self.crr is not None and not self.ssl:
            # CRR module API: unbatched support/query/latent-mask maps, keyword
            # semantic organ id (1..num_classes; the CRR maps it to row id-1)
            # and original-mask foreground area.
            foreground_area = int(context["support_mask"].sum().item())
            crr_result = self.crr(
                support_features[0],
                query_features[0],
                latent_mask[0],
                class_id=context["class_id"],
                foreground_area=foreground_area,
            )
            refined_query = _refined_query(
                crr_result, query_features[0], "crr"
            )

        self.last_result = {
            "support_features": support_features,
            "query_features": query_features,
            "refined_query_features": refined_query,
            "latent_mask": latent_mask,
            "foreground_area": foreground_area,
            "pcm_result": pcm_result,
            "loss_be": loss_be,
            "crr_result": crr_result,
        }
        return torch.cat((support_features, refined_query), dim=0)


class PMCR(nn.Module):
    """Thin, auditable PMCR wrapper over the author FewShotSeg.

    The bridge is real submodule composition: ``few_shot_seg.encoder`` becomes an
    :class:`EncoderEquationBridge` wrapping (not replacing) the author encoder.
    The author classifier and alignment loss remain untouched.

    ``update_bank`` is deliberately separate from ``forward`` and must be called
    by the trainer after ``optimizer.step()``.  It never runs under SSL and never
    updates memory implicitly.
    """

    equation_recipe: dict[str, Any]

    def __init__(
        self,
        few_shot_seg: nn.Module | None = None,
        *,
        pcm: Callable[..., Any] | None = None,
        crr: Callable[..., Any] | None = None,
        mask_projector: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor] | None = None,
        num_classes: int | None = None,
        ssl: bool = False,
        coco_weights: str | None = None,
        coco_sha256: str | None = None,
        coco_init: bool = True,
        align: bool = False,
        encoder_factory: Callable[[], nn.Module] | None = None,
        upstream_root: str | None = None,
        proto_grid_size: int = 8,
        feature_hw: int = 32,
    ):
        super().__init__()
        if few_shot_seg is None:
            few_shot_seg = _upstream_baseline(
                coco_weights,
                coco_sha256,
                align=align,
                coco_init=coco_init,
                encoder_factory=encoder_factory,
                upstream_root=upstream_root,
                proto_grid_size=proto_grid_size,
                feature_hw=feature_hw,
            )
        if not isinstance(few_shot_seg, nn.Module):
            raise TypeError("few_shot_seg must be an nn.Module")
        if not hasattr(few_shot_seg, "encoder") or not hasattr(few_shot_seg, "cls_unit"):
            raise TypeError("few_shot_seg must be an author FewShotSeg-style model")
        encoder_module = few_shot_seg.encoder
        if not isinstance(encoder_module, nn.Module):
            raise TypeError("few_shot_seg.encoder must be an nn.Module")

        if num_classes is None:
            num_classes = getattr(crr, "num_classes", None)
        if num_classes is not None:
            if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
                raise ValueError("num_classes must be a positive integer")
        self.num_classes = num_classes
        self.ssl = bool(ssl)
        self.few_shot_seg = few_shot_seg
        bridge = EncoderEquationBridge(
            encoder_module,
            pcm=pcm,
            crr=crr,
            mask_projector=mask_projector,
            num_classes=num_classes,
            ssl=self.ssl,
        )
        few_shot_seg.encoder = bridge
        self.config = getattr(few_shot_seg, "config", {})
        self.class_registry: dict[str, int] = {}
        self._active = False
        self._bank_pending: tuple[int, torch.Tensor] | None = None
        self.compatibility = dict(self.encoder_bridge.compatibility)
        self.compatibility.update(
            {
                "author_forward": "unchanged",
                "author_classifier": "unchanged",
                "author_alignment": "unchanged",
                "crr_class_ids": "semantic organ ids 1..num_classes (CRR row id-1)",
                "ssl_pseudo_class": "0 allowed only with ssl=True; CRR skipped",
                "bank_update": "explicit-post-optimizer-training-only",
                "bank_update_enabled": "property reflects a pending eligible update",
                "ssl_bank_update": "forbidden",
            }
        )

    # ------------------------------------------------------------------ API
    @property
    def seg(self) -> nn.Module:
        return self.few_shot_seg

    @property
    def encoder_bridge(self) -> EncoderEquationBridge:
        """The single registered bridge, owned by the author model's encoder slot."""
        bridge = self.few_shot_seg.encoder
        if not isinstance(bridge, EncoderEquationBridge):
            raise RuntimeError("few_shot_seg.encoder is not an EncoderEquationBridge")
        return bridge

    def export_upstream_state(self) -> dict[str, torch.Tensor]:
        """Canonical author state only: ``encoder.*`` plus ``cls_unit.*``.

        The bridge, PCM and CRR are excluded by construction, so an SSL phase can
        checkpoint the author model and a GT phase can load it before wrapping.
        """
        bridge = self.encoder_bridge
        state: dict[str, torch.Tensor] = {}
        encoder = bridge.encoder
        if not isinstance(encoder, nn.Module):
            raise RuntimeError("bridge.encoder must be an nn.Module")
        classifier = self.few_shot_seg.cls_unit
        if not isinstance(classifier, nn.Module):
            raise RuntimeError("few_shot_seg.cls_unit must be an nn.Module")
        for key, value in encoder.state_dict().items():
            state[f"encoder.{key}"] = value
        for key, value in classifier.state_dict().items():
            state[f"cls_unit.{key}"] = value
        return state

    @property
    def pcm(self):
        return self.encoder_bridge.pcm

    @property
    def crr(self):
        return self.encoder_bridge.crr

    @property
    def mask_projector(self):
        return self.encoder_bridge.mask_projector

    def set_ssl_mode(self, enabled: bool) -> None:
        self.ssl = bool(enabled)
        self.encoder_bridge.ssl = bool(enabled)

    @property
    def has_crr(self) -> bool:
        return self.encoder_bridge.crr is not None

    @property
    def bank_update_enabled(self) -> bool:
        """True only when a post-optimizer CRR bank update is actually pending."""
        return bool(
            self.training
            and not self.ssl
            and self.encoder_bridge.crr is not None
            and self._bank_pending is not None
        )

    def register_class(self, name: str, class_id: int) -> int:
        """Register a stable semantic name for a class index."""
        if not isinstance(name, str) or not name:
            raise ValueError("class name must be a non-empty string")
        cid = _class_id_from(class_id, self.num_classes, "class_id")
        if name in self.class_registry:
            if self.class_registry[name] != cid:
                raise ValueError(f"class {name!r} is already registered as {self.class_registry[name]}")
            return cid
        if cid in self.class_registry.values():
            raise ValueError(f"class id {cid} is already registered to another name")
        self.class_registry[name] = cid
        return cid

    def _resolve_class_id(self, class_id: Any) -> int | None:
        if class_id is None:
            return None
        if isinstance(class_id, str):
            if class_id not in self.class_registry:
                raise ValueError(f"class {class_id!r} is not registered")
            return self.class_registry[class_id]
        if self.ssl and class_id == 0:
            return 0
        return _class_id_from(class_id, self.num_classes, "class_id")

    def forward(
        self,
        support: torch.Tensor,
        query: torch.Tensor,
        support_mask: torch.Tensor,
        class_id: int | str | None = None,
        *,
        isval: bool = False,
        val_wsize: int | None = None,
    ) -> dict[str, Any]:
        """Run one 1-way, 1-shot, batch-1 episode through the author forward."""
        if self._active:
            raise RuntimeError("PMCR.forward is not reentrant")
        if not isinstance(support, torch.Tensor) or not isinstance(query, torch.Tensor):
            raise TypeError("support and query must be tensors")
        if support.ndim != 4 or query.ndim != 4:
            raise ValueError("support and query must be [1,3,H,W]")
        if support.shape != query.shape:
            raise ValueError("support and query must have identical shapes")
        if support.shape[0] != 1 or support.shape[1] != 3:
            raise ValueError("only 1-way, 1-shot, batch-1 episodes are supported")
        if support.device != query.device or support.dtype != query.dtype:
            raise ValueError("support and query must share device and dtype")
        _validate_mask(support_mask)
        if support_mask.device != support.device:
            raise ValueError("support_mask must be on the image device")
        if support_mask.shape[-2:] != support.shape[-2:]:
            raise ValueError("support_mask spatial size must match the images")
        cid = self._resolve_class_id(class_id)
        if not self.ssl and cid == 0:
            raise ValueError("class_id=0 is the SSL pseudo-class and requires ssl=True")
        if self.encoder_bridge.crr is not None and cid is None and not self.ssl:
            raise ValueError("class_id is required for CRR")
        if isval and val_wsize is None:
            raise ValueError("val_wsize is required when isval=True")

        fore = support_mask.to(dtype=support.dtype)
        back = 1.0 - fore
        self._active = True
        self._bank_pending = None
        try:
            self.encoder_bridge.begin_episode(support_mask, cid)
            output, align_loss, visualizes, assign_maps = self.few_shot_seg(
                [[support]],
                [[fore]],
                [[back]],
                [query],
                bool(isval),
                val_wsize,
            )
            episode = self.encoder_bridge.pop_result()
            if episode is None:
                raise RuntimeError("author forward returned without an encoder episode")
            if not isinstance(align_loss, torch.Tensor):
                align_loss = output.new_zeros(())
            if not torch.isfinite(align_loss).all():
                raise RuntimeError("author alignment loss is non-finite")

            crr_result = episode["crr_result"]
            if self.training and self.encoder_bridge.crr is not None and isinstance(crr_result, dict):
                centroids = crr_result.get("centroids")
                if isinstance(centroids, torch.Tensor) and centroids.numel() and cid is not None:
                    self._bank_pending = (cid, centroids.detach())

            return {
                "logits": output,
                "align_loss": align_loss,
                "align": align_loss,
                "loss_align": align_loss,
                "loss_be": episode["loss_be"],
                "crr": crr_result,
                "pcm": episode["pcm_result"],
                "assign_maps": assign_maps,
                "visualizations": visualizes,
                "crr_pending": self._bank_pending is not None,
                "features": {
                    "support": episode["support_features"],
                    "query": episode["query_features"],
                    "refined_query": episode["refined_query_features"],
                    "latent_mask": episode["latent_mask"],
                },
            }
        finally:
            self.encoder_bridge.end_episode()
            self._active = False

    def update_bank(self, class_id: int | str | None = None) -> None:
        """Apply the latest CRR centroids after ``optimizer.step()``.

        This is never called by ``forward`` and is rejected in evaluation or SSL
        mode.  The pending episode is consumed once.
        """
        if not self.training:
            raise RuntimeError("update_bank is only allowed in training mode")
        if self.ssl:
            raise RuntimeError("update_bank is forbidden under SSL")
        if self.encoder_bridge.crr is None:
            raise RuntimeError("update_bank requires a CRR callable")
        if self._bank_pending is None:
            raise RuntimeError("no CRR centroids pending; run a training forward first")
        pending_id, centroids = self._bank_pending
        cid = pending_id if class_id is None else self._resolve_class_id(class_id)
        if cid != pending_id:
            raise ValueError(f"pending bank class {pending_id} != requested class {cid}")
        crr = self.encoder_bridge.crr
        update = getattr(crr, "update_memory", None)
        if update is None:
            update = getattr(crr, "update_bank", None)
        if not callable(update):
            raise TypeError("CRR exposes neither update_memory nor update_bank")
        update(cid, centroids)
        self._bank_pending = None


PMCRModel = PMCR
