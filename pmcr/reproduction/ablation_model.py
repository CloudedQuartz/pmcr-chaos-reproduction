"""Complete independent ResNet/ALP PMCR, with explicit ablation controls.

PCM is a parallel training regularizer. CRR refines the query encoding used by
ALP. Both heads are constructed in every arm so seeded head initialization does
not depend on the ablation flag; only disabled heads are frozen. The shared
encoder is never frozen. Support/query masks here are binary episode masks;
``bank_class_id`` is the stable semantic organ id minus one, not episode label 1.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .crr import RealCRR
from .model import COCOResNet101Encoder, SSLALPNet
from .pcm import RealPCM

ARMS = ("baseline", "pcm", "crr", "both")
MODEL_RECIPE = {
    "version": "full-independent-pmcr-v1",
    "claim": "independent-reconstruction-with-disclosed-conventions",
    "channels": 256,
    "pcm_prototypes": 16,
    "pcm_representation_policy": "rms-sqrt-C-attention-unit-cosine-similarities",
    "sigmoid_aggregation": "sum-no-context-count-division",
    "rank_threshold": "largest-singular-value-times-max-matrix-dimension-times-dtype-epsilon",
    "svd": "explicit-cpu-detached-bases-live-feature-projection",
    "ot_entropy": "convex-sign-correction",
    "ot_epsilon": 0.1,
    "ot_iterations": 100,
    "centroids": {"pixels_per_centroid": 80, "maximum": 10, "minimum": 1,
                  "iterations": 5, "count_space": "original-mask-area",
                  "count_cap": "latent-foreground-count"},
    "bank": {"classes": 4, "slots_per_class": 5, "update": "explicit-training-only",
             "retrieval": "all-valid-other-class-slots-readonly"},
    "query_nodes": 16,
    "query_projection": "fixed-spatial-linear-1024-to-16-per-channel",
    "graph_channels": 256,
    "graph_affinities": "raw-dot-not-edge-softmax",
    "graph_softmax": "nodes",
    "kernel_softmax": "spatial",
    "kernel_size": 3,
    "kernel_branches": "channel-transformed-refined-bag-and-refined-bag",
    "kernel_initialization": {"base": "dirac", "channel": "identity",
                              "node_to_spatial_std": 1e-3},
}


class PMCRALPNet(SSLALPNet):
    """Full one-way K-shot PMCR; the paper's primary protocol uses K=1."""

    def __init__(self, encoder: nn.Module, *, arm: str = "both", channels: int = 256,
                 feature_size: tuple[int, int] = (32, 32), pcm_numerics: str = "rms_cosine",
                 seed: int = 1234, shots: int = 1):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        super().__init__(encoder, channels=channels)
        self.arm = arm
        self.pcm_enabled = arm in ("pcm", "both")
        self.crr_enabled = arm in ("crr", "both")
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer")
        self.max_shots = shots
        self.pcm_numerics = pcm_numerics
        self.pcm = RealPCM(channels=channels, prototypes=16, numerics=pcm_numerics)
        self.crr = RealCRR(channels=channels, feature_size=feature_size, seed=seed,
                           max_shots=shots)
        self.pcm.requires_grad_(self.pcm_enabled)
        self.crr.requires_grad_(self.crr_enabled)

    def load_ssl_state_dict(self, state: Mapping[str, Any]) -> None:
        """Strictly restore the old SSL encoder/classifier, not optimizer or RNG.

        Newly introduced PCM/CRR keys are the only permissible missing keys.
        Check compatibility before copying anything into the model.
        """
        shared = {key: value for key, value in self.state_dict().items()
                  if not key.startswith(("pcm.", "crr."))}
        if set(state) != set(shared):
            raise ValueError("SSL initializer keys do not match the shared encoder/classifier")
        for key, expected in shared.items():
            value = state[key]
            if not isinstance(value, torch.Tensor) or value.shape != expected.shape:
                raise ValueError(f"SSL initializer tensor mismatch: {key}")
        result = self.load_state_dict(dict(state), strict=False)
        if result.unexpected_keys or any(
            not key.startswith(("pcm.", "crr.")) for key in result.missing_keys
        ):
            raise ValueError("SSL initializer failed strict shared-model restoration")

    def forward(self, support_images: torch.Tensor, support_masks: torch.Tensor,
                query_image: torch.Tensor, support_background_masks=None,
                compute_alignment=False, *, bank_class_id: int | None = None,
                compute_auxiliary: bool = True) -> dict[str, Any]:
        self._validate(support_images, support_masks, query_image, support_background_masks)
        if compute_alignment:
            raise ValueError("the supervised PMCR objective has no ALP alignment CE")
        shots = support_images.shape[0]
        if not 1 <= shots <= self.max_shots:
            raise ValueError(f"support shots must be in 1..{self.max_shots}")
        if bank_class_id is not None and (isinstance(bank_class_id, bool)
                                         or bank_class_id not in range(4)):
            raise ValueError("bank_class_id must be a stable organ index 0..3")
        features = self._features(torch.cat((support_images, query_image)), shots)
        support, query = features[:shots], features[shots:]
        foreground = F.interpolate(support_masks.to(features.dtype).unsqueeze(1),
                                   size=features.shape[-2:], mode="bilinear",
                                   align_corners=False)[:, 0]
        output: dict[str, Any] = {
            "support_features": support,
            "query_features": query,
            "loss_be": features.new_zeros(()),
            "alignment_loss": None,
        }
        # Never use the query ground truth in either feature branch.
        if self.pcm_enabled and self.training and compute_auxiliary:
            pcm = self.pcm(support, query, support_masks)
            output["loss_be"] = pcm["loss_be"]
            output["pcm_diagnostics"] = pcm["diagnostics"]
        refined_query = query
        if self.crr_enabled:
            if bank_class_id is None:
                raise ValueError("CRR requires an explicit semantic bank_class_id")
            crr = self.crr(support, query, support_masks, bank_class_id)
            refined_query = crr["features"]
            output["centroids"] = crr["centroids"]
            output["crr_diagnostics"] = crr["diagnostics"]
        background = 1 - foreground if support_background_masks is None else F.interpolate(
            support_background_masks.to(features.dtype).unsqueeze(1),
            size=features.shape[-2:], mode="bilinear", align_corners=False,
        )[:, 0]
        feature_logits = self.classifier(support, refined_query, foreground, background)
        output["logits"] = F.interpolate(feature_logits, size=query_image.shape[-2:],
                                         mode="bilinear", align_corners=False)
        output["refined_query_features"] = refined_query
        return output

    def update_memory(self, bank_class_id: int, outputs: Mapping[str, Any]) -> None:
        """Called only after a successful supervised optimizer step."""
        if not self.training:
            raise RuntimeError("evaluation cannot update class memory")
        if self.crr_enabled:
            self.crr.update_memory(bank_class_id, outputs["centroids"])


def build_ablation_model(*, arm: str = "both", pcm_numerics: str = "rms_cosine",
                         device: torch.device | str = "cpu", encoder: nn.Module | None = None,
                         seed: int = 1234, shots: int = 1) -> PMCRALPNet:
    encoder = COCOResNet101Encoder(weights_path=None) if encoder is None else encoder
    return PMCRALPNet(encoder, arm=arm, pcm_numerics=pcm_numerics, seed=seed,
                     shots=shots).to(device)
