"""Reference evaluation for the SSL-ALPNet baseline on CHAOS T2SPIR.

The protocol helpers (:func:`patient_split`, :func:`group_classes`,
:func:`support_slice_indices`, :func:`organ_roi_range`, :func:`query_part_index`)
are re-exported from :mod:`pmcr.reproduction.protocol`, the single source of truth
written by the protocol stage; they are not duplicated here.

Reference (pinned commit ``a3029d82768678982a57b3b09158f3ce3ded6b51``):

* Support sampling (three organ-positive slices at 1/6, 1/2, 5/6 of the positive
  slice list) and the contiguous organ ROI: ``dataloaders/ManualAnnoDatasetv2.py``
  ``get_support``.
  https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/blob/a3029d82768678982a57b3b09158f3ce3ded6b51/dataloaders/ManualAnnoDatasetv2.py
* Volume-level metric: ``util/metric.py`` records per-slice TP/FP/FN and scores
  ``2*TP / (2*TP + FP + FN)`` from the *summed* counts, i.e. a scan/volume Dice,
  not a mean of per-slice Dice values.
  https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/blob/a3029d82768678982a57b3b09158f3ce3ded6b51/util/metric.py

Evaluation-specific decisions (recorded, not inferred from the one-way binary task):

* Background support masks are the reference complement ``1 - foreground``
  (``label != class_id`` at 1-way), so this module calls the model with the
  foreground masks only and never feeds a raw ``label == 0`` background mask.
* The single-channel T2SPIR slice is replicated to three channels for the ResNet
  input, matching the reference ``tile_z_dim`` behaviour.
* Ground truth is used only to choose the queried ROI slices (the protocol's
  metadata ROI) and to score; it is never given to the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pmcr.reproduction.protocol import (
    group_classes,
    leave_one_organ_classes,
    organ_roi_range,
    paper_query_part_index,
    paper_support_slice_indices,
    patient_split,
    query_part_index,
    support_slice_indices,
)

__all__ = [
    "evaluate_fold",
    "group_classes",
    "organ_roi_range",
    "patient_split",
    "query_part_index",
    "support_slice_indices",
]

#: ResNet input channel count; the reference tiles the grayscale T2SPIR slice.
INPUT_CHANNELS = 3


def _tile_channels(slices, device):
    """``[H,W]`` or ``[K,H,W]`` single-channel slices -> ``[K,3,H,W]`` float32."""
    tensor = torch.as_tensor(np.asarray(slices, dtype=np.float32), dtype=torch.float32,
                             device=device)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3:
        raise ValueError("slices must be [H,W] or [K,H,W]")
    return tensor.unsqueeze(1).repeat(1, INPUT_CHANNELS, 1, 1)


def _support_sample(volume, class_id, indices, device):
    """Support images ``[K,3,H,W]`` and foreground masks ``[K,H,W]`` for one class."""
    image = np.asarray(volume["image"], dtype=np.float32)
    label = np.asarray(volume["label"])
    images = _tile_channels(image[list(indices)], device)
    masks = np.stack([(label[z] == class_id) for z in indices], axis=0).astype(np.float32)
    return images, torch.as_tensor(masks, dtype=torch.float32, device=device)


def evaluate_fold(model, volumes, fold, group=None, device="xpu", output_dir=None, *,
                  novel_class=None, partition_support=None, semantic_classes=False):
    """Score ROI volume Dice under the paper or preserved legacy protocol.

    ``novel_class`` selects one held-out organ and the other three base classes.
    That mode defaults to partition-matched one-shot support. Legacy group calls
    keep pooled three-slice support unless ``partition_support=True`` is explicit.
    ``semantic_classes=True`` passes the known requested organ id (minus one) to
    the CRR bank; query ground-truth masks are never passed to the model.
    """
    # Keep the legacy callable contract, but distinguish it in result provenance.
    return _evaluate_fold(model, volumes, fold, group, device, output_dir,
                          novel_class=novel_class, partition_support=partition_support,
                          semantic_classes=semantic_classes)


def _evaluate_fold(model, volumes, fold, group, device, output_dir, *,
                   novel_class, partition_support, semantic_classes):
    """Implementation shared by explicitly labelled evaluation protocols.

    Args:
        model: callable returning ``{"logits": [1,2,H,W]}`` for
            ``(support_images[K,3,H,W], support_masks[K,H,W], query_image[1,3,H,W])``.
        volumes: object exposing ``patient_ids`` and ``get(patient_id) -> dict`` with
            ``image`` (float32 ``[Z,256,256]``) and ``label`` (``[Z,256,256]`` class ids);
            :class:`pmcr.reproduction.data.ChaosVolumes` satisfies this.
        fold: 0-based fold index for :func:`patient_split`.
        group: 0 or 1 label group for :func:`group_classes`.
        device: torch device string for the episode tensors.
        output_dir: when given, the result is also written as JSON there.  Real
            metrics are only produced when an approved run controller passes it.

    Returns:
        dict with ``roi_volume_dice_fraction`` (mean over the held-out classes of the
        mean volume-level Dice over the fold's query volumes), ``organ_scores``
        (per held-out class, 0..1), the per-case TP/FP/FN records, the patient split
        manifest and the encoder checkpoint fingerprint when available.
    """
    split = patient_split(volumes.patient_ids, fold)
    if novel_class is None:
        if group is None:
            raise ValueError("specify a novel_class or a legacy group")
        train_classes, test_classes = group_classes(group)
        suffix = f"group{int(group)}"
    else:
        if group is not None:
            raise ValueError("choose novel_class or a legacy group, not both")
        train_classes, test_classes = leave_one_organ_classes(novel_class)
        suffix = f"novel{int(novel_class)}"
    if partition_support is None:
        partition_support = novel_class is not None
    if not isinstance(partition_support, bool) or not isinstance(semantic_classes, bool):
        raise ValueError("partition_support and semantic_classes must be boolean")
    if novel_class is not None and not partition_support:
        raise ValueError("paper organ evaluation requires partition-matched support")
    model.eval()

    cases = []
    per_class_scores = {int(class_id): [] for class_id in test_classes}
    support_slices = {}
    with torch.no_grad():
        support_volume = volumes.get(split["support_id"])
        support_label = np.asarray(support_volume["label"])
        for class_id in test_classes:
            class_id = int(class_id)
            sample_support = paper_support_slice_indices if partition_support else support_slice_indices
            indices = tuple(int(z) for z in sample_support(support_label, class_id, npart=3))
            support_slices[class_id] = list(indices)
            support_images, support_masks = _support_sample(support_volume, class_id, indices, device)
            for patient_id in split["query_ids"]:
                volume = volumes.get(patient_id)
                label = np.asarray(volume["label"])
                if not bool((label == class_id).any()):
                    continue  # organ absent from this volume: nothing to score
                z_min, z_max = organ_roi_range(label, class_id)
                image = np.asarray(volume["image"], dtype=np.float32)
                tp = fp = fn = 0
                slices = []
                part_matches = []
                for z in range(z_min, z_max + 1):
                    query = _tile_channels(image[z], device)
                    part_function = paper_query_part_index if partition_support else query_part_index
                    part = int(part_function(z, z_min, z_max, 3))
                    episode_images = support_images[part:part + 1] if partition_support else support_images
                    episode_masks = support_masks[part:part + 1] if partition_support else support_masks
                    if semantic_classes:
                        outputs = model(episode_images, episode_masks, query,
                                        bank_class_id=class_id - 1)
                    else:
                        outputs = model(episode_images, episode_masks, query)
                    logits = outputs["logits"]
                    if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] != 2:
                        raise ValueError("model must return [1,2,H,W] logits")
                    predicted = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(bool)
                    truth = (label[z] == class_id)
                    tp += int(np.count_nonzero(predicted & truth))
                    fp += int(np.count_nonzero(predicted & ~truth))
                    fn += int(np.count_nonzero(~predicted & truth))
                    slices.append(int(z))
                    part_match = {"z": int(z), "part": part}
                    if partition_support:
                        part_match["support_z"] = indices[part]
                    part_matches.append(part_match)
                denominator = 2 * tp + fp + fn
                # The ROI is organ-positive by construction, so the denominator can
                # only be zero if the volume lacks the class; documented as 1.0
                # (both empty) and otherwise unreachable.
                dice = 1.0 if denominator == 0 else 2.0 * tp / denominator
                per_class_scores[class_id].append(dice)
                cases.append({
                    "patient_id": str(patient_id),
                    "class_id": class_id,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "dice": dice,
                    "roi": [int(z_min), int(z_max)],
                    "slices": slices,
                    "part_matches": part_matches,
                })

    organ_scores = {}
    for class_id, values in per_class_scores.items():
        if not values:
            raise ValueError(f"held-out class {class_id} has no query volume to score")
        organ_scores[str(class_id)] = float(np.mean(values))
    fraction = float(np.mean([organ_scores[str(int(class_id))] for class_id in test_classes]))

    encoder = getattr(model, "encoder", None)
    weights_path = getattr(encoder, "weights_path", None)
    result = {
        "fold": int(fold),
        "group": None if group is None else int(group),
        "novel_class": novel_class,
        "support_protocol": ("partition-matched-one-shot" if partition_support
                             else "pooled-three-slice-support"),
        "device": str(device),
        "train_classes": [int(class_id) for class_id in train_classes],
        "held_out_classes": [int(class_id) for class_id in test_classes],
        "roi_volume_dice_fraction": fraction,
        "organ_scores": organ_scores,
        "support_slices": {str(class_id): zs for class_id, zs in support_slices.items()},
        "split": {
            "train_ids": list(split["train_ids"]),
            "query_ids": list(split["query_ids"]),
            "support_id": str(split["support_id"]),
        },
        "cases": cases,
        "coco_sha256": getattr(encoder, "coco_sha256", None),
        "weights_path": str(weights_path) if weights_path is not None else None,
    }
    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"eval_fold{int(fold)}_{suffix}.json"
        if path.is_symlink():
            raise FileExistsError(f"refusing symlink evaluation output {path}")
        result["output_path"] = str(path)
        try:
            with open(path, "x", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, sort_keys=True)
        except FileExistsError as error:
            raise FileExistsError(f"refusing to overwrite evaluation output {path}") from error
        except OSError as error:
            raise OSError(f"failed to publish evaluation output {path}: {error}") from error
    return result
