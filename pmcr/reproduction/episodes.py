"""Supervised (ground-truth) episode sampling for the fine-tuning ablation stage.

This module is the training-side companion to the SSL episode sampler, but it builds
*ground-truth* episodes instead of pseudo-label pairs.  Support and query come from
**two distinct training patients of the same target organ**, both drawn from the fold's
15 train patients (:func:`pmcr.reproduction.protocol.patient_split`); the fold's held-out
query/support patients are never used here.  The target mask is binary and only marks the
target organ; every other organ (including the novel/test organs) is background, which is
the Setting 1 label complement.  Under Setting 2 the *training slice candidates* drop
slices whose ground truth contains a novel organ, while the target mask itself is
unchanged (evaluation is untouched by the setting, matching
:func:`pmcr.reproduction.protocol.candidate_ssl_slices`).

Sampling order (paper-underspecified, declared here for reproducibility):

1. pick the target ("base") class uniformly from the group's train classes;
2. pick the support patient uniformly among train patients that have a positive slice;
3. pick the query patient uniformly among the remaining same-class train patients;
4. pick one positive slice uniformly per patient;
5. draw one augmented view each for support and query from the sampler's private RNG.

Because support and query are different patients, ``JointViewAugmenter.pair`` is never
used (that draws two views of one object); :meth:`JointViewAugmenter.view` is called once
per source.

State ownership / return contract
---------------------------------

* The sampler owns exactly one random stream, ``self.rng`` (``np.random.RandomState``).
  Nothing else in this module consumes randomness; the default augmenter is fed that same
  generator so a replay is reproducible.  The training controller owns persistence: it
  encodes ``sampler.rng.get_state()`` with ``pmcr.reproduction.train._numpy_rng_payload``
  and restores it with ``_restore_numpy_rng`` (native ``get_state``/``set_state``, no JSON
  reshaping of the stream inside this module).
* :meth:`SupervisedEpisodes.sample` returns a :class:`SupervisedEpisode` holding CPU
  tensors only: ``support_images`` ``float32 [1,3,H,W]``, ``support_masks``
  ``float32 [1,H,W]``, ``query_image`` ``float32 [1,3,H,W]`` and ``query_mask``
  ``int64 [1,H,W]`` binary 0/1.  ``class_id`` is the organ class (1..4) and
  ``bank_class_id`` is ``class_id - 1`` (stable bank index).  ``provenance`` records the
  support/query patient ids and slice indices plus the foreground areas.
* Per-episode augmentation is bounded: an empty/non-binary/degenerate view triggers a
  full resample of the episode (class, patients, slices) up to ``max_attempts``; labels
  are never edited to force foreground, and exhaustion raises
  :class:`EpisodeSamplingError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .augment import AugmentationError, JointViewAugmenter
from .protocol import (
    CLASS_IDS,
    CLASS_NAMES,
    ORGAN_CLASS_IDS,
    SETTING_1,
    SETTING_2,
    candidate_ssl_slices,
    leave_one_organ_classes,
    patient_split,
)
from .protocol import group_classes as _protocol_group_classes

__all__ = [
    "EpisodeProvenance",
    "EpisodeSamplingError",
    "SupervisedEpisode",
    "SupervisedEpisodes",
    "group_classes",
]

INPUT_CHANNELS = 3
DEFAULT_SEED = 1234
DEFAULT_MAX_ATTEMPTS = 10


class ViewAugmenter(Protocol):
    """Duck type of the augmenter used for one support/query view."""

    def view(
        self, rng: np.random.RandomState, image: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]: ...


class VolumeAccess(Protocol):
    """Duck type of the volume accessor (``ChaosVolumes`` and test doubles)."""

    @property
    def patient_ids(self) -> tuple[str, ...]: ...

    def get(self, patient_id: str) -> object: ...


class EpisodeSamplingError(RuntimeError):
    """Raised when bounded episode regeneration cannot produce a valid episode."""


@dataclass(frozen=True)
class EpisodeProvenance:
    """Identifiers and areas of the source slices behind one supervised episode."""

    class_id: int
    support_patient_id: str
    support_slice: int
    query_patient_id: str
    query_slice: int
    support_area: int
    query_area: int
    support_patient_ids: tuple[str, ...] = ()
    support_slices: tuple[int, ...] = ()
    support_areas: tuple[int, ...] = ()


@dataclass(frozen=True, eq=False)
class SupervisedEpisode:
    """One ground-truth support/query episode, CPU tensors only."""

    support_images: torch.Tensor
    support_masks: torch.Tensor
    query_image: torch.Tensor
    query_mask: torch.Tensor
    class_id: int
    provenance: EpisodeProvenance

    def __post_init__(self):
        if isinstance(self.class_id, bool) or self.class_id not in ORGAN_CLASS_IDS:
            raise ValueError(f"class_id must be one of {ORGAN_CLASS_IDS}, got {self.class_id!r}")
        if self.support_images.ndim != 4 or self.support_images.shape[0] < 1:
            raise ValueError(
                f"support_images must be [K,C,H,W], got {tuple(self.support_images.shape)}"
            )
        if self.query_image.ndim != 4 or self.query_image.shape[0] != 1:
            raise ValueError(
                f"query_image must be [1,C,H,W], got {tuple(self.query_image.shape)}"
            )
        if self.support_images.shape[1] != INPUT_CHANNELS:
            raise ValueError(
                f"support_images must have {INPUT_CHANNELS} channels, "
                f"got {self.support_images.shape[1]}"
            )
        if self.query_image.shape[1] != INPUT_CHANNELS:
            raise ValueError(
                f"query_image must have {INPUT_CHANNELS} channels, "
                f"got {self.query_image.shape[1]}"
            )
        if (self.support_masks.ndim != 3 or self.query_mask.ndim != 3
                or self.support_masks.shape[0] != self.support_images.shape[0]
                or self.query_mask.shape[0] != 1):
            raise ValueError("support_masks must be [K,H,W] and query_mask [1,H,W]")
        if tuple(self.support_masks.shape[-2:]) != tuple(self.support_images.shape[-2:]):
            raise ValueError("support_masks spatial shape must match support_images")
        if tuple(self.query_mask.shape[-2:]) != tuple(self.query_image.shape[-2:]):
            raise ValueError("query_mask spatial shape must match query_image")
        if self.query_mask.dtype != torch.int64:
            raise TypeError(f"query_mask must be int64, got {self.query_mask.dtype}")
        if not bool(((self.query_mask == 0) | (self.query_mask == 1)).all()):
            raise ValueError("query_mask must be binary 0/1")

    @property
    def bank_class_id(self) -> int:
        """Stable 0-based bank index for :attr:`class_id` (organ class id minus one)."""
        return int(self.class_id) - 1


def group_classes(group: int) -> dict[str, tuple[int, ...]]:
    """Train/test organ classes for one label group as ``{'train', 'test'}``.

    :func:`pmcr.reproduction.protocol.group_classes` remains the single source of truth
    for the ``(train, test)`` split; this wrapper only names the two sets.
    """
    train_classes, test_classes = _protocol_group_classes(group)
    return {"train": tuple(train_classes), "test": tuple(test_classes)}


def _normalize_setting(setting):
    if isinstance(setting, bool) or setting not in (1, 2, SETTING_1, SETTING_2):
        raise ValueError(f"setting must be one of {(1, 2, SETTING_1, SETTING_2)}, got {setting!r}")
    return 2 if setting in (2, SETTING_2) else 1


def _valid_target(mask) -> bool:
    """A usable supervision view: binary, non-empty and not fully foreground."""
    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0:
        return False
    if not np.isin(np.unique(array), (0, 1)).all():
        return False
    return 0 < int(array.sum()) < array.size


def _tile_image(image) -> torch.Tensor:
    array = np.ascontiguousarray(np.asarray(image, dtype=np.float32))
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0).repeat(1, INPUT_CHANNELS, 1, 1)


def _support_mask_tensor(mask) -> torch.Tensor:
    array = np.ascontiguousarray(np.asarray(mask, dtype=np.float32))
    return torch.from_numpy(array).unsqueeze(0)


def _query_mask_tensor(mask) -> torch.Tensor:
    array = np.ascontiguousarray(np.asarray(mask, dtype=np.int64))
    return torch.from_numpy(array).unsqueeze(0)


class SupervisedEpisodes:
    """Ground-truth support/query episode sampler for one fold/group/setting.

    Parameters
    ----------
    volumes:
        Volume accessor exposing ``patient_ids`` and ``get(patient_id)`` (the latter a
        ``ChaosVolumes`` record mapping, or any duck type with ``image``/``label``).
    fold, group, setting:
        Protocol coordinates; ``setting`` accepts ``1``/``2`` or ``"setting1"``/
        ``"setting2"``.
    novel_class:
        For the paper protocol, explicitly choose one held-out organ (1..4).
        The other three organs are training classes. ``None`` preserves the
        historical two-organ group sampler for existing diagnostics only.
    seed:
        Seed of the sampler's private ``np.random.RandomState``.
    augmenter:
        Object with ``view(rng, image, mask)``; ``None`` builds the default
        :class:`~pmcr.reproduction.augment.JointViewAugmenter`.  Tests may inject an
        identity ``view`` to disable augmentation.
    max_attempts:
        Number of full episode resamples before raising
        :class:`EpisodeSamplingError`.
    """

    def __init__(
        self,
        volumes: VolumeAccess,
        fold: int = 0,
        group: int = 0,
        setting: int | str = 1,
        seed: int = DEFAULT_SEED,
        augmenter: ViewAugmenter | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        novel_class: int | None = None,
        shots: int = 1,
    ):
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer")
        self.shots = shots
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError(f"max_attempts must be a positive int, got {max_attempts!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int, got {seed!r}")

        self.volumes = volumes
        self.fold = fold
        self.group = group
        self.setting = _normalize_setting(setting)
        self.setting_name = SETTING_2 if self.setting == 2 else SETTING_1
        self.seed = int(seed)
        self.max_attempts = int(max_attempts)
        self.augmenter = augmenter if augmenter is not None else JointViewAugmenter()
        self.rng = np.random.RandomState(self.seed)

        self.split = patient_split(volumes.patient_ids, fold)
        self.novel_class = novel_class
        if novel_class is None:
            self.classes = group_classes(group)
        else:
            train_classes, test_classes = leave_one_organ_classes(novel_class)
            self.classes = {"train": train_classes, "test": test_classes}
        self.train_classes = self.classes["train"]
        self.test_classes = self.classes["test"]
        self.patient_ids = tuple(self.split["train_ids"])

        self._by_class = self._build_candidates()
        for class_id, per_patient in self._by_class.items():
            if len(per_patient) < self.shots + 1:
                raise ValueError(
                    f"class {class_id} ({CLASS_NAMES[class_id]}) has {len(per_patient)} "
                    f"training patient(s) with a positive slice under {self.setting_name}; "
                    f"supervised episodes need at least {self.shots + 1} distinct train patients"
                )

        #: Cached ``(class_id, patient_id, slice_index)`` positive-slice candidates.
        self.candidate_slices = tuple(
            (class_id, patient_id, slice_index)
            for class_id in self.train_classes
            for patient_id in sorted(self._by_class[int(class_id)], key=int)
            for slice_index in self._by_class[int(class_id)][patient_id]
        )

    # -- volume access -----------------------------------------------------

    @staticmethod
    def _field(volume, key: str, patient_id: str):
        if isinstance(volume, Mapping):
            if key not in volume:
                raise KeyError(f"volume {patient_id!r} is missing the {key!r} field")
            return volume[key]
        if hasattr(volume, key):
            return getattr(volume, key)
        raise TypeError(
            f"volume {patient_id!r} must be a mapping or expose a {key!r} attribute"
        )

    def _label(self, patient_id: str, volume) -> np.ndarray:
        label = np.asarray(self._field(volume, "label", patient_id))
        if label.ndim != 3:
            raise ValueError(f"patient {patient_id!r}: label must be [Z,H,W], got {label.shape}")
        if not np.issubdtype(label.dtype, np.integer):
            raise TypeError(f"patient {patient_id!r}: label must be integral, got {label.dtype}")
        if label.size and not np.isin(label, CLASS_IDS).all():
            raise ValueError(f"patient {patient_id!r}: label must use class ids {CLASS_IDS}")
        return label

    def _frame(self, patient_id: str) -> tuple[np.ndarray, np.ndarray]:
        volume = self.volumes.get(patient_id)
        label = self._label(patient_id, volume)
        image = np.asarray(self._field(volume, "image", patient_id), dtype=np.float32)
        if image.shape != label.shape:
            raise ValueError(
                f"patient {patient_id!r}: image shape {image.shape} != label shape {label.shape}"
            )
        return image, label

    # -- candidates --------------------------------------------------------

    def _build_candidates(self) -> dict[int, dict[str, tuple[int, ...]]]:
        by_class: dict[int, dict[str, tuple[int, ...]]] = {}
        for class_id in self.train_classes:
            per_patient: dict[str, tuple[int, ...]] = {}
            for patient_id in self.patient_ids:
                volume = self.volumes.get(patient_id)
                label = self._label(patient_id, volume)
                positive = (label == class_id).astype(np.int32)
                slices = candidate_ssl_slices(
                    positive, label, self.test_classes, self.setting_name
                )
                if slices.size:
                    per_patient[str(patient_id)] = tuple(int(index) for index in slices)
            by_class[int(class_id)] = per_patient
        return by_class

    # -- sampling ----------------------------------------------------------

    def _sample_slice(self, class_id: int,
                      exclude: str | tuple[str, ...] | None = None) -> tuple[str, int]:
        per_patient = self._by_class[class_id]
        excluded = () if exclude is None else (exclude,) if isinstance(exclude, str) else exclude
        patients = [pid for pid in sorted(per_patient, key=int) if pid not in excluded]
        if not patients:
            raise EpisodeSamplingError(
                f"class {class_id} ({CLASS_NAMES[class_id]}) has no training patient left "
                f"after excluding {exclude!r}"
            )
        patient_id = patients[int(self.rng.randint(len(patients)))]
        slices = per_patient[patient_id]
        slice_index = int(slices[int(self.rng.randint(len(slices)))])
        return patient_id, slice_index

    def sample(self) -> SupervisedEpisode:
        """Draw one supervised episode, resampling fully on a degenerate view."""
        for _ in range(self.max_attempts):
            class_id = int(self.train_classes[int(self.rng.randint(len(self.train_classes)))])
            support_sources: list[tuple[str, int]] = []
            for _shot in range(self.shots):
                excluded = tuple(pid for pid, _z in support_sources)
                support_sources.append(self._sample_slice(class_id, exclude=excluded))
            support_patient, support_slice = support_sources[0]
            query_patient, query_slice = self._sample_slice(
                class_id, exclude=tuple(pid for pid, _z in support_sources)
            )
            support_views: list[tuple[np.ndarray, np.ndarray]] = []
            for patient_id, slice_index in support_sources:
                support_image, support_label = self._frame(patient_id)
                support_target = (support_label[slice_index] == class_id).astype(np.uint8)
                try:
                    view = self.augmenter.view(self.rng, support_image[slice_index], support_target)
                except AugmentationError:
                    break
                if not _valid_target(view[1]):
                    break
                support_views.append(view)
            if len(support_views) != self.shots:
                continue
            query_image, query_label = self._frame(query_patient)
            query_target = (query_label[query_slice] == class_id).astype(np.int64)

            try:
                aug_query = self.augmenter.view(
                    self.rng, query_image[query_slice], query_target
                )
            except AugmentationError:
                continue
            query_view_image, query_view_mask = aug_query
            if not _valid_target(query_view_mask):
                continue

            return SupervisedEpisode(
                support_images=torch.cat([_tile_image(image) for image, _mask in support_views]),
                support_masks=torch.cat([_support_mask_tensor(mask) for _image, mask in support_views]),
                query_image=_tile_image(query_view_image),
                query_mask=_query_mask_tensor(query_view_mask),
                class_id=class_id,
                provenance=EpisodeProvenance(
                    class_id=class_id,
                    support_patient_id=support_patient,
                    support_slice=support_slice,
                    query_patient_id=query_patient,
                    query_slice=query_slice,
                    support_area=int(np.asarray(support_views[0][1]).sum()),
                    query_area=int(np.asarray(query_view_mask).sum()),
                    support_patient_ids=tuple(pid for pid, _z in support_sources),
                    support_slices=tuple(z for _pid, z in support_sources),
                    support_areas=tuple(int(np.asarray(mask).sum()) for _image, mask in support_views),
                ),
            )

        raise EpisodeSamplingError(
            f"no valid supervised episode for fold {self.fold} group {self.group} "
            f"{self.setting_name} after {self.max_attempts} fully resampled attempts "
            "(augmented views were empty, full or non-binary; labels were not modified)"
        )
