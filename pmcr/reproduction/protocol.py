"""CHAOS T2SPIR protocol: class convention, 5-fold splits, and slice sampling.

Single source of truth for the organ/class convention used by the data stage.
The raw CHAOS ground-truth PNGs encode the organs as fixed grey levels
(:data:`RAW_LABEL_VALUES`); class ids are assigned through the fixed
:data:`RAW_TO_CLASS` mapping and are never derived from ``np.unique`` ordering, so
a volume that happens to miss an organ cannot shift the remaining class indices.

Reference recipe (pinned):
https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/
blob/a3029d82768678982a57b3b09158f3ce3ded6b51/data/CHAOST2/image_normalize.ipynb
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np

__all__ = [
    "CANONICAL_PATIENT_IDS",
    "CLASS_IDS",
    "CLASS_NAMES",
    "ORGAN_CLASS_IDS",
    "RAW_LABEL_VALUES",
    "RAW_TO_CLASS",
    "SETTING_1",
    "SETTING_2",
    "SETTINGS",
    "PatientSplit",
    "group_classes",
    "leave_one_organ_classes",
    "candidate_ssl_slices",
    "organ_roi_range",
    "patient_split",
    "query_part_index",
    "support_slice_indices",
    "paper_support_slice_indices",
    "paper_query_part_index",
]

# --- label convention ------------------------------------------------------

#: Class ids are dense and fixed: 0 background, 1 liver, 2 right kidney,
#: 3 left kidney, 4 spleen.
CLASS_NAMES = ("background", "liver", "right_kidney", "left_kidney", "spleen")
CLASS_IDS = (0, 1, 2, 3, 4)
ORGAN_CLASS_IDS = (1, 2, 3, 4)

#: Grey levels used by the CHAOS ground-truth PNGs (BG, liver, RK, LK, spleen).
RAW_LABEL_VALUES = (0, 63, 126, 189, 252)

#: Fixed raw grey level -> class id mapping.  Never rebuilt from the values that
#: happen to be present in one volume.
RAW_TO_CLASS = dict(zip(RAW_LABEL_VALUES, CLASS_IDS, strict=True))

#: The 20 CHAOS MR T2SPIR training patients, in canonical (numeric) order.
CANONICAL_PATIENT_IDS = (
    "1", "2", "3", "5", "8", "10", "13", "15", "19", "20",
    "21", "22", "31", "32", "33", "34", "36", "37", "38", "39",
)

# --- query/test settings ---------------------------------------------------

#: Setting 1: the training (SSL) pool keeps every pseudo-labelled slice; no
#: ground-truth test-organ exclusion is applied.
SETTING_1 = "setting1"
#: Setting 2: the training (SSL) pool drops the slices whose ground truth contains a test
#: class.  Query evaluation does not change with the setting: it always scores the
#: contiguous organ-positive slice ROI (zero z margin) from :func:`organ_roi_range`.
SETTING_2 = "setting2"
SETTINGS = (SETTING_1, SETTING_2)

N_FOLDS = 5


def _numeric_key(patient_id):
    text = str(patient_id)
    if not text.isdigit():
        raise ValueError(f"patient ids must be numeric strings, got {patient_id!r}")
    return int(text)


def _normalize_setting(setting):
    if isinstance(setting, bool) or setting not in (SETTING_1, SETTING_2, 1, 2):
        raise ValueError(f"setting must be one of {SETTINGS} or 1/2, got {setting!r}")
    return SETTING_1 if setting in (SETTING_1, 1) else SETTING_2


def _as_label_array(labels):
    arr = np.asarray(labels)
    if arr.ndim != 3:
        raise ValueError(f"labels must be a 3D [Z,H,W] array, got shape {arr.shape}")
    values = np.unique(arr)
    if values.size and not np.isin(values, CLASS_IDS).all():
        raise ValueError(f"labels must use class ids {CLASS_IDS}, got {values.tolist()}")
    return arr


def _check_organ_class(class_id):
    if isinstance(class_id, bool) or class_id not in ORGAN_CLASS_IDS:
        raise ValueError(f"class_id must be one of {ORGAN_CLASS_IDS}, got {class_id!r}")
    return int(class_id)


class PatientSplit(TypedDict):
    """Return of :func:`patient_split`: 15 train patients, 4 query patients, 1 support."""

    train_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    support_id: str


def patient_split(patient_ids, fold: int, n_folds: int = N_FOLDS) -> PatientSplit:
    """Split patients into train/query/support for one fold of the 5-fold protocol.

    Patient ids are ordered numerically.  The query block is the fold's
    ``n_query`` consecutive patients (``4*fold .. 4*fold+3`` for the 20-patient
    CHAOS cohort); the support is the patient directly after the query block,
    wrapping to the first patient on the last fold; the remaining 15 patients
    form the train pool.  The three groups are disjoint.

    Returns a dict with ``train_ids`` (15-tuple), ``query_ids`` (4-tuple) and
    ``support_id`` (str).
    """
    if isinstance(fold, bool) or not isinstance(fold, int):
        raise ValueError(f"fold must be an int, got {fold!r}")
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")

    ordered = tuple(sorted((str(p) for p in patient_ids), key=_numeric_key))
    if not ordered:
        raise ValueError("patient_ids must not be empty")
    if len(ordered) % n_folds:
        raise ValueError(f"{len(ordered)} patients cannot be split into {n_folds} equal folds")
    per_fold = len(ordered) // n_folds

    query_ids = ordered[fold * per_fold:(fold + 1) * per_fold]
    support_id = ordered[((fold + 1) * per_fold) % len(ordered)]
    held_out = set(query_ids) | {support_id}
    train_ids = tuple(pid for pid in ordered if pid not in held_out)
    return {"train_ids": train_ids, "query_ids": query_ids, "support_id": support_id}


def group_classes(group):
    """Organ classes held out from / exercised by one label-group setting.

    Group 0 uses ``(liver, spleen)`` as train classes and both kidneys as test
    classes.  Group 1 is the exact inverse.

    Returns ``(train_class_ids, test_class_ids)`` as tuples.
    """
    if isinstance(group, bool) or group not in (0, 1):
        raise ValueError(f"group must be 0 or 1, got {group!r}")
    if group == 0:
        return (1, 4), (2, 3)
    return (2, 3), (1, 4)


def leave_one_organ_classes(novel_class: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Paper Setting 1/2 organ split: one novel organ, the other three base organs.

    This is deliberately separate from the historical two-organ ``group_classes``
    protocol so old SSL checkpoints and diagnostic results keep their meaning.
    """
    novel = _check_organ_class(novel_class)
    return tuple(class_id for class_id in ORGAN_CLASS_IDS if class_id != novel), (novel,)


def support_slice_indices(label, class_id, npart=3):
    """One organ-positive slice per longitudinal part, for support shots.

    The positive slice list is scanned at ``int(pct * len)`` for ``pct`` at the
    centre of each of the ``npart`` equal parts (``1/6, 1/2, 5/6`` for the default
    three parts).  The list is guaranteed non-empty and indices are clamped, so a
    class visible on a single slice still yields ``npart`` usable support indices
    (that slice repeated).

    Returns a tuple of ``npart`` slice indices.
    """
    arr = _as_label_array(label)
    class_id = _check_organ_class(class_id)
    if isinstance(npart, bool) or not isinstance(npart, int) or npart < 1:
        raise ValueError(f"npart must be a positive int, got {npart!r}")

    positive = np.flatnonzero((arr == class_id).any(axis=(1, 2)))
    if positive.size == 0:
        raise ValueError(
            f"class {class_id} ({CLASS_NAMES[class_id]}) is absent from all "
            f"{arr.shape[0]} slices"
        )
    total = int(positive.size)
    indices = []
    for part in range(npart):
        pct = (part + 0.5) / npart
        index = min(max(int(pct * total), 0), total - 1)
        indices.append(int(positive[index]))
    return tuple(indices)


def organ_roi_range(labels, class_id):
    """Contiguous ``(z_min, z_max)`` slice range spanned by an organ.

    This is the first-to-last organ-positive slice *including* internal slices on
    which the organ is absent, matching the reference scorer whose organ ROI is a
    contiguous z range with zero margin.
    """
    arr = _as_label_array(labels)
    class_id = _check_organ_class(class_id)
    positive = np.flatnonzero((arr == class_id).any(axis=(1, 2)))
    if positive.size == 0:
        raise ValueError(
            f"class {class_id} ({CLASS_NAMES[class_id]}) is absent from all "
            f"{arr.shape[0]} slices"
        )
    return int(positive[0]), int(positive[-1])


def query_part_index(z, z_min, z_max, npart: int = 3) -> int:
    """Index of the longitudinal part containing slice ``z`` within ``[z_min, z_max]``.

    ``floor((z - z_min) / ((z_max - z_min) / npart))`` clamped to ``[0, npart-1]``.
    A degenerate (tiny) z range has a single part, so part ``0`` is returned.
    """
    if isinstance(npart, bool) or not isinstance(npart, int) or npart < 1:
        raise ValueError(f"npart must be a positive int, got {npart!r}")
    z_min, z_max = int(z_min), int(z_max)
    if z_max < z_min:
        raise ValueError(f"z_max ({z_max}) must be >= z_min ({z_min})")
    span = (z_max - z_min) / npart
    if span <= 0:
        return 0
    return int(min(max(math.floor((int(z) - z_min) / span), 0), npart - 1))


def paper_support_slice_indices(labels, class_id: int, npart: int = 3) -> tuple[int, ...]:
    """Middle slices of equal-spaced chunks of the contiguous support organ ROI.

    Unlike the legacy helper, empty internal ROI slices are not removed before
    partitioning. Selection is at floor((part + 1/2) * ROI_length / npart).
    """
    if isinstance(npart, bool) or not isinstance(npart, int) or npart < 1:
        raise ValueError("npart must be a positive integer")
    z_min, z_max = organ_roi_range(labels, class_id)
    length = z_max - z_min + 1
    return tuple(z_min + min(int((part + 0.5) * length / npart), length - 1)
                 for part in range(npart))


def paper_query_part_index(z: int, z_min: int, z_max: int, npart: int = 3) -> int:
    """Match a query ROI slice to its equal-spaced chunk, counting both endpoints."""
    if isinstance(npart, bool) or not isinstance(npart, int) or npart < 1:
        raise ValueError("npart must be a positive integer")
    z, z_min, z_max = int(z), int(z_min), int(z_max)
    if z_max < z_min or not z_min <= z <= z_max:
        raise ValueError("query slice must lie in a non-empty ROI")
    return (z - z_min) * npart // (z_max - z_min + 1)


def candidate_ssl_slices(pseudo, label, test_class_ids, setting: str | int = SETTING_1) -> np.ndarray:
    """Slices usable for pseudo-label (self-supervised) training.

    Candidate slices form the training (SSL) pool only.  A candidate must contain at
    least one pseudo-label region, i.e. one of the ``1..max`` pseudo values emitted per
    slice by the offline generator.  Under Setting 2 the training pool additionally
    drops the slices whose real ground truth contains any test class.

    Query evaluation is not filtered by the setting: it always scores the contiguous
    organ-positive slice ROI (zero z margin) from :func:`organ_roi_range`.

    Returns an ascending ``int64`` array of slice indices.
    """
    pseudo = np.asarray(pseudo)
    if pseudo.ndim != 3:
        raise ValueError(f"pseudo must be a 3D [Z,H,W] array, got shape {pseudo.shape}")
    if not np.issubdtype(pseudo.dtype, np.integer):
        raise ValueError(f"pseudo must be an integer array, got dtype {pseudo.dtype}")
    if pseudo.size and int(pseudo.min()) < 0:
        raise ValueError("pseudo labels must be non-negative (0 is background)")
    arr = _as_label_array(label)
    if pseudo.shape != arr.shape:
        raise ValueError(f"pseudo shape {pseudo.shape} != label shape {arr.shape}")
    setting = _normalize_setting(setting)
    try:
        class_ids = tuple(_check_organ_class(class_id) for class_id in test_class_ids)
    except TypeError as error:
        raise ValueError(f"test_class_ids must be iterable, got {test_class_ids!r}") from error
    if not class_ids:
        raise ValueError("test_class_ids must not be empty")

    has_pseudo = (pseudo > 0).any(axis=(1, 2))
    if setting == SETTING_2:
        for class_id in class_ids:
            has_pseudo &= ~(arr == class_id).any(axis=(1, 2))
    return np.flatnonzero(has_pseudo).astype(np.int64)
