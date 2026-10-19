"""CPU-only access to the preprocessed CHAOS T2SPIR volumes.

The volumes are produced offline by :mod:`pmcr.reproduction.preprocess` and
described by ``manifest.json`` in the processed directory.  Nothing here touches
the GPU, and nothing here reads the training set to compute statistics:
intensity normalization is whole-volume, per patient, inside
:class:`RuntimeVolumeDataset`.

Two access layers:

* :class:`ChaosVolumes` -- validated NPZ loading on CPU.  ``get(pid)`` returns
  ``image`` (the whole-volume z-scored ``float32`` volume the sampler consumes),
  ``raw_image`` (the preprocessed native intensities before z-scoring, kept for
  provenance), ``label`` (``uint8`` class ids), ``pseudo`` (``int32`` Felzenszwalb
  pseudo-labels) and the subject metadata record.
* :class:`RuntimeVolumeDataset` -- torch ``Dataset`` that additionally applies the
  whole-volume z-score, using only the statistics of the volume being returned.
"""

from __future__ import annotations

import copy
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from .protocol import CLASS_IDS, CLASS_NAMES, ORGAN_CLASS_IDS

__all__ = ["ChaosVolumes", "RuntimeVolumeDataset", "zscore_volume"]

MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = 1
VOLUME_SHAPE = (256, 256)


def _numeric_key(patient_id):
    text = str(patient_id)
    if not text.isdigit():
        raise ValueError(f"manifest patient ids must be numeric strings, got {patient_id!r}")
    return int(text)


def _validate_manifest(manifest, processed_dir):
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    version = manifest.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"manifest schema_version must be {SCHEMA_VERSION}, got {version!r}")
    if tuple(manifest.get("class_names", ())) != CLASS_NAMES:
        raise ValueError(
            f"manifest class_names must be {CLASS_NAMES}, got {manifest.get('class_names')!r}"
        )
    subjects = manifest.get("subjects")
    if not isinstance(subjects, list) or not subjects:
        raise ValueError("manifest requires a non-empty 'subjects' list")
    seen = []
    for record in subjects:
        if not isinstance(record, dict):
            raise ValueError("every manifest subject must be an object")
        pid = record.get("patient_id")
        if pid is None:
            raise ValueError("every manifest subject requires a 'patient_id'")
        npz = record.get("npz")
        if not isinstance(npz, str) or not npz:
            raise ValueError(f"subject {pid} requires an 'npz' file name")
        if not (processed_dir / npz).is_file():
            raise FileNotFoundError(f"subject {pid}: missing volume file {npz}")
        pseudo_npz = record.get("pseudo_npz")
        if not isinstance(pseudo_npz, str) or not pseudo_npz:
            raise ValueError(f"subject {pid} requires a 'pseudo_npz' file name")
        if not (processed_dir / pseudo_npz).is_file():
            raise FileNotFoundError(f"subject {pid}: missing pseudo-label file {pseudo_npz}")
        seen.append(str(pid))
    if len(set(seen)) != len(seen):
        raise ValueError("manifest patient ids must be unique")
    if seen != sorted(seen, key=_numeric_key):
        raise ValueError("manifest patient ids must be sorted numerically")


def _as_volume(archive, key):
    if key not in archive.files:
        raise ValueError(f"volume NPZ is missing the {key!r} array")
    return archive[key]


def zscore_volume(image):
    """Z-score one whole volume using only that volume's own statistics.

    Returns ``(normalized_float32, mean, std)``.  Statistics are accumulated in
    ``float64``; a constant volume uses a unit scale instead of dividing by zero.
    """
    array = np.asarray(image, dtype=np.float32)
    if array.size == 0:
        raise ValueError("cannot z-score an empty volume")
    mean = float(np.mean(array, dtype=np.float64))
    std = float(np.std(array, dtype=np.float64))
    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("volume statistics are not finite")
    scale = std if std > 0.0 else 1.0
    normalized = ((array - np.float32(mean)) / np.float32(scale)).astype(np.float32)
    return normalized, mean, std


class VolumeRecord(TypedDict):
    """Value returned by :meth:`ChaosVolumes.get`."""

    patient_id: str
    image: np.ndarray
    raw_image: np.ndarray
    label: np.ndarray
    pseudo: np.ndarray
    foreground: np.ndarray
    mean: float
    std: float
    spacing: np.ndarray
    origin: np.ndarray
    crop_reference: np.ndarray
    class_ids_present: tuple[int, ...]
    metadata: dict[str, Any]


class ChaosVolumes:
    """Validated, cached, CPU-only access to preprocessed CHAOS volumes.

    Parameters
    ----------
    processed_dir:
        Directory holding ``manifest.json`` and the per-patient ``.npz`` files.
    cache_size:
        Number of decoded volumes kept in memory (FIFO eviction).  ``0`` disables
        caching.

    Attributes
    ----------
    patient_ids:
        Tuple of patient id strings, sorted numerically.
    """

    def __init__(self, processed_dir, cache_size=2):
        self.processed_dir = Path(processed_dir)
        manifest_path = self.processed_dir / MANIFEST_NAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"no preprocessed manifest at {manifest_path}")
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except json.JSONDecodeError as error:
            raise ValueError(f"{manifest_path} is not valid JSON: {error}") from error
        _validate_manifest(manifest, self.processed_dir)

        self.manifest = manifest
        self._records: dict[str, dict[str, Any]] = {
            str(record["patient_id"]): record for record in manifest["subjects"]
        }
        self._cache = OrderedDict()
        self.cache_size = max(0, int(cache_size))

    # -- access ------------------------------------------------------------

    @property
    def patient_ids(self):
        """Patient ids in canonical (numeric) order."""
        return tuple(sorted(self._records, key=_numeric_key))

    def __len__(self):
        return len(self._records)

    def __contains__(self, patient_id):
        return str(patient_id) in self._records

    def _record(self, patient_id):
        pid = str(patient_id)
        if pid not in self._records:
            raise KeyError(f"patient {pid} is not in {self.processed_dir / MANIFEST_NAME}")
        return pid, self._records[pid]

    def metadata(self, patient_id):
        """Subject metadata record from the manifest (deep-copied)."""
        _, record = self._record(patient_id)
        return copy.deepcopy(record)

    def get(self, patient_id: str) -> VolumeRecord:
        """Load one volume.

        Returns a dict with ``patient_id`` (str), ``image`` (``float32``
        ``[Z,256,256]`` whole-volume z-scored intensities, i.e. the sampler input),
        ``raw_image`` (``float32`` ``[Z,256,256]`` preprocessed native intensities
        before z-scoring, for provenance), ``label`` (``uint8`` ``[Z,256,256]`` class
        ids from :data:`pmcr.reproduction.protocol.CLASS_IDS`, background 0 and all
        four organs preserved), ``pseudo`` (``int32`` ``[Z,256,256]`` per-slice
        Felzenszwalb pseudo-labels, 0 background), ``foreground`` (``uint8``
        ``[Z,256,256]`` pseudo-label foreground mask),
        ``spacing``/``origin``/``crop_reference`` (geometry from preprocessing),
        ``class_ids_present`` (organ ids present in the volume), ``mean``/``std``
        (the z-score statistics of this volume) and ``metadata`` (manifest record).
        """
        pid, record = self._record(patient_id)
        cached = self._cache.get(pid)
        if cached is not None:
            self._cache.move_to_end(pid)
            return cached

        with np.load(self.processed_dir / record["npz"], allow_pickle=False) as archive:
            raw_image = np.asarray(_as_volume(archive, "image"), dtype=np.float32)
            labels = np.asarray(_as_volume(archive, "label"))
            spacing = np.asarray(_as_volume(archive, "spacing"), dtype=np.float64)
            origin = np.asarray(_as_volume(archive, "origin"), dtype=np.float64)
            crop_reference = np.asarray(_as_volume(archive, "crop_reference"), dtype=np.int64)
            present = np.asarray(_as_volume(archive, "class_ids_present"))
        with np.load(self.processed_dir / record["pseudo_npz"], allow_pickle=False) as archive:
            pseudo = np.asarray(_as_volume(archive, "pseudo"))
            foreground = np.asarray(_as_volume(archive, "foreground"))

        _validate_volume(pid, raw_image, labels, pseudo, foreground)
        image, mean, std = zscore_volume(raw_image)
        item: VolumeRecord = {
            "patient_id": pid,
            "image": image,
            "raw_image": raw_image,
            "label": labels,
            "pseudo": pseudo,
            "foreground": foreground,
            "mean": mean,
            "std": std,
            "spacing": spacing,
            "origin": origin,
            "crop_reference": crop_reference,
            "class_ids_present": tuple(int(value) for value in present.tolist()),
            "metadata": record,
        }
        if self.cache_size:
            self._cache[pid] = item
            self._cache.move_to_end(pid)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return item

    def image(self, patient_id):
        """Whole-volume z-scored intensities as ``float32`` (the sampler input)."""
        return self.get(patient_id)["image"]

    def raw_image(self, patient_id):
        """Preprocessed native intensities (clipped/resampled/cropped) as ``float32``."""
        return self.get(patient_id)["raw_image"]

    def pseudo(self, patient_id):
        """Per-slice Felzenszwalb pseudo-label volume as ``int32`` (0 is background)."""
        return self.get(patient_id)["pseudo"]

    def label(self, patient_id):
        """Class-id label volume as ``uint8``."""
        return self.get(patient_id)["label"]

    def present_class_ids(self, patient_id):
        """Organ class ids present in one volume, ascending."""
        return self.get(patient_id)["class_ids_present"]

    def foreground_mask(self, patient_id):
        """Boolean ``[Z,256,256]`` mask of every voxel labelled as any organ."""
        return self.get(patient_id)["label"] != 0

    def class_mask(self, patient_id, class_id):
        """Boolean ``[Z,256,256]`` mask for one class id."""
        if isinstance(class_id, bool) or class_id not in CLASS_IDS:
            raise ValueError(f"class_id must be one of {CLASS_IDS}, got {class_id!r}")
        return self.get(patient_id)["label"] == class_id


def _validate_volume(patient_id, image, labels, pseudo, foreground):
    if image.ndim != 3 or tuple(image.shape[1:]) != VOLUME_SHAPE:
        raise ValueError(f"patient {patient_id}: image must be [Z,{VOLUME_SHAPE[0]},{VOLUME_SHAPE[1]}], got {image.shape}")
    if labels.shape != image.shape:
        raise ValueError(f"patient {patient_id}: labels shape {labels.shape} != image shape {image.shape}")
    if labels.dtype.kind not in "iu":
        raise ValueError(f"patient {patient_id}: labels must be integral, got {labels.dtype}")
    if not np.isfinite(image).all():
        raise ValueError(f"patient {patient_id}: image contains non-finite values")
    if not np.isin(labels, CLASS_IDS).all():
        raise ValueError(f"patient {patient_id}: labels must use class ids {CLASS_IDS}")
    missing = [CLASS_NAMES[c] for c in ORGAN_CLASS_IDS if not (labels == c).any()]
    if missing:
        raise ValueError(f"patient {patient_id}: organ classes missing from labels: {missing}")
    if pseudo.shape != labels.shape:
        raise ValueError(f"patient {patient_id}: pseudo shape {pseudo.shape} != label shape {labels.shape}")
    if pseudo.dtype != np.int32:
        raise ValueError(f"patient {patient_id}: pseudo must be int32, got {pseudo.dtype}")
    if pseudo.size and int(pseudo.min()) < 0:
        raise ValueError(f"patient {patient_id}: pseudo labels must be non-negative")
    if foreground.shape != labels.shape:
        raise ValueError(f"patient {patient_id}: foreground shape {foreground.shape} != label shape {labels.shape}")


class RuntimeVolumeDataset(Dataset):
    """Whole volumes with per-volume z-scoring, for runtime feature extraction.

    Normalization is a whole-volume z-score computed from the voxels of the volume
    being returned only (:meth:`zscore_volume`), so no train-set global statistic
    leaks into a query or support volume.  :meth:`ChaosVolumes.get` applies exactly
    this normalization, so the dataset returns ``image`` unchanged and reports the
    ``mean``/``std`` it was normalized with rather than normalizing a second time.
    """

    def __init__(self, volumes, patient_ids=None):
        if not isinstance(volumes, ChaosVolumes):
            raise TypeError(f"volumes must be a ChaosVolumes, got {type(volumes).__name__}")
        ids = volumes.patient_ids if patient_ids is None else tuple(str(pid) for pid in patient_ids)
        unknown = [pid for pid in ids if pid not in volumes]
        if unknown:
            raise KeyError(f"unknown patient ids: {unknown}")
        self.volumes = volumes
        self.patient_ids = ids

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, index):
        pid = self.patient_ids[index]
        item = self.volumes.get(pid)
        return {
            "patient_id": pid,
            "image": torch.from_numpy(item["image"]),
            "raw_image": torch.from_numpy(item["raw_image"]),
            "label": torch.from_numpy(np.array(item["label"], dtype=np.uint8, copy=True)),
            "pseudo": torch.from_numpy(np.array(item["pseudo"], dtype=np.int32, copy=True)),
            "mean": item["mean"],
            "std": item["std"],
        }

    @staticmethod
    def zscore_volume(image):
        """Z-score one whole volume with its own statistics.

        Returns ``(normalized_float32, mean, std)``.  Delegates to the module-level
        :func:`zscore_volume`, which is the same normalization
        :meth:`ChaosVolumes.get` applies.
        """
        return zscore_volume(image)
