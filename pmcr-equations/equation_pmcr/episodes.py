"""Frozen, CPU-only staged training-episode packer.

This module packs ground-truth (``gt``) and self-supervised (``ssl``) training
episodes from the native-grid CHAOS preprocessed store.  It intentionally does
not import NumPy, PyTorch, the author checkout or the fresh
``equation_pmcr.data_upstream`` adapter at module import time.  The adapter is
imported lazily inside :func:`pack_training_episodes`, so planning/importing this
module touches no arrays and no model code.

Inputs are the already-declared native-grid products: ``image`` (float32
``[Z, H, W]``), ``label`` (uint8 class ids) and the per-slice pseudo labels.  The
source manifest's stated departure from the historical DICOM -> NIfTI -> PNG
recipe is recorded verbatim; no author-NIfTI orientation parity is claimed.
Only training-patient array files are opened.  Held query/support patient files
are never decoded while packing.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "CANONICAL_PATIENT_IDS",
    "MAX_FOREGROUND_DRAWS",
    "MAX_OUTPUT_BYTES",
    "make_split",
    "pack_training_episodes",
]

MANIFEST_NAME = "manifest.json"
SCHEMA = "pmcr-staged-training-episodes-v1"
NUM_ORGANS = 4
MAX_FOREGROUND_DRAWS = 64
MAX_OUTPUT_BYTES = 64 * 1024**3
NATIVE_INPUT_SIZE = 256
FOLD_QUERY_SIZE = 4
FOLD_COUNT = 5

# The declared source list.  Validation accepts any 20 unique numeric ids (the
# generic split helper is deliberately fixture-friendly); actual data uses this
# canonical order after numeric sorting.
CANONICAL_PATIENT_IDS = (
    "1", "2", "3", "5", "8", "10", "13", "15", "19", "20",
    "21", "22", "31", "32", "33", "34", "36", "37", "38", "39",
)
EXPECTED_CLASS_NAMES = ("background", "liver", "right_kidney", "left_kidney", "spleen")


# ---------------------------------------------------------------------------
# Small validation helpers (no array library at import time)
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(value: Any, name: str, *, minimum: int | None = None,
                 maximum: int | None = None) -> int:
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {result}")
    return result


def _numeric_ids(patient_ids: Sequence[Any], name: str = "patient_ids") -> list[str]:
    if isinstance(patient_ids, (str, bytes)) or not isinstance(patient_ids, Sequence):
        raise ValueError(f"{name} must be a sequence of numeric patient ids")
    result: list[str] = []
    seen: set[int] = set()
    for value in patient_ids:
        if isinstance(value, bool) or isinstance(value, (bytes, bytearray)):
            raise ValueError(f"{name} must contain numeric ids, got {value!r}")
        text = str(value)
        if not text.isdigit():
            raise ValueError(f"{name} ids must be numeric, got {value!r}")
        number = int(text)
        if number in seen:
            raise ValueError(f"{name} contains duplicate numeric id {text!r}")
        seen.add(number)
        result.append(str(number))
    result.sort(key=int)
    if len(result) != 20:
        raise ValueError(f"{name} must contain exactly 20 patient ids, got {len(result)}")
    return result


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonable(value: Any) -> Any:
    """Best-effort JSON conversion for adapter/author metadata."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return str(value)


def _parse_deadline(value: Any) -> tuple[datetime | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, datetime):
        deadline = value
        text = deadline.isoformat()
    elif isinstance(value, str):
        text = value
        try:
            deadline = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"deadline_utc is not ISO-8601: {value!r}") from error
    else:
        raise ValueError("deadline_utc must be an ISO-8601 string, datetime, or None")
    if deadline.tzinfo is None:
        raise ValueError("deadline_utc must be timezone-aware")
    return deadline.astimezone(timezone.utc), text


def _check_deadline(deadline: datetime | None, step: str) -> None:
    if deadline is not None and datetime.now(timezone.utc) > deadline:
        raise TimeoutError(f"deadline exceeded before {step}")


# ---------------------------------------------------------------------------
# Declaration split
# ---------------------------------------------------------------------------


def make_split(
    patient_ids: Sequence[Any],
    *,
    fold: int = 0,
    novel_class: int = 2,
    num_organs: int = NUM_ORGANS,
) -> dict[str, Any]:
    """Return the declared MR fold split (query 4, support 1, train 15).

    Fold separators are 0, 4, 8, 12, 16 and 20.  Fold zero therefore has query
    ids at positions 0..3, the following id as the one support, and every other
    id in training.  The helper is generic over 20 unique numeric fixture ids.
    """
    ids = _numeric_ids(patient_ids)
    fold = _require_int(fold, "fold", minimum=0, maximum=FOLD_COUNT - 1)
    num_organs = _require_int(num_organs, "num_organs", minimum=2)
    novel_class = _require_int(novel_class, "novel_class", minimum=1, maximum=num_organs)

    start = fold * FOLD_QUERY_SIZE
    query_ids = ids[start:start + FOLD_QUERY_SIZE]
    support_id = ids[(start + FOLD_QUERY_SIZE) % len(ids)]
    held = set(query_ids) | {support_id}
    train_ids = [pid for pid in ids if pid not in held]
    if len(query_ids) != FOLD_QUERY_SIZE or len(train_ids) != 15:
        raise ValueError("declared 20-patient fold must yield 4 query, 1 support and 15 train ids")
    if held & set(train_ids):
        raise ValueError("query/support/train patient roles must be disjoint")
    train_classes = [value for value in range(1, num_organs + 1) if value != novel_class]
    if len(train_classes) != 3:
        raise ValueError(f"declared one-class holdout must leave three training classes, got {train_classes}")
    return {
        "train_ids": train_ids,
        "query_ids": query_ids,
        "support_id": support_id,
        "train_classes": train_classes,
        "novel_classes": [novel_class],
        "fold": fold,
    }


# ---------------------------------------------------------------------------
# Source manifest and bounded volume index
# ---------------------------------------------------------------------------


def _read_source_manifest(source_dir: Path) -> tuple[dict[str, Any], bytes]:
    path = source_dir / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no source manifest at {path}")
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"source manifest is not valid JSON: {path}") from error
    if not isinstance(manifest, dict):
        raise ValueError("source manifest must be a JSON object")
    if manifest.get("schema_version") != 1:
        raise ValueError(f"source manifest schema_version must be 1, got {manifest.get('schema_version')!r}")
    class_names = tuple(manifest.get("class_names", ()))
    if class_names != EXPECTED_CLASS_NAMES:
        raise ValueError(f"source manifest class_names must be {EXPECTED_CLASS_NAMES}, got {class_names!r}")
    ids = _numeric_ids(manifest.get("patient_ids", ()), "manifest.patient_ids")
    subjects = manifest.get("subjects")
    if not isinstance(subjects, list) or len(subjects) != len(ids):
        raise ValueError("source manifest requires exactly one subject per patient id")
    by_id: dict[str, dict[str, Any]] = {}
    for record in subjects:
        if not isinstance(record, dict):
            raise ValueError("every source subject must be an object")
        pid = str(record.get("patient_id", ""))
        if pid not in ids:
            raise ValueError(f"subject patient_id {pid!r} is not in manifest.patient_ids")
        if pid in by_id:
            raise ValueError(f"duplicate subject record for patient {pid}")
        for key in ("npz", "pseudo_npz"):
            name = record.get(key)
            if not isinstance(name, str) or not name:
                raise ValueError(f"subject {pid} requires a {key!r} file name")
            if Path(name).name != name or name in (".", ".."):
                raise ValueError(f"subject {pid} {key} must be a plain file name, got {name!r}")
            if not (source_dir / name).is_file():
                raise FileNotFoundError(f"subject {pid}: missing source file {name}")
        by_id[pid] = record
    if set(by_id) != set(ids):
        raise ValueError("source subject ids must exactly match manifest.patient_ids")
    return manifest, raw


def _used_file_hashes(
    source_dir: Path, subjects: Mapping[str, Mapping[str, Any]], train_ids: Sequence[str],
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for pid in train_ids:
        record = subjects[pid]
        result[pid] = {
            "npz": str(record["npz"]),
            "npz_sha256": _sha256_file(source_dir / str(record["npz"])),
            "pseudo_npz": str(record["pseudo_npz"]),
            "pseudo_npz_sha256": _sha256_file(source_dir / str(record["pseudo_npz"])),
        }
    return result


def _flat_hashes(manifest_name: str, manifest_sha: str,
                 files: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    result = {manifest_name: manifest_sha}
    for record in files.values():
        result[str(record["npz"])] = str(record["npz_sha256"])
        result[str(record["pseudo_npz"])] = str(record["pseudo_npz_sha256"])
    return result


@dataclass(frozen=True)
class _Volume:
    image: Any
    label: Any
    pseudo: Any
    foreground: Any


class _VolumeStore:
    """Immutable LRU-2 volume cache plus a bounded label/pseudo index."""

    def __init__(
        self,
        source_dir: Path,
        subjects: Mapping[str, Mapping[str, Any]],
        train_ids: Sequence[str],
        normalizer: Callable[[Any], Any],
        *,
        setting: int,
        novel_class: int,
        input_size: int,
    ) -> None:
        self.source_dir = source_dir
        self.subjects = subjects
        self.train_ids = list(train_ids)
        self.normalizer = normalizer
        self.setting = setting
        self.novel_class = novel_class
        self.input_size = input_size
        self._cache: OrderedDict[str, _Volume] = OrderedDict()
        self.slices_by_class: dict[str, dict[int, list[int]]] = {}
        self.pseudo_max: dict[str, list[int]] = {}
        self.has_novel: dict[str, list[bool]] = {}
        self._build_index()

    def _load(self, patient_id: str) -> _Volume:
        cached = self._cache.get(patient_id)
        if cached is not None:
            self._cache.move_to_end(patient_id)
            return cached
        np = _numpy()
        record = self.subjects[patient_id]
        image_path = self.source_dir / str(record["npz"])
        pseudo_path = self.source_dir / str(record["pseudo_npz"])
        try:
            with np.load(image_path, allow_pickle=False) as archive:
                for key in ("image", "label"):
                    if key not in archive.files:
                        raise ValueError(f"{image_path} is missing required key {key!r}")
                image = np.array(archive["image"], copy=True)
                label = np.array(archive["label"], copy=True)
            with np.load(pseudo_path, allow_pickle=False) as archive:
                for key in ("pseudo", "foreground"):
                    if key not in archive.files:
                        raise ValueError(f"{pseudo_path} is missing required key {key!r}")
                pseudo = np.array(archive["pseudo"], copy=True)
                foreground = np.array(archive["foreground"], copy=True)
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"cannot load source arrays for patient {patient_id}: {error}") from error

        if image.dtype != np.float32:
            raise ValueError(f"patient {patient_id} image must be float32, got {image.dtype}")
        if label.dtype != np.uint8:
            raise ValueError(f"patient {patient_id} label must be uint8, got {label.dtype}")
        if pseudo.dtype != np.int32:
            raise ValueError(f"patient {patient_id} pseudo must be int32, got {pseudo.dtype}")
        if image.ndim != 3 or image.shape[1:] != (self.input_size, self.input_size):
            raise ValueError(
                f"patient {patient_id} image grid must be [Z,{self.input_size},{self.input_size}], "
                f"got {image.shape}"
            )
        if label.shape != image.shape:
            raise ValueError(f"patient {patient_id} label shape {label.shape} != image {image.shape}")
        if pseudo.shape != image.shape or foreground.shape != image.shape:
            raise ValueError(f"patient {patient_id} pseudo/foreground grid differs from image")
        if not np.isfinite(image).all():
            raise ValueError(f"patient {patient_id} image has non-finite values")
        if np.any(label < 0) or np.any(pseudo < 0):
            raise ValueError(f"patient {patient_id} labels/pseudo labels must be nonnegative")
        if not np.isin(foreground, (0, 1)).all():
            raise ValueError(f"patient {patient_id} foreground must be binary")

        normalized = self.normalizer(image)
        normalized = np.asarray(normalized, dtype=np.float32)
        if normalized.shape != image.shape:
            raise ValueError(
                f"normalizer changed patient {patient_id} shape from {image.shape} to {normalized.shape}"
            )
        if not np.isfinite(normalized).all():
            raise ValueError(f"normalizer produced non-finite values for patient {patient_id}")
        for array in (image, label, pseudo, foreground, normalized):
            array.setflags(write=False)
        volume = _Volume(
            image=normalized,
            label=label,
            pseudo=pseudo,
            foreground=foreground,
        )
        self._cache[patient_id] = volume
        if len(self._cache) > 2:
            self._cache.popitem(last=False)
        return volume

    def _build_index(self) -> None:
        for pid in self.train_ids:
            volume = self._load(pid)
            classes = {value: [] for value in range(1, NUM_ORGANS + 1)}
            maxima: list[int] = []
            novel_present: list[bool] = []
            for z in range(int(volume.label.shape[0])):
                label = volume.label[z]
                contains_novel = bool((label == self.novel_class).any())
                novel_present.append(contains_novel)
                if self.setting == 2 and contains_novel:
                    maxima.append(0)
                    continue
                for value in range(1, NUM_ORGANS + 1):
                    if (label == value).any():
                        classes[value].append(z)
                maxima.append(int(volume.pseudo[z].max(initial=0)))
            self.slices_by_class[pid] = classes
            self.pseudo_max[pid] = maxima
            self.has_novel[pid] = novel_present

    def get(self, patient_id: str) -> _Volume:
        return self._load(patient_id)


def _numpy():
    import numpy as np

    return np


# ---------------------------------------------------------------------------
# Lazy author adapter
# ---------------------------------------------------------------------------


def _import_data_upstream():
    from . import data_upstream

    return data_upstream


def _author_augmentation_manifest(module: Any) -> dict[str, Any]:
    loader = getattr(module, "load_data_upstream", None)
    if not callable(loader):
        return {"status": "unavailable", "reason": "data_upstream has no load_data_upstream()"}
    try:
        result = loader()
        manifest = getattr(result, "manifest", None)
        if manifest is None and isinstance(result, Mapping):
            manifest = result.get("manifest")
        if manifest is None:
            return {"status": "unavailable", "reason": "load_data_upstream() returned no manifest"}
        payload = _jsonable(manifest)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return {"status": "recorded", "manifest": payload, "manifest_sha256": _sha256_bytes(canonical.encode())}
    except Exception as error:  # provenance is recorded, but augmentation may still work
        return {"status": "error", "error": f"{type(error).__name__}: {error}"}


# ---------------------------------------------------------------------------
# Episode sampling
# ---------------------------------------------------------------------------


def _augment(augmenter: Callable[[Any, Any, int], Any], image: Any, mask: Any,
             seed: int, *, label: str) -> tuple[Any, Any]:
    np = _numpy()
    result = augmenter(image, np.asarray(mask, dtype=np.uint8), int(seed))
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError(f"augmenter must return (image, mask), got {type(result).__name__} for {label}")
    augmented_image, augmented_mask = result
    augmented_image = np.asarray(augmented_image, dtype=np.float32)
    augmented_mask = np.asarray(augmented_mask)
    if augmented_image.ndim != 3 or augmented_image.shape[2] != 3:
        raise ValueError(f"augmented {label} image must be HWC3, got {augmented_image.shape}")
    if augmented_mask.shape != augmented_image.shape[:2]:
        raise ValueError(
            f"augmented {label} mask shape {augmented_mask.shape} != image HW "
            f"{augmented_image.shape[:2]}"
        )
    if not np.isin(augmented_mask, (0, 1)).all():
        raise ValueError(f"augmented {label} mask must be binary")
    if not np.isfinite(augmented_image).all():
        raise ValueError(f"augmented {label} image has non-finite values")
    return augmented_image, augmented_mask.astype(np.uint8, copy=False)


def _gt_pools(store: _VolumeStore, split: Mapping[str, Any]) -> dict[int, list[str]]:
    pools: dict[int, list[str]] = {}
    for class_id in split["train_classes"]:
        patients = [pid for pid in split["train_ids"] if store.slices_by_class[pid][class_id]]
        if len(patients) >= 2:
            pools[int(class_id)] = patients
    if not pools:
        raise ValueError(
            "GT pools are insufficient after the declared setting filter; no fallback sampling is used"
        )
    return pools


def _ssl_pairs(store: _VolumeStore, split: Mapping[str, Any]) -> list[tuple[str, int]]:
    pairs: list[tuple[str, int]] = []
    for pid in split["train_ids"]:
        for z, maximum in enumerate(store.pseudo_max[pid]):
            if maximum >= 2:
                pairs.append((pid, z))
    if not pairs:
        raise ValueError(
            "SSL pools are insufficient after the declared setting filter; no fallback sampling is used"
        )
    return pairs


def _gt_candidate(
    store: _VolumeStore,
    split: Mapping[str, Any],
    pools: Mapping[int, list[str]],
    rng: Any,
    augmenter: Callable[[Any, Any, int], Any],
) -> tuple[dict[str, Any], dict[str, Any], int]:
    np = _numpy()
    classes = sorted(pools)
    class_id = int(classes[int(rng.integers(len(classes)))])
    patients = pools[class_id]
    chosen = rng.choice(len(patients), size=2, replace=False)
    support_pid = patients[int(chosen[0])]
    query_pid = patients[int(chosen[1])]
    if support_pid == query_pid:
        raise RuntimeError("GT sampler selected the same patient twice")
    support_volume = store.get(support_pid)
    query_volume = store.get(query_pid)
    support_slices = store.slices_by_class[support_pid][class_id]
    query_slices = store.slices_by_class[query_pid][class_id]
    support_z = int(support_slices[int(rng.integers(len(support_slices)))])
    query_z = int(query_slices[int(rng.integers(len(query_slices)))])
    support_seed = int(rng.integers(0, 2**31 - 1))
    query_seed = int(rng.integers(0, 2**31 - 1))
    support_mask = (support_volume.label[support_z] == class_id).astype(np.uint8)
    query_target = (query_volume.label[query_z] == class_id).astype(np.uint8)
    support_image = np.repeat(support_volume.image[support_z][..., None], 3, axis=2)
    query_image = np.repeat(query_volume.image[query_z][..., None], 3, axis=2)
    support_image, support_mask = _augment(
        augmenter, support_image, support_mask, support_seed, label="support"
    )
    query_image, query_target = _augment(
        augmenter, query_image, query_target, query_seed, label="query"
    )
    record = {
        "stage": "gt",
        "class_id": class_id,
        "support_patient": support_pid,
        "query_patient": query_pid,
        "support_z": support_z,
        "query_z": query_z,
        "support_augment_seed": support_seed,
        "query_augment_seed": query_seed,
    }
    arrays = {
        "support_image": support_image,
        "query_image": query_image,
        "mask": support_mask,
        "target": query_target,
    }
    return arrays, record, int(not support_mask.any() or not query_target.any())


def _ssl_candidate(
    store: _VolumeStore,
    pairs: Sequence[tuple[str, int]],
    rng: Any,
    augmenter: Callable[[Any, Any, int], Any],
) -> tuple[dict[str, Any], dict[str, Any], int]:
    np = _numpy()
    patient_id, z = pairs[int(rng.integers(len(pairs)))]
    maximum = int(store.pseudo_max[patient_id][z])
    if maximum < 2:
        raise RuntimeError("SSL sampler selected a slice without an eligible superpixel")
    # The upstream convention uses randint(1, max): ids are 1..max-1.
    region_id = int(rng.integers(1, maximum))
    volume = store.get(patient_id)
    region = (volume.pseudo[z] == region_id).astype(np.uint8)
    image = np.repeat(volume.image[z][..., None], 3, axis=2)
    support_seed = int(rng.integers(0, 2**31 - 1))
    query_seed = int(rng.integers(0, 2**31 - 1))
    support_image, support_mask = _augment(
        augmenter, image, region, support_seed, label="support"
    )
    query_image, query_target = _augment(
        augmenter, image, region, query_seed, label="query"
    )
    record = {
        "stage": "ssl",
        "class_id": 0,
        "support_patient": patient_id,
        "query_patient": patient_id,
        "support_z": int(z),
        "query_z": int(z),
        "support_augment_seed": support_seed,
        "query_augment_seed": query_seed,
        "pseudo_region_id": region_id,
        "pseudo_max": maximum,
    }
    arrays = {
        "support_image": support_image,
        "query_image": query_image,
        "mask": support_mask,
        "target": query_target,
    }
    return arrays, record, int(not support_mask.any() or not query_target.any())


def _episode_payload(arrays: Mapping[str, Any], record: Mapping[str, Any], index: int) -> dict[str, Any]:
    np = _numpy()
    support = np.transpose(
        np.asarray(arrays["support_image"], dtype=np.float32), (2, 0, 1)
    )[None, ...]
    query = np.transpose(
        np.asarray(arrays["query_image"], dtype=np.float32), (2, 0, 1)
    )[None, ...]
    mask = np.asarray(arrays["mask"], dtype=np.uint8)[None, ...]
    target = np.asarray(arrays["target"], dtype=np.uint8).astype(np.int64)[None, ...]
    if support.ndim != 4 or support.shape[1] != 3:
        raise ValueError(f"support must be [1,3,H,W], got {support.shape}")
    if query.shape != support.shape:
        raise ValueError(f"query shape {query.shape} != support shape {support.shape}")
    if mask.shape != (1, support.shape[2], support.shape[3]):
        raise ValueError(f"mask must be [1,H,W], got {mask.shape}")
    if target.shape != mask.shape or target.dtype != np.int64:
        raise ValueError(f"target must be int64 [1,H,W], got {target.shape}/{target.dtype}")
    if not np.isin(mask, (0, 1)).all() or not np.isin(target, (0, 1)).all():
        raise ValueError("episode mask/target must be binary")
    return {
        "support": support,
        "query": query,
        "mask": mask,
        "target": target,
        "support_patient": np.asarray(str(record["support_patient"])),
        "query_patient": np.asarray(str(record["query_patient"])),
        "class_id": np.int64(record["class_id"]),
        "support_z": np.int64(record["support_z"]),
        "query_z": np.int64(record["query_z"]),
        "support_augment_seed": np.int64(record["support_augment_seed"]),
        "query_augment_seed": np.int64(record["query_augment_seed"]),
        "episode_index": np.int64(index),
    }


# ---------------------------------------------------------------------------
# Exclusive, deterministic archive output
# ---------------------------------------------------------------------------


def _canonicalize_zip(path: Path) -> None:
    """Make ZIP timestamps deterministic after np.savez_compressed wrote it.

    NumPy's helper has no timestamp argument, so the archive is first created
    exactly through ``np.savez_compressed`` on an exclusive file handle and then
    rewritten with fixed ZIP metadata.  Array bytes and entry order are kept.
    """
    with zipfile.ZipFile(path, "r") as source:
        entries = [
            (info.filename, info.compress_type, source.read(info.filename))
            for info in source.infolist()
        ]
    with open(path, "r+b") as stream:
        stream.seek(0)
        stream.truncate()
        with zipfile.ZipFile(
            stream, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
        ) as target:
            for name, compress_type, data in entries:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = compress_type
                info.external_attr = 0o600 << 16
                target.writestr(info, data)


def _write_episode(path: Path, payload: Mapping[str, Any]) -> tuple[int, str]:
    np = _numpy()
    with open(path, "xb") as stream:
        np.savez_compressed(stream, **payload)
    _canonicalize_zip(path)
    return path.stat().st_size, _sha256_file(path)


# ---------------------------------------------------------------------------
# Public packing entry point
# ---------------------------------------------------------------------------


def pack_training_episodes(
    source_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    stage: str,
    count: int,
    seed: int,
    fold: int = 0,
    novel_class: int = 2,
    setting: int = 1,
    input_size: int = NATIVE_INPUT_SIZE,
    deadline_utc: str | datetime | None = None,
    augmenter: Callable[[Any, Any, int], Any] | None = None,
    normalizer: Callable[[Any], Any] | None = None,
) -> Path:
    """Pack ``count`` ordered episodes and return the exclusive manifest path.

    Nothing is imported from the author adapter until this function runs.  The
    two callable injections are the only intended production extension points;
    identity CPU functions are used by unit tests.
    """
    # Validate the complete declared config before touching source arrays.
    if stage not in ("gt", "ssl"):
        raise ValueError(f"stage must be 'gt' or 'ssl', got {stage!r}")
    count = _require_int(count, "count", minimum=1)
    seed = _require_int(seed, "seed", minimum=0)
    fold = _require_int(fold, "fold", minimum=0, maximum=FOLD_COUNT - 1)
    novel_class = _require_int(novel_class, "novel_class", minimum=1, maximum=NUM_ORGANS)
    setting = _require_int(setting, "setting", minimum=1, maximum=2)
    input_size = _require_int(input_size, "input_size", minimum=1)
    if augmenter is not None and not callable(augmenter):
        raise ValueError("augmenter must be callable")
    if normalizer is not None and not callable(normalizer):
        raise ValueError("normalizer must be callable")
    deadline, deadline_text = _parse_deadline(deadline_utc)

    source_path = Path(source_dir)
    out_path = Path(out_dir)
    if not source_path.is_dir():
        raise FileNotFoundError(f"source_dir is not a directory: {source_path}")
    if out_path.exists():
        raise FileExistsError(f"output already exists and is never reused: {out_path}")

    _check_deadline(deadline, "source manifest")
    manifest, manifest_raw = _read_source_manifest(source_path)
    ids = _numeric_ids(manifest["patient_ids"], "manifest.patient_ids")
    subjects: dict[str, dict[str, Any]] = {
        str(record["patient_id"]): record for record in manifest["subjects"]
    }
    split = make_split(ids, fold=fold, novel_class=novel_class, num_organs=NUM_ORGANS)
    held = set(split["query_ids"]) | {split["support_id"]}
    if held & set(split["train_ids"]):
        raise ValueError("split roles must remain disjoint")

    # Lazy dependency binding: module import is deliberately inside packing.
    adapter_module = None
    if augmenter is None or normalizer is None:
        adapter_module = _import_data_upstream()
    augmentation_record: dict[str, Any]
    if augmenter is None:
        augmenter = getattr(adapter_module, "augment_view", None)
        if not callable(augmenter):
            raise RuntimeError("equation_pmcr.data_upstream.augment_view is not callable")
        augmentation_record = {
            "adapter": "data_upstream.augment_view",
            "author_manifest": _author_augmentation_manifest(adapter_module),
        }
    else:
        augmentation_record = {
            "adapter": "injected",
            "author_manifest": {
                "status": "not_loaded",
                "reason": "author augmentation was not selected for this packing run",
            },
        }
    if normalizer is None:
        normalizer = getattr(adapter_module, "normalize_mr", None)
        if not callable(normalizer):
            raise RuntimeError("equation_pmcr.data_upstream.normalize_mr is not callable")
        augmentation_record["normalizer"] = "data_upstream.normalize_mr"
    else:
        augmentation_record["normalizer"] = "injected"

    _check_deadline(deadline, "source hashes")
    manifest_sha_before = _sha256_bytes(manifest_raw)
    files_before = _used_file_hashes(source_path, subjects, split["train_ids"])
    hashes_before = _flat_hashes(MANIFEST_NAME, manifest_sha_before, files_before)

    _check_deadline(deadline, "bounded index")
    store = _VolumeStore(
        source_path,
        subjects,
        split["train_ids"],
        normalizer,
        setting=setting,
        novel_class=novel_class,
        input_size=input_size,
    )
    if stage == "gt":
        pools = _gt_pools(store, split)
        ssl_pairs = None
    else:
        pools = None
        ssl_pairs = _ssl_pairs(store, split)

    episodes: list[dict[str, Any]] = []
    rejection_counts: list[int] = []
    total_bytes = 0
    created = False
    np = _numpy()
    for index in range(count):
        _check_deadline(deadline, f"episode {index} sampling")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, index, 0x504D4352])))
        rejections = 0
        for attempt in range(MAX_FOREGROUND_DRAWS):
            _check_deadline(deadline, f"episode {index} draw {attempt}")
            if stage == "gt":
                assert pools is not None
                arrays, record, empty = _gt_candidate(store, split, pools, rng, augmenter)
            else:
                assert ssl_pairs is not None
                arrays, record, empty = _ssl_candidate(store, ssl_pairs, rng, augmenter)
            if not empty:
                break
            rejections += 1
        else:
            raise ValueError(
                f"episode {index}: {MAX_FOREGROUND_DRAWS} post-augmentation draws "
                "left empty foreground; no unrecorded fallback is used"
            )

        payload = _episode_payload(arrays, record, index)
        if not created:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.mkdir(exist_ok=False)
            created = True
        archive_name = f"{index:04d}.npz"
        archive_path = out_path / archive_name
        size, digest = _write_episode(archive_path, payload)
        total_bytes += size
        if total_bytes > MAX_OUTPUT_BYTES:
            raise RuntimeError(
                f"output cap exceeded: {total_bytes} bytes > {MAX_OUTPUT_BYTES} (64 GiB)"
            )
        episode_record = {
            "index": index,
            "path": archive_name,
            "sha256": digest,
            "bytes": size,
            "rejected_draws": rejections,
        }
        episode_record.update(record)
        episodes.append(episode_record)
        rejection_counts.append(rejections)

    _check_deadline(deadline, "final source verification")
    manifest_sha_after = _sha256_file(source_path / MANIFEST_NAME)
    files_after = _used_file_hashes(source_path, subjects, split["train_ids"])
    hashes_after = _flat_hashes(MANIFEST_NAME, manifest_sha_after, files_after)
    if hashes_after != hashes_before:
        raise RuntimeError("source manifest or training files changed while packing")

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "stage": stage,
        "num_organs": NUM_ORGANS,
        "fold": fold,
        "novel_class": novel_class,
        "setting": setting,
        "count": count,
        "seed": seed,
        "input_size": input_size,
        "repeat_episodes": False,
        "split": split,
        "requested": {
            "source_dir": str(source_path),
            "out_dir": str(out_path),
            "stage": stage,
            "count": count,
            "seed": seed,
            "fold": fold,
            "novel_class": novel_class,
            "setting": setting,
            "input_size": input_size,
            "deadline_utc": deadline_text,
        },
        "sampling": {
            "gt": (
                "uniform eligible training class -> 2 distinct eligible training patients "
                "-> independent uniform foreground slices; separate augmentation seeds"
            ),
            "ssl": (
                "uniform eligible training patient+slice with max pseudo id >= 2 -> "
                "uniform region id in [1, max) (upstream exclusive high) -> same slice, "
                "two independent augmentations, target from query augmentation"
            ),
            "class_id_gt": "selected training class",
            "class_id_ssl": 0,
            "target_source_ssl": "query-augmented binary selected-region mask",
            "order": "declared local completion; not the author's identical episode order",
            "selection": "no PCM-latent or performance-based selection",
            "setting_2": "every slice containing the novel class is removed before pool construction",
            "held_query_support_array_files_read": False,
        },
        "augmentation": augmentation_record,
        "source": {
            "root": str(source_path),
            "manifest": str(source_path / MANIFEST_NAME),
            "manifest_sha256_before": manifest_sha_before,
            "manifest_sha256_after": manifest_sha_after,
            "hashes_before": hashes_before,
            "hashes_after": hashes_after,
            "files_before": files_before,
            "files_after": files_after,
            "raw_preprocess_departure": manifest.get("converter_departure"),
            "pseudo_renumber_per_slice": _jsonable(
                (manifest.get("pseudo") or {}).get("renumber_per_slice")
                if isinstance(manifest.get("pseudo"), Mapping) else None
            ),
            "orientation_claim": (
                "native preprocessed grid; no exact author-NIfTI orientation parity is claimed"
            ),
            "data_unchanged": True,
        },
        "source_hashes_before": hashes_before,
        "source_hashes_after": hashes_after,
        "budget": {
            "deadline_utc": deadline_text,
            "max_output_bytes": MAX_OUTPUT_BYTES,
            "archive_bytes": total_bytes,
            "max_foreground_draws_per_episode": MAX_FOREGROUND_DRAWS,
            "rejections": {
                "per_episode": rejection_counts,
                "total": int(sum(rejection_counts)),
                "reason": "post-augmentation empty foreground only",
            },
        },
        "episodes": [record["path"] for record in episodes],
        "episode_records": episodes,
    }

    manifest_bytes = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if total_bytes + len(manifest_bytes) > MAX_OUTPUT_BYTES:
        raise RuntimeError("output cap exceeded by the episode manifest")
    _check_deadline(deadline, "manifest output")
    manifest_path = out_path / MANIFEST_NAME
    with open(manifest_path, "x", encoding="utf-8", newline="\n") as stream:
        stream.write(manifest_bytes.decode("utf-8"))
    return manifest_path
