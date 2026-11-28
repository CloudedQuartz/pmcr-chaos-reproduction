"""Frozen, CPU-only evaluation-episode packer for the novel-class Dice protocol.

The packer reads only the explicitly declared held query patients and the one
declared support patient.  It never opens, hashes, indexes or samples a training
volume.  Arrays are already on the declared native grid; no DICOM/NIfTI
conversion, orientation-parity claim, augmentation, test-time augmentation or
model/GPU work is performed here.

The three support candidates and the query-part assignment reproduce the author
formulas in ``upstream/ssl-alpnet``:

* support slices use ``pcts = 1/6, 1/2, 5/6`` and
  ``zlist[int(pct * len(zlist))]``;
* query parts use ``int((z - zmin) // ((zmax - zmin) / 3))`` clamped to 0..2,
  with a single-slice extent assigned part 0;
* only query slices in the inclusive validation ROI
  ``zmin - z_margin <= z <= zmax + z_margin`` are emitted.

NumPy and the fresh author adapter are imported lazily so importing this module
touches no arrays and no author code.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

__all__ = [
    "EVAL_PROTOCOL",
    "MANIFEST_NAME",
    "N_PART",
    "SUPPORT_PCTS",
    "pack_evaluation_episodes",
    "query_part_index",
    "support_pct_indices",
]

EVAL_PROTOCOL = "pmcr-eval-volume-dice-p3-v1"
SCHEMA = "pmcr-evaluation-episodes-v1"
MANIFEST_NAME = "manifest.json"
N_PART = 3
SUPPORT_PCTS = (1 / 6, 1 / 2, 5 / 6)
MAX_OUTPUT_BYTES = 64 * 1024**3
NUM_ORGANS = 4


# ---------------------------------------------------------------------------
# Frozen author formulas
# ---------------------------------------------------------------------------


def support_pct_indices(z_count: int) -> tuple[int, int, int]:
    """Return the three author support indices for a non-empty zlist."""
    if isinstance(z_count, bool) or not isinstance(z_count, int) or z_count < 1:
        raise ValueError(f"z_count must be a positive integer, got {z_count!r}")
    return tuple(int(pct * z_count) for pct in SUPPORT_PCTS)  # type: ignore[return-value]


def query_part_index(z: int, z_min: int, z_max: int, npart: int = N_PART) -> int:
    """Author query-part assignment, including the single-valid-slice case."""
    if npart < 1:
        raise ValueError(f"npart must be positive, got {npart!r}")
    if z_min > z_max:
        raise ValueError(f"z_min {z_min} exceeds z_max {z_max}")
    if z_min == z_max:
        return 0
    part = int((z - z_min) // ((z_max - z_min) / npart))
    return min(npart - 1, max(0, part))


# ---------------------------------------------------------------------------
# Small validation / hashing helpers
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


def _patient_id(value: Any, name: str) -> str:
    if isinstance(value, bool) or isinstance(value, (bytes, bytearray)):
        raise ValueError(f"{name} must be a numeric patient id, got {value!r}")
    text = str(value)
    if not text.isdigit():
        raise ValueError(f"{name} must be a numeric patient id, got {value!r}")
    return str(int(text))


def _id_list(values: Any, name: str, expected: int) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of patient ids")
    ids = [_patient_id(value, name) for value in values]
    if len(ids) != expected:
        raise ValueError(f"{name} must contain exactly {expected} ids, got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate patient ids")
    return ids


def _validate_split(split: Any, novel_class: int) -> dict[str, Any]:
    if not isinstance(split, Mapping):
        raise ValueError("split must be the training split declaration object")
    for key in ("train_ids", "query_ids", "support_id", "train_classes", "novel_classes"):
        if key not in split:
            raise ValueError(f"split is missing required training declaration field {key!r}")
    train_ids = _id_list(split["train_ids"], "split.train_ids", 15)
    query_ids = _id_list(split["query_ids"], "split.query_ids", 4)
    support_id = _patient_id(split["support_id"], "split.support_id")
    if support_id in train_ids or support_id in query_ids:
        raise ValueError("split support id must be disjoint from query and train ids")
    if set(train_ids) & set(query_ids):
        raise ValueError("split query and train ids must be disjoint")
    if len(set(train_ids) | set(query_ids) | {support_id}) != 20:
        raise ValueError("split must declare exactly 20 unique patient ids")

    train_classes = split["train_classes"]
    if isinstance(train_classes, (str, bytes)) or not isinstance(train_classes, Sequence):
        raise ValueError("split.train_classes must be a sequence")
    classes = [_require_int(value, "split.train_classes", minimum=1, maximum=NUM_ORGANS)
               for value in train_classes]
    expected_classes = [value for value in range(1, NUM_ORGANS + 1) if value != novel_class]
    if classes != expected_classes:
        raise ValueError(
            f"split.train_classes must be {expected_classes} for novel_class {novel_class}, "
            f"got {classes}"
        )

    novel_classes = split["novel_classes"]
    if isinstance(novel_classes, (str, bytes)) or not isinstance(novel_classes, Sequence):
        raise ValueError("split.novel_classes must be a sequence")
    novels = [_require_int(value, "split.novel_classes", minimum=1, maximum=NUM_ORGANS)
              for value in novel_classes]
    if novels != [novel_class]:
        raise ValueError(f"split.novel_classes must be [{novel_class}], got {novels}")

    fold = split.get("fold", 0)
    if _require_int(fold, "split.fold", minimum=0) != 0:
        raise ValueError(f"training declaration uses fold 0, got {fold!r}")

    result = {
        "train_ids": train_ids,
        "query_ids": query_ids,
        "support_id": support_id,
        "train_classes": classes,
        "novel_classes": novels,
        "fold": 0,
    }
    if "num_organs" in split:
        if _require_int(split["num_organs"], "split.num_organs", minimum=2) != NUM_ORGANS:
            raise ValueError("split.num_organs does not match the four-class protocol")
        result["num_organs"] = NUM_ORGANS
    return result


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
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


def _check_deadline(deadline: datetime | None, step: str, checks: list[str]) -> None:
    checks.append(step)
    if deadline is not None and datetime.now(timezone.utc) > deadline:
        raise TimeoutError(f"deadline exceeded before {step}")


# ---------------------------------------------------------------------------
# Source declaration and bounded access
# ---------------------------------------------------------------------------


def _read_source_manifest(source_dir: Path) -> tuple[dict[str, Any] | None, bytes | None]:
    path = source_dir / MANIFEST_NAME
    if not path.is_file():
        return None, None
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"source manifest is not valid JSON: {path}") from error
    if not isinstance(manifest, dict):
        raise ValueError("source manifest must be a JSON object")
    return manifest, raw


def _subject_records(manifest: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    if manifest is None:
        return {}
    subjects = manifest.get("subjects")
    if subjects is None:
        return {}
    if not isinstance(subjects, list):
        raise ValueError("source manifest subjects must be a list")
    result: dict[str, Mapping[str, Any]] = {}
    for record in subjects:
        if not isinstance(record, Mapping):
            raise ValueError("every source subject must be an object")
        pid = _patient_id(record.get("patient_id", ""), "source subject patient_id")
        if pid in result:
            raise ValueError(f"duplicate source subject for patient {pid}")
        result[pid] = record
    return result


def _source_file(record: Mapping[str, Any] | None, patient_id: str) -> str:
    name = record.get("npz") if record is not None else None
    if name is None:
        name = f"chaos_t2spir_{patient_id}.npz"
    if not isinstance(name, str) or not name:
        raise ValueError(f"patient {patient_id} requires a source npz file name")
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(f"patient {patient_id} source npz must be a plain file name, got {name!r}")
    return name


def _held_files(
    source_dir: Path,
    subjects: Mapping[str, Mapping[str, Any]],
    split: Mapping[str, Any],
) -> dict[str, str]:
    held = list(split["query_ids"]) + [split["support_id"]]
    result: dict[str, str] = {}
    for pid in held:
        if subjects and pid not in subjects:
            raise ValueError(f"source manifest has no subject record for held patient {pid}")
        name = _source_file(subjects.get(pid), pid)
        if not (source_dir / name).is_file():
            raise FileNotFoundError(f"held patient {pid}: missing source file {name}")
        result[pid] = name
    return result


def _hashes(manifest_name: str | None, manifest_sha: str | None,
            files: Mapping[str, str]) -> dict[str, str]:
    result: dict[str, str] = {}
    if manifest_name is not None and manifest_sha is not None:
        result[manifest_name] = manifest_sha
    result.update(files)
    return result


def _file_hashes(source_dir: Path, files: Mapping[str, str]) -> dict[str, str]:
    return {name: _sha256_file(source_dir / name) for name in files.values()}


def _numpy():
    import numpy as np

    return np


def _import_data_upstream():
    from . import data_upstream

    return data_upstream


def _load_volume(source_dir: Path, name: str, *, input_size: int,
                 normalizer: Callable[[Any], Any], patient_id: str) -> tuple[Any, Any]:
    np = _numpy()
    path = source_dir / name
    try:
        with np.load(path, allow_pickle=False) as archive:
            for key in ("image", "label"):
                if key not in archive.files:
                    raise ValueError(f"{path} is missing required key {key!r}")
            image = np.array(archive["image"], copy=True)
            label = np.array(archive["label"], copy=True)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"cannot load held source arrays for patient {patient_id}: {error}") from error

    if image.dtype != np.float32:
        raise ValueError(f"patient {patient_id} image must be float32, got {image.dtype}")
    if label.dtype != np.uint8:
        raise ValueError(f"patient {patient_id} label must be uint8, got {label.dtype}")
    if image.ndim != 3 or image.shape[1:] != (input_size, input_size):
        raise ValueError(
            f"patient {patient_id} image grid must be [Z,{input_size},{input_size}], "
            f"got {image.shape}"
        )
    if label.shape != image.shape:
        raise ValueError(f"patient {patient_id} label shape {label.shape} != image {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError(f"patient {patient_id} image has non-finite values")

    normalized = np.asarray(normalizer(image), dtype=np.float32)
    if normalized.shape != image.shape:
        raise ValueError(
            f"normalizer changed patient {patient_id} shape from {image.shape} to {normalized.shape}"
        )
    if not np.isfinite(normalized).all():
        raise ValueError(f"normalizer produced non-finite values for patient {patient_id}")
    return normalized, label


def _class_slices(label: Any, class_id: int) -> list[int]:
    np = _numpy()
    return [int(z) for z in range(int(label.shape[0])) if bool((label[z] == class_id).any())]


# ---------------------------------------------------------------------------
# Exclusive deterministic archive output
# ---------------------------------------------------------------------------


def _canonicalize_zip(path: Path) -> None:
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


def _write_archive(path: Path, payload: Mapping[str, Any]) -> tuple[int, str]:
    np = _numpy()
    with open(path, "xb") as stream:
        np.savez_compressed(stream, **payload)
    _canonicalize_zip(path)
    return path.stat().st_size, _sha256_file(path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def pack_evaluation_episodes(
    source_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    split: Mapping[str, Any],
    novel_class: int = 2,
    input_size: int = 256,
    z_margin: int = 0,
    deadline_utc: str | datetime | None = None,
    normalizer: Callable[[Any], Any] | None = None,
) -> Path:
    """Pack the frozen P=3 novel-class evaluation episodes.

    ``split`` is the exact training split declaration object.  The returned path
    is the exclusive snapshot manifest under ``out_dir``.  The output directory
    is never reused.  Query and support source files are hashed before and after
    packing; training source files are never opened.
    """
    novel_class = _require_int(novel_class, "novel_class", minimum=1, maximum=NUM_ORGANS)
    input_size = _require_int(input_size, "input_size", minimum=1)
    z_margin = _require_int(z_margin, "z_margin", minimum=0)
    if normalizer is not None and not callable(normalizer):
        raise ValueError("normalizer must be callable")
    split_record = _validate_split(split, novel_class)
    deadline, deadline_text = _parse_deadline(deadline_utc)
    checks: list[str] = []

    source_path = Path(source_dir)
    out_path = Path(out_dir)
    if not source_path.is_dir():
        raise FileNotFoundError(f"source_dir is not a directory: {source_path}")
    if out_path.exists():
        raise FileExistsError(f"output already exists and is never reused: {out_path}")

    _check_deadline(deadline, "source manifest", checks)
    manifest, manifest_raw = _read_source_manifest(source_path)
    subjects = _subject_records(manifest)
    files = _held_files(source_path, subjects, split_record)
    manifest_name = MANIFEST_NAME if manifest_raw is not None else None
    manifest_sha_before = _sha256_bytes(manifest_raw) if manifest_raw is not None else None

    _check_deadline(deadline, "source hashes", checks)
    files_before = _file_hashes(source_path, files)
    hashes_before = _hashes(manifest_name, manifest_sha_before, files_before)

    adapter_module = None
    if normalizer is None:
        adapter_module = _import_data_upstream()
        normalizer = getattr(adapter_module, "normalize_mr", None)
        if not callable(normalizer):
            raise RuntimeError("equation_pmcr.data_upstream.normalize_mr is not callable")
        normalization = {
            "policy": "data_upstream.normalize_mr",
            "source": "lazy author-adapter import",
            "applied": "once per held volume before slicing",
        }
    else:
        normalization = {
            "policy": "injected normalizer",
            "source": "caller",
            "applied": "once per held volume before slicing",
        }

    # Load only the declared held patients.  Reject an absent novel class before
    # creating the output directory; no fake empty-target/Dice-0 record is made.
    _check_deadline(deadline, "held volume load", checks)
    support_volume = _load_volume(
        source_path, files[split_record["support_id"]], input_size=input_size,
        normalizer=normalizer, patient_id=split_record["support_id"],
    )
    volumes = {split_record["support_id"]: support_volume}
    for pid in split_record["query_ids"]:
        volumes[pid] = _load_volume(
            source_path, files[pid], input_size=input_size,
            normalizer=normalizer, patient_id=pid,
        )

    support_label = support_volume[1]
    support_zlist = _class_slices(support_label, novel_class)
    if not support_zlist:
        raise ValueError(
            f"support patient {split_record['support_id']} has no pixel of novel class "
            f"{novel_class}; explicit rejection, no fake Dice-0 episode"
        )
    support_indices = support_pct_indices(len(support_zlist))
    support_zs = [support_zlist[index] for index in support_indices]

    query_info: dict[str, dict[str, Any]] = {}
    plans: list[tuple[str, int, int]] = []
    for pid in split_record["query_ids"]:
        label = volumes[pid][1]
        zlist = _class_slices(label, novel_class)
        if not zlist:
            raise ValueError(
                f"query patient {pid} has no pixel of novel class {novel_class}; "
                "explicit rejection, no fake Dice-0 episode"
            )
        z_min, z_max = zlist[0], zlist[-1]
        z_count = int(label.shape[0])
        lower = max(0, z_min - z_margin)
        upper = min(z_count - 1, z_max + z_margin)
        for z in range(lower, upper + 1):
            plans.append((pid, z, query_part_index(z, z_min, z_max)))
        query_info[pid] = {
            "zlist": zlist,
            "z_min": z_min,
            "z_max": z_max,
            "roi_inclusive": [lower, upper],
        }

    if not plans:
        raise ValueError("the declared query ROI contains no slices")

    np = _numpy()
    support_images = np.stack(
        [np.repeat(volumes[split_record["support_id"]][0][z][None, ...], 3, axis=0)
         for z in support_zs],
        axis=0,
    ).astype(np.float32, copy=False)
    support_masks = np.stack(
        [(support_label[z] == novel_class).astype(np.uint8) for z in support_zs],
        axis=0,
    )
    if support_images.shape != (N_PART, 3, input_size, input_size):
        raise RuntimeError(f"support candidate shape is {support_images.shape}")
    if support_masks.shape != (N_PART, input_size, input_size):
        raise RuntimeError(f"support mask shape is {support_masks.shape}")

    _check_deadline(deadline, "output creation", checks)
    out_path.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    total_bytes = 0
    for index, (pid, z, part) in enumerate(plans):
        _check_deadline(deadline, f"record {index}", checks)
        normalized, label = volumes[pid]
        query_image = np.repeat(normalized[z][None, ...], 3, axis=0)[None, ...]
        target = (label[z] == novel_class).astype(np.int64)[None, ...]
        payload = {
            "support": support_images,
            "mask": support_masks,
            "query": query_image.astype(np.float32, copy=False),
            "target": target,
            "support_patient": np.asarray(str(split_record["support_id"])),
            "query_patient": np.asarray(str(pid)),
            "class_id": np.int64(novel_class),
            "query_slice": np.int64(z),
            "query_part": np.int64(part),
            "support_z": np.asarray(support_zs, dtype=np.int64),
        }
        name = f"{index:04d}_{pid}_z{z:04d}.npz"
        size, digest = _write_archive(out_path / name, payload)
        total_bytes += size
        if total_bytes > MAX_OUTPUT_BYTES:
            raise RuntimeError("evaluation output exceeds the declared 64 GiB cap")
        info = query_info[pid]
        records.append({
            "index": index,
            "path": name,
            "sha256": digest,
            "bytes": size,
            "support_patient": split_record["support_id"],
            "query_patient": pid,
            "class_id": novel_class,
            "support_z": support_zs,
            "query_slice": z,
            "query_part": part,
            "query_z_min": info["z_min"],
            "query_z_max": info["z_max"],
            "roi_inclusive": info["roi_inclusive"],
            "target_positive_pixels": int(target.sum()),
        })

    _check_deadline(deadline, "final source verification", checks)
    if manifest_raw is not None:
        manifest_sha_after = _sha256_file(source_path / MANIFEST_NAME)
    else:
        manifest_sha_after = None
    files_after = _file_hashes(source_path, files)
    hashes_after = _hashes(manifest_name, manifest_sha_after, files_after)
    if hashes_after != hashes_before:
        raise RuntimeError("held source files or source manifest changed while packing")

    departure = manifest.get("converter_departure") if manifest is not None else None
    departure_json = _jsonable(departure)
    if departure is None:
        departure_hash = None
    elif isinstance(departure, str):
        departure_hash = _sha256_bytes(departure.encode("utf-8"))
    else:
        departure_hash = _sha256_bytes(
            json.dumps(departure_json, sort_keys=True, separators=(",", ":"),
                       allow_nan=False).encode("utf-8")
        )

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "protocol": EVAL_PROTOCOL,
        "split": split_record,
        "novel_class": novel_class,
        "input_size": input_size,
        "z_margin": z_margin,
        "num_organs": NUM_ORGANS,
        "count": len(records),
        "episodes": records,
        "records": records,
        "formulas": {
            "n_part": N_PART,
            "support_pcts": list(SUPPORT_PCTS),
            "support_half_part": "1 / (npart * 2)",
            "support_part_interval": "(1 - 1 / npart) / (npart - 1)",
            "support_z_index": "int(pct * len(zlist))",
            "support_zlist": "slices where label[z] == novel_class contains at least one pixel",
            "query_part": "int((z - zmin) // ((zmax - zmin) / npart))",
            "query_part_clamp": [0, N_PART - 1],
            "query_zmin_equals_zmax": 0,
        },
        "rounding": {
            "support_percentile_index": "int() truncation toward zero",
            "query_part": "int() truncation after floor division, then clamp to 0..2",
            "single_slice_part": 0,
        },
        "roi": {
            "inclusive": True,
            "formula": "zmin - z_margin <= z <= zmax + z_margin",
            "z_margin": z_margin,
            "policy": "emit only inclusive-ROI query slices; whole volumes are not emitted",
            "source": "upstream/ssl-alpnet/validation.py metric guard",
        },
        "support": {
            "patient": split_record["support_id"],
            "class_id": novel_class,
            "zlist": support_zlist,
            "candidate_slices": support_zs,
            "candidates": N_PART,
            "policy": "all three candidates are fixed for this support patient/organ; "
                      "the evaluator selects exactly one by query_part",
        },
        "queries": {
            pid: {
                "zlist": info["zlist"],
                "z_min": info["z_min"],
                "z_max": info["z_max"],
                "roi_inclusive": info["roi_inclusive"],
            }
            for pid, info in query_info.items()
        },
        "normalization": normalization,
        "no_augmentation": True,
        "no_tta": True,
        "source": {
            "root": str(source_path),
            "manifest": str(source_path / MANIFEST_NAME) if manifest_raw is not None else None,
            "manifest_sha256_before": manifest_sha_before,
            "manifest_sha256_after": manifest_sha_after,
            "files_before": files_before,
            "files_after": files_after,
            "hashes_before": hashes_before,
            "hashes_after": hashes_after,
            "hashes_policy": "SHA-256 of the source manifest (when present) and every explicitly "
                             "used query/support NPZ; training volume files are never opened or hashed",
            "roles_read": {
                "query_ids": split_record["query_ids"],
                "support_id": split_record["support_id"],
            },
            "train_volume_files_read": False,
            "data_unchanged": True,
            "native_grid_policy": "consume the declared native-grid arrays as-is; no DICOM/NIfTI "
                                  "conversion and no author-NIfTI orientation parity claim",
            "conversion_departure": departure_json,
            "conversion_departure_sha256": departure_hash,
        },
        "provenance": {
            "source_manifest": str(source_path / MANIFEST_NAME) if manifest_raw is not None else None,
            "source_manifest_sha256": manifest_sha_before,
            "native_grid_conversion_departure": departure_json,
            "native_grid_conversion_departure_sha256": departure_hash,
            "policy": "native-grid arrays are consumed as-is; no conversion, augmentation or TTA; "
                      "only declared query/support volumes are read",
        },
        "source_hashes_before": hashes_before,
        "source_hashes_after": hashes_after,
        "deadline": {
            "deadline_utc": deadline_text,
            "checks": checks,
            "policy": "timezone-aware UTC deadline checked before manifest, hashing, held loads, "
                      "each record, final verification and snapshot write",
        },
        "budget": {
            "archive_bytes": total_bytes,
            "max_output_bytes": MAX_OUTPUT_BYTES,
        },
    }

    manifest_bytes = (
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    if total_bytes + len(manifest_bytes) > MAX_OUTPUT_BYTES:
        raise RuntimeError("evaluation output exceeds the declared 64 GiB cap with its manifest")
    _check_deadline(deadline, "snapshot manifest", checks)
    manifest_path = out_path / MANIFEST_NAME
    with open(manifest_path, "x", encoding="utf-8", newline="\n") as stream:
        stream.write(manifest_bytes.decode("utf-8"))
    return manifest_path
