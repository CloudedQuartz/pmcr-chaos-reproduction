"""Dependency-injected PMCR episode runner and frozen P=3 evaluator.

The runner is deliberately independent of the model/loss implementations.  Training
consumes a read-only JSON manifest ``{split:{train_ids,query_ids,support_id}, stage,
episodes:[npz,...]}``.  ``split`` roles are pairwise disjoint.  Each training NPZ has
``support``/``query`` ``[1,3,H,W]``, binary ``mask`` ``[1,H,W]``, integer ``target``
``[1,H,W]``, and ``support_patient``/``query_patient``/``class_id`` metadata.  Both
episode patients must be in ``train_ids``; ``gt`` requires distinct patients and a
positive semantic class, while ``ssl`` permits one patient and class 0.

Evaluation uses a separate manifest declaring ``protocol`` and precomputed query
slices.  Each query slice has exactly three declared supports and a ``query_slice``
metadata field.  Duplicate ``(query_patient, query_slice, class_id)`` entries and
support/query patient overlap are rejected.  Metrics sum TP/FP/FN per patient/organ
before forming volume Dice; there is no test-time adaptation or score-based choice of
ground-truth support.  A checkpoint may be bound by hashing only; it is never loaded.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = [
    "NonFiniteError",
    "bind_checkpoint",
    "checkpoint_binding",
    "evaluate_episodes",
    "state_sha256",
    "train_episode_stream",
]

TRAIN_STAGES = ("gt", "ssl")
EVAL_PROTOCOL = "pmcr-eval-volume-dice-p3-v1"
CHECKPOINT_FORMAT = "pmcr-equation-runner-checkpoint-v1"
SUPPORT_P = 3
_MISSING = object()


class NonFiniteError(RuntimeError):
    """A loss or gradient was non-finite; the optimizer was not stepped."""


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _require_number(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _id_text(value: Any, name: str) -> str:
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"{name} must be scalar, got shape {value.shape}")
        value = value.reshape(()).item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if value is None or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a patient id, got {value!r}")
    text = str(value)
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


def _id_list(value: Any, name: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of patient ids")
    result = [_id_text(item, name) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate patient ids")
    return result


def _support_id_list(value: Any, name: str) -> list[str]:
    array = np.asarray(value)
    if array.ndim == 0:
        return [_id_text(array.reshape(()).item(), name)]
    if array.ndim != 1:
        raise ValueError(f"{name} must be scalar or one-dimensional")
    result = [_id_text(item, name) for item in array.tolist()]
    if len(result) not in (1, SUPPORT_P):
        raise ValueError(f"{name} must name one patient or exactly {SUPPORT_P} supports")
    return result


def _scalar(value: Any, name: str) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{name} must be scalar, got shape {array.shape}")
    return array.reshape(()).item()


def _json_safe(value: Any, name: str) -> Any:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be JSON-serializable with finite values") from error


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_source(episode_manifest: Any) -> tuple[dict[str, Any], str, Path]:
    if isinstance(episode_manifest, Mapping):
        detached = _json_safe(dict(episode_manifest), "episode_manifest")
        if not isinstance(detached, dict):
            raise ValueError("episode_manifest must be a JSON object")
        canonical = json.dumps(
            detached, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return detached, hashlib.sha256(canonical).hexdigest(), Path.cwd()
    if isinstance(episode_manifest, (str, os.PathLike)):
        path = Path(episode_manifest)
        raw = path.read_bytes()
        try:
            manifest = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"episode manifest is not valid JSON: {path}") from error
        if not isinstance(manifest, dict):
            raise ValueError("episode manifest must contain a JSON object")
        return manifest, hashlib.sha256(raw).hexdigest(), path.parent
    raise TypeError("episode_manifest must be a path or a JSON-compatible mapping")


def _split(manifest: Mapping[str, Any], *, required: bool) -> dict[str, Any] | None:
    split = manifest.get("split")
    if split is None and not required:
        return None
    if not isinstance(split, Mapping):
        raise ValueError("manifest.split must be an object")
    if not all(key in split for key in ("train_ids", "query_ids", "support_id")):
        raise ValueError("manifest.split requires train_ids, query_ids and support_id")
    train_ids = _id_list(split["train_ids"], "split.train_ids")
    query_ids = _id_list(split["query_ids"], "split.query_ids")
    support_id = _id_text(split["support_id"], "split.support_id")
    train, query = set(train_ids), set(query_ids)
    if train & query:
        raise ValueError("split.train_ids and split.query_ids must be disjoint")
    if support_id in train or support_id in query:
        raise ValueError("split.support_id must be disjoint from train_ids and query_ids")
    class_roles = None
    if 'train_classes' in split or 'novel_classes' in split:
        from .protocol import validate_class_split
        class_roles = validate_class_split(dict(split), int(manifest.get('num_organs', 4)))
    return {
        "train_ids": train_ids,
        "query_ids": query_ids,
        "support_id": support_id,
        "class_roles": class_roles,
        "train_set": train,
        "query_set": query,
    }


def _entry_path(entry: Any, base: Path) -> tuple[Path, Mapping[str, Any]]:
    if isinstance(entry, Mapping):
        if "path" not in entry:
            raise ValueError("episode object requires a path")
        value = entry["path"]
        overrides = entry
    else:
        value = entry
        overrides = {}
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError("episode path must be a string or path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path, overrides


def _metadata(path: Path, overrides: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    expected_sha = overrides.get('sha256')
    if expected_sha is not None and _sha256_file(path) != expected_sha:
        raise RuntimeError('Episode SHA-256 differs from the frozen manifest')
    with np.load(path, allow_pickle=False) as archive:
        for key in keys:
            if key in overrides and overrides[key] is not None:
                if key in archive.files and not np.array_equal(np.asarray(overrides[key]), archive[key]):
                    raise ValueError(f'Manifest metadata {key} conflicts with the episode archive')
                result[key] = overrides[key]
            elif key in archive.files:
                result[key] = archive[key]
    return result


def _train_episodes(
    manifest: Mapping[str, Any], base: Path, stage: str, split: Mapping[str, Any]
) -> list[dict[str, Any]]:
    episodes = manifest.get("episodes")
    if isinstance(episodes, (str, bytes)) or not isinstance(episodes, Sequence) or not episodes:
        raise ValueError("manifest.episodes must be a non-empty list")
    records = []
    for index, entry in enumerate(episodes):
        path, overrides = _entry_path(entry, base)
        meta = _metadata(
            path, overrides, ("support_patient", "query_patient", "class_id")
        )
        for key in ("support_patient", "query_patient", "class_id"):
            if key not in meta:
                raise ValueError(f"episode {index} lacks metadata {key}")
        support_patient = _id_text(
            _scalar(meta["support_patient"], "support_patient"), "support_patient"
        )
        query_patient = _id_text(
            _scalar(meta["query_patient"], "query_patient"), "query_patient"
        )
        class_id = _require_int(_scalar(meta["class_id"], "class_id"), "class_id", minimum=0)
        if support_patient not in split["train_set"] or query_patient not in split["train_set"]:
            raise ValueError("training support and query patients must both be in train_ids")
        if stage == "gt":
            if support_patient == query_patient:
                raise ValueError("gt training requires distinct support and query patients")
            if class_id <= 0:
                raise ValueError("gt training requires a positive semantic class_id")
            if split['class_roles'] is not None and class_id not in split['class_roles']['train_classes']:
                raise ValueError('GT training episode uses a held-out or undeclared semantic class')
        records.append(
            {
                "path": path,
                "support_patient": support_patient,
                "query_patient": query_patient,
                "class_id": class_id,
            }
        )
    for record in records:
        _read_train_arrays(record["path"])
        record["archive_sha256"] = _sha256_file(record["path"])
    return records


def _assert_episode_unchanged(record: Mapping[str, Any]) -> None:
    if _sha256_file(record["path"]) != record["archive_sha256"]:
        raise RuntimeError(
            f"training episode changed after preflight: {record['path']}"
        )


def _validate_train_config(
    model: Any,
    steps: Any,
    device: Any,
    seed: Any,
    momentum: Any,
    weight_decay: Any,
    max_seconds: Any,
    record_choices: Any,
) -> tuple[int, torch.device, int, float, float, float | None, dict[str, Any]]:
    steps_int = _require_int(steps, "steps", minimum=0)
    seed_int = _require_int(seed, "seed", minimum=0)
    momentum_value = _require_number(momentum, "momentum", minimum=0.0)
    weight_decay_value = _require_number(weight_decay, "weight_decay", minimum=0.0)
    if max_seconds is None:
        max_seconds_value = None
    else:
        max_seconds_value = _require_number(max_seconds, "max_seconds", minimum=0.0)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("model must have at least one trainable parameter")
    if not isinstance(record_choices, Mapping):
        raise TypeError("record_choices must be a JSON-compatible mapping")
    choices = _json_safe(dict(record_choices), "record_choices")
    try:
        torch_device = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid device: {device!r}") from error
    return (
        steps_int,
        torch_device,
        seed_int,
        momentum_value,
        weight_decay_value,
        max_seconds_value,
        choices,
    )


def _read_train_arrays(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in ("support", "query", "mask", "target") if key not in archive.files]
        if missing:
            raise ValueError(f"training episode {path} lacks fields {missing}")
        support = np.asarray(archive["support"])
        query = np.asarray(archive["query"])
        mask = np.asarray(archive["mask"])
        target = np.asarray(archive["target"])
    if support.ndim != 4 or support.shape[:2] != (1, 3):
        raise ValueError(f"support must be [1,3,H,W], got {support.shape}")
    if query.ndim != 4 or query.shape != support.shape:
        raise ValueError(f"query must match support [1,3,H,W], got {query.shape}")
    height, width = support.shape[-2:]
    if mask.shape != (1, height, width) or target.shape != (1, height, width):
        raise ValueError("mask and target must be [1,H,W] matching support")
    if target.dtype.kind not in "iu":
        raise ValueError("target must have an integer dtype")
    for name, array in (("support", support), ("query", query)):
        if array.dtype.kind not in "buif" or not np.isfinite(array).all():
            raise ValueError(f"{name} must contain finite numeric data")
    if mask.dtype.kind not in "buif" or not np.isfinite(mask).all():
        raise ValueError("mask must contain finite numeric data")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("mask must be binary")
    return support, query, mask, target, (int(height), int(width))


def _load_train_tensors(
    path: Path, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
    support, query, mask, target, shape = _read_train_arrays(path)
    support_tensor = torch.as_tensor(support, dtype=torch.float32, device=device)
    query_tensor = torch.as_tensor(query, dtype=torch.float32, device=device)
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=device)
    target_tensor = torch.as_tensor(target, dtype=torch.long, device=device)
    return support_tensor, query_tensor, mask_tensor, target_tensor, shape


def _loss_total(result: Any, device: torch.device) -> tuple[torch.Tensor, dict[str, float | None]]:
    components: dict[str, float | None]
    if isinstance(result, Mapping):
        if "total" not in result:
            raise ValueError("loss_fn mapping must contain 'total'")
        value = result["total"]
        components = {
            key: _optional_float(result.get(key)) for key in ("segmentation", "pcm", "dice")
        }
    else:
        value = result
        components = {"segmentation": None, "pcm": None, "dice": None}
    total = value if torch.is_tensor(value) else torch.as_tensor(value, device=device)
    if total.numel() != 1:
        raise ValueError("loss total must be scalar")
    total = total.reshape(())
    if not torch.is_floating_point(total):
        raise ValueError("loss total must be floating point")
    if not bool(torch.isfinite(total).all()):
        raise NonFiniteError("loss is non-finite before backward")
    return total, components


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError("loss component must be scalar")
        value = value.detach().cpu().item()
    result = float(value)
    if not math.isfinite(result):
        raise NonFiniteError("loss component is non-finite")
    return result


def _check_gradients(model: Any) -> None:
    seen = False
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        seen = True
        if not bool(torch.isfinite(parameter.grad).all()):
            raise NonFiniteError(f"gradient for {name} is non-finite")
    if not seen:
        raise RuntimeError("no parameter gradients were produced")


def _call_execution_guard(guard: Any, stage: str, step: int) -> None:
    if guard is not None:
        guard(stage, step)


def _update_bank_if_enabled(model: Any, stage: str) -> bool:
    if stage != "gt":
        return False
    explicit = getattr(model, "bank_update_enabled", _MISSING)
    if explicit is not _MISSING:
        if not isinstance(explicit, (bool, np.bool_)):
            raise TypeError("model.bank_update_enabled must be boolean")
        if not bool(explicit):
            return False
        update_bank = getattr(model, "update_bank", None)
        if not callable(update_bank):
            raise RuntimeError("bank_update_enabled is true but update_bank is missing")
        update_bank()
        return True
    update_bank = getattr(model, "update_bank", None)
    if callable(update_bank):
        update_bank()
        return True
    return False


def _write_json(path: Path, payload: Mapping[str, Any], *, exclusive: bool = True) -> None:
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _checkpoint_binding(checkpoint: str | os.PathLike[str], metadata: Any) -> dict[str, Any]:
    path = Path(checkpoint)
    digest = _sha256_file(path)
    if metadata is None:
        metadata_dict: dict[str, Any] = {}
    elif isinstance(metadata, Mapping):
        metadata_dict = _json_safe(dict(metadata), "checkpoint metadata")
    else:
        raise TypeError("checkpoint metadata must be a mapping or None")
    recorded = metadata_dict.get("checkpoint_sha256", metadata_dict.get("sha256"))
    if recorded is not None and str(recorded) != digest:
        raise ValueError("checkpoint sha256 does not match the supplied metadata")
    return {"path": str(path), "sha256": digest, "metadata": metadata_dict}


def checkpoint_binding(checkpoint: str | os.PathLike[str], metadata: Any = None) -> dict[str, Any]:
    """Hash a checkpoint and optionally verify caller-supplied sha256 metadata.

    The checkpoint is not opened by Torch and no checkpoint factory is constructed.
    """
    return _checkpoint_binding(checkpoint, metadata)


bind_checkpoint = checkpoint_binding


def state_sha256(model: Any) -> str:
    """Stable sha256 over sorted named parameters and buffers (no model loading)."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        value = state[name]
        if not torch.is_tensor(value):
            raise TypeError(f"state entry {name!r} is not a tensor")
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _save_checkpoint(path: Path, payload: Mapping[str, Any]) -> str:
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save(dict(payload), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()
        raise
    try:
        directory = os.open(path.parent, os.O_RDONLY)
    except OSError:
        directory = None
    if directory is not None:
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    return _sha256_file(path)


def _numpy_rng_payload() -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "name": str(name),
        "keys": np.asarray(keys).tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": _numpy_rng_payload(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = list(torch.cuda.get_rng_state_all())
    if device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            state["torch_xpu"] = list(xpu.get_rng_state_all())
    return state


def train_episode_stream(
    model: Any,
    loss_fn: Any,
    episode_manifest: Any,
    output: str | os.PathLike[str],
    *,
    steps: int,
    device: str | torch.device,
    seed: int,
    momentum: float,
    weight_decay: float,
    max_seconds: float | None,
    record_choices: Mapping[str, Any],
    execution_guard: Any = None,
) -> dict[str, Any]:
    """Train one SGD episode stream with fixed batch/lr and exclusive evidence files.

    ``loss_fn(outputs, target)`` may return a scalar tensor or a mapping whose
    ``total`` key is the backward scalar.  Model outputs are passed through unchanged.
    ``execution_guard(stage, step)`` is optional; it is called before ``model.train()``,
    before each episode load, before ``optimizer.step()``, and immediately after the
    optimizer-step counter increments.  A guard failure aborts without retry and
    preserves the counts and failed-model checkpoint.
    """
    (
        steps_requested,
        torch_device,
        seed_int,
        momentum_value,
        weight_decay_value,
        max_seconds_value,
        choices,
    ) = _validate_train_config(
        model, steps, device, seed, momentum, weight_decay, max_seconds, record_choices
    )
    output_path = Path(output)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to reuse output directory {output_path}")
    manifest, manifest_sha, base = _manifest_source(episode_manifest)
    stage = manifest.get("stage")
    if stage not in TRAIN_STAGES:
        raise ValueError(f"manifest.stage must be one of {TRAIN_STAGES}, got {stage!r}")
    split = _split(manifest, required=True)
    assert split is not None
    records = _train_episodes(manifest, base, stage, split)
    if steps_requested > len(records) and manifest.get('repeat_episodes') is not True:
        raise ValueError('Requested steps exceed the frozen episode stream; declare repeat_episodes=true explicitly or supply all episodes')
    if not callable(loss_fn):
        raise TypeError("loss_fn must be callable")
    if execution_guard is not None and not callable(execution_guard):
        raise TypeError("execution_guard must be callable or None")

    try:
        output_path.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(f"refusing to reuse output directory {output_path}") from None

    counts = {"steps_completed": 0, "samples": 0, "optimizer_steps": 0, "bank_updates": 0}
    try:
        _write_json(
            output_path / "recipe.json",
            {
                "schema": "pmcr-equation-runner-recipe-v1",
                "stage": stage,
                "manifest_sha256": manifest_sha,
                "episode_paths": [str(record["path"]) for record in records],
                "episode_archives": [{'path': str(record['path']), 'sha256': record['archive_sha256']} for record in records],
                "repeat_episodes": manifest.get('repeat_episodes') is True,
                "choices": choices,
                "config": {
                    "steps": steps_requested,
                    "batch_size": 1,
                    "learning_rate": 0.001,
                    "momentum": momentum_value,
                    "weight_decay": weight_decay_value,
                    "step_size": 1000,
                    "gamma": 0.95,
                    "seed": seed_int,
                    "device": str(torch_device),
                    "max_seconds": max_seconds_value,
                },
            },
        )
        _write_json(output_path / 'episode-manifest.json', manifest)
        random.seed(seed_int)
        np.random.seed(seed_int)
        torch.manual_seed(seed_int)
        if torch_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

        _call_execution_guard(execution_guard, stage, 0)
        model.train()
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.001,
            momentum=momentum_value,
            weight_decay=weight_decay_value,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
        started = time.monotonic()
        stopped_reason = "steps"
        with (output_path / "steps.jsonl").open("x", encoding="utf-8") as stream:
            for step_index in range(steps_requested):
                if (
                    max_seconds_value is not None
                    and time.monotonic() - started >= max_seconds_value
                ):
                    stopped_reason = "max_seconds"
                    break
                record = records[step_index % len(records)]
                _assert_episode_unchanged(record)
                _call_execution_guard(execution_guard, stage, step_index)
                support, query, mask, target, _ = _load_train_tensors(
                    record["path"], torch_device
                )
                _assert_episode_unchanged(record)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(
                    support, query, mask, class_id=int(record["class_id"])
                )
                if not isinstance(outputs, Mapping) or "logits" not in outputs:
                    raise ValueError("model must return a mapping containing logits")
                total, components = _loss_total(loss_fn(outputs, target), torch_device)
                total.backward()
                _check_gradients(model)
                _call_execution_guard(execution_guard, stage, step_index)
                optimizer.step()
                counts["optimizer_steps"] += 1
                _call_execution_guard(execution_guard, stage, step_index)
                for name, parameter in model.named_parameters():
                    if not bool(torch.isfinite(parameter).all()):
                        raise NonFiniteError(f'parameter {name} became non-finite after optimizer.step()')
                if _update_bank_if_enabled(model, stage):
                    counts["bank_updates"] += 1
                scheduler.step()
                counts["steps_completed"] += 1
                counts["samples"] += 1
                elapsed = time.monotonic() - started
                row = {
                    "step": counts["steps_completed"],
                    "steps_completed": counts["steps_completed"],
                    "samples": counts["samples"],
                    "optimizer_steps": counts["optimizer_steps"],
                    "bank_updates": counts["bank_updates"],
                    "loss": float(total.detach().cpu().item()),
                    "segmentation": components["segmentation"],
                    "pcm": components["pcm"],
                    "dice": components["dice"],
                    "class_id": int(record["class_id"]),
                    "support_patient": record["support_patient"],
                    "query_patient": record["query_patient"],
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                    "elapsed_seconds": float(elapsed),
                }
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

        checkpoint_path = output_path / "checkpoint.pt"
        checkpoint_payload = {
            "format": CHECKPOINT_FORMAT,
            "stage": stage,
            "step": counts["steps_completed"],
            "manifest_sha256": manifest_sha,
            "choices": choices,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": _rng_state(torch_device),
        }
        export_upstream = getattr(model, "export_upstream_state", None)
        if callable(export_upstream):
            checkpoint_payload["upstream_model"] = export_upstream()
        checkpoint_sha = _save_checkpoint(checkpoint_path, checkpoint_payload)
        report = {
            "status": "completed" if stopped_reason == "steps" else "max_seconds",
            "stopped_reason": stopped_reason,
            "steps_requested": steps_requested,
            "steps_completed": counts["steps_completed"],
            "samples": counts["samples"],
            "optimizer_steps": counts["optimizer_steps"],
            "bank_updates": counts["bank_updates"],
            "episodes": len(records),
            "stage": stage,
            "device": str(torch_device),
            "manifest_sha256": manifest_sha,
            "choices": choices,
            "output": str(output_path),
            "summary": str(output_path / "summary.json"),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha,
            "elapsed_seconds": float(time.monotonic() - started),
        }
        _write_json(output_path / "summary.json", report)
        return report
    except BaseException as error:
        failure = {
            "status": "failed",
            "steps_requested": steps_requested,
            "steps_completed": counts["steps_completed"],
            "samples": counts["samples"],
            "optimizer_steps": counts["optimizer_steps"],
            "bank_updates": counts["bank_updates"],
            "manifest_sha256": manifest_sha,
            "stage": stage,
            "error": {"type": type(error).__name__, "message": str(error)},
        }
        try:
            failed_path = output_path / 'failed-model.pt'
            failure['failed_model_sha256'] = _save_checkpoint(failed_path, {
                'format': 'pmcr-equation-failed-state-v1', 'model': model.state_dict(),
                'counts': dict(counts), 'choices': choices, 'manifest_sha256': manifest_sha,
                'rng': _rng_state(torch_device), 'resume_supported': False,
            })
            failure['failed_model'] = str(failed_path)
        except Exception as preservation_error:
            failure['state_preservation_error'] = str(preservation_error)
        with contextlib.suppress(OSError):
            _write_json(output_path / "failure.json", failure)
        raise


def _eval_descriptor(entry: Any, base: Path) -> dict[str, Any]:
    if isinstance(entry, Mapping):
        overrides = entry
        if "query_path" in entry:
            query_path = Path(entry["query_path"]).expanduser()
            if not query_path.is_absolute():
                query_path = base / query_path
            support_paths = entry.get("support_paths")
            if support_paths is not None:
                if (
                    isinstance(support_paths, (str, bytes))
                    or not isinstance(support_paths, Sequence)
                    or len(support_paths) != SUPPORT_P
                ):
                    raise ValueError(f"support_paths must list exactly {SUPPORT_P} paths")
                paths = []
                for value in support_paths:
                    path = Path(value).expanduser()
                    if not path.is_absolute():
                        path = base / path
                    paths.append(path)
                return {
                    "query_path": query_path,
                    "support_paths": paths,
                    "support_path": None,
                    "overrides": overrides,
                }
            support_path = entry.get("support_path")
            if support_path is None:
                raise ValueError("query_path requires support_paths or support_path")
            path = Path(support_path).expanduser()
            if not path.is_absolute():
                path = base / path
            return {
                "query_path": query_path,
                "support_paths": None,
                "support_path": path,
                "overrides": overrides,
            }
        path, nested = _entry_path(entry, base)
        return {
            "query_path": path,
            "support_paths": None,
            "support_path": None,
            "overrides": nested,
        }
    path, overrides = _entry_path(entry, base)
    return {
        "query_path": path,
        "support_paths": None,
        "support_path": None,
        "overrides": overrides,
    }


def _eval_metadata(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    query_path = descriptor["query_path"]
    overrides = descriptor["overrides"]
    query_meta = _metadata(
        query_path, overrides, ("query_patient", "query_slice", "query_part", "class_id")
    )
    for key in ("query_patient", "query_slice", "query_part", "class_id"):
        if key not in query_meta:
            raise ValueError(f"evaluation episode lacks metadata {key}")
    if descriptor["support_paths"] is not None:
        support_ids = []
        for path in descriptor["support_paths"]:
            support_meta = _metadata(path, overrides, ("support_patient",))
            if "support_patient" not in support_meta:
                raise ValueError("evaluation support lacks support_patient")
            support_ids.append(
                _id_text(_scalar(support_meta["support_patient"], "support_patient"),
                         "support_patient")
            )
    else:
        support_meta = _metadata(
            descriptor["support_path"] or query_path,
            overrides,
            ("support_patient", "support_patients"),
        )
        value = support_meta.get("support_patients", support_meta.get("support_patient"))
        if value is None:
            raise ValueError("evaluation episode lacks support_patient")
        support_ids = _support_id_list(value, "support_patient")
    query_part = _require_int(
        _scalar(query_meta["query_part"], "query_part"), "query_part", minimum=0
    )
    if query_part >= SUPPORT_P:
        raise ValueError(f"query_part must be in 0..{SUPPORT_P - 1}, got {query_part}")
    return {
        "query_patient": _id_text(
            _scalar(query_meta["query_patient"], "query_patient"), "query_patient"
        ),
        "query_slice": _require_int(
            _scalar(query_meta["query_slice"], "query_slice"), "query_slice", minimum=0
        ),
        "query_part": query_part,
        "class_id": _require_int(
            _scalar(query_meta["class_id"], "class_id"), "class_id", minimum=1
        ),
        "support_patients": support_ids,
    }


def _eval_paths(record: Mapping[str, Any]) -> list[Path]:
    paths = [Path(record["query_path"])]
    if record["support_paths"] is not None:
        paths.extend(Path(path) for path in record["support_paths"])
    elif record["support_path"] is not None:
        paths.append(Path(record["support_path"]))
    unique = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique


def _eval_hashes(record: Mapping[str, Any]) -> dict[str, str]:
    return {str(path): _sha256_file(path) for path in _eval_paths(record)}


def _assert_eval_unchanged(record: Mapping[str, Any]) -> None:
    if _eval_hashes(record) != record["archive_sha256"]:
        raise RuntimeError("evaluation archive changed after preflight")


def _eval_records(
    manifest: Mapping[str, Any], base: Path, split: Mapping[str, Any]
) -> list[dict[str, Any]]:
    episodes = manifest.get("episodes")
    if isinstance(episodes, (str, bytes)) or not isinstance(episodes, Sequence) or not episodes:
        raise ValueError("manifest.episodes must be a non-empty list")
    records = []
    seen = set()
    for index, entry in enumerate(episodes):
        descriptor = _eval_descriptor(entry, base)
        meta = _eval_metadata(descriptor)
        if meta["query_patient"] not in split["query_set"]:
            raise ValueError(
                f"evaluation query patient {meta['query_patient']!r} is not in split.query_ids"
            )
        for support_patient in meta["support_patients"]:
            if support_patient != split["support_id"]:
                raise ValueError(
                    f"evaluation support patient {support_patient!r} is not split.support_id"
                )
        if split is not None and split['class_roles'] is not None and meta['class_id'] not in split['class_roles']['novel_classes']:
            raise ValueError('Evaluation episode class is not a declared novel class')
        if meta["query_patient"] in meta["support_patients"]:
            raise ValueError("evaluation support and query patients must not overlap")
        key = (meta["query_patient"], meta["query_slice"], meta["class_id"])
        if key in seen:
            raise ValueError(
                "duplicate evaluation patient/slice/class entry: "
                f"{meta['query_patient']}/{meta['query_slice']}/{meta['class_id']}"
            )
        seen.add(key)
        records.append({**descriptor, **meta, "index": index})
    for record in records:
        before = _eval_hashes(record)
        _load_eval_arrays(record)
        after = _eval_hashes(record)
        if before != after:
            raise RuntimeError("evaluation archive changed during preflight")
        record["archive_sha256"] = after
    sampled = {record["query_patient"] for record in records}
    if sampled != split["query_set"]:
        missing = split["query_set"] - sampled
        extra = sampled - split["query_set"]
        raise ValueError(
            "evaluation manifest query roles must exactly match split.query_ids; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return records


def _load_eval_arrays(record: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    query_path = record["query_path"]
    if record["support_paths"] is not None:
        with np.load(query_path, allow_pickle=False) as archive:
            if "query" not in archive.files or "target" not in archive.files:
                raise ValueError("evaluation query archive requires query and target")
            query = np.asarray(archive["query"])
            target = np.asarray(archive["target"])
        supports = []
        masks = []
        for path in record["support_paths"]:
            with np.load(path, allow_pickle=False) as archive:
                if "support" not in archive.files or "mask" not in archive.files:
                    raise ValueError("evaluation support archive requires support and mask")
                supports.append(np.asarray(archive["support"]))
                masks.append(np.asarray(archive["mask"]))
        support = np.concatenate(supports, axis=0)
        mask = np.concatenate(masks, axis=0)
    elif record["support_path"] is not None:
        with np.load(query_path, allow_pickle=False) as archive:
            if "query" not in archive.files or "target" not in archive.files:
                raise ValueError("evaluation query archive requires query and target")
            query = np.asarray(archive["query"])
            target = np.asarray(archive["target"])
        with np.load(record["support_path"], allow_pickle=False) as archive:
            if "support" not in archive.files or "mask" not in archive.files:
                raise ValueError("evaluation support archive requires support and mask")
            support = np.asarray(archive["support"])
            mask = np.asarray(archive["mask"])
    else:
        with np.load(query_path, allow_pickle=False) as archive:
            missing = [key for key in ("support", "query", "mask", "target") if key not in archive.files]
            if missing:
                raise ValueError(f"evaluation archive lacks fields {missing}")
            support = np.asarray(archive["support"])
            query = np.asarray(archive["query"])
            mask = np.asarray(archive["mask"])
            target = np.asarray(archive["target"])
    if support.ndim != 4 or support.shape[:2] != (SUPPORT_P, 3):
        raise ValueError(f"evaluation support must be [{SUPPORT_P},3,H,W], got {support.shape}")
    if query.ndim != 4 or query.shape[:2] != (1, 3):
        raise ValueError(f"evaluation query must be [1,3,H,W], got {query.shape}")
    height, width = support.shape[-2:]
    if query.shape[-2:] != (height, width):
        raise ValueError("evaluation support and query spatial shapes must match")
    if mask.shape != (SUPPORT_P, height, width):
        raise ValueError(f"evaluation mask must be [{SUPPORT_P},H,W]")
    if target.shape != (1, height, width):
        raise ValueError("evaluation target must be [1,H,W]")
    if target.dtype.kind not in "iu":
        raise ValueError("evaluation target must have an integer dtype")
    if not np.isin(target, (0, 1)).all():
        raise ValueError('Evaluation targets must be explicit binary episode labels; convert semantic maps before packing')
    for name, array in (("support", support), ("query", query)):
        if array.dtype.kind not in "buif" or not np.isfinite(array).all():
            raise ValueError(f"{name} must contain finite numeric data")
    if mask.dtype.kind not in "buif" or not np.isfinite(mask).all():
        raise ValueError("evaluation mask must contain finite numeric data")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("evaluation mask must be binary")
    return support, query, mask, target


def _prediction(logits: Any, height: int, width: int) -> np.ndarray:
    if not torch.is_tensor(logits):
        raise ValueError("model logits must be a tensor")
    if logits.ndim == 4:
        if logits.shape[0] != 1 or logits.shape[-2:] != (height, width):
            raise ValueError("model logits must match the query spatial shape")
        if logits.shape[1] >= 2:
            result = logits.argmax(dim=1)[0]
        elif logits.shape[1] == 1:
            result = logits[0, 0] > 0
        else:
            raise ValueError("model logits must have at least one channel")
    elif logits.ndim == 3:
        if logits.shape != (1, height, width):
            raise ValueError("model logits must match the query spatial shape")
        result = logits[0] > 0
    else:
        raise ValueError("model logits must be [1,C,H,W] or [1,H,W]")
    return result.detach().cpu().numpy().astype(bool)


def _truth(target: np.ndarray, class_id: int) -> np.ndarray:
    # Semantic organ identity belongs to metadata, never inferred from labels.
    del class_id
    return target.reshape(target.shape[-2:]) == 1


def evaluate_episodes(
    model: Any,
    episode_manifest: Any,
    *,
    device: str | torch.device = "cpu",
    protocol: str | None = None,
    checkpoint: str | os.PathLike[str] | None = None,
    checkpoint_metadata: Mapping[str, Any] | None = None,
    expected_state_sha256: str | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score precomputed query slices with three declared supports and no adaptation.

    The model is called with tensor inputs and is not loaded from a checkpoint.
    Volume Dice is accumulated from summed TP/FP/FN counts per patient/organ.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    try:
        torch_device = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid device: {device!r}") from error
    manifest, manifest_sha, base = _manifest_source(episode_manifest)
    declared = manifest.get("protocol")
    if declared is not None and declared != EVAL_PROTOCOL:
        raise ValueError(f"evaluation protocol must be {EVAL_PROTOCOL!r}, got {declared!r}")
    if protocol is not None and protocol != EVAL_PROTOCOL:
        raise ValueError(f"evaluation protocol must be {EVAL_PROTOCOL!r}, got {protocol!r}")
    protocol_name = EVAL_PROTOCOL
    split = _split(manifest, required=True)
    assert split is not None
    records = _eval_records(manifest, base, split)
    if expected_state_sha256 is not None and not isinstance(expected_state_sha256, str):
        raise TypeError("expected_state_sha256 must be a string or None")

    checkpoint_info = None
    if checkpoint is not None:
        checkpoint_info = checkpoint_binding(checkpoint, checkpoint_metadata)
        if checkpoint_metadata is not None:
            recorded_manifest = checkpoint_metadata.get("manifest_sha256")
            if recorded_manifest is not None and str(recorded_manifest) != manifest_sha:
                raise ValueError("checkpoint metadata manifest_sha256 does not match manifest")

    forward_kwargs = _json_safe(dict(model_kwargs or {}), 'evaluation model kwargs')
    if 'class_id' in forward_kwargs:
        raise ValueError('Evaluation model kwargs may not override semantic class_id')
    before = state_sha256(model)
    if expected_state_sha256 is not None and before != expected_state_sha256:
        raise ValueError("model state sha256 does not match expected_state_sha256")
    model.eval()
    accumulators: dict[tuple[str, int], dict[str, Any]] = {}
    with torch.no_grad():
        for record in records:
            _assert_eval_unchanged(record)
            support, query, mask, target = _load_eval_arrays(record)
            _assert_eval_unchanged(record)
            part = int(record["query_part"])
            support = support[part:part + 1]
            mask = mask[part:part + 1]
            height, width = target.shape[-2:]
            support_tensor = torch.as_tensor(support, dtype=torch.float32, device=torch_device)
            query_tensor = torch.as_tensor(query, dtype=torch.float32, device=torch_device)
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=torch_device)
            outputs = model(
                support_tensor,
                query_tensor,
                mask_tensor,
                class_id=int(record["class_id"]),
                **forward_kwargs,
            )
            if not isinstance(outputs, Mapping) or "logits" not in outputs:
                raise ValueError("model must return a mapping containing logits")
            predicted = _prediction(outputs["logits"], height, width)
            truth = _truth(target, int(record["class_id"]))
            key = (record["query_patient"], int(record["class_id"]))
            accumulator = accumulators.setdefault(
                key,
                {"patient_id": record["query_patient"], "class_id": int(record["class_id"]),
                 "tp": 0, "fp": 0, "fn": 0, "slices": [], "query_parts": []},
            )
            accumulator["tp"] += int(np.count_nonzero(predicted & truth))
            accumulator["fp"] += int(np.count_nonzero(predicted & ~truth))
            accumulator["fn"] += int(np.count_nonzero(~predicted & truth))
            accumulator["slices"].append(int(record["query_slice"]))
            accumulator["query_parts"].append(part)

    after = state_sha256(model)
    if after != before:
        raise RuntimeError("model parameters or buffers changed during frozen evaluation")
    cases = []
    for key in sorted(accumulators):
        accumulator = accumulators[key]
        tp, fp, fn = accumulator["tp"], accumulator["fp"], accumulator["fn"]
        denominator = 2 * tp + fp + fn
        cases.append(
            {
                **accumulator,
                "dice": 1.0 if denominator == 0 else 2.0 * tp / denominator,
                "slices": sorted(accumulator["slices"]),
                "query_parts": sorted(accumulator["query_parts"]),
            }
        )
    organ_counts: dict[int, list[int]] = {}
    patient_dice: dict[int, list[float]] = {}
    for case in cases:
        patient_dice.setdefault(case["class_id"], []).append(float(case["dice"]))
        counts = organ_counts.setdefault(case["class_id"], [0, 0, 0])
        counts[0] += case["tp"]
        counts[1] += case["fp"]
        counts[2] += case["fn"]
    organ_dice = {
        str(class_id): float(np.mean(patient_dice[class_id]))
        for class_id in sorted(patient_dice)
    }
    pooled_organ_dice = {}
    for class_id in sorted(organ_counts):
        tp, fp, fn = organ_counts[class_id]
        denominator = 2 * tp + fp + fn
        pooled_organ_dice[str(class_id)] = (
            1.0 if denominator == 0 else 2.0 * tp / denominator
        )
    return {
        "protocol": protocol_name,
        "model_forward_kwargs": forward_kwargs,
        "class_roles": None if split is None else split['class_roles'],
        "manifest_sha256": manifest_sha,
        "device": str(torch_device),
        "episodes": len(records),
        "query_slices": len(records),
        "query_parts": [int(record["query_part"]) for record in records],
        "cases": cases,
        "organ_dice": organ_dice,
        "pooled_organ_dice": pooled_organ_dice,
        "volume_dice": float(np.mean([case["dice"] for case in cases])),
        "mean_organ_dice": float(np.mean(list(organ_dice.values()))),
        "tp": sum(case["tp"] for case in cases),
        "fp": sum(case["fp"] for case in cases),
        "fn": sum(case["fn"] for case in cases),
        "frozen_state_sha256": before,
        "checkpoint": checkpoint_info,
        "checkpoint_sha256": None if checkpoint_info is None else checkpoint_info["sha256"],
        "split": {
            "train_ids": split["train_ids"],
            "query_ids": split["query_ids"],
            "support_id": split["support_id"],
        },
    }
