"""Failure-atomic sequential queue for the eight-cell PMCR controlled factorial.

``python -m pmcr.reproduction.factorial --experiment-spec SPEC [--reuse-baseline]``

The queue consumes a JSON experiment specification that fixes one fold, one
novel organ, one seed, one shot, the supervised step budget, and the eight
binary cells of the ``(pcm, crr, dice_loss)`` factorial.  It trains every cell
*in this process* through :func:`pmcr.reproduction.fit.train` and evaluates the
fixed final-step checkpoint through the documented ``evaluate-pmcr`` CLI in a
child process.  It is a state machine, not a framework: cells run in the
specified order, never concurrently, and the queue never resumes, re-selects a
checkpoint by held-out Dice, or changes a recipe or budget.

Safety contract
---------------

* Training is the in-process ``fit.train(PMCRConfig)`` call, so the training
  PID is the queue process and the existing :meth:`PMCRController._sigint_guard`
  owns SIGINT handling.  This module installs **no** signal handler.
* A first SIGINT makes ``fit.train`` finish the current step, snapshot, and
  return ``state == "interrupted"``; the queue stops without advancing.
* ``KeyboardInterrupt`` between phases, in the evaluation child, or escaping a
  snapshot window also stops the queue.  A stop is appended to the journal with
  evidence; an interrupted or unverified cell is never retried automatically.
* Every owned path is checked for symlinks; the journal is created exclusively
  and every record is flushed and ``fsync``-ed; an existing journal is refused.
* Only the explicit ``001`` baseline may pre-exist as completed artifacts and
  only with ``--reuse-baseline``.  Every later cell and every evaluation
  directory must be fresh, and a partially populated directory is refused.
* The accelerator is released with ``gc.collect()`` then
  ``torch.xpu.empty_cache()`` after training, before evaluation.  There is no CPU
  device fallback anywhere.

Independent reconstruction
--------------------------

This module is not an author port.  It reuses the production fit/eval contract
(``fit.train``, ``fit.read_checkpoint``, ``evaluate-pmcr``) and pins the current
method source hashes in the journal so a later stale-recipe run can be detected.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import torch

from . import fit as _fit
from .fit import (
    GRADIENT_CONVENTION,
    PCM_NUMERICS,
    PMCR_CHECKPOINT_FORMAT,
    PMCRConfig,
    read_checkpoint,
)
from .protocol import ORGAN_CLASS_IDS, leave_one_organ_classes, patient_split
from .train import SCHEDULER_RECIPE, _dataset_sha256, _sha256_file

__all__ = [
    "BASELINE_CELL",
    "EXPECTED_CELL_IDS",
    "FACTORS",
    "FINAL_STEP",
    "FLOOR_FREE_BYTES",
    "JOURNAL_NAME",
    "MIN_START_FREE_BYTES",
    "FactorialQueue",
    "QueueStop",
    "build_parser",
    "cell_config",
    "expected_model_recipe",
    "load_experiment_spec",
    "main",
    "sampling_rng_sha256",
]

#: Binary factors addressed in cell-id order: ``pcm``, ``crr``, ``dice_loss``.
FACTORS = ("pcm", "crr", "dice_loss")
#: The pre-existing baseline that ``--reuse-baseline`` may adopt.
BASELINE_CELL = "001"
#: The full factorial, in the mandated execution order.
EXPECTED_CELL_IDS = ("001", "111", "000", "100", "010", "110", "101", "011")
#: Exclusive, append-only queue journal written next to the experiment spec.
JOURNAL_NAME = "queuejournal.jsonl"
MANIFEST_NAME = "manifest.json"
#: Supervised GT steps per cell; the queue requires exactly this many.
FINAL_STEP = 2000
#: Free space required before the queue starts (>= 70 GiB).
MIN_START_FREE_BYTES = 70 * 1024 ** 3
#: Free space required before every later cell/evaluation (floor 10 GiB).
FLOOR_FREE_BYTES = 10 * 1024 ** 3
#: Declared common-spec strings; a mismatch is a stale-recipe refusal.
OPTIMIZER_SPEC = "fresh SGD lr=0.001 momentum=0.9 weight_decay=0.0005"
SCHEDULER_SPEC = "StepLR step_size=1000 gamma=0.95"
EVALUATION_SPEC = "fixed-final-step partition-matched-one-shot P=3 ROI-volume Dice, frozen semantic bank"
#: Required keys of ``spec["common"]``; unknown keys are refused.
COMMON_KEYS = frozenset(
    {
        "processed",
        "ssl_init",
        "ssl_init_sha256",
        "dataset_manifest_sha256",
        "fold",
        "novel_class",
        "setting",
        "seed",
        "device",
        "shots",
        "steps",
        "snapshot_every",
        "log_every",
        "optimizer",
        "scheduler",
        "evaluation",
    }
)
#: Method source files hashed at queue start so a mutated recipe is auditable.
CORE_SOURCE_FILES = (
    "fit.py",
    "ablation_model.py",
    "evaluation.py",
    "episodes.py",
    "augment.py",
    "losses.py",
    "protocol.py",
    "train.py",
    "__main__.py",
    "model.py",
    "pcm.py",
    "crr.py",
    "data.py",
    "factorial.py",
)

TrainFn = Callable[..., dict]
EvalFn = Callable[[Path, Path, PMCRConfig, dict], dict]
FreeFn = Callable[[Path], int]
ReleaseFn = Callable[[str], None]


class QueueStop(RuntimeError):
    """A controlled queue stop: the reason and the evidence are journalled."""

    def __init__(self, reason: str, evidence: dict | None = None):
        super().__init__(str(reason))
        self.reason = str(reason)
        self.evidence = dict(evidence or {})

    def record(self, *, cell: str | None, phase: str | None) -> dict:
        return {
            "phase": "stop",
            "reason": self.reason,
            "cell": cell,
            "at_phase": phase,
            "evidence": self.evidence,
        }


# ---------------------------------------------------------------------------
# spec / configuration helpers
# ---------------------------------------------------------------------------


def load_experiment_spec(path: str | Path) -> dict:
    """Read the experiment specification JSON without interpreting it."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"refusing symlinked experiment spec {path}")
    if not path.is_file():
        raise FileNotFoundError(f"experiment spec not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _cell_flags(cell_id: str) -> tuple[int, int, int, str]:
    """Decode a cell id into ``(pcm, crr, dice_loss, arm)``."""
    text = str(cell_id)
    if not re.fullmatch(r"[01]{3}", text):
        raise ValueError(f"cell id must be three bits, got {cell_id!r}")
    pcm, crr, dice = (int(bit) for bit in text)
    arm = {(0, 0): "baseline", (1, 0): "pcm", (0, 1): "crr", (1, 1): "both"}[(pcm, crr)]
    return pcm, crr, dice, arm


def cell_config(spec: dict, cell_id: str, root: str | Path) -> PMCRConfig:
    """Build the pinned :class:`PMCRConfig` for one factorial cell.

    The initial source, split, budget, seed, device and logging cadence come from
    ``spec["common"]``; only ``arm``/``dice_enabled`` vary with the cell id.  The
    supervised stage starts a fresh optimizer and never resumes.
    """
    common = spec["common"]
    _, _, dice, arm = _cell_flags(cell_id)
    return PMCRConfig(
        processed=str(common["processed"]),
        run_dir=str(Path(root) / f"cell-{cell_id}"),
        ssl_init=str(common["ssl_init"]),
        weights=None,
        fold=int(common["fold"]),
        novel_class=int(common["novel_class"]),
        setting=int(common["setting"]),
        steps=int(common["steps"]),
        seed=int(common["seed"]),
        device=str(common["device"]),
        arm=arm,
        dice_enabled=bool(dice),
        shots=int(common["shots"]),
        resume=None,
        snapshot_every=int(common["snapshot_every"]),
        log_every=int(common["log_every"]),
    )


def expected_model_recipe(config: PMCRConfig) -> dict:
    """Recompute the recipe :meth:`PMCRController._model_recipe` records.

    The eight overridden keys mirror that method; the parent recipe comes from the
    single production source.  A controller recipe change therefore makes reused
    baseline artifacts fail this strict-current check (fail closed).
    """
    recipe = _fit._parent_model_recipe()
    recipe.update(
        {
            "channels": 256,
            "pcm_numerics": PCM_NUMERICS,
            "arm": config.arm,
            "pcm_enabled": config.arm in ("pcm", "both"),
            "crr_enabled": config.arm in ("crr", "both"),
            "dice_enabled": bool(config.dice_enabled),
            "shots": int(config.shots),
        }
    )
    return recipe


def sampling_rng_sha256(payload: dict) -> str:
    """Digest a checkpoint's stored ``sampler_rng`` exactly as fit.py does."""
    return hashlib.sha256(
        json.dumps(payload["sampler_rng"], sort_keys=True).encode("utf-8")
    ).hexdigest()


def _expected_split(spec: dict) -> dict:
    """Reconstruct the exact patient split from the processed manifest alone."""
    processed = Path(spec["common"]["processed"])
    manifest_path = processed / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"processed manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise QueueStop("dataset_manifest_unreadable", {"path": str(manifest_path)}) from error
    split = patient_split(manifest["patient_ids"], int(spec["common"]["fold"]))
    return {
        "train_ids": [str(pid) for pid in split["train_ids"]],
        "query_ids": [str(pid) for pid in split["query_ids"]],
        "support_id": str(split["support_id"]),
    }


def _expected_protocol(config: PMCRConfig, split: dict) -> dict:
    train_classes, test_classes = leave_one_organ_classes(config.novel_class)
    return {
        "fold": int(config.fold),
        "novel_class": int(config.novel_class),
        "setting": int(config.setting_number),
        "train_classes": [int(class_id) for class_id in train_classes],
        "test_classes": [int(class_id) for class_id in test_classes],
        "split": split,
    }


def _free_bytes(path: Path) -> int:
    return int(shutil.disk_usage(str(path)).free)


def _release_accelerator(device: str) -> None:
    """Drop Python garbage then the XPU allocator cache; no CPU fallback."""
    gc.collect()
    if not str(device).lower().startswith("xpu"):
        raise ValueError(f"accelerator release requires an xpu device, got {device!r}")
    torch.xpu.empty_cache()


def _reject_symlinks(path: str | Path) -> None:
    """Refuse ``path`` or any ancestor that is a symlink."""
    current = Path(path)
    while True:
        if current.is_symlink():
            raise QueueStop("symlinked_path", {"path": str(current)})
        parent = current.parent
        if parent == current:
            return
        current = parent


class _Journal:
    """Exclusive, append-only, fsync-ed JSON-lines journal."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        _reject_symlinks(self.path)
        if self.path.exists():
            raise FileExistsError(
                f"refusing to reuse existing queue journal {self.path}; "
                "the queue is not resumable, use a new run root"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self.path, flags, 0o644)
        self._handle = os.fdopen(descriptor, "a", encoding="utf-8")

    def append(self, record: dict) -> None:
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        self._handle.close()


def _eval_command(checkpoint: Path, eval_dir: Path, config: PMCRConfig) -> list[str]:
    """The documented ``evaluate-pmcr`` argv; no undocumented flag is used."""
    return [
        sys.executable,
        "-m",
        "pmcr.reproduction",
        "evaluate-pmcr",
        "--checkpoint",
        str(checkpoint),
        "--processed",
        str(config.processed),
        "--output-dir",
        str(eval_dir),
        "--device",
        str(config.device),
        "--fold",
        str(config.fold),
        "--novel-class",
        str(config.novel_class),
        "--setting",
        str(config.setting_number),
    ]


def _default_eval_runner(checkpoint: Path, eval_dir: Path, config: PMCRConfig, spec: dict) -> dict:
    """Run the evaluation child and return its parsed result JSON."""
    command = _eval_command(checkpoint, eval_dir, config)
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as error:
        raise QueueStop(
            "evaluation_subprocess_failed",
            {"returncode": int(error.returncode), "command": command},
        ) from error
    result_path = eval_dir / f"eval_fold{config.fold}_novel{config.novel_class}.json"
    if result_path.is_symlink() or not result_path.is_file():
        raise QueueStop(
            "evaluation_result_missing", {"path": str(result_path), "command": command}
        )
    try:
        return json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise QueueStop("evaluation_result_unreadable", {"path": str(result_path)}) from error


# ---------------------------------------------------------------------------
# queue
# ---------------------------------------------------------------------------


class FactorialQueue:
    """Sequential, failure-atomic state machine over one experiment spec."""

    def __init__(
        self,
        spec: dict,
        root: str | Path,
        *,
        reuse_baseline: bool = False,
        train: TrainFn | None = None,
        eval_runner: EvalFn | None = None,
        free_bytes: FreeFn | None = None,
        release: ReleaseFn | None = None,
        final_step: int = FINAL_STEP,
        min_start_free: int = MIN_START_FREE_BYTES,
        floor_free: int = FLOOR_FREE_BYTES,
    ):
        self.spec = spec
        self.root = Path(root)
        self.reuse_baseline = bool(reuse_baseline)
        self.train: TrainFn = _fit.train if train is None else train
        self.eval_runner: EvalFn = _default_eval_runner if eval_runner is None else eval_runner
        self.free_bytes: FreeFn = _free_bytes if free_bytes is None else free_bytes
        self.release: ReleaseFn = _release_accelerator if release is None else release
        self.final_step = int(final_step)
        self.min_start_free = int(min_start_free)
        self.floor_free = int(floor_free)
        self.journal: _Journal | None = None
        self._cell: str | None = None
        self._phase: str | None = None
        self._source_hashes: dict[str, str] | None = None

    # -- validation ---------------------------------------------------------

    def _validate_spec(self) -> None:
        spec = self.spec
        if spec.get("kind") != "independent-pmcr-controlled-factorial":
            raise ValueError(f"unexpected experiment kind {spec.get('kind')!r}")
        if spec.get("claim") != "independent-reconstruction-not-author-identical":
            raise ValueError("experiment claim is not the declared independent reconstruction")
        if list(spec.get("factors_in_cell_id_order", [])) != list(FACTORS):
            raise ValueError("factors_in_cell_id_order does not match (pcm, crr, dice_loss)")
        order = list(spec.get("execution_order", []))
        if order != list(EXPECTED_CELL_IDS):
            raise ValueError(
                f"execution_order must be exactly {list(EXPECTED_CELL_IDS)}, got {order!r}"
            )
        if spec.get("initial_baseline_is_one_of_eight") is not True:
            raise ValueError("the baseline must be declared as one of the eight cells")
        primary = spec.get("primary_contrast") or {}
        if primary.get("baseline") != BASELINE_CELL or primary.get("full") != "111":
            raise ValueError("primary_contrast must be baseline 001 vs full 111")
        if spec.get("paper_component_baseline") != "000":
            raise ValueError("paper_component_baseline must be 000")
        common = spec.get("common")
        if not isinstance(common, dict):
            raise ValueError("spec.common must be an object")
        if set(common) != set(COMMON_KEYS):
            missing = sorted(COMMON_KEYS - set(common))
            extra = sorted(set(common) - COMMON_KEYS)
            raise ValueError(f"spec.common keys differ; missing={missing} extra={extra}")
        self._validate_common(common)

    def _validate_common(self, common: dict) -> None:
        for key in ("processed", "ssl_init"):
            if not isinstance(common[key], str) or not common[key]:
                raise ValueError(f"common.{key} must be a non-empty string")
        for key in ("ssl_init_sha256", "dataset_manifest_sha256"):
            value = common[key]
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"common.{key} must be a lowercase sha256 hex digest")
        fold = common["fold"]
        if isinstance(fold, bool) or not isinstance(fold, int) or fold < 0:
            raise ValueError(f"common.fold must be a non-negative int, got {fold!r}")
        if common["novel_class"] not in ORGAN_CLASS_IDS:
            raise ValueError(f"common.novel_class must be one of {ORGAN_CLASS_IDS}")
        if common["setting"] not in (1, 2):
            raise ValueError("common.setting must be 1 or 2")
        if isinstance(common["seed"], bool) or not isinstance(common["seed"], int):
            raise ValueError("common.seed must be an int")
        if str(common["device"]).lower() != "xpu":
            raise ValueError(
                f"common.device must be xpu; no CPU fallback is permitted, got {common['device']!r}"
            )
        if common["shots"] != 1:
            raise ValueError("one-shot evaluation requires common.shots == 1")
        if common["steps"] != self.final_step:
            raise ValueError(
                f"common.steps must be the fixed endpoint {self.final_step}, got {common['steps']!r}"
            )
        snapshot_every = common["snapshot_every"]
        if isinstance(snapshot_every, bool) or not isinstance(snapshot_every, int) or snapshot_every <= 0:
            raise ValueError("common.snapshot_every must be a positive int")
        log_every = common["log_every"]
        if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 0:
            raise ValueError("common.log_every must be a non-negative int")
        if common["optimizer"] != OPTIMIZER_SPEC:
            raise ValueError(f"common.optimizer is not the pinned recipe: {common['optimizer']!r}")
        if common["scheduler"] != SCHEDULER_SPEC:
            raise ValueError(f"common.scheduler is not the pinned recipe: {common['scheduler']!r}")
        if common["evaluation"] != EVALUATION_SPEC:
            raise ValueError("common.evaluation is not the pinned one-shot protocol")

    def _source_hashes_now(self) -> dict[str, str]:
        base = Path(_fit.__file__).parent
        return {
            name: _sha256_file(base / name)
            for name in CORE_SOURCE_FILES
            if (base / name).is_file()
        }

    def _check_sources(self) -> None:
        """Resolve the actual source and processed manifests and verify their hashes."""
        common = self.spec["common"]
        source = Path(common["ssl_init"])
        _reject_symlinks(source)
        if not source.is_file():
            raise FileNotFoundError(f"SSL initial source not found: {source}")
        if _sha256_file(source) != common["ssl_init_sha256"]:
            raise ValueError(f"SSL initial source hash does not match the spec: {source}")
        manifest = Path(common["processed"]) / MANIFEST_NAME
        if not manifest.is_file():
            raise FileNotFoundError(f"processed manifest not found: {manifest}")
        if _sha256_file(manifest) != common["dataset_manifest_sha256"]:
            raise ValueError(f"processed manifest hash does not match the spec: {manifest}")

    def _check_source_hashes_unchanged(self) -> None:
        if self._source_hashes is None:
            return
        current = self._source_hashes_now()
        if current != self._source_hashes:
            changed = sorted(
                name
                for name in set(current) | set(self._source_hashes)
                if current.get(name) != self._source_hashes.get(name)
            )
            raise QueueStop("source_changed_during_queue", {"changed": changed})

    def _check_disk(self, minimum: int, *, phase: str) -> None:
        free = self.free_bytes(self.root)
        if free < minimum:
            raise QueueStop(
                "insufficient_disk",
                {"free_bytes": int(free), "required_bytes": int(minimum), "phase": phase},
            )

    # -- artifact validation ------------------------------------------------

    @staticmethod
    def _config_mismatches(saved: Any, expected: PMCRConfig) -> list[str]:
        if not isinstance(saved, dict):
            return ["config_not_object"]
        wanted = asdict(expected)
        mismatches: list[str] = []
        for key in sorted(set(saved) | set(wanted)):
            if key == "run_dir":
                left = Path(str(saved.get(key, ""))).resolve()
                right = Path(str(wanted.get(key, ""))).resolve()
                if left != right:
                    mismatches.append(f"run_dir:{saved.get(key)!r}!={wanted.get(key)!r}")
                continue
            if saved.get(key) != wanted.get(key):
                mismatches.append(f"{key}:{saved.get(key)!r}!={wanted.get(key)!r}")
        return mismatches

    def _validate_manifest(self, manifest: Any, config: PMCRConfig) -> dict:
        if not isinstance(manifest, dict):
            raise QueueStop("manifest_not_object", {})
        common = self.spec["common"]
        checks = {
            "kind": ("pmcr-gt-reconstruction", manifest.get("kind")),
            "format": (PMCR_CHECKPOINT_FORMAT, manifest.get("format")),
            "state": ("finished", manifest.get("state")),
            "steps_requested": (config.steps, manifest.get("steps_requested")),
            "steps_executed": (self.final_step, manifest.get("steps_executed")),
            "resumed_from_step": (None, manifest.get("resumed_from_step")),
            "device": ("xpu", manifest.get("device")),
            "pcm_numerics": (PCM_NUMERICS, manifest.get("pcm_numerics")),
            "gradient_convention": (GRADIENT_CONVENTION, manifest.get("gradient_convention")),
            "source_sha256": (common["ssl_init_sha256"], manifest.get("source_sha256")),
            "dataset_manifest_sha256": (
                common["dataset_manifest_sha256"],
                manifest.get("dataset_manifest_sha256"),
            ),
        }
        mismatches = [f"{name}:{got!r}!={want!r}" for name, (want, got) in checks.items() if got != want]
        mismatches.extend(self._config_mismatches(manifest.get("config"), config))
        if manifest.get("model_recipe") != expected_model_recipe(config):
            mismatches.append("model_recipe:mismatch")
        expected_protocol = _expected_protocol(config, _expected_split(self.spec))
        if manifest.get("protocol") != expected_protocol:
            mismatches.append("protocol:mismatch")
        properties = manifest.get("device_properties")
        if not isinstance(properties, dict) or properties.get("type") != "xpu":
            mismatches.append("device_properties:not_xpu")
        episode_hash = manifest.get("episode_hash")
        if not isinstance(episode_hash, str) or not episode_hash:
            mismatches.append("episode_hash:missing")
        final_name = f"checkpoint-{self.final_step:08d}.pt"
        if final_name not in (manifest.get("checkpoints") or []):
            mismatches.append(f"checkpoints:missing_{final_name}")
        if manifest.get("elapsed_seconds") is None or manifest.get("steps_per_second") is None:
            mismatches.append("timing:missing")
        if mismatches:
            raise QueueStop("manifest_mismatch", {"mismatches": mismatches})
        return manifest

    def _validate_checkpoint_payload(self, payload: dict, config: PMCRConfig) -> None:
        common = self.spec["common"]
        checks = {
            "format": (PMCR_CHECKPOINT_FORMAT, payload.get("format")),
            "global_step": (self.final_step, payload.get("global_step")),
            "device": ("xpu", payload.get("device")),
            "pcm_numerics": (PCM_NUMERICS, payload.get("pcm_numerics")),
            "gradient_convention": (GRADIENT_CONVENTION, payload.get("gradient_convention")),
            "scheduler_recipe": (SCHEDULER_RECIPE, payload.get("scheduler_recipe")),
            "source_sha256": (common["ssl_init_sha256"], payload.get("source_sha256")),
            "dataset_manifest_sha256": (
                common["dataset_manifest_sha256"],
                payload.get("dataset_manifest_sha256"),
            ),
        }
        mismatches = [f"{name}:{got!r}!={want!r}" for name, (want, got) in checks.items() if got != want]
        mismatches.extend(self._config_mismatches(payload.get("config"), config))
        if payload.get("model_recipe") != expected_model_recipe(config):
            mismatches.append("model_recipe:mismatch")
        expected_protocol = _expected_protocol(config, _expected_split(self.spec))
        if payload.get("protocol") != expected_protocol:
            mismatches.append("protocol:mismatch")
        model = payload.get("model")
        if not isinstance(model, dict) or not model:
            mismatches.append("model:missing")
        episode_hash = payload.get("episode_hash")
        if not isinstance(episode_hash, str) or not episode_hash:
            mismatches.append("episode_hash:missing")
        sampler = payload.get("sampler_rng")
        if not isinstance(sampler, dict):
            mismatches.append("sampler_rng:missing")
        if mismatches:
            raise QueueStop("checkpoint_mismatch", {"mismatches": mismatches})

    def _read_json(self, path: Path) -> Any:
        if path.is_symlink() or not path.is_file():
            raise QueueStop("artifact_missing", {"path": str(path)})
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise QueueStop("artifact_unreadable", {"path": str(path)}) from error

    def _finished_cell_evidence(self, cell: str, config: PMCRConfig) -> dict:
        """Validate one already-completed cell and return its evidence."""
        cell_dir = self.root / f"cell-{cell}"
        manifest = self._validate_manifest(self._read_json(cell_dir / MANIFEST_NAME), config)
        checkpoint = cell_dir / f"checkpoint-{self.final_step:08d}.pt"
        _reject_symlinks(checkpoint)
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise QueueStop("final_checkpoint_missing", {"path": str(checkpoint)})
        payload = read_checkpoint(checkpoint)
        self._validate_checkpoint_payload(payload, config)
        if payload["episode_hash"] != manifest["episode_hash"]:
            raise QueueStop(
                "checkpoint_manifest_episode_hash_mismatch",
                {"checkpoint": payload["episode_hash"], "manifest": manifest["episode_hash"]},
            )
        return {
            "cell": cell,
            "state": "finished",
            "steps_executed": self.final_step,
            "device": "xpu",
            "xpu_hard_executed": True,
            "episode_hash": manifest["episode_hash"],
            "sampler_rng_sha256": sampling_rng_sha256(payload),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha256_file(checkpoint),
            "reused": True,
        }

    def _inspect_eval_dir(self, eval_dir: Path, config: PMCRConfig) -> tuple[str, Any]:
        """Return ``("fresh", None)`` or ``("existing", parsed_result)``."""
        _reject_symlinks(eval_dir)
        if not eval_dir.exists():
            return "fresh", None
        if eval_dir.is_symlink() or not eval_dir.is_dir():
            raise QueueStop("eval_path_not_directory", {"path": str(eval_dir)})
        entries = list(eval_dir.iterdir())
        if not entries:
            return "fresh", None
        result_path = eval_dir / f"eval_fold{config.fold}_novel{config.novel_class}.json"
        if result_path.is_symlink() or not result_path.is_file() or entries != [result_path]:
            raise QueueStop(
                "eval_dir_partial", {"path": str(eval_dir), "entries": [p.name for p in entries]}
            )
        return "existing", self._read_json(result_path)

    def _require_fresh_dir(self, path: Path, cell: str) -> None:
        _reject_symlinks(path)
        if not path.exists():
            return
        if path.is_symlink() or not path.is_dir():
            raise QueueStop("path_not_fresh_directory", {"cell": cell, "path": str(path)})
        if any(path.iterdir()):
            raise QueueStop("path_not_empty", {"cell": cell, "path": str(path)})

    def _preflight(self) -> dict:
        """Read-only check of every owned path before any training starts."""
        result: dict = {"baseline": None, "evals": {}}
        for cell in self.spec["execution_order"]:
            config = cell_config(self.spec, cell, self.root)
            cell_dir = self.root / f"cell-{cell}"
            eval_dir = self.root / f"cell-{cell}-eval"
            _reject_symlinks(cell_dir)
            _reject_symlinks(eval_dir)
            if cell == BASELINE_CELL and self.reuse_baseline:
                evidence = self._finished_cell_evidence(cell, config)
                result["baseline"] = evidence
                status, existing = self._inspect_eval_dir(eval_dir, config)
                if status == "existing":
                    self._validate_eval_result(existing, cell, config, evidence)
                    result["evals"][cell] = existing
                else:
                    self._require_fresh_dir(eval_dir, cell)
            else:
                self._require_fresh_dir(cell_dir, cell)
                status, _existing = self._inspect_eval_dir(eval_dir, config)
                if status == "existing":
                    raise QueueStop(
                        "unexpected_existing_eval", {"cell": cell, "path": str(eval_dir)}
                    )
        return result

    # -- training gate ------------------------------------------------------

    def _gate_summary(self, summary: Any, config: PMCRConfig, cell_dir: Path) -> None:
        if not isinstance(summary, dict):
            raise QueueStop("training_return_not_dict", {"type": type(summary).__name__})
        required = (
            "state",
            "steps_executed",
            "steps_requested",
            "device",
            "xpu_hard_executed",
            "episode_hash",
            "sampler_rng_sha256",
            "source_sha256",
            "run_dir",
            "checkpoints",
        )
        missing = [key for key in required if key not in summary]
        if missing:
            raise QueueStop("training_summary_missing_fields", {"missing": missing})
        common = self.spec["common"]
        if summary["state"] != "finished":
            raise QueueStop("training_not_finished", {"state": summary["state"]})
        if int(summary["steps_executed"]) != self.final_step:
            raise QueueStop("training_step_count", {"steps_executed": summary["steps_executed"]})
        if int(summary["steps_requested"]) != self.final_step:
            raise QueueStop("training_step_request", {"steps_requested": summary["steps_requested"]})
        if str(summary["device"]) != "xpu":
            raise QueueStop("training_device_not_xpu", {"device": summary["device"]})
        if not summary["xpu_hard_executed"]:
            raise QueueStop("training_xpu_not_executed", {"xpu_hard_executed": False})
        if Path(str(summary["run_dir"])).resolve() != cell_dir.resolve():
            raise QueueStop("training_run_dir_mismatch", {"run_dir": summary["run_dir"]})
        if summary["source_sha256"] != common["ssl_init_sha256"]:
            raise QueueStop("training_source_hash_mismatch", {"source_sha256": summary["source_sha256"]})
        episode_hash = summary["episode_hash"]
        sampler = summary["sampler_rng_sha256"]
        if not isinstance(episode_hash, str) or not episode_hash:
            raise QueueStop("training_episode_hash_missing", {})
        if not isinstance(sampler, str) or len(sampler) != 64:
            raise QueueStop("training_sampler_digest_invalid", {"sampler_rng_sha256": sampler})
        final_name = f"checkpoint-{self.final_step:08d}.pt"
        if final_name not in (summary.get("checkpoints") or []):
            raise QueueStop("training_final_checkpoint_not_listed", {"checkpoints": summary.get("checkpoints")})

    def _post_train_gate(self, summary: Any, config: PMCRConfig, cell: str) -> dict:
        cell_dir = self.root / f"cell-{cell}"
        self._gate_summary(summary, config, cell_dir)
        manifest = self._validate_manifest(self._read_json(cell_dir / MANIFEST_NAME), config)
        if manifest["episode_hash"] != summary["episode_hash"]:
            raise QueueStop(
                "manifest_episode_hash_mismatch",
                {"manifest": manifest["episode_hash"], "summary": summary["episode_hash"]},
            )
        checkpoint = cell_dir / f"checkpoint-{self.final_step:08d}.pt"
        _reject_symlinks(checkpoint)
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise QueueStop("final_checkpoint_missing", {"path": str(checkpoint)})
        payload = read_checkpoint(checkpoint)
        self._validate_checkpoint_payload(payload, config)
        sampler = sampling_rng_sha256(payload)
        if sampler != summary["sampler_rng_sha256"]:
            raise QueueStop(
                "sampler_digest_mismatch",
                {"checkpoint": sampler, "summary": summary["sampler_rng_sha256"]},
            )
        if payload["episode_hash"] != manifest["episode_hash"]:
            raise QueueStop(
                "checkpoint_manifest_episode_hash_mismatch",
                {"checkpoint": payload["episode_hash"], "manifest": manifest["episode_hash"]},
            )
        return {
            "cell": cell,
            "state": "finished",
            "steps_executed": self.final_step,
            "device": "xpu",
            "xpu_hard_executed": bool(summary["xpu_hard_executed"]),
            "episode_hash": summary["episode_hash"],
            "sampler_rng_sha256": sampler,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha256_file(checkpoint),
            "reused": False,
        }

    def _train_and_gate(self, cell: str, config: PMCRConfig) -> dict:
        try:
            summary = self.train(config)
        except KeyboardInterrupt:
            raise QueueStop("training_interrupted", {"cell": cell}) from None
        except Exception as error:  # noqa: BLE001 - every failure is a controlled stop
            raise QueueStop("training_failed", {"cell": cell, "error": repr(error)}) from error
        try:
            return self._post_train_gate(summary, config, cell)
        except KeyboardInterrupt:
            raise
        except QueueStop:
            raise
        except Exception as error:  # noqa: BLE001
            raise QueueStop(
                "post_training_gate_failed", {"cell": cell, "error": repr(error)}
            ) from error

    @staticmethod
    def _require_parity(cell: str, evidence: dict, reference: tuple[str, str]) -> None:
        ref_hash, ref_sampler = reference
        if evidence["episode_hash"] != ref_hash or evidence["sampler_rng_sha256"] != ref_sampler:
            raise QueueStop(
                "episode_stream_mismatch",
                {
                    "cell": cell,
                    "reference_episode_hash": ref_hash,
                    "cell_episode_hash": evidence["episode_hash"],
                    "reference_sampler_rng_sha256": ref_sampler,
                    "cell_sampler_rng_sha256": evidence["sampler_rng_sha256"],
                },
            )

    # -- evaluation ---------------------------------------------------------

    def _validate_eval_result(
        self, result: Any, cell: str, config: PMCRConfig, evidence: dict
    ) -> dict:
        if not isinstance(result, dict):
            raise QueueStop("eval_result_not_object", {"cell": cell})
        checks = {
            "checkpoint_sha256": (evidence["checkpoint_sha256"], result.get("checkpoint_sha256")),
            "global_step": (self.final_step, result.get("global_step")),
            "fold": (int(config.fold), result.get("fold")),
            "novel_class": (int(config.novel_class), result.get("novel_class")),
            "group": (None, result.get("group")),
            "support_protocol": ("partition-matched-one-shot", result.get("support_protocol")),
            "reconstruction_claim": ("independent-not-author-code", result.get("reconstruction_claim")),
        }
        mismatches = [f"{name}:{got!r}!={want!r}" for name, (want, got) in checks.items() if got != want]
        checkpoint = Path(str(result.get("checkpoint", ""))).resolve()
        if checkpoint != Path(evidence["checkpoint"]).resolve():
            mismatches.append("checkpoint:path_mismatch")
        if not str(result.get("device", "")).lower().startswith("xpu"):
            mismatches.append("device:not_xpu")
        if result.get("model_recipe") != expected_model_recipe(config):
            mismatches.append("model_recipe:mismatch")
        train_classes, _test_classes = leave_one_organ_classes(config.novel_class)
        if result.get("train_classes") != [int(class_id) for class_id in train_classes]:
            mismatches.append("train_classes:mismatch")
        if result.get("held_out_classes") != [int(config.novel_class)]:
            mismatches.append("held_out_classes:mismatch")
        organ_scores = result.get("organ_scores")
        if not isinstance(organ_scores, dict) or set(organ_scores) != {str(config.novel_class)}:
            mismatches.append("organ_scores:unexpected_classes")
        else:
            score = organ_scores[str(config.novel_class)]
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                mismatches.append("organ_scores:not_finite")
            elif not 0.0 <= float(score) <= 1.0:
                mismatches.append("organ_scores:out_of_range")
        support_slices = result.get("support_slices")
        if not isinstance(support_slices, dict):
            mismatches.append("support_slices:missing")
        else:
            indices = support_slices.get(str(config.novel_class))
            if not isinstance(indices, list) or len(indices) != 3:
                mismatches.append("support_slices:expected_three_partitions")
        if result.get("split") != _expected_split(self.spec):
            mismatches.append("split:mismatch")
        fraction = result.get("roi_volume_dice_fraction")
        if not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)):
            mismatches.append("roi_volume_dice_fraction:not_finite")
        elif not 0.0 <= float(fraction) <= 1.0:
            mismatches.append("roi_volume_dice_fraction:out_of_range")
        cases = result.get("cases")
        if not isinstance(cases, list) or not cases:
            mismatches.append("cases:missing")
        else:
            valid_cases = all(self._case_is_valid(case, int(config.novel_class)) for case in cases)
            if not valid_cases:
                mismatches.append("cases:invalid_record")
            else:
                patients = [case.get("patient_id") for case in cases]
                expected_patients = _expected_split(self.spec)["query_ids"]
                if sorted(patients) != sorted(expected_patients):
                    mismatches.append("cases:query_identity_or_uniqueness_mismatch")
                mean_dice = sum(float(case["dice"]) for case in cases) / len(cases)
                for name, value in (("roi_volume_dice_fraction", fraction),
                                    ("organ_scores", organ_scores.get(str(config.novel_class))
                                     if isinstance(organ_scores, dict) else None)):
                    if not isinstance(value, (int, float)) or not math.isclose(
                        float(value), mean_dice, rel_tol=1e-12, abs_tol=1e-12
                    ):
                        mismatches.append(f"{name}:case_mean_mismatch")
        if mismatches:
            raise QueueStop("evaluation_result_mismatch", {"cell": cell, "mismatches": mismatches})
        return result

    def _artifact_stat_for_step(self, config: PMCRConfig) -> dict:
        cell_dir = Path(config.run_dir)
        stats = {}
        for label, path in (
            ("manifest", cell_dir / MANIFEST_NAME),
            ("checkpoint", cell_dir / f"checkpoint-{self.final_step:08d}.pt"),
        ):
            try:
                info = path.stat()
            except FileNotFoundError:
                stats[label] = None
            else:
                stats[label] = [int(info.st_size), int(info.st_mtime_ns)]
        return stats

    @staticmethod
    def _case_is_valid(case: Any, novel_class: int) -> bool:
        if not isinstance(case, dict) or case.get("class_id") != novel_class:
            return False
        if not isinstance(case.get("patient_id"), str):
            return False
        dice = case.get("dice")
        if not isinstance(dice, (int, float)) or not math.isfinite(float(dice)):
            return False
        if not 0.0 <= float(dice) <= 1.0:
            return False
        for key in ("tp", "fp", "fn"):
            count = case.get(key)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                return False
        denominator = 2 * case["tp"] + case["fp"] + case["fn"]
        expected_dice = 2 * case["tp"] / denominator if denominator else 1.0
        return math.isclose(float(dice), expected_dice, rel_tol=1e-12, abs_tol=1e-12)

    def _run_and_validate_eval(self, cell: str, config: PMCRConfig, evidence: dict) -> dict:
        eval_dir = self.root / f"cell-{cell}-eval"
        _reject_symlinks(eval_dir)
        self._require_fresh_dir(eval_dir, cell)
        self._check_source_hashes_unchanged()
        self._check_sources()
        self._check_checkpoint_unchanged(evidence)
        before = self._artifact_stat_for_step(config)
        try:
            result = self.eval_runner(Path(evidence["checkpoint"]), eval_dir, config, self.spec)
        except KeyboardInterrupt:
            raise QueueStop("evaluation_interrupted", {"cell": cell}) from None
        except QueueStop:
            raise
        except subprocess.CalledProcessError as error:
            raise QueueStop(
                "evaluation_subprocess_failed", {"cell": cell, "returncode": int(error.returncode)}
            ) from error
        except Exception as error:  # noqa: BLE001
            raise QueueStop("evaluation_failed", {"cell": cell, "error": repr(error)}) from error
        self._validate_eval_result(result, cell, config, evidence)
        self._check_source_hashes_unchanged()
        self._check_sources()
        self._check_checkpoint_unchanged(evidence)
        after = self._artifact_stat_for_step(config)
        if before != after:
            raise QueueStop(
                "training_artifacts_changed_during_eval",
                {"cell": cell, "before": before, "after": after},
            )
        return result

    @staticmethod
    def _check_checkpoint_unchanged(evidence: dict) -> None:
        checkpoint = Path(evidence["checkpoint"])
        _reject_symlinks(checkpoint)
        if _sha256_file(checkpoint) != evidence["checkpoint_sha256"]:
            raise QueueStop("checkpoint_changed_after_gate", {"path": str(checkpoint)})

    def _eval_record(self, cell: str, config: PMCRConfig, evidence: dict, result: dict) -> dict:
        return {
            "phase": "eval_done",
            "cell": cell,
            "run_dir": str(config.run_dir),
            "eval_dir": str(self.root / f"cell-{cell}-eval"),
            "checkpoint": evidence["checkpoint"],
            "checkpoint_sha256": evidence["checkpoint_sha256"],
            "global_step": self.final_step,
            "support_protocol": result.get("support_protocol"),
            "roi_volume_dice_fraction": result.get("roi_volume_dice_fraction"),
            "reused": bool(evidence.get("reused", False)),
        }

    # -- run ----------------------------------------------------------------

    def _safe_stop(self, stop: QueueStop) -> None:
        if self.journal is None:
            return
        with suppress(Exception):
            self.journal.append(stop.record(cell=self._cell, phase=self._phase))

    def _execute(self, preflight: dict) -> int:
        if self.journal is None:
            raise QueueStop("journal_not_open", {})
        order = list(self.spec["execution_order"])
        reference: tuple[str, str] | None = None
        completed: list[str] = []

        if self.reuse_baseline:
            baseline = preflight["baseline"]
            if baseline is None:
                raise QueueStop("baseline_not_validated", {})
            reference = (baseline["episode_hash"], baseline["sampler_rng_sha256"])
            config = cell_config(self.spec, BASELINE_CELL, self.root)
            self._cell = BASELINE_CELL
            self._phase = "pending"
            self.journal.append(
                {"phase": "pending", "cell": BASELINE_CELL, "reused": True, "config": asdict(config)}
            )
            self._phase = "train_done"
            self.journal.append(
                {
                    "phase": "train_done",
                    "cell": BASELINE_CELL,
                    "reused": True,
                    "state": "finished",
                    "steps_executed": self.final_step,
                    "device": "xpu",
                    "episode_hash": baseline["episode_hash"],
                    "sampler_rng_sha256": baseline["sampler_rng_sha256"],
                    "checkpoint": baseline["checkpoint"],
                    "checkpoint_sha256": baseline["checkpoint_sha256"],
                }
            )
            self._check_disk(self.floor_free, phase="baseline_eval")
            self._phase = "eval"
            existing = preflight["evals"].get(BASELINE_CELL)
            if existing is not None:
                self._check_source_hashes_unchanged()
                self._check_sources()
                self._check_checkpoint_unchanged(baseline)
                result = self._validate_eval_result(existing, BASELINE_CELL, config, baseline)
            else:
                result = self._run_and_validate_eval(BASELINE_CELL, config, baseline)
            self._phase = "eval_done"
            self.journal.append(self._eval_record(BASELINE_CELL, config, baseline, result))
            completed.append(BASELINE_CELL)

        for cell in order:
            if self.reuse_baseline and cell == BASELINE_CELL:
                continue
            self._cell = cell
            config = cell_config(self.spec, cell, self.root)
            self._check_source_hashes_unchanged()
            self._check_sources()
            self._require_fresh_dir(self.root / f"cell-{cell}", cell)
            self._check_disk(self.floor_free, phase=f"train_{cell}")
            self._phase = "pending"
            self.journal.append(
                {"phase": "pending", "cell": cell, "reused": False, "config": asdict(config)}
            )
            self._phase = "training"
            evidence = self._train_and_gate(cell, config)
            if reference is None:
                reference = (evidence["episode_hash"], evidence["sampler_rng_sha256"])
            else:
                self._require_parity(cell, evidence, reference)
            self.release(config.device)
            self._phase = "train_done"
            self.journal.append(
                {
                    "phase": "train_done",
                    "cell": cell,
                    "reused": False,
                    "state": evidence["state"],
                    "steps_executed": evidence["steps_executed"],
                    "device": evidence["device"],
                    "xpu_hard_executed": evidence["xpu_hard_executed"],
                    "episode_hash": evidence["episode_hash"],
                    "sampler_rng_sha256": evidence["sampler_rng_sha256"],
                    "checkpoint": evidence["checkpoint"],
                    "checkpoint_sha256": evidence["checkpoint_sha256"],
                }
            )
            self._check_disk(self.floor_free, phase=f"eval_{cell}")
            self._phase = "eval"
            result = self._run_and_validate_eval(cell, config, evidence)
            self._phase = "eval_done"
            self.journal.append(self._eval_record(cell, config, evidence, result))
            completed.append(cell)

        if reference is None:
            raise QueueStop("no_cells_executed", {})
        if sorted(completed) != sorted(EXPECTED_CELL_IDS):
            raise QueueStop("incomplete_factorial", {"completed": completed})
        self._check_source_hashes_unchanged()
        self._check_sources()
        self._phase = "stop"
        self.journal.append(
            {
                "phase": "stop",
                "reason": "completed",
                "cells": completed,
                "episode_hash": reference[0],
                "sampler_rng_sha256": reference[1],
            }
        )
        return 0

    def run(self) -> int:
        """Validate, preflight, and execute the queue; raise :class:`QueueStop` to stop."""
        self._validate_spec()
        self._check_sources()
        self._check_disk(self.min_start_free, phase="start")
        preflight = self._preflight()
        journal = _Journal(self.root / JOURNAL_NAME)
        self.journal = journal
        self._source_hashes = self._source_hashes_now()
        try:
            journal.append(
                {
                    "phase": "start",
                    "spec": str(self.spec.get("kind")),
                    "order": list(self.spec["execution_order"]),
                    "reuse_baseline": self.reuse_baseline,
                    "final_step": self.final_step,
                    "source_hashes": self._source_hashes,
                }
            )
            return self._execute(preflight)
        except QueueStop as stop:
            self._safe_stop(stop)
            raise
        except KeyboardInterrupt:
            self._safe_stop(
                QueueStop("keyboard_interrupt", {"cell": self._cell, "phase": self._phase})
            )
            raise
        except BaseException as error:  # noqa: BLE001 - journalled then re-raised
            self._safe_stop(
                QueueStop("unexpected_error", {"error": repr(error), "phase": self._phase})
            )
            raise
        finally:
            journal.close()


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pmcr.reproduction.factorial",
        description="Sequential, failure-atomic queue for the eight-cell PMCR factorial.",
    )
    parser.add_argument(
        "--experiment-spec",
        required=True,
        help="path to the factorial experiment_spec.json",
    )
    parser.add_argument(
        "--reuse-baseline",
        action="store_true",
        help="adopt the completed cell-001 baseline and (if present) its exact evaluation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the queue; return a non-zero status on every stop or error."""
    args = build_parser().parse_args(argv)
    spec_path = Path(args.experiment_spec)
    try:
        spec = load_experiment_spec(spec_path)
        root = spec_path.resolve().parent
        queue = FactorialQueue(spec, root, reuse_baseline=args.reuse_baseline)
        return queue.run()
    except QueueStop as stop:
        print(f"error: queue stopped: {stop.reason}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: queue interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - launched by the parent as a background job
    raise SystemExit(main())
