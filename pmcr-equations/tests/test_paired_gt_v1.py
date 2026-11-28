"""Focused CPU-only tests for the paired PCM-off/PCM-on GT experiment.

No real encoder, model weights, clinical episode array, XPU allocation or
held-out artifact is used.  The tiny models and archives here are synthetic
fixtures.  Tests load the new experiment modules by path so the existing
package/test layout is untouched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

# Preload the shared dependencies used by the paired experiment before the
# sandbox snapshot.  Native SciPy/NumPy extension modules cannot be unloaded
# and imported again in one process, so they must stay outside the temporary
# namespace instead of being deleted by the exact restoration below.
from equation_pmcr import (  # noqa: F401
    cli,
    factory,
    losses,
    protocol,
    registry,
    safety,
)
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "paired-gt-v1"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, EXP / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_experiment_modules():
    """Load the experiment behind a temporary import namespace.

    The production modules import each other by bare name (``import training``,
    ``import plan``).  Expose ``EXP`` and those names only while loading, then
    restore the exact pre-existing ``sys.path`` and ``sys.modules`` mappings so
    that later test modules import their own ``plan``/``preflight`` modules.
    """
    path_before = list(sys.path)
    modules_before = dict(sys.modules)
    try:
        sys.path.insert(0, str(EXP))
        # training._load_path_module() reuses existing entries; force it to
        # load this experiment's siblings rather than a stale module.
        for name in ("paired_gt_adapted_pcm", "paired_gt_precision_policy"):
            sys.modules.pop(name, None)
        return (
            _load("plan", "plan.py"),
            _load("training", "training.py"),
            _load("preflight", "preflight.py"),
            _load("paired_gt_run", "run.py"),
        )
    finally:
        sys.path[:] = path_before
        for name in tuple(sys.modules):
            if name not in modules_before:
                del sys.modules[name]
        sys.modules.update(modules_before)


pg_plan, pg_training, pg_preflight, pg_run = _load_experiment_modules()

COEFFICIENT = pg_plan.CALIBRATION_COEFFICIENT


# --------------------------------------------------------------------------- #
# Synthetic fixtures (CPU only)                                               #
# --------------------------------------------------------------------------- #


class TinyPCM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mb = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.transport = nn.Parameter(torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
        self.register_buffer("reference", torch.tensor([[0.5, 0.6], [0.7, 0.8]]))


class TinyModel(nn.Module):
    def __init__(
        self,
        pcm_enabled: bool = True,
        *,
        bad_raw: bool = False,
        latent_pixels: int = 1,
        connect_encoder_in_adapted: bool = True,
    ) -> None:
        super().__init__()
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = nn.Module()
        self.few_shot_seg.encoder.encoder = nn.Linear(48, 4)
        self.few_shot_seg.cls_unit = nn.Linear(1, 1, bias=False)
        self.bn = nn.BatchNorm1d(4)
        if pcm_enabled:
            self.few_shot_seg.encoder.pcm = TinyPCM()
        self.pcm_enabled = pcm_enabled
        self.bad_raw = bad_raw
        self.latent_pixels = latent_pixels
        self.connect_encoder_in_adapted = connect_encoder_in_adapted
        self.forward_calls = 0

    @property
    def pcm(self):
        return getattr(self.few_shot_seg.encoder, "pcm", None)

    def export_upstream_state(self):
        return {
            "encoder.weight": self.few_shot_seg.encoder.encoder.weight,
            "encoder.bias": self.few_shot_seg.encoder.encoder.bias,
            "cls_unit.weight": self.few_shot_seg.cls_unit.weight,
        }

    def forward(self, support, query, mask, class_id=None):
        self.forward_calls += 1
        height, width = support.shape[-2:]
        z = self.few_shot_seg.encoder.encoder(support.reshape(1, -1))
        z = self.bn(torch.cat([z, z], dim=0))[:1]
        logits = z.view(1, 4, 1, 1).expand(-1, -1, height, width)
        latent = torch.zeros((1, height, width), dtype=torch.bool, device=support.device)
        latent.reshape(-1)[: self.latent_pixels] = True
        pcm_output = None
        loss_be = None
        if self.pcm_enabled:
            pcm = self.pcm
            # The adapted loss must reach both the shared encoder and the PCM
            # head, as the real PCM operands do.
            encoder_term = z.reshape(2, 2) * 0.01 if self.connect_encoder_in_adapted else 0.0
            pcm_mb = pcm.mb + encoder_term
            loss = (pcm_mb - pcm.reference).square().sum()
            if self.bad_raw:
                loss = loss * float("inf")
            pcm_output = {
                "loss_be": loss,
                "mb": pcm_mb,
                "reference": pcm.reference,
                "transport": pcm.transport,
                "encoder_term": encoder_term
                if isinstance(encoder_term, torch.Tensor)
                else torch.zeros_like(pcm.mb),
                "diagnostics": {
                    "transport_loss": pcm.transport,
                    "rank": 1 if self.latent_pixels == 1 else 2,
                    "support_foreground_pixels": self.latent_pixels,
                    "normalizer_name": "squared-score-energy",
                    "svd_fn_name": "live_cpu64_native_svd",
                    "transport_for_loss_name": "transport_identity",
                },
            }
            loss_be = loss
        return {
            "logits": logits,
            "loss_be": loss_be,
            "pcm": pcm_output,
            "features": {"latent_mask": latent},
        }


class FakeGuard:
    def __init__(
        self,
        wall_deadline_utc=None,
        *,
        metrics=None,
        fail_at: str | None = None,
        error: BaseException | None = None,
        max_bytes: int = 4 * 1024**3,
    ) -> None:
        self.wall_deadline_utc = wall_deadline_utc
        self.max_bytes = max_bytes
        self.checks = 0
        self.last_stage = None
        self.last_step = None
        self.last_metrics = metrics or {
            "memory_allocated": 100,
            "memory_reserved": 200,
            "max_memory_allocated": 300,
            "max_memory_reserved": 400,
        }
        self.fail_at = fail_at
        self.error = error or MemoryError("synthetic guard failure")

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        if self.fail_at == stage:
            raise self.error


def _episode_arrays(class_id: int = 1):
    support = np.zeros((1, 3, 4, 4), dtype=np.float32)
    support[0, 0, 0, 0] = 1.0
    query = support.copy()
    mask = np.zeros((1, 4, 4), dtype=np.uint8)
    mask[0, 0, 0] = 1
    target = np.ones((1, 4, 4), dtype=np.int64)
    target[0, 0, 0] = class_id
    return support, query, mask, target


def _write_archive(directory: Path, name: str, *, class_id: int = 1) -> dict:
    support, query, mask, target = _episode_arrays(class_id)
    path = directory / name
    np.savez(
        path,
        support=support,
        query=query,
        mask=mask,
        target=target,
        support_patient=np.array("1"),
        query_patient=np.array("2"),
        class_id=np.array(class_id),
    )
    return {
        "index": 0,
        "path": name,
        "resolved_path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "stage": "gt",
        "class_id": class_id,
        "support_patient": "1",
        "query_patient": "2",
    }


def _write_test_manifest(directory: Path, count: int = 2) -> dict:
    records = []
    for index in range(count):
        binding = _write_archive(directory, f"{index:04d}.npz")
        binding["index"] = index
        records.append(
            {
                "index": index,
                "path": f"{index:04d}.npz",
                "sha256": binding["sha256"],
                "bytes": binding["bytes"],
                "stage": "gt",
                "class_id": 1,
                "support_patient": "1",
                "query_patient": "2",
            }
        )
    episodes = [f"{index:04d}.npz" for index in range(1000)]
    for index in range(count, 1000):
        records.append(
            {
                "index": index,
                "path": f"{index:04d}.npz",
                "sha256": "0" * 64,
                "bytes": 1,
                "stage": "gt",
                "class_id": 1,
                "support_patient": "1",
                "query_patient": "2",
            }
        )
    return {
        "schema": "pmcr-staged-training-episodes-v1",
        "stage": "gt",
        "count": 1000,
        "repeat_episodes": False,
        "num_organs": 4,
        "episodes": episodes,
        "episode_records": records,
        "split": {
            "train_ids": ["1", "2"],
            "query_ids": ["3"],
            "support_id": "4",
            "train_classes": [1, 3, 4],
            "novel_classes": [2],
        },
    }


def _run_loop(
    directory: Path,
    *,
    arm: str,
    steps: int = 2,
    loss_fn=None,
    guard=None,
    bindings=None,
    checkpoint_steps=None,
    output_name: str | None = None,
):
    if bindings is None:
        binding = _write_archive(directory, f"{arm}-0000.npz")
        bindings = [binding] * steps
    elif len(bindings) < steps:
        bindings = list(bindings) * steps
    model = TinyModel(pcm_enabled=arm == "on")
    if loss_fn is None:
        loss_fn = lambda outputs, target: pg_training.combined_loss(
            outputs["logits"],
            target,
            outputs.get("pcm"),
            arm=arm,
            coefficient=COEFFICIENT,
        )
    guard = guard or FakeGuard()
    output = directory / (output_name or f"out-{arm}")
    checkpoint_steps = checkpoint_steps or tuple(range(steps + 1))
    summary = pg_training.run_training_loop(
        model=model,
        loss_fn=loss_fn,
        bindings=bindings,
        output=output,
        arm=arm,
        pcm_enabled=arm == "on",
        steps=steps,
        seed=1234,
        checkpoint_steps=checkpoint_steps,
        guard=guard,
        recipe={"test": "synthetic"},
        protocol_sha256="protocol-sha",
        source_sha256="source-sha",
        manifest={"sha256": "manifest-sha", "canonical_sha256": "manifest-canonical"},
        teacher={"sha256": "teacher-sha"},
        coco={"sha256": "coco-sha"},
        config={"test": True},
        device="cpu",
        require_xpu_rng=False,
        verify_saved_checkpoints=True,
    )
    return summary, model, guard, output


def _write_minimal_arm(
    directory: Path,
    *,
    arm: str,
    steps: int,
    checkpoint_steps,
    pcm_hash: str | None,
) -> None:
    directory.mkdir(parents=True)
    optimizer = {
        "name": "SGD",
        "learning_rate": 0.001,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "author_parameter_names": ["author"],
        "author_parameter_count": 1,
        "pcm_parameter_names": ["pcm"] if arm == "on" else [],
        "pcm_parameter_count": 1 if arm == "on" else 0,
    }
    scheduler = {"step_size": 1000, "gamma": 0.95}
    recipe = {
        "arm": arm,
        "pcm_enabled": arm == "on",
        "crr_enabled": False,
        "dice_enabled": False,
        "augmentation": False,
        "seed": 1234,
        "episode_bindings": [{"index": index} for index in range(steps)],
        "episode_bindings_sha256": "bindings",
        "manifest": {"sha256": "manifest", "canonical_sha256": "canonical"},
        "optimizer": optimizer,
        "scheduler": scheduler,
        "source_sha256": "source",
        "protocol_sha256": "protocol",
        "teacher_state_sha256": "teacher",
        "initial_state": {
            "author_state_sha256": "author",
            "pcm_state_sha256": pcm_hash,
        },
        "precision_policy": None if arm == "off" else {"name": "PrecisionPolicy"},
    }
    (directory / "recipe.json").write_text(json.dumps(recipe))
    (directory / "summary.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "optimizer_steps": steps,
                "bank_updates": 0,
            }
        )
    )
    (directory / "source-integrity.json").write_text(
        json.dumps({"sources_unchanged": True, "upstream_unchanged": True})
    )
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir()
    for value in checkpoint_steps:
        (checkpoints / f"step-{value:04d}.pt").write_bytes(b"dummy")
        (checkpoints / f"step-{value:04d}.json").write_text(
            json.dumps(
                {
                    "arm": arm,
                    "step": value,
                    "pcm_state_sha256": pcm_hash,
                    "checkpoint_sha256": "f" * 64,
                }
            )
        )


# --------------------------------------------------------------------------- #
# Import isolation                                                            #
# --------------------------------------------------------------------------- #


class ImportIsolationTests(unittest.TestCase):
    def test_loading_restores_import_namespace(self):
        path_before = list(sys.path)
        modules_before = dict(sys.modules)

        loaded = _load_experiment_modules()

        self.assertEqual(sys.path, path_before)
        self.assertEqual(set(sys.modules), set(modules_before))
        for name, module in modules_before.items():
            self.assertIs(sys.modules[name], module)
        self.assertIs(loaded[2].training, loaded[1])
        self.assertIs(loaded[3].experiment_plan, loaded[0])

    def test_conflicting_aliases_are_restored(self):
        sentinel = object()
        missing = object()
        names = (
            "plan",
            "training",
            "preflight",
            "paired_gt_run",
            "paired_gt_adapted_pcm",
            "paired_gt_precision_policy",
        )
        previous = {name: sys.modules.get(name, missing) for name in names}
        try:
            for name in names:
                sys.modules[name] = sentinel
            _load_experiment_modules()
            for name in names:
                self.assertIs(sys.modules[name], sentinel)
        finally:
            for name, value in previous.items():
                if value is missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

    def test_loading_failure_still_restores_import_namespace(self):
        path_before = list(sys.path)
        modules_before = dict(sys.modules)
        original_load = _load

        def failing_load(name: str, filename: str):
            if filename == "preflight.py":
                raise RuntimeError("synthetic import failure")
            return original_load(name, filename)

        with (
            unittest.mock.patch.dict(globals(), {"_load": failing_load}),
            self.assertRaises(RuntimeError),
        ):
            _load_experiment_modules()

        self.assertEqual(sys.path, path_before)
        self.assertEqual(set(sys.modules), set(modules_before))
        for name, module in modules_before.items():
            self.assertIs(sys.modules[name], module)


# --------------------------------------------------------------------------- #
# Calibration                                                                 #
# --------------------------------------------------------------------------- #


class CalibrationTests(unittest.TestCase):
    def _rows(self):
        rows = []
        with pg_plan.PROBES_PATH.open("r", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("candidate_id") == pg_plan.CANDIDATE_ID:
                    rows.append(record)
        return rows

    def _write_rows(self, directory: Path, rows) -> tuple[Path, str]:
        path = directory / "probes.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def test_live_calibration_exact_formula_and_six_records(self):
        record = pg_plan.extract_calibration()
        self.assertEqual(record["coefficient"], COEFFICIENT)
        self.assertEqual(len(record["rows"]), 6)
        self.assertEqual([row["sequence"] for row in record["rows"]], list(pg_plan.CANDIDATE_SEQUENCES))
        ratios = [row["segmentation_norm"] / row["adapted_norm"] for row in record["rows"]]
        self.assertEqual(record["median_ratio"], float(__import__("statistics").median(ratios)))
        self.assertEqual(COEFFICIENT, 0.1 * record["median_ratio"])
        self.assertTrue(all(math.isfinite(row["segmentation_norm"]) and row["segmentation_norm"] > 0 for row in record["rows"]))
        self.assertTrue(all(math.isfinite(row["adapted_norm"]) and row["adapted_norm"] > 0 for row in record["rows"]))

    def test_changed_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest = self._write_rows(Path(tmp), self._rows())
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.extract_calibration(path, expected_sha256="0" * 64)
            self.assertEqual(
                pg_plan.extract_calibration(path, expected_sha256=digest)["coefficient"],
                COEFFICIENT,
            )

    def test_missing_duplicate_and_nonfinite_are_rejected(self):
        rows = self._rows()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)

            missing, missing_sha = self._write_rows(directory, rows[:-1])
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.extract_calibration(missing, expected_sha256=missing_sha)

            duplicate, duplicate_sha = self._write_rows(directory, [rows[0], *rows])
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.extract_calibration(duplicate, expected_sha256=duplicate_sha)

            broken = json.loads(json.dumps(rows))
            broken[0]["metrics"]["gradient"]["segmentation_eq15"]["value"] = float("inf")
            nonfinite, nonfinite_sha = self._write_rows(directory, broken)
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.extract_calibration(nonfinite, expected_sha256=nonfinite_sha)


# --------------------------------------------------------------------------- #
# Loss                                                                        #
# --------------------------------------------------------------------------- #


class LossTests(unittest.TestCase):
    def _inputs(self):
        logits = torch.tensor(
            [[[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]], [[0.9, 1.0], [1.1, 1.2]], [[1.3, 1.4], [1.5, 1.6]]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        target = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.long)
        mb = torch.tensor([[0.2, 0.4], [0.6, 0.8]], dtype=torch.float64, requires_grad=True)
        transport = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64, requires_grad=True)
        reference = torch.tensor([[0.3, 0.5], [0.7, 0.9]], dtype=torch.float64)
        pcm = {
            "loss_be": (mb - reference).square().sum(),
            "mb": mb,
            "reference": reference,
            "transport": transport,
            "diagnostics": {"transport_loss": transport},
        }
        return logits, target, pcm

    def test_direct_coefficient_not_half(self):
        logits, target, pcm = self._inputs()
        result = pg_training.combined_loss(
            logits, target, pcm, arm="on", coefficient=COEFFICIENT
        )
        probabilities = logits.softmax(dim=1).permute(0, 2, 3, 1)
        target_onehot = torch.nn.functional.one_hot(target, 4)
        segmentation = -torch.special.xlogy(target_onehot, probabilities).sum() / (2 * 2 * 4)
        adapted = pg_training.adapted_pcm.adapted_pcm_loss(pcm)
        expected = segmentation + COEFFICIENT * adapted
        self.assertTrue(torch.allclose(result["segmentation"], segmentation))
        self.assertTrue(torch.allclose(result["adapted"], adapted))
        self.assertTrue(torch.allclose(result["total"], expected))
        self.assertFalse(torch.allclose(result["total"], segmentation + 0.5 * adapted))
        self.assertEqual(result["coefficient"], COEFFICIENT)

    def test_off_has_only_segmentation(self):
        logits, target, _ = self._inputs()
        result = pg_training.combined_loss(
            logits, target, None, arm="off", coefficient=COEFFICIENT
        )
        self.assertIsNone(result["adapted"])
        self.assertIsNone(result["raw_eq9"])
        self.assertTrue(torch.allclose(result["total"], result["segmentation"]))

    def test_author_binary_two_class_output_is_used(self):
        logits = torch.tensor(
            [[[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        target = torch.tensor([[[0, 1], [0, 1]]], dtype=torch.long)
        mb = torch.tensor([[0.2, 0.4], [0.6, 0.8]], dtype=torch.float64, requires_grad=True)
        transport = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64, requires_grad=True)
        reference = torch.tensor([[0.3, 0.5], [0.7, 0.9]], dtype=torch.float64)
        pcm = {
            "loss_be": (mb - reference).square().sum(),
            "mb": mb,
            "reference": reference,
            "transport": transport,
            "diagnostics": {"transport_loss": transport},
        }
        result = pg_training.combined_loss(
            logits, target, pcm, arm="on", coefficient=COEFFICIENT
        )
        self.assertTrue(torch.isfinite(result["total"]))
        self.assertEqual(result["segmentation"].shape, ())

    def test_raw_eq9_nonfinite_fails_closed_as_wrapper_limit(self):
        logits, target, pcm = self._inputs()
        pcm = dict(pcm)
        pcm["loss_be"] = torch.tensor(float("inf"), dtype=torch.float64)
        with self.assertRaises(pg_training.RawEq9WrapperLimit):
            pg_training.combined_loss(
                logits, target, pcm, arm="on", coefficient=COEFFICIENT
            )


# --------------------------------------------------------------------------- #
# Episode binding, order and held-out exclusion                               #
# --------------------------------------------------------------------------- #


class BindingTests(unittest.TestCase):
    def test_record_hashes_and_order_are_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = _write_test_manifest(directory)
            bindings = pg_plan.bind_episode_records(
                manifest, steps=2, manifest_dir=directory
            )
            self.assertEqual([item["index"] for item in bindings], [0, 1])
            self.assertEqual(
                [item["path"] for item in bindings], ["0000.npz", "0001.npz"]
            )
            pg_plan.verify_archive_files(bindings, base_dir=directory)
            digest = pg_plan.archive_mapping_digest(bindings)
            order = pg_plan.episode_order_digest(bindings)
            self.assertEqual(digest, pg_plan.archive_mapping_digest(list(bindings)))
            self.assertEqual(order, pg_plan.episode_order_digest(list(bindings)))

            path = directory / "0001.npz"
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.verify_archive_files(bindings, base_dir=directory)

            changed = [dict(item) for item in bindings]
            changed[0]["sha256"] = "1" * 64
            self.assertNotEqual(digest, pg_plan.archive_mapping_digest(changed))

    def test_manifest_strings_cannot_bypass_record_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = _write_test_manifest(directory)
            manifest["episodes"][0] = "different-name.npz"
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.bind_episode_records(manifest, steps=1, manifest_dir=directory)
            manifest = _write_test_manifest(directory)
            manifest["episode_records"][0]["sha256"] = "2" * 64
            bindings = pg_plan.bind_episode_records(
                manifest, steps=1, manifest_dir=directory
            )
            self.assertEqual(bindings[0]["sha256"], "2" * 64)
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.verify_archive_files(bindings, base_dir=directory)

    def test_heldout_patients_and_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = _write_test_manifest(directory)
            manifest["episode_records"][0]["support_patient"] = "3"  # query role
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.bind_episode_records(manifest, steps=1, manifest_dir=directory)

            manifest = _write_test_manifest(directory)
            manifest["episodes"][0] = "../episodes-evaluation/0000.npz"
            manifest["episode_records"][0]["path"] = "../episodes-evaluation/0000.npz"
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.bind_episode_records(manifest, steps=1, manifest_dir=directory)

    def test_no_zero_episode_false_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = _write_test_manifest(directory)
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.bind_episode_records(manifest, steps=0, manifest_dir=directory)
            with self.assertRaises(ValueError):
                pg_training.run_training_loop(
                    model=TinyModel(pcm_enabled=False),
                    loss_fn=lambda outputs, target: outputs["logits"].sum(),
                    bindings=[],
                    output=directory / "zero",
                    arm="off",
                    pcm_enabled=False,
                    steps=1,
                    seed=1234,
                    checkpoint_steps=(0, 1),
                    guard=FakeGuard(),
                    recipe={},
                    protocol_sha256="p",
                    source_sha256="s",
                    manifest={},
                    teacher={},
                    coco={},
                    config={},
                    device="cpu",
                )
            self.assertFalse((directory / "zero").exists())


# --------------------------------------------------------------------------- #
# Optimizer/scheduler and preflight restoration                               #
# --------------------------------------------------------------------------- #


class OptimizerPreflightTests(unittest.TestCase):
    def test_optimizer_and_scheduler_contract(self):
        off = TinyModel(pcm_enabled=False)
        on = TinyModel(pcm_enabled=True)
        off_optimizer, off_record = pg_training.make_optimizer(off)
        on_optimizer, on_record = pg_training.make_optimizer(on)
        self.assertEqual(off_record["learning_rate"], 0.001)
        self.assertEqual(off_record["momentum"], 0.9)
        self.assertEqual(off_record["weight_decay"], 0.0005)
        self.assertEqual(off_record["author_parameter_names"], on_record["author_parameter_names"])
        self.assertEqual(off_record["pcm_parameter_names"], [])
        self.assertGreater(on_record["pcm_parameter_count"], 0)
        self.assertEqual(off_optimizer.param_groups[0]["lr"], 0.001)
        self.assertEqual(on_optimizer.param_groups[0]["momentum"], 0.9)
        self.assertEqual(on_optimizer.param_groups[0]["weight_decay"], 0.0005)

        scheduler, scheduler_record = pg_training.make_scheduler(on_optimizer)
        self.assertEqual(scheduler_record, {"name": "StepLR", "step_size": 1000, "gamma": 0.95})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for _ in range(1000):
                scheduler.step()
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 0.001 * 0.95)

    def _preflight_episode(self):
        support = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
        query = support.clone()
        mask = torch.zeros((1, 4, 4), dtype=torch.bool)
        mask[0, 0, 0] = True
        target = torch.ones((1, 4, 4), dtype=torch.long)
        return {
            "index": 54,
            "path": "0054.npz",
            "sha256": "episode-sha",
            "class_id": 1,
            "support_patient": "1",
            "query_patient": "2",
            "support": support,
            "query": query,
            "mask": mask,
            "target": target,
        }

    def test_preflight_restores_model_bn_rng_and_grads(self):
        model = TinyModel()
        model.train()
        model.few_shot_seg.encoder.encoder.weight.grad = torch.ones_like(
            model.few_shot_seg.encoder.encoder.weight
        )
        random.seed(77)
        torch.manual_seed(77)
        state_before = pg_training.full_state_sha256(model)
        rng_before = pg_training.rng_snapshot("cpu")
        grads_before = pg_training.snapshot_grads(model)
        record = pg_preflight.run_preflight_core(
            model,
            self._preflight_episode(),
            guard=FakeGuard(),
            coefficient=COEFFICIENT,
            seed=1234,
        )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["counts"]["optimizer_updates"], 0)
        self.assertEqual(record["counts"]["bank_updates"], 0)
        self.assertEqual(record["counts"]["forwards"], 1)
        self.assertEqual(record["counts"]["autograd_grad_calls"], 2)
        self.assertTrue(record["state"]["model_state_restored"])
        self.assertTrue(record["state"]["training_mode_restored"])
        self.assertTrue(record["state"]["rng_restored"])
        self.assertTrue(record["state"]["grads_restored"])
        self.assertTrue(record["state"]["gradients_untouched_before_restore"])
        self.assertTrue(record["state"]["changed_buffer_entries_before_restore"])
        self.assertEqual(state_before, pg_training.full_state_sha256(model))
        self.assertTrue(pg_training.rng_equal(rng_before, pg_training.rng_snapshot("cpu")))
        self.assertTrue(pg_training.grads_equal(model, grads_before))
        self.assertEqual(record["observed"]["latent_foreground_pixels"], 1)
        self.assertEqual(record["observed"]["rank"], 1)
        self.assertGreater(
            record["adapted_connectivity"]["shared_encoder_connected"], 0
        )
        self.assertGreater(record["adapted_connectivity"]["pcm_head_connected"], 0)
        self.assertIn("all trainable", record["gradients"]["norm_scope"])
        self.assertIn(
            "not the encoder-only calibration", record["gradients"]["norm_scope"]
        )
        self.assertFalse(record["updates"]["optimizer_constructed"])
        self.assertEqual(record["updates"]["optimizer_step_calls"], 0)

    def test_preflight_restores_mixed_module_training_flags(self):
        model = TinyModel()
        model.bn.eval()
        record = pg_preflight.run_preflight_core(
            model,
            self._preflight_episode(),
            guard=FakeGuard(),
            coefficient=COEFFICIENT,
            seed=1234,
        )
        self.assertEqual(record["status"], "completed")
        self.assertTrue(model.training)
        self.assertFalse(model.bn.training)
        self.assertTrue(model.few_shot_seg.encoder.encoder.training)
        self.assertTrue(record["state"]["training_mode_restored"])
        self.assertEqual(record["state"]["training_mode_mismatches"], [])

    def test_preflight_rejects_wrong_latent_episode_and_restores(self):
        model = TinyModel(latent_pixels=2)
        state_before = pg_training.full_state_sha256(model)
        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                model,
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        record = caught.exception.record
        self.assertEqual(record["status"], "failed")
        self.assertTrue(record["state"]["model_state_restored"])
        self.assertTrue(pg_preflight._state_restored(record))
        self.assertTrue(
            pg_preflight._preflight_assertions(record)["state_restored"]
        )
        self.assertEqual(state_before, pg_training.full_state_sha256(model))

    def test_preflight_raw_overflow_is_wrapper_limitation_and_restores(self):
        model = TinyModel(bad_raw=True)
        state_before = pg_training.full_state_sha256(model)
        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                model,
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        record = caught.exception.record
        self.assertEqual(record["classification"], "raw_eq9_wrapper_limit")
        self.assertTrue(record["state"]["model_state_restored"])
        self.assertEqual(state_before, pg_training.full_state_sha256(model))

    def test_preflight_guard_failure_restores_and_does_not_retry(self):
        model = TinyModel()
        state_before = pg_training.full_state_sha256(model)
        guard = FakeGuard(
            fail_at="before_preflight_grad",
            error=pg_training.MemoryStatsError("synthetic missing XPU stats"),
        )
        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                model,
                self._preflight_episode(),
                guard=guard,
                coefficient=COEFFICIENT,
                seed=1234,
            )
        record = caught.exception.record
        self.assertEqual(record["classification"], "guard")
        self.assertTrue(record["state"]["model_state_restored"])
        self.assertTrue(pg_preflight._state_restored(record))
        self.assertTrue(
            pg_preflight._preflight_assertions(record)["state_restored"]
        )
        self.assertEqual(state_before, pg_training.full_state_sha256(model))
        self.assertEqual(model.forward_calls, 1)

    def test_preflight_does_not_construct_optimizer(self):
        model = TinyModel()
        with unittest.mock.patch.object(torch.optim, "SGD", side_effect=AssertionError("SGD created")):
            record = pg_preflight.run_preflight_core(
                model,
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        self.assertEqual(record["counts"]["optimizer_updates"], 0)
        self.assertFalse(record["updates"]["optimizer_constructed"])
        self.assertEqual(record["updates"]["optimizer_step_calls"], 0)
        self.assertIn("structural", record["updates"]["basis"])

    def test_preflight_assertions_track_restoration_not_status(self):
        restored = {
            "status": "failed",
            "state": {key: True for key in pg_preflight.STATE_RESTORE_KEYS},
        }
        unrestored = {
            "status": "completed",
            "state": {key: False for key in pg_preflight.STATE_RESTORE_KEYS},
        }
        self.assertTrue(pg_preflight._preflight_assertions(restored)["state_restored"])
        self.assertFalse(
            pg_preflight._preflight_assertions(unrestored)["state_restored"]
        )
        restored["state"]["restore_errors"] = ["synthetic restore error"]
        self.assertFalse(pg_preflight._preflight_assertions(restored)["state_restored"])

    def test_preflight_fails_closed_when_model_restore_fails(self):
        model = TinyModel()
        with (
            unittest.mock.patch.object(
                model,
                "load_state_dict",
                side_effect=RuntimeError("synthetic restore failure"),
            ),
            self.assertRaises(pg_preflight.PreflightAborted) as caught,
        ):
            pg_preflight.run_preflight_core(
                model,
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        record = caught.exception.record
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["classification"], "state_restore")
        self.assertFalse(record["state"]["model_state_restored"])
        self.assertTrue(record["state"]["restore_failed"])
        self.assertFalse(pg_preflight._state_restored(record))
        self.assertFalse(
            pg_preflight._preflight_assertions(record)["state_restored"]
        )
        self.assertTrue(
            any(
                "model state restore" in item
                for item in record["state"]["restore_errors"]
            )
        )

    def test_preflight_expected_counts_bind_to_episode(self):
        model = TinyModel(latent_pixels=2)
        record = pg_preflight.run_preflight_core(
            model,
            self._preflight_episode(),
            guard=FakeGuard(),
            coefficient=COEFFICIENT,
            seed=1234,
            expected_latent_foreground_pixels=2,
            expected_rank=2,
        )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(
            record["expected"], {"latent_foreground_pixels": 2, "rank": 2}
        )
        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                TinyModel(latent_pixels=2),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
                expected_latent_foreground_pixels=1,
                expected_rank=1,
            )
        mismatch = caught.exception.record
        self.assertEqual(mismatch["status"], "failed")
        self.assertIn("expected 1", mismatch["error"]["message"])
        self.assertTrue(pg_preflight._state_restored(mismatch))

    def test_preflight_adapted_loss_zero_with_live_graph_is_connected(self):
        def zero_connected_adapted(pcm):
            return (
                pcm["mb"].sum() + pcm["diagnostics"]["transport_loss"].sum()
            ) * 0.0

        record = pg_preflight.run_preflight_core(
            TinyModel(),
            self._preflight_episode(),
            guard=FakeGuard(),
            coefficient=COEFFICIENT,
            seed=1234,
            adapted_loss_fn=zero_connected_adapted,
        )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["losses"]["adapted"], 0.0)
        self.assertGreater(
            record["adapted_connectivity"]["shared_encoder_connected"], 0
        )
        self.assertGreater(record["adapted_connectivity"]["pcm_head_connected"], 0)
        self.assertTrue(record["adapted_connectivity"]["zero_gradient_is_allowed"])
        self.assertTrue(record["state"]["model_state_restored"])

    def test_preflight_disconnected_adapted_loss_fails(self):
        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                TinyModel(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
                adapted_loss_fn=lambda pcm: pcm["loss_be"].detach(),
            )
        record = caught.exception.record
        self.assertEqual(record["status"], "failed")
        self.assertIn("autograd graph", record["error"]["message"])
        self.assertTrue(pg_preflight._state_restored(record))

    def test_preflight_adapted_loss_must_reach_encoder_and_pcm_separately(self):
        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                TinyModel(connect_encoder_in_adapted=False),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        record = caught.exception.record
        self.assertEqual(record["status"], "failed")
        self.assertIn("shared-encoder", record["error"]["message"])
        self.assertEqual(
            record["adapted_connectivity"]["shared_encoder_connected"], 0
        )
        self.assertGreater(record["adapted_connectivity"]["pcm_head_connected"], 0)
        self.assertTrue(pg_preflight._state_restored(record))

    def test_preflight_adapted_loss_must_reach_pcm_even_if_encoder_connected(self):
        def encoder_only_adapted(pcm):
            return pcm["encoder_term"].sum() * 0.0

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                TinyModel(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
                adapted_loss_fn=encoder_only_adapted,
            )
        record = caught.exception.record
        self.assertEqual(record["status"], "failed")
        self.assertIn("PCM-head", record["error"]["message"])
        self.assertGreater(
            record["adapted_connectivity"]["shared_encoder_connected"], 0
        )
        self.assertEqual(record["adapted_connectivity"]["pcm_head_connected"], 0)
        self.assertTrue(pg_preflight._state_restored(record))

    def test_preflight_nonfinite_adapted_gradient_fails_independently(self):
        def nonfinite_adapted_gradient(pcm):
            difference = pcm["mb"] - pcm["mb"].detach()
            return torch.sqrt(difference.abs() + 0.0).sum()

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                TinyModel(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
                adapted_loss_fn=nonfinite_adapted_gradient,
            )
        record = caught.exception.record
        self.assertEqual(record["classification"], "nonfinite")
        self.assertIn("adapted gradient", record["error"]["message"])
        self.assertTrue(pg_preflight._state_restored(record))

    def test_preflight_typed_transport_rejection_and_no_message_collision(self):
        class TransportReject(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                raise pg_training.PrecisionPolicyInputError(
                    "synthetic zero marginal", code="zero_marginal"
                )

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                TransportReject(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        self.assertEqual(caught.exception.record["classification"], "transport_input")

        class MessageReject(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                raise ValueError("pcm transport must be finite")

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                MessageReject(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        self.assertNotEqual(
            caught.exception.record["classification"], "raw_eq9_wrapper_limit"
        )
        self.assertEqual(caught.exception.record["classification"], "implementation")

    def test_preflight_domain_rejection_is_distinct_from_implementation(self):
        from equation_pmcr import pcm as equation_pcm

        class DomainReject(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                equation_pcm.validate_unit_mass(torch.tensor([2.0]))
                raise AssertionError("unreachable")

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                DomainReject(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        self.assertEqual(caught.exception.record["classification"], "input_domain")

    def test_preflight_legacy_classification_is_site_specific(self):
        from equation_pmcr import model as equation_model

        namespace = {"__name__": "equation_pmcr.model"}
        exec(  # noqa: S102 - synthetic frames must carry the equation module name
            "def _scalar_loss():\n"
            "    raise ValueError('pcm.loss_be loss must be finite and floating')\n"
            "def implementation_bug():\n"
            "    raise ValueError('synthetic implementation error')\n",
            namespace,
        )

        class RawWrapperReject(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                namespace["_scalar_loss"]()

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                RawWrapperReject(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        self.assertEqual(
            caught.exception.record["classification"], "raw_eq9_wrapper_limit"
        )

        class OtherWrapperLoss(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                equation_model._scalar_loss(
                    float("inf"), torch.zeros(()), "pcm.loss"
                )

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                OtherWrapperLoss(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        self.assertEqual(caught.exception.record["classification"], "implementation")

        class ImplementationReject(TinyModel):
            def forward(self, support, query, mask, class_id=None):
                namespace["implementation_bug"]()

        with self.assertRaises(pg_preflight.PreflightAborted) as caught:
            pg_preflight.run_preflight_core(
                ImplementationReject(),
                self._preflight_episode(),
                guard=FakeGuard(),
                coefficient=COEFFICIENT,
                seed=1234,
            )
        self.assertEqual(caught.exception.record["classification"], "implementation")

    def test_missing_allocator_statistics_are_rejected(self):
        with self.assertRaises(pg_training.MemoryStatsError):
            pg_training.require_allocator_metrics(
                {
                    "memory_allocated": 1,
                    "memory_reserved": 2,
                    "max_memory_allocated": 3,
                }
            )


# --------------------------------------------------------------------------- #
# Preflight execution wrapper                                                 #
# --------------------------------------------------------------------------- #


class PreflightWrapperTests(unittest.TestCase):
    def _plan_document(self, directory: Path, binding: dict) -> dict:
        return {
            "manifest": {
                "sha256": "manifest-sha",
                "canonical_sha256": "canonical-sha",
                "path": str(directory / "manifest.json"),
                "preflight_episode": dict(binding),
            },
            "seed": 1234,
            "safety": {"max_bytes": pg_preflight.MAX_BYTES},
            "preflight": {
                "episode_index": 0,
                "expected_latent_foreground_pixels": 1,
                "expected_rank": 1,
            },
            "source_sha256": "source-sha",
            "protocol_sha256": "protocol-sha",
            "plan_sha256": "plan-sha",
            "calibration": {"coefficient": COEFFICIENT},
            "coco": {"path": "coco", "sha256": "coco-sha"},
            "teacher": {
                "path": "teacher",
                "sha256": "teacher-sha",
                "state_key": "upstream_model",
            },
            "protocol": {"protocol": dict(pg_plan.PROTOCOL)},
            "choices_on": {},
            "sources": {},
            "upstream": {},
        }

    def _fake_plan(self, binding: dict):
        class FakePlan:
            def verify_plan_document(self, document):
                return {}

            def load_manifest(self, path, **kwargs):
                return {}, None

            def bind_episode_records(self, manifest, steps):
                return [dict(binding)]

            def verify_archive_files(self, bindings):
                return []

            def source_hashes(self):
                return {}

            def source_manifest_sha256(self, hashes):
                return "source-sha"

            def audit_upstream(self):
                return {}

        return FakePlan()

    def _binding(self) -> dict:
        return {
            "index": 54,
            "path": "0054.npz",
            "resolved_path": "/synthetic/0054.npz",
            "sha256": "episode-sha",
            "bytes": 1,
            "stage": "gt",
            "class_id": 1,
            "support_patient": "1",
            "query_patient": "2",
        }

    def _execute_with_core(self, directory: Path, output: Path, core, *, plan=None):
        binding = self._binding()
        document = self._plan_document(directory, binding) if plan is None else plan

        class DummyModel:
            def to(self, device):
                return self

        with (
            unittest.mock.patch.object(
                pg_preflight.training,
                "load_sibling_module",
                return_value=self._fake_plan(binding),
            ),
            unittest.mock.patch.object(pg_preflight, "ExecutionGuard", FakeGuard),
            unittest.mock.patch.object(
                pg_preflight.torch,
                "xpu",
                unittest.mock.Mock(
                    reset_peak_memory_stats=unittest.mock.Mock(),
                    manual_seed_all=unittest.mock.Mock(),
                ),
            ),
            unittest.mock.patch.object(
                pg_preflight.training, "build_model", return_value=DummyModel()
            ),
            unittest.mock.patch.object(
                pg_preflight.training,
                "install_precision_policy",
                return_value={"name": "fake"},
            ),
            unittest.mock.patch.object(
                pg_preflight.training,
                "teacher_state_sha256",
                return_value="teacher-state",
            ),
            unittest.mock.patch.object(
                pg_preflight.training,
                "author_state_sha256",
                return_value="teacher-state",
            ),
            unittest.mock.patch.object(
                pg_preflight.training, "full_state_sha256", return_value="full"
            ),
            unittest.mock.patch.object(
                pg_preflight.training, "pcm_state_sha256", return_value="pcm"
            ),
            unittest.mock.patch.object(
                pg_preflight.training, "parameter_sha256", return_value="param"
            ),
            unittest.mock.patch.object(
                pg_preflight.training, "buffer_sha256", return_value="buffer"
            ),
            unittest.mock.patch.object(
                pg_preflight.training,
                "load_episode_tensors",
                return_value=(
                    torch.zeros(1),
                    torch.zeros(1),
                    torch.zeros(1),
                    torch.zeros(1),
                ),
            ),
            unittest.mock.patch.object(
                pg_preflight, "run_preflight_core", side_effect=core
            ),
            unittest.mock.patch.object(pg_preflight.random, "seed"),
            unittest.mock.patch.object(pg_preflight.np.random, "seed"),
            unittest.mock.patch.object(pg_preflight.torch, "manual_seed"),
        ):
            return pg_preflight.execute_preflight(
                document,
                output,
                deadline_utc="2030-01-01T00:00:00+00:00",
                manifest_sha256="manifest-sha",
                manifest_canonical_sha256="canonical-sha",
                seed=1234,
                require_xpu=False,
            )

    def test_deadline_validation_precedes_output_allocation(self):
        future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
        self.assertEqual(pg_preflight._validated_deadline_utc(future).tzinfo, UTC)
        self.assertEqual(
            pg_preflight._validated_deadline_utc("2030-01-01T00:00:00Z").utcoffset(),
            timedelta(0),
        )
        for invalid in (
            "not-a-date",
            "2030-01-01T00:00:00",
            "2000-01-01T00:00:00+00:00",
        ):
            with self.assertRaises(ValueError):
                pg_preflight._validated_deadline_utc(invalid)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "preflight"
            with self.assertRaises(ValueError):
                pg_preflight.execute_preflight(
                    {},
                    output,
                    deadline_utc="not-a-date",
                    manifest_sha256="manifest-sha",
                    manifest_canonical_sha256="canonical-sha",
                    seed=1234,
                    require_xpu=False,
                )
            self.assertFalse(output.exists())

    def test_execute_records_episode_identity_before_tensor_load(self):
        binding = self._binding()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            output = directory / "preflight"
            with (
                unittest.mock.patch.object(
                    pg_preflight.training,
                    "load_sibling_module",
                    return_value=self._fake_plan(binding),
                ),
                unittest.mock.patch.object(pg_preflight, "ExecutionGuard", FakeGuard),
                unittest.mock.patch.object(
                    pg_preflight.torch,
                    "xpu",
                    unittest.mock.Mock(
                        reset_peak_memory_stats=unittest.mock.Mock()
                    ),
                ),
                unittest.mock.patch.object(
                    pg_preflight.training,
                    "build_model",
                    side_effect=RuntimeError("synthetic model failure"),
                ),
                self.assertRaises(RuntimeError),
            ):
                pg_preflight.execute_preflight(
                    self._plan_document(directory, binding),
                    output,
                    deadline_utc="2030-01-01T00:00:00+00:00",
                    manifest_sha256="manifest-sha",
                    manifest_canonical_sha256="canonical-sha",
                    seed=1234,
                    require_xpu=False,
                )
            record = json.loads((output / "failure.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["episode"]["index"], 54)
            self.assertEqual(record["episode"]["path"], "0054.npz")
            self.assertEqual(record["episode"]["sha256"], "episode-sha")
            self.assertFalse(record["assertions"]["state_restored"])
            self.assertFalse(record["updates"]["optimizer_constructed"])
            self.assertIn("structural", record["updates"]["basis"])

    def test_execute_passes_frozen_expected_counts_to_core(self):
        binding = self._binding()
        captured = {}

        def fake_core(model, episode, **kwargs):
            captured.update(kwargs)
            return {
                "schema": pg_preflight.PREFLIGHT_SCHEMA,
                "status": "completed",
                "counts": {
                    "optimizer_updates": 0,
                    "bank_updates": 0,
                    "forwards": 1,
                    "autograd_grad_calls": 2,
                },
                "state": {
                    key: True for key in pg_preflight.STATE_RESTORE_KEYS
                },
            }

        plan = self._plan_document(Path(tempfile.gettempdir()), binding)
        plan["preflight"]["expected_latent_foreground_pixels"] = 2
        plan["preflight"]["expected_rank"] = 3
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "preflight"
            record = self._execute_with_core(Path(tmp), output, fake_core, plan=plan)
            self.assertEqual(
                captured["expected_latent_foreground_pixels"], 2
            )
            self.assertEqual(captured["expected_rank"], 3)
            self.assertTrue(record["assertions"]["state_restored"])
            self.assertTrue((output / "preflight.json").is_file())

    def test_execute_aborted_assertion_uses_recorded_state(self):
        for restored in (True, False):
            with self.subTest(restored=restored), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                output = directory / "preflight"
                aborted = {
                    "schema": pg_preflight.PREFLIGHT_SCHEMA,
                    "status": "failed",
                    "counts": {
                        "optimizer_updates": 0,
                        "bank_updates": 0,
                        "forwards": 1,
                        "autograd_grad_calls": 2,
                    },
                    "state": {
                        key: restored for key in pg_preflight.STATE_RESTORE_KEYS
                    },
                }

                def abort_core(model, episode, _aborted=aborted, **kwargs):
                    raise pg_preflight.PreflightAborted(_aborted)

                with self.assertRaises(pg_preflight.PreflightAborted):
                    self._execute_with_core(directory, output, abort_core)
                saved = json.loads((output / "failure.json").read_text())
                self.assertEqual(saved["assertions"]["state_restored"], restored)

    def test_deadline_is_rechecked_before_output_allocation(self):
        binding = self._binding()
        steps = iter(
            [
                datetime.now(UTC) + timedelta(days=1),
                ValueError("synthetic expired deadline"),
            ]
        )

        def recheck(value):
            result = next(steps)
            if isinstance(result, BaseException):
                raise result
            return result

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            output = directory / "preflight"
            with (
                unittest.mock.patch.object(
                    pg_preflight,
                    "_validated_deadline_utc",
                    side_effect=recheck,
                ),
                unittest.mock.patch.object(
                    pg_preflight.training,
                    "load_sibling_module",
                    return_value=self._fake_plan(binding),
                ),
                self.assertRaises(ValueError),
            ):
                pg_preflight.execute_preflight(
                    self._plan_document(directory, binding),
                    output,
                    deadline_utc="2030-01-01T00:00:00+00:00",
                    manifest_sha256="manifest-sha",
                    manifest_canonical_sha256="canonical-sha",
                    seed=1234,
                    require_xpu=False,
                )
            self.assertFalse(output.exists())


# --------------------------------------------------------------------------- #
# Checkpoints and failures                                                    #
# --------------------------------------------------------------------------- #


class CheckpointFailureTests(unittest.TestCase):
    def test_full_trajectory_checkpoints_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            summary, _, _, output = _run_loop(directory, arm="on", steps=2)
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["optimizer_steps"], 2)
            self.assertEqual(summary["bank_updates"], 0)
            checkpoints = sorted((output / "checkpoints").glob("step-*.pt"))
            self.assertEqual([path.name for path in checkpoints], ["step-0000.pt", "step-0001.pt", "step-0002.pt"])
            payload = torch.load(output / "checkpoints" / "step-0000.pt", map_location="cpu", weights_only=True)
            for key in (
                "model",
                "upstream_model",
                "pcm_model",
                "optimizer",
                "scheduler",
                "rng",
                "seed",
                "step",
                "next_episode_index",
                "source_sha256",
                "protocol_sha256",
                "recipe_sha256",
                "state_verification",
            ):
                self.assertIn(key, payload)
            self.assertEqual(payload["step"], 0)
            self.assertEqual(payload["next_episode_index"], 0)
            for key in ("python", "numpy", "torch", "torch_xpu"):
                self.assertIn(key, payload["rng"])
            self.assertIsNotNone(payload["pcm_model"])
            self.assertTrue(payload["state_verification"]["state_unchanged_while_serializing"])
            sidecar = json.loads((output / "checkpoints" / "step-0000.json").read_text())
            self.assertTrue(sidecar["saved_payload_verified"])
            self.assertEqual(sidecar["checkpoint_sha256"], hashlib.sha256((output / "checkpoints" / "step-0000.pt").read_bytes()).hexdigest())
            final = torch.load(output / "checkpoints" / "step-0002.pt", map_location="cpu", weights_only=True)
            self.assertEqual(final["step"], 2)
            self.assertEqual(final["next_episode_index"], 2)
            self.assertIsNone(final["next_episode_path"])

    def test_off_checkpoint_has_no_pcm_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, output = _run_loop(Path(tmp), arm="off", steps=1)
            payload = torch.load(output / "checkpoints" / "step-0000.pt", map_location="cpu", weights_only=True)
            self.assertIsNone(payload["pcm_model"])
            self.assertIsNone(payload["state_verification"]["pcm_state_sha256"])

    def test_checkpoint_and_output_paths_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _, model, _, output = _run_loop(directory, arm="off", steps=1)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
            with self.assertRaises(FileExistsError):
                pg_training.save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    output=output,
                    step=0,
                    next_episode=None,
                    arm="off",
                    pcm_enabled=False,
                    seed=1234,
                    config={},
                    recipe={},
                    source_sha256="s",
                    protocol_sha256="p",
                    manifest={},
                    teacher={},
                    coco={},
                    counts={"steps_completed": 0},
                    device="cpu",
                    require_xpu_rng=False,
                )
            with self.assertRaises(FileExistsError):
                _run_loop(directory, arm="off", steps=1, output_name=output.name)

    def test_nonfinite_aborts_without_retry_and_retains_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binding = _write_archive(directory, "e.npz")
            calls = {"loss": 0}

            def bad_loss(outputs, target):
                calls["loss"] += 1
                if calls["loss"] == 2:
                    return {"total": torch.tensor(float("nan"))}
                return pg_training.combined_loss(
                    outputs["logits"], target, outputs.get("pcm"), arm="off", coefficient=COEFFICIENT
                )

            model = TinyModel(pcm_enabled=False)
            output = directory / "failed"
            with self.assertRaises(pg_training.TrainingAborted) as caught:
                pg_training.run_training_loop(
                    model=model,
                    loss_fn=bad_loss,
                    bindings=[binding] * 3,
                    output=output,
                    arm="off",
                    pcm_enabled=False,
                    steps=3,
                    seed=1234,
                    checkpoint_steps=(0, 1, 2, 3),
                    guard=FakeGuard(),
                    recipe={},
                    protocol_sha256="p",
                    source_sha256="s",
                    manifest={},
                    teacher={},
                    coco={},
                    config={},
                    device="cpu",
                    require_xpu_rng=False,
                )
            record = caught.exception.record
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["classification"], "nonfinite")
            self.assertEqual(record["optimizer_steps"], 1)
            self.assertTrue(record["partial"])
            self.assertEqual(model.forward_calls, 2)
            self.assertTrue((output / "failure.json").is_file())
            self.assertTrue((output / "failed-state.pt").is_file())
            self.assertFalse((output / "summary.json").exists())
            self.assertFalse((output / "checkpoints" / "step-0002.pt").exists())

    def test_wrapper_pcm_nonfinite_is_classified_as_wrapper_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binding = _write_archive(directory, "e.npz")

            class WrapperFail(TinyModel):
                def forward(self, support, query, mask, class_id=None):
                    raise ValueError("pcm.loss_be loss must be finite and floating")

            output = directory / "wrapper-fail"
            with self.assertRaises(pg_training.TrainingAborted) as caught:
                pg_training.run_training_loop(
                    model=WrapperFail(pcm_enabled=True),
                    loss_fn=lambda outputs, target: outputs,
                    bindings=[binding],
                    output=output,
                    arm="on",
                    pcm_enabled=True,
                    steps=1,
                    seed=1234,
                    checkpoint_steps=(0, 1),
                    guard=FakeGuard(),
                    recipe={},
                    protocol_sha256="p",
                    source_sha256="s",
                    manifest={},
                    teacher={},
                    coco={},
                    config={},
                    device="cpu",
                    require_xpu_rng=False,
                )
            self.assertEqual(caught.exception.record["classification"], "raw_eq9_wrapper_limit")
            self.assertTrue((output / "failure.json").is_file())

    def test_guard_failure_and_missing_statistics_are_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            guard = FakeGuard(
                fail_at="after_loss",
                error=pg_training.MemoryStatsError("synthetic missing XPU stats"),
            )
            with self.assertRaises(pg_training.TrainingAborted) as caught:
                _run_loop(directory, arm="off", steps=1, guard=guard)
            record = caught.exception.record
            self.assertEqual(record["classification"], "guard")
            self.assertEqual(record["optimizer_steps"], 0)
            self.assertTrue((directory / "out-off" / "failure.json").is_file())

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            guard = FakeGuard(
                metrics={
                    "memory_allocated": 1,
                    "memory_reserved": 2,
                    "max_memory_allocated": 3,
                }
            )
            with self.assertRaises(pg_training.TrainingAborted) as caught:
                _run_loop(directory, arm="off", steps=1, guard=guard)
            self.assertEqual(caught.exception.record["classification"], "guard")


# --------------------------------------------------------------------------- #
# Parent comparison and no-retry                                              #
# --------------------------------------------------------------------------- #


class ParentTests(unittest.TestCase):
    def test_matched_artifacts_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            steps = 2
            checkpoints = (0, 1, 2)
            _write_minimal_arm(root / "off", arm="off", steps=steps, checkpoint_steps=checkpoints, pcm_hash=None)
            _write_minimal_arm(root / "on", arm="on", steps=steps, checkpoint_steps=checkpoints, pcm_hash="pcm")
            preflight = root / "preflight"
            preflight.mkdir()
            (preflight / "preflight.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "counts": {"optimizer_updates": 0, "bank_updates": 0},
                        "assertions": {"training_budget_consumed": 0},
                        "initial_state": {"pcm_state_sha256": "pcm", "author_state_sha256": "author"},
                        "precision_policy": {"name": "PrecisionPolicy"},
                    }
                )
            )
            comparison = pg_run.compare_arm_artifacts(
                root / "off", root / "on", preflight, steps=steps, checkpoint_steps=checkpoints
            )
            self.assertEqual(comparison["status"], "matched", comparison["mismatches"])

            on_recipe = json.loads((root / "on" / "recipe.json").read_text())
            on_recipe["optimizer"]["momentum"] = 0.8
            (root / "on" / "recipe.json").write_text(json.dumps(on_recipe))
            mismatch = pg_run.compare_arm_artifacts(
                root / "off", root / "on", preflight, steps=steps, checkpoint_steps=checkpoints
            )
            self.assertEqual(mismatch["status"], "mismatched")
            self.assertIn("matched-optimizer", mismatch["mismatches"])

    def test_run_children_stops_after_one_failure(self):
        calls = []

        class Result:
            returncode = 1

        def runner(command, **kwargs):
            calls.append(command)
            return Result()

        results = pg_run.run_children(
            [
                {"name": "one", "command": ["one"], "result_path": "/missing/one"},
                {"name": "two", "command": ["two"], "result_path": "/missing/two"},
            ],
            log_dir=Path(tempfile.mkdtemp()),
            runner=runner,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "failed")

    def test_run_children_rejects_missing_completed_result(self):
        calls = []

        class Result:
            returncode = 0

        def runner(command, **kwargs):
            calls.append(command)
            return Result()

        with tempfile.TemporaryDirectory() as tmp:
            results = pg_run.run_children(
                [
                    {"name": "one", "command": ["one"], "result_path": Path(tmp) / "missing.json"},
                    {"name": "two", "command": ["two"], "result_path": Path(tmp) / "missing2.json"},
                ],
                log_dir=Path(tmp) / "logs",
                runner=runner,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(results[0]["status"], "missing-result")

    def test_no_evaluation_command(self):
        parser = pg_run.build_parser()
        choices = set(parser._subparsers._group_actions[0].choices)
        self.assertEqual(choices, {"plan", "verify", "preflight", "arm", "all"})
        self.assertNotIn("evaluate", choices)


# --------------------------------------------------------------------------- #
# Source freeze and plan-only import                                          #
# --------------------------------------------------------------------------- #


class SourceFreezeTests(unittest.TestCase):
    def test_file_set_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "a.py").write_text("A = 1\n")
            (directory / "b.py").write_text("B = 2\n")
            expected = pg_plan.hash_file_set(["a.py", "b.py"], directory)
            self.assertEqual(expected, pg_plan.verify_file_set(expected, ["a.py", "b.py"], directory))
            (directory / "b.py").write_text("B = 3\n")
            with self.assertRaises(pg_plan.ProvenanceError):
                pg_plan.verify_file_set(expected, ["a.py", "b.py"], directory)

    def test_source_manifest_is_deterministic_and_binds_new_files(self):
        hashes = pg_plan.source_hashes()
        self.assertEqual(hashes, pg_plan.source_hashes())
        self.assertEqual(pg_plan.source_manifest_sha256(hashes), pg_plan.source_manifest_sha256(hashes))
        for required in (
            "experiments/paired-gt-v1/plan.py",
            "experiments/paired-gt-v1/training.py",
            "experiments/paired-gt-v1/preflight.py",
            "experiments/paired-gt-v1/run.py",
            "experiments/adapted-pcm-v1/adapted_pcm_loss.py",
            "experiments/pcm-ambiguity-probes-v1/precision_policy.py",
            "equation_pmcr/factory.py",
        ):
            self.assertIn(required, hashes)

    def test_plan_rejects_changed_sources(self):
        plan = pg_plan.build_plan(verify_archives=False)
        changed = json.loads(json.dumps(plan))
        changed["sources"]["equation_pmcr/pcm.py"] = "0" * 64
        changed["source_sha256"] = pg_plan.source_manifest_sha256(changed["sources"])
        changed["plan_sha256"] = pg_plan.plan_sha256(changed)
        with self.assertRaises(pg_plan.ProvenanceError):
            pg_plan.verify_plan_document(changed, verify_archives=False)

    def test_plan_module_import_does_not_import_torch(self):
        code = f"""
import importlib.util, sys
sys.path.insert(0, {str(ROOT)!r})
spec = importlib.util.spec_from_file_location('paired_plan_probe', {str(EXP / 'plan.py')!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert 'torch' not in sys.modules, 'plan import loaded torch'
print('ok')
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
