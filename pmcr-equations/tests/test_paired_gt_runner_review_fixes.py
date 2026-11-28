"""Targeted CPU-only regression tests for the paired-gt-v1 review fixes.

These tests use tiny synthetic models and archives only.  They never load a real
model, weight, clinical episode array, XPU allocation or held-out artifact.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Preload shared dependencies (including SciPy and NumPy native submodules) before
# the temporary import namespace, so restoring sys.modules cannot unload them.
from equation_pmcr import (  # noqa: F401
    cli,
    factory,
    losses,
    protocol,
    registry,
    safety,
)
from equation_pmcr.transport import log_sinkhorn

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
    path_before = list(sys.path)
    modules_before = dict(sys.modules)
    try:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(EXP))
        for name in ("paired_gt_adapted_pcm", "paired_gt_precision_policy"):
            sys.modules.pop(name, None)
        plan_mod = _load("plan", "plan.py")
        training_mod = _load("training", "training.py")
        run_mod = _load("review_run", "run.py")
        return plan_mod, training_mod, run_mod
    finally:
        sys.path[:] = path_before
        for name in tuple(sys.modules):
            if name not in modules_before:
                del sys.modules[name]
        sys.modules.update(modules_before)


pg_plan, pg_training, pg_run = _load_experiment_modules()
AUTHOR_SHA = pg_plan.CANDIDATE_AUTHOR_STATE_SHA256
HEAD_SHA = pg_plan.CANDIDATE_PCM_HEAD_SHA256


# --------------------------------------------------------------------------- #
# Tiny fixtures                                                               #
# --------------------------------------------------------------------------- #


class TinyPCM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mb = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.transport = nn.Parameter(torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
        self.register_buffer("reference", torch.tensor([[0.5, 0.6], [0.7, 0.8]]))


class TinyModel(nn.Module):
    def __init__(self, pcm_enabled: bool = False) -> None:
        super().__init__()
        self.few_shot_seg = nn.Module()
        self.few_shot_seg.encoder = nn.Module()
        self.few_shot_seg.encoder.encoder = nn.Linear(48, 4)
        self.few_shot_seg.cls_unit = nn.Linear(1, 1, bias=False)
        self.bn = nn.BatchNorm1d(4)
        if pcm_enabled:
            self.few_shot_seg.encoder.pcm = TinyPCM()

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
        height, width = support.shape[-2:]
        features = self.embed(support.reshape(1, -1))
        logits = features.view(1, 4, 1, 1).expand(-1, -1, height, width)
        return {"logits": logits}

    def embed(self, flat):
        hidden = self.few_shot_seg.encoder.encoder(flat)
        return self.bn(torch.cat([hidden, hidden], dim=0))[:1]


def _make_model(pcm_enabled: bool = False) -> TinyModel:
    torch.manual_seed(1234)
    return TinyModel(pcm_enabled=pcm_enabled)


def _probe_plan(author: str, head: str) -> dict:
    return {
        "initialization": {
            "probe_author_state_sha256": author,
            "probe_pcm_head_sha256": head,
            "enforce_at_execution": True,
        },
        "calibration": {
            "candidate_author_state_sha256": author,
            "candidate_pcm_head_sha256": head,
        },
    }


MemoryStatsError = pg_training.MemoryStatsError


class RecordingGuard:
    def __init__(
        self,
        *,
        output: Path | None = None,
        fail_at: str | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.output = output
        self.fail_at = fail_at
        self.error = error or MemoryStatsError("synthetic guard failure")
        self.calls: list[tuple[str, int]] = []
        self.checkpoint_files: list[tuple[int, bool]] = []
        self.max_bytes = 4 * 1024**3
        self.checks = 0
        self.last_stage = None
        self.last_step = None
        self.last_metrics = {
            "memory_allocated": 100,
            "memory_reserved": 200,
            "max_memory_allocated": 300,
            "max_memory_reserved": 400,
        }

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        self.calls.append((stage, step))
        if stage == "after_checkpoint" and self.output is not None:
            path = self.output / "checkpoints" / f"step-{int(step):04d}.pt"
            self.checkpoint_files.append((int(step), path.is_file()))
        if stage == self.fail_at:
            raise self.error


def _episode_arrays():
    support = np.zeros((1, 3, 4, 4), dtype=np.float32)
    support[0, 0, 0, 0] = 1.0
    mask = np.zeros((1, 4, 4), dtype=np.uint8)
    mask[0, 0, 0] = 1
    target = np.ones((1, 4, 4), dtype=np.int64)
    return support, support.copy(), mask, target


def _write_archive(directory: Path, name: str) -> dict:
    support, query, mask, target = _episode_arrays()
    path = directory / name
    np.savez(
        path,
        support=support,
        query=query,
        mask=mask,
        target=target,
        class_id=np.asarray(1),
        support_patient=np.asarray("10"),
        query_patient=np.asarray("11"),
    )
    return {
        "index": 0,
        "path": name,
        "resolved_path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "stage": "gt",
        "class_id": 1,
        "support_patient": "10",
        "query_patient": "11",
    }


def _run_loop(
    directory: Path,
    *,
    steps: int = 1,
    guard=None,
    checkpoint_steps=None,
    step_size: int = 1000,
    gamma: float = 0.95,
    recipe=None,
):
    binding = _write_archive(directory, "episode-0000.npz")
    output = directory / "out"
    guard = guard or RecordingGuard(output=output)
    model = _make_model(pcm_enabled=False)
    summary = pg_training.run_training_loop(
        model=model,
        loss_fn=lambda outputs, target: outputs["logits"].sum(),
        bindings=[binding] * steps,
        output=output,
        arm="off",
        pcm_enabled=False,
        steps=steps,
        seed=1234,
        checkpoint_steps=checkpoint_steps or tuple(range(steps + 1)),
        guard=guard,
        recipe=recipe or {"test": "synthetic"},
        protocol_sha256="protocol-sha",
        source_sha256="source-sha",
        manifest={"sha256": "manifest-sha", "canonical_sha256": "manifest-canonical"},
        teacher={"sha256": "teacher-sha"},
        coco={"sha256": "coco-sha"},
        config={"test": True},
        device="cpu",
        require_xpu_rng=False,
        verify_saved_checkpoints=True,
        step_size=step_size,
        gamma=gamma,
    )
    return summary, model, guard, output


# --------------------------------------------------------------------------- #
# D1: probe initialization hashes                                             #
# --------------------------------------------------------------------------- #


class ProbeInitializationPlanTests(unittest.TestCase):
    def test_calibration_rows_and_plan_expose_the_same_hashes(self):
        calibration = pg_plan.extract_calibration()
        self.assertEqual(calibration["candidate_author_state_sha256"], AUTHOR_SHA)
        self.assertEqual(calibration["candidate_pcm_head_sha256"], HEAD_SHA)
        self.assertEqual(len(calibration["rows"]), 6)
        for row in calibration["rows"]:
            self.assertEqual(row["candidate_author_state_sha256"], AUTHOR_SHA)
            self.assertEqual(row["candidate_pcm_head_sha256"], HEAD_SHA)

        plan = pg_plan.build_plan(verify_archives=False)
        initialization = plan["initialization"]
        self.assertEqual(initialization["probe_author_state_sha256"], AUTHOR_SHA)
        self.assertEqual(initialization["probe_pcm_head_sha256"], HEAD_SHA)
        self.assertIs(initialization["enforce_at_execution"], True)
        self.assertIs(initialization["preflight_trusted_alone"], False)

    def test_tampered_author_or_head_row_is_a_provenance_error(self):
        rows = []
        with pg_plan.PROBES_PATH.open("r", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("candidate_id") == pg_plan.CANDIDATE_ID:
                    rows.append(record)
        self.assertEqual(len(rows), 6)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for key in ("candidate_pcm_head_sha256", "candidate_author_state_sha256"):
                broken = json.loads(json.dumps(rows))
                broken[2][key] = "0" * 64
                path = directory / f"probes-{key}.jsonl"
                path.write_text(
                    "".join(json.dumps(row) + "\n" for row in broken),
                    encoding="utf-8",
                )
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with self.assertRaises(pg_plan.ProvenanceError):
                    pg_plan.extract_calibration(path, expected_sha256=digest)

    def test_missing_probe_plan_is_provenance_not_os_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing-frozen-plan.json"
            with (
                unittest.mock.patch.object(pg_plan, "PROBE_PLAN_PATH", missing),
                self.assertRaises(pg_plan.ProvenanceError),
            ):
                pg_plan.extract_calibration()


class ProbeInitializationModelTests(unittest.TestCase):
    def test_off_and_on_authors_match_the_same_probe_hash(self):
        on = _make_model(pcm_enabled=True)
        off = _make_model(pcm_enabled=False)
        author = pg_training.author_state_sha256(on)
        self.assertEqual(author, pg_training.author_state_sha256(off))
        head = pg_training.pcm_head_sha256(on)
        self.assertIsNotNone(head)
        self.assertIsNone(pg_training.pcm_head_sha256(off))

    def test_matching_synthetic_state_passes_and_mismatch_fails_closed(self):
        on = _make_model(pcm_enabled=True)
        off = _make_model(pcm_enabled=False)
        author = pg_training.author_state_sha256(on)
        head = pg_training.pcm_head_sha256(on)
        plan = _probe_plan(author, head)

        on_state = pg_training.verify_probe_initial_state(
            on, plan, pcm_enabled=True
        )
        off_state = pg_training.verify_probe_initial_state(
            off, plan, pcm_enabled=False
        )
        self.assertTrue(on_state["probe_author_match"])
        self.assertTrue(on_state["probe_pcm_head_match"])
        self.assertEqual(on_state["author_state_sha256"], off_state["author_state_sha256"])
        self.assertIsNone(off_state["pcm_head_sha256"])

        wrong_head = _probe_plan(author, "1" * 64)
        with self.assertRaises(pg_training.ProbeInitialStateError):
            pg_training.verify_probe_initial_state(on, wrong_head, pcm_enabled=True)

        wrong_author = _probe_plan("2" * 64, head)
        with self.assertRaises(pg_training.ProbeInitialStateError):
            pg_training.verify_probe_initial_state(off, wrong_author, pcm_enabled=False)

    def test_missing_or_inconsistent_binding_fails_closed(self):
        model = _make_model(pcm_enabled=True)
        author = pg_training.author_state_sha256(model)
        head = pg_training.pcm_head_sha256(model)
        with self.assertRaises(pg_training.ProbeInitialStateError):
            pg_training.verify_probe_initial_state(model, {}, pcm_enabled=True)

        inconsistent = _probe_plan(author, head)
        inconsistent["calibration"]["candidate_pcm_head_sha256"] = "3" * 64
        with self.assertRaises(pg_training.ProbeInitialStateError):
            pg_training.verify_probe_initial_state(
                model, inconsistent, pcm_enabled=True
            )

        not_enforced = _probe_plan(author, head)
        not_enforced["initialization"]["enforce_at_execution"] = False
        with self.assertRaises(pg_training.ProbeInitialStateError):
            pg_training.verify_probe_initial_state(model, not_enforced, pcm_enabled=True)

    def test_state_hashes_include_probe_head_scope(self):
        model = _make_model(pcm_enabled=True)
        hashes = pg_training._state_hashes(model)
        self.assertEqual(hashes["pcm_head_sha256"], pg_training.pcm_head_sha256(model))
        off_hashes = pg_training._state_hashes(_make_model(pcm_enabled=False))
        self.assertIsNone(off_hashes["pcm_head_sha256"])


# --------------------------------------------------------------------------- #
# D5/D6/D8: checkpoint truthfulness, guard coverage, learning rate            #
# --------------------------------------------------------------------------- #


class CheckpointAndGuardTests(unittest.TestCase):
    def test_payload_has_no_readback_claim_and_sidecar_is_truthful(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, output = _run_loop(Path(tmp), steps=1)
            checkpoint = output / "checkpoints" / "step-0000.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            verification = payload["state_verification"]
            self.assertNotIn("saved_payload_verified", verification)
            self.assertIsNone(verification["pcm_head_sha256"])

            sidecar = json.loads(
                (output / "checkpoints" / "step-0000.json").read_text()
            )
            self.assertIs(sidecar["saved_payload_verified"], True)
            self.assertEqual(
                sidecar["checkpoint_sha256"],
                hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            self.assertEqual(sidecar["readback_sha256"], sidecar["checkpoint_sha256"])

    def test_guard_runs_after_every_checkpoint_save_including_zero_and_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            guard = RecordingGuard(output=directory / "out")
            _, _, _, output = _run_loop(
                directory, steps=2, guard=guard, checkpoint_steps=(0, 1, 2)
            )
            checkpoint_calls = [
                step for stage, step in guard.calls if stage == "after_checkpoint"
            ]
            self.assertEqual(checkpoint_calls, [0, 1, 2])
            self.assertEqual(
                guard.checkpoint_files,
                [(0, True), (1, True), (2, True)],
            )
            for step in (0, 1, 2):
                self.assertTrue(
                    (output / "checkpoints" / f"step-{step:04d}.pt").is_file()
                )

    def test_setup_failure_after_output_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                unittest.mock.patch.object(
                    pg_training,
                    "make_optimizer",
                    side_effect=RuntimeError("synthetic optimizer setup failure"),
                ),
                self.assertRaises(pg_training.TrainingAborted) as caught,
            ):
                _run_loop(Path(tmp), steps=1)
            record = caught.exception.record
            self.assertEqual(record["classification"], "implementation")
            output = Path(tmp) / "out"
            self.assertTrue((output / "failure.json").is_file())
            self.assertTrue((output / "failed-state.json").is_file())
            self.assertFalse((output / "summary.json").exists())

    def test_failure_evidence_precedes_failed_state_serialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                unittest.mock.patch.object(
                    pg_training,
                    "_save_failed_state",
                    side_effect=OSError("synthetic preservation failure"),
                ),
                self.assertRaises(pg_training.TrainingAborted),
            ):
                _run_loop(
                    Path(tmp),
                    steps=1,
                    guard=RecordingGuard(
                        output=Path(tmp) / "out",
                        fail_at="after_loss",
                        error=MemoryStatsError("synthetic guard failure"),
                    ),
                )
            output = Path(tmp) / "out"
            failure = json.loads((output / "failure.json").read_text())
            self.assertIn("failed_state_preservation", failure)
            preservation = json.loads((output / "failed-state.json").read_text())
            self.assertIs(preservation["failed_state_preserved"], False)
            self.assertIn("synthetic preservation failure", preservation["error"])
            self.assertFalse((output / "failed-state.pt").exists())

    def test_guard_after_checkpoint_failure_is_terminal_and_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            guard = RecordingGuard(
                output=directory / "out",
                fail_at="after_checkpoint",
                error=MemoryStatsError("synthetic post-checkpoint guard failure"),
            )
            with self.assertRaises(pg_training.TrainingAborted) as caught:
                _run_loop(directory, steps=1, guard=guard, checkpoint_steps=(0, 1))
            record = caught.exception.record
            self.assertEqual(record["classification"], "guard")
            self.assertEqual(record["optimizer_steps"], 0)
            output = directory / "out"
            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "summary.json").exists())
            self.assertTrue((output / "checkpoints" / "step-0000.pt").is_file())
            self.assertFalse((output / "checkpoints" / "step-0001.pt").exists())

    def test_learning_rate_is_the_rate_used_not_the_next_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, output = _run_loop(
                Path(tmp), steps=2, checkpoint_steps=(0, 1, 2), step_size=1, gamma=0.5
            )
            rows = [
                json.loads(line)
                for line in (output / "steps.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["learning_rate"] for row in rows], [0.001, 0.0005])

    def test_recipe_preserves_probe_initial_state_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            recipe = {
                "test": "synthetic",
                "initial_state": {
                    "probe_author_state_sha256": "a" * 64,
                    "probe_pcm_head_sha256": "b" * 64,
                    "probe_author_match": True,
                },
            }
            _, _, _, output = _run_loop(Path(tmp), steps=1, recipe=recipe)
            saved = json.loads((output / "recipe.json").read_text())
            initial = saved["initial_state"]
            self.assertEqual(initial["probe_author_state_sha256"], "a" * 64)
            self.assertEqual(initial["probe_pcm_head_sha256"], "b" * 64)
            self.assertIs(initial["probe_author_match"], True)
            self.assertIsNone(initial["pcm_head_sha256"])

    def test_interpreter_identity_is_recorded_without_version_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, output = _run_loop(Path(tmp), steps=1)
            recipe = json.loads((output / "recipe.json").read_text())
            environment = recipe["environment"]
            self.assertEqual(environment["python_executable"], sys.executable)
            self.assertIn("python_implementation", environment)
            self.assertIn("not", environment["version_binding"])
            self.assertIn("enforced", environment["version_binding"])


# --------------------------------------------------------------------------- #
# D4: solver failure classification and diagnostics                           #
# --------------------------------------------------------------------------- #


SOLVER_TAG = (
    "Sinkhorn did not converge within the explicit iteration budget: "
    "max_iter=10000, tol=0.001, mu=0.1, row L1 residual=1e-2, "
    "col L1 residual=1e-2"
)


class SolverFailureClassificationTests(unittest.TestCase):
    def test_real_adapter_solver_failure_uses_its_metrics(self):
        policy = pg_training.precision.PrecisionPolicy(
            tolerance=1e-12, max_iter=1
        )
        cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
        row = torch.tensor([0.3, 0.7], dtype=torch.float64)
        col = torch.tensor([0.6, 0.4], dtype=torch.float64)
        try:
            policy(cost, row, col, 0.1)
        except RuntimeError as error:
            caught = error
        else:
            self.fail("synthetic adapter run unexpectedly converged")
        metrics = policy.last_metrics
        self.assertIsInstance(metrics, dict)
        self.assertEqual(metrics["failure"], "solver_error")
        self.assertEqual(metrics["message"], str(caught))
        self.assertEqual(
            pg_training.classify_failure(caught, precision_metrics=metrics),
            "transport_solver",
        )
        self.assertEqual(
            pg_training.classify_failure(caught), "transport_solver"
        )
        stale = {"failure": "solver_error", "message": "different message"}
        self.assertEqual(
            pg_training.classify_failure(caught, precision_metrics=stale),
            "implementation",
        )

    def test_arbitrary_tagged_runtime_error_is_not_classified_as_solver(self):
        metrics = {
            "failure": "solver_error",
            "message": SOLVER_TAG,
            "accepted": False,
        }
        try:
            raise RuntimeError(SOLVER_TAG)
        except RuntimeError as error:
            tagged = error
        self.assertEqual(
            pg_training.classify_failure(tagged, precision_metrics=metrics),
            "implementation",
        )
        self.assertEqual(pg_training.classify_failure(tagged), "implementation")

    def test_real_sinkhorn_origin_is_classified_without_metrics(self):
        cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
        row = torch.tensor([0.3, 0.7], dtype=torch.float64)
        col = torch.tensor([0.6, 0.4], dtype=torch.float64)
        try:
            log_sinkhorn(cost, row, col, 0.1, max_iter=1, tol=1e-12)
        except RuntimeError as error:
            caught = error
        else:
            self.fail("synthetic Sinkhorn run unexpectedly converged")
        self.assertTrue(str(caught).startswith("Sinkhorn did not converge"))
        self.assertEqual(pg_training.classify_failure(caught), "transport_solver")
        # The same text without a solver-origin frame is not classified.
        self.assertEqual(
            pg_training.classify_failure(RuntimeError(str(caught))),
            "implementation",
        )

    def test_resource_failures_are_not_reclassified_as_solver(self):
        metrics = {
            "failure": "solver_error",
            "message": "out of memory",
            "accepted": False,
        }
        self.assertEqual(
            pg_training.classify_failure(
                MemoryError("out of memory"), precision_metrics=metrics
            ),
            "resource",
        )
        self.assertEqual(
            pg_training.classify_failure(
                RuntimeError("XPU out of memory"), precision_metrics=metrics
            ),
            "resource",
        )

    def test_provenance_failures_keep_their_classification(self):
        self.assertEqual(
            pg_training.classify_failure(
                pg_plan.ProvenanceError("missing frozen probe plan")
            ),
            "provenance",
        )
        self.assertEqual(
            pg_training.classify_failure(
                pg_training.ProbeInitialStateError("probe initialization differs")
            ),
            "provenance",
        )

    def test_input_error_code_marginal_and_json_safe_metrics_are_attached(self):
        error = pg_training.PrecisionPolicyInputError(
            "row must be strictly positive",
            code="zero_marginal",
            marginal="row",
        )
        metrics = {
            "failure": "invalid_input",
            "accepted": False,
            "tolerance": 0.001,
            "nonfinite": float("nan"),
        }
        record = pg_training._failure_record(
            arm="on",
            pcm_enabled=True,
            steps=4,
            counts={"optimizer_steps": 0},
            guard=RecordingGuard(),
            error=error,
            source_sha256="source-sha",
            protocol_sha256="protocol-sha",
            last_episode=None,
            precision_metrics=metrics,
        )
        self.assertEqual(record["classification"], "transport_input")
        self.assertEqual(record["error"]["code"], "zero_marginal")
        self.assertEqual(record["error"]["marginal"], "row")
        self.assertIsNone(record["error"]["precision_policy_metrics"]["nonfinite"])
        json.dumps(record, sort_keys=True, allow_nan=False)

    def test_precision_policy_metrics_reads_property_and_stays_json_safe(self):
        class FakeSolver:
            def __init__(self):
                self.last_metrics = {
                    "failure": "solver_error",
                    "message": "solver message",
                    "max_castback_l1": float("inf"),
                }

        class FakePCM:
            transport_solver = FakeSolver()

        class FakeModel:
            pcm = FakePCM()

        metrics = pg_training.precision_policy_metrics(FakeModel())
        self.assertEqual(metrics["failure"], "solver_error")
        self.assertIsNone(metrics["max_castback_l1"])
        self.assertIsNone(pg_training.precision_policy_metrics(object()))


# --------------------------------------------------------------------------- #
# D2/D7: deadline validation, timeout records, pre-output failure             #
# --------------------------------------------------------------------------- #


class RunnerDeadlineTests(unittest.TestCase):
    def test_2100_deadline_is_accepted_and_past_or_naive_is_rejected(self):
        self.assertIsNotNone(
            pg_run.validate_deadline_utc("2100-01-01T00:00:00+00:00")
        )
        self.assertIsNotNone(pg_run.validate_deadline_utc("2100-01-01T00:00:00Z"))
        with self.assertRaises(ValueError):
            pg_run.validate_deadline_utc("2000-01-01T00:00:00+00:00")
        with self.assertRaises(ValueError):
            pg_run.validate_deadline_utc("2100-01-01T00:00:00")

    def test_timeout_is_recorded_and_run_stops_without_retry(self):
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 1.0))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = pg_run.run_children(
                [
                    {"name": "one", "command": ["one"], "result_path": root / "one.json"},
                    {"name": "two", "command": ["two"], "result_path": root / "two.json"},
                ],
                log_dir=root / "logs",
                runner=runner,
                timeout_seconds=0.01,
            )
            self.assertEqual(calls, [["one"]])
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["status"], "timeout")
            self.assertIs(results[0]["timeout_record_persisted"], True)
            record = json.loads((root / "logs" / "one.timeout.json").read_text())
            self.assertEqual(record["schema"], "pmcr-paired-gt-child-timeout-v1")
            self.assertIs(record["retry_performed"], False)
            self.assertIsNone(record["lifecycle"]["child_spawned"])
            self.assertIs(record["lifecycle"]["child_killed"], False)
            self.assertIn("not guaranteed", record["native_kernel_interruption"])

    @unittest.skipUnless(hasattr(signal, "SIGALRM"), "SIGALRM required")
    def test_main_thread_alarm_is_armed_and_restored(self):
        guard = pg_training.ExecutionGuard(
            datetime.now(timezone.utc) + timedelta(seconds=0.2)
        )
        previous_handler = signal.getsignal(signal.SIGALRM)
        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        try:
            with (
                self.assertRaises(pg_training.DeadlineExceededError),
                pg_training._deadline_alarm(guard),
            ):
                self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 0.0)
                time.sleep(2.0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
        self.assertIs(signal.getsignal(signal.SIGALRM), previous_handler)
        if previous_timer[0] == 0.0:
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0.0)

    def test_default_runner_real_timeout_persists_record_before_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = pg_run.run_children(
                [
                    {
                        "name": "sleep",
                        "command": [
                            sys.executable,
                            "-c",
                            "import time; time.sleep(5)",
                        ],
                        "result_path": root / "sleep.json",
                    }
                ],
                log_dir=root / "logs",
                timeout_seconds=0.5,
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["status"], "timeout")
            self.assertIs(results[0]["timeout_record_persisted"], True)
            record = json.loads((root / "logs" / "sleep.timeout.json").read_text())
            self.assertIs(record["lifecycle"]["child_spawned"], True)
            self.assertIs(record["lifecycle"]["child_killed"], True)
            self.assertIs(record["lifecycle"]["record_written_before_kill"], True)
            self.assertNotEqual(results[0]["returncode"], 0)

    def test_expired_deadline_does_not_spawn_a_child(self):
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = pg_run.run_children(
                [
                    {
                        "name": "one",
                        "command": ["one"],
                        "result_path": root / "one.json",
                    }
                ],
                log_dir=root / "logs",
                runner=runner,
                deadline_utc="2000-01-01T00:00:00+00:00",
                timeout_seconds=100.0,
            )
            self.assertEqual(calls, [])
            self.assertEqual(results[0]["status"], "timeout")
            self.assertTrue((root / "logs" / "one.timeout.json").is_file())
            record = json.loads((root / "logs" / "one.timeout.json").read_text())
            self.assertIs(record["lifecycle"]["child_spawned"], False)
            self.assertIs(record["lifecycle"]["child_killed"], False)

    def test_post_output_setup_failure_is_recorded_without_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "parent"
            args = argparse.Namespace(
                plan=str(Path(tmp) / "plan.json"),
                manifest_sha256="manifest",
                manifest_canonical_sha256="canonical",
                seed=1234,
                execute=True,
                steps=1,
                out=str(out),
                deadline_utc="2100-01-01T00:00:00+00:00",
            )
            with (
                unittest.mock.patch.object(
                    pg_run, "_load_plan", return_value={"steps": 1}
                ),
                unittest.mock.patch.object(pg_run, "_verify_frozen", return_value={}),
                unittest.mock.patch.object(
                    pg_run.experiment_plan,
                    "write_plan_exclusive",
                    side_effect=OSError("synthetic disk failure"),
                ),
            ):
                returncode = pg_run._run_all(args)
            self.assertEqual(returncode, 1)
            self.assertFalse((out / "parent-summary.json").exists())
            record = json.loads((out / "parent-failure.json").read_text())
            self.assertEqual(record["phase"], "post-output")
            self.assertIs(record["output_created"], True)
            self.assertIn("synthetic disk failure", record["error"]["message"])

    def test_existing_parent_directory_is_rejected_without_touching_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "parent"
            out.mkdir()
            sentinel = out / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            args = argparse.Namespace(
                plan=str(Path(tmp) / "plan.json"),
                manifest_sha256="manifest",
                manifest_canonical_sha256="canonical",
                seed=1234,
                execute=True,
                steps=1,
                out=str(out),
                deadline_utc="2100-01-01T00:00:00+00:00",
            )
            with (
                unittest.mock.patch.object(
                    pg_run, "_load_plan", return_value={"steps": 1}
                ),
                unittest.mock.patch.object(pg_run, "_verify_frozen", return_value={}),
                self.assertRaises(FileExistsError),
            ):
                pg_run._run_all(args)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertFalse((out / "parent-failure.json").exists())
            self.assertFalse((out / "parent-summary.json").exists())

    def test_parent_prevalidation_failure_does_not_consume_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "parent"
            args = argparse.Namespace(
                plan=str(Path(tmp) / "plan.json"),
                manifest_sha256="manifest",
                manifest_canonical_sha256="canonical",
                seed=1234,
                execute=True,
                steps=1,
                out=str(out),
                deadline_utc="2100-01-01T00:00:00+00:00",
            )
            stderr = io.StringIO()
            with (
                unittest.mock.patch.object(pg_run, "_load_plan", return_value={}),
                unittest.mock.patch.object(
                    pg_run,
                    "_verify_frozen",
                    side_effect=ValueError("synthetic invalid frozen plan"),
                ),
                contextlib.redirect_stderr(stderr),
            ):
                returncode = pg_run._run_all(args)
            self.assertEqual(returncode, 1)
            self.assertFalse(out.exists())
            payload = json.loads(stderr.getvalue())
            self.assertEqual(payload["phase"], "prevalidation")
            self.assertIs(payload["output_created"], False)
            self.assertIn("synthetic invalid frozen plan", payload["error"]["message"])


if __name__ == "__main__":
    unittest.main()
