"""CPU-only tests for the optional PCM ambiguity preflight.

No real XPU, model weights, clinical arrays, evaluation manifest or scoring is
used.  The synthetic execution tests inject a fake builder, policy installer,
episode loader, probe and guard into the private test-only execution function.
The plan-only test runs in an isolated subprocess and proves that the default
path imports no Torch and writes no file.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "pcm-ambiguity-probes-v1"
for path in (str(EXPERIMENT), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import execute  # noqa: E402
import preflight  # noqa: E402

plan = preflight.plan
SOFTMAX = "softmax-dot-mean"
ENERGY = "squared-score-energy"
TARGET = plan.build_candidates()[0]
EPISODES = [
    {**dict(record), "path": str((plan.EPISODE_DIR / record["path"]).resolve())}
    for record in plan.FROZEN_EPISODES
]
EXPECTED_AUTHOR = execute._state_sha256({
    "encoder.weight": torch.arange(4, dtype=torch.float32).reshape(2, 2),
})


class FakeGuard:
    max_bytes = plan.MAX_BYTES

    def __init__(self):
        self.calls = []
        self.checks = 0
        self.last_metrics = {
            "memory_allocated": 11,
            "memory_reserved": 22,
            "max_memory_allocated": 33,
            "max_memory_reserved": 44,
        }
        self.last_stage = None
        self.last_step = None

    def __call__(self, stage, step):
        self.calls.append((stage, step))
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        return dict(self.last_metrics)


class FailingGuard(FakeGuard):
    def __call__(self, stage, step):
        self.calls.append((stage, step))
        raise execute.MemoryStatsError("synthetic unavailable allocator statistics")


class FakeMonitor:
    def __init__(self):
        self.started = False
        self.stopped = False
        self.record = {
            "available": True,
            "max_rss_bytes": 123456789,
            "sample_count": 3,
            "observational_only": True,
            "hard_cap": False,
        }

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True
        return dict(self.record)


def _fake_solver(cost, row, col, mu):
    return cost


class FakePolicy:
    def __init__(self):
        self.solver_function = _fake_solver
        self.solver_settings = {
            "max_iter": plan.PROTOCOL["ot_iterations"],
            "tol": plan.PROTOCOL["ot_tolerance"],
        }
        self.installation = {"installed_after_factory_build": True}
        self.last_grad_probe = {
            "grad_enabled": True,
            "inputs_require_grad": True,
            "raw_plan_requires_grad": True,
        }

    def metrics(self):
        return {"accepted": True, "fallback": "none"}


class FakePCM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transport_solver = None
        self.transport_for_loss = None
        self.mu = plan.MU


class FakeModel(torch.nn.Module):
    def __init__(self, choices):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.pcm = FakePCM()
        self.crr = None
        self.has_crr = False
        self.equation_recipe = {
            "choices": dict(choices),
            "pcm_enabled": True,
            "crr_enabled": False,
            "stage": "gt",
        }

    def export_upstream_state(self):
        return {
            "encoder.weight": torch.arange(4, dtype=torch.float32).reshape(2, 2),
        }


def verified_document(tmpdir, normalizer=preflight.DEFAULT_NORMALIZER):
    candidates = plan.build_candidates()
    payload = {
        "source_sha256": "a" * 64,
        "sources": {"fake.py": "b" * 64},
        "frozen": {
            "episode_metadata_sha256": preflight._sha256_bytes(
                plan.canonical_json(EPISODES).encode("utf-8")
            ),
        },
    }
    return {
        "payload": payload,
        "plan_path": str(Path(tmpdir) / "plan.json"),
        "file_sha256": "c" * 64,
        "canonical_sha256": "d" * 64,
        "approved_sha256": "d" * 64,
        "candidate_selection": preflight.select_candidate(
            candidates, normalizer=normalizer
        ),
        "episode_selection": preflight.select_episode(EPISODES),
        "candidates_sha256": preflight._sha256_bytes(
            plan.canonical_json(candidates).encode("utf-8")
        ),
        "episodes_sha256": preflight._sha256_bytes(
            plan.canonical_json(EPISODES).encode("utf-8")
        ),
        "counts": {"candidates": 96, "episodes": 6, "planned_probes": 576},
        "episode_indices": [record["index"] for record in EPISODES],
        "split": dict(plan.FROZEN_SPLIT),
    }


def fake_probe_factory(
    status="completed",
    *,
    restore_rng=True,
    mutate=False,
    raise_status=None,
    calls=None,
):
    calls = calls if calls is not None else []

    def probe(model, episode, candidate, *, guard, sequence, torch_mod=torch,
              device_type="cpu"):
        calls.append({
            "candidate_id": candidate["candidate_id"],
            "episode_index": episode["index"],
            "sequence": sequence,
        })
        if raise_status is not None:
            raise execute.FatalProbeError(
                "synthetic fatal probe", status=raise_status, phase="probe"
            )
        for stage in (
            "before_forward", "after_forward", "before_grad", "after_grad",
            "after_restore",
        ):
            guard(stage, sequence)

        snapshot = execute.rng_snapshot(torch_mod=torch_mod, device_type=device_type)
        random.random()
        np.random.rand()
        torch.rand(1)
        if restore_rng:
            execute.rng_restore(snapshot, torch_mod=torch_mod, device_type=device_type)
        if mutate:
            with torch.no_grad():
                model.encoder.weight.add_(1.0)

        failure = None
        if status != "completed":
            failure = {
                "status": status,
                "fatal": False,
                "phase": "forward",
                "exception_type": "SyntheticProbeFailure",
                "message": f"synthetic {status}",
                "subtype": "synthetic",
                "is_equation_evidence": status in {
                    "unsupported", "invalid_marginal", "nonfinite", "solver_cap"
                },
                "raw_eq9_overflow": False,
                "adapted_objective_reached": None,
                "details": None,
            }
        return {
            "schema": plan.SCHEMA_ROW,
            "sequence": sequence,
            "candidate_id": candidate["candidate_id"],
            "episode_index": episode["index"],
            "episode_sha256": episode["sha256"],
            "attempted": True,
            "completed": status == "completed",
            "status": status,
            "metrics": {"synthetic": True} if status == "completed" else None,
            "failure": failure,
            "state": {
                "parameter_unchanged": True,
                "state_restored": True,
                "rng_restored": True,
                "optimizer_updates": 0,
                "bank_updates": 0,
                "training_mode_used": True,
            },
        }

    return probe


def run_fake(
    tmpdir,
    *,
    status="completed",
    restore_rng=True,
    mutate=False,
    raise_status=None,
    guard=None,
    verify_author=EXPECTED_AUTHOR,
    normalizer=preflight.DEFAULT_NORMALIZER,
):
    verified = verified_document(tmpdir, normalizer=normalizer)
    out = Path(tmpdir) / "out"
    out.mkdir()
    guard = guard if guard is not None else FakeGuard()
    monitor = FakeMonitor()
    trace = []
    build_calls = []
    install_calls = []
    load_calls = []
    probe_calls = []
    verify_calls = []
    require_calls = []
    reset_calls = []

    def verify_inputs(payload):
        trace.append("verify_inputs")
        verify_calls.append(payload)
        return verify_author

    def require_xpu():
        trace.append("require_xpu")
        require_calls.append(True)

    def reset_peak():
        trace.append("reset_peak")
        reset_calls.append(True)

    def build_model(**kwargs):
        trace.append("build_model")
        build_calls.append(kwargs)
        return FakeModel(kwargs["choices"])

    def install_policy(model, candidate, *, protocol=None):
        trace.append("install_policy")
        install_calls.append((model, candidate, protocol))
        policy = FakePolicy()
        model.pcm.transport_solver = policy
        return policy

    def load_episode(record, *, device, torch_mod, np_mod):
        trace.append("load_episode")
        load_calls.append(dict(record))
        return {
            **dict(record),
            "support": torch.zeros(1, 3, 2, 2),
            "query": torch.zeros(1, 3, 2, 2),
            "mask": torch.ones(1, 2, 2, dtype=torch.bool),
            "target": torch.zeros(1, 2, 2, dtype=torch.long),
        }

    probe = fake_probe_factory(
        status, restore_rng=restore_rng, mutate=mutate,
        raise_status=raise_status, calls=probe_calls,
    )
    record = preflight._execute_preflight(
        verified,
        out,
        guard=guard,
        build_model_fn=build_model,
        install_policy_fn=install_policy,
        probe_episode_fn=probe,
        episode_loader_fn=load_episode,
        verify_inputs_fn=verify_inputs,
        require_xpu_fn=require_xpu,
        torch_mod=torch,
        device="cpu",
        reset_peak_fn=reset_peak,
        rss_monitor=monitor,
        use_alarm=False,
        _allow_test_inputs=True,
    )
    return {
        "record": record,
        "out": out,
        "verified": verified,
        "guard": guard,
        "monitor": monitor,
        "trace": trace,
        "build_calls": build_calls,
        "install_calls": install_calls,
        "load_calls": load_calls,
        "probe_calls": probe_calls,
        "verify_calls": verify_calls,
        "require_calls": require_calls,
        "reset_calls": reset_calls,
    }


class PlanPathTests(unittest.TestCase):
    def test_plan_only_subprocess_imports_no_torch_and_writes_nothing(self):
        script = f"""
import os, sys, tempfile
sys.path.insert(0, {str(EXPERIMENT)!r})
sys.path.insert(0, {str(ROOT)!r})
import plan, preflight
document = plan.build_plan()
tmp = tempfile.mkdtemp()
plan_path = os.path.join(tmp, "plan.json")
plan.write_plan(document, plan_path)
before = set(os.listdir(tmp))
rc = preflight.main([
    "--plan", plan_path,
    "--plan-sha256", document["plan_sha256"],
])
after = set(os.listdir(tmp))
assert rc == 0, rc
assert before == after, (before, after)
assert "torch" not in sys.modules, [m for m in sys.modules if m.startswith("torch")]
print("ok")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)

    def test_selection_is_by_exact_properties_not_position(self):
        self.assertEqual(TARGET["choices"], preflight.SELECTED_CHOICES)
        self.assertEqual(TARGET["loss"], "raw-eq9")
        reversed_candidates = list(reversed(plan.build_candidates()))
        selected = preflight.select_candidate(reversed_candidates)
        self.assertEqual(selected["candidate"]["candidate_id"], TARGET["candidate_id"])
        self.assertEqual(selected["matched_count"], 1)
        self.assertEqual(selected["candidate_index"], len(reversed_candidates) - 1)

        with self.assertRaises(ValueError):
            preflight.select_candidate(list(plan.build_candidates()) + [dict(TARGET)])
        decoy = json.loads(json.dumps(TARGET))
        decoy["choices"]["normalizer"] = "l1-dot-mean"
        with self.assertRaises(ValueError):
            preflight.select_candidate([decoy])

        selected_episode = preflight.select_episode(list(reversed(EPISODES)))
        self.assertEqual(selected_episode["episode"]["index"], 0)
        self.assertEqual(selected_episode["position"], len(EPISODES) - 1)
        with self.assertRaises(ValueError):
            preflight.select_episode(list(EPISODES) + [dict(EPISODES[0])])

    def test_normalizer_cli_allows_exactly_two_predeclared_values(self):
        self.assertEqual(tuple(preflight.SELECTABLE_NORMALIZERS), (SOFTMAX, ENERGY))
        self.assertEqual(preflight.DEFAULT_NORMALIZER, SOFTMAX)
        self.assertEqual(preflight.SELECTED_CHOICES["normalizer"], SOFTMAX)
        parser = preflight.build_parser()
        action = next(
            action for action in parser._actions if action.dest == "normalizer"
        )
        self.assertEqual(tuple(action.choices), (SOFTMAX, ENERGY))
        self.assertEqual(action.default, SOFTMAX)
        base = ["--plan", "plan.json", "--plan-sha256", "0" * 64]
        self.assertEqual(parser.parse_args(base).normalizer, SOFTMAX)
        for value in (SOFTMAX, ENERGY):
            self.assertEqual(
                parser.parse_args(base + ["--normalizer", value]).normalizer, value
            )
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(base + ["--normalizer", "l1-dot-mean"])

    def test_energy_candidate_is_unique_distinct_and_preserves_fixed_choices(self):
        candidates = plan.build_candidates()
        before = plan.canonical_json(candidates)
        softmax = preflight.select_candidate(candidates)
        energy = preflight.select_candidate(candidates, normalizer=ENERGY)

        self.assertEqual(softmax["candidate"]["candidate_id"], TARGET["candidate_id"])
        self.assertEqual(energy["matched_count"], 1)
        self.assertNotEqual(
            energy["candidate"]["candidate_id"], TARGET["candidate_id"]
        )
        expected = dict(TARGET["choices"])
        expected["normalizer"] = ENERGY
        self.assertEqual(energy["candidate"]["choices"], expected)
        self.assertEqual(energy["criteria"]["choices"], expected)
        for key in (
            "loss", "loss_is_paper_eq9", "pcm_enabled", "crr_enabled",
            "dice_enabled",
        ):
            self.assertEqual(energy["candidate"][key], TARGET[key])
        self.assertEqual(energy["criteria"]["loss"], "raw-eq9")

        reversed_selection = preflight.select_candidate(
            list(reversed(candidates)), normalizer=ENERGY
        )
        self.assertEqual(
            reversed_selection["candidate"]["candidate_id"],
            energy["candidate"]["candidate_id"],
        )
        self.assertEqual(
            reversed_selection["candidate_index"],
            len(candidates) - 1 - energy["candidate_index"],
        )

        with self.assertRaises(ValueError):
            preflight.select_candidate(
                candidates + [dict(energy["candidate"])], normalizer=ENERGY
            )
        without_energy = [
            candidate for candidate in candidates
            if candidate["choices"]["normalizer"] != ENERGY
        ]
        with self.assertRaises(ValueError):
            preflight.select_candidate(without_energy, normalizer=ENERGY)
        for unsupported in ("l1-dot-mean", "", None):
            with self.subTest(unsupported=unsupported), self.assertRaises(ValueError):
                preflight.select_candidate(candidates, normalizer=unsupported)

        # Selection is per-call: no module-level mutable selector changed and the
        # plan candidates are returned untouched.
        self.assertEqual(preflight.SELECTED_CHOICES["normalizer"], SOFTMAX)
        self.assertEqual(
            preflight.CANDIDATE_CRITERIA["choices"]["normalizer"], SOFTMAX
        )
        self.assertEqual(plan.canonical_json(candidates), before)

    def test_plan_only_evidence_reports_selected_normalizer_and_preflight_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            document = plan.build_plan()
            plan_path = Path(directory) / "plan.json"
            plan.write_plan(document, plan_path)
            verified = preflight.verify_plan_and_select(
                plan_path, document["plan_sha256"], normalizer=ENERGY,
            )
            self.assertEqual(verified["normalizer"], ENERGY)
            self.assertEqual(
                verified["candidate_selection"]["candidate"]["choices"]["normalizer"],
                ENERGY,
            )
            self.assertEqual(verified["episode_selection"]["episode"]["index"], 0)
            record = preflight.plan_only_record(verified)
            self.assertEqual(record["mode"], "plan-only")
            self.assertEqual(record["status"], "plan-verified")
            self.assertEqual(record["outputs"]["written"], [])
            self.assertEqual(record["selection"]["normalizer"], ENERGY)
            self.assertEqual(
                record["selection"]["candidate"]["choices"]["normalizer"], ENERGY
            )
            self.assertEqual(
                record["selection"]["candidate"]["criteria"]["choices"]["normalizer"],
                ENERGY,
            )
            self.assertEqual(record["selection"]["episode"]["index"], 0)
            self.assertEqual(
                record["selection"]["episode"]["sha256"],
                plan.FROZEN_EPISODES[0]["sha256"],
            )
            self.assertEqual(record["selection"]["counts"]["candidates"], 96)
            self.assertEqual(
                record["sources"]["preflight"]["sha256"],
                preflight.preflight_source_sha256(),
            )

            default_verified = preflight.verify_plan_and_select(
                plan_path, document["plan_sha256"],
            )
            self.assertEqual(default_verified["normalizer"], SOFTMAX)
            default_record = preflight.plan_only_record(default_verified)
            self.assertEqual(default_record["selection"]["normalizer"], SOFTMAX)
            self.assertEqual(verified["file_sha256"], default_verified["file_sha256"])
            self.assertEqual(
                verified["canonical_sha256"], default_verified["canonical_sha256"]
            )

            with self.assertRaises(ValueError):
                preflight.verify_plan_and_select(
                    plan_path, document["plan_sha256"], normalizer="l1-dot-mean",
                )

    def test_plan_only_main_propagates_normalizer_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            document = plan.build_plan()
            plan_path = Path(directory) / "plan.json"
            plan.write_plan(document, plan_path)
            before = sorted(path.name for path in Path(directory).iterdir())
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = preflight.main([
                    "--plan", str(plan_path),
                    "--plan-sha256", document["plan_sha256"],
                    "--normalizer", ENERGY,
                ])
            self.assertEqual(status, 0)
            printed = json.loads(output.getvalue())
            self.assertEqual(printed["selection"]["normalizer"], ENERGY)
            self.assertEqual(
                printed["sources"]["preflight"]["sha256"],
                preflight.preflight_source_sha256(),
            )
            self.assertEqual(
                sorted(path.name for path in Path(directory).iterdir()), before
            )
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(
                io.StringIO()
            ):
                preflight.main([
                    "--plan", str(plan_path),
                    "--plan-sha256", document["plan_sha256"],
                    "--normalizer", "l1-dot-mean",
                ])

    def test_frozen_plan_verification_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            document = plan.build_plan()
            plan_path = Path(directory) / "plan.json"
            plan.write_plan(document, plan_path)
            verified = preflight.verify_plan_and_select(
                plan_path, document["plan_sha256"]
            )
            self.assertEqual(
                verified["file_sha256"],
                hashlib.sha256(plan_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(verified["canonical_sha256"], document["plan_sha256"])
            self.assertEqual(verified["approved_sha256"], document["plan_sha256"])
            self.assertEqual(verified["counts"], {
                "candidates": 96, "episodes": 6, "planned_probes": 576,
            })
            self.assertEqual(verified["episode_indices"], [0, 1, 2, 4, 7, 8])
            self.assertEqual(
                verified["candidates_sha256"],
                hashlib.sha256(
                    plan.canonical_json(document["candidates"]).encode("utf-8")
                ).hexdigest(),
            )
            self.assertEqual(
                verified["episodes_sha256"],
                document["frozen"]["episode_metadata_sha256"],
            )
            self.assertEqual(
                verified["candidate_selection"]["candidate"]["candidate_id"],
                TARGET["candidate_id"],
            )
            self.assertEqual(
                verified["episode_selection"]["episode"]["sha256"],
                plan.FROZEN_EPISODES[0]["sha256"],
            )

            record = preflight.plan_only_record(verified)
            self.assertEqual(record["mode"], "plan-only")
            self.assertEqual(record["status"], "plan-verified")
            self.assertEqual(record["outputs"]["written"], [])
            self.assertFalse(record["execution"]["performed"])
            self.assertEqual(
                record["sources"]["preflight"]["sha256"],
                preflight.preflight_source_sha256(),
            )
            self.assertEqual(
                record["sources"]["plan"]["sources_sha256"],
                document["source_sha256"],
            )
            self.assertFalse(record["sources"]["teacher"]["verified"])
            self.assertIsNone(record["sources"]["teacher"]["author_state_sha256"])
            self.assertEqual(
                record["selection"]["candidate"]["candidate_id"],
                TARGET["candidate_id"],
            )
            self.assertEqual(record["selection"]["episode"]["index"], 0)

            with self.assertRaises(ValueError):
                preflight.verify_plan_and_select(plan_path, "0" * 64)

            payload = json.loads(json.dumps(document))
            payload["factors"]["optimizer_updates"] = 1
            with self.assertRaises(ValueError):
                preflight._require_fixed_plan(payload)

            records = [dict(record) for record in EPISODES]
            held = json.loads(json.dumps(records))
            held[0]["class_id"] = 2
            with self.assertRaises(ValueError):
                preflight._require_exact_frozen_episodes(held)

            patient = json.loads(json.dumps(records))
            patient[0]["support_patient"] = "1"
            with self.assertRaises(ValueError):
                preflight._require_exact_frozen_episodes(patient)

    def test_plan_only_rejects_explicit_output_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            document = plan.build_plan()
            plan_path = Path(directory) / "plan.json"
            plan.write_plan(document, plan_path)
            with self.assertRaises(SystemExit):
                preflight.main([
                    "--plan", str(plan_path),
                    "--plan-sha256", document["plan_sha256"],
                    "--out", str(Path(directory) / "out"),
                ])


class DeadlineAndMonitorTests(unittest.TestCase):
    def test_effective_deadline_uses_min_of_approved_and_max_seconds(self):
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        capped = preflight.effective_deadline(
            (now + timedelta(hours=1)).isoformat(), 900.0, now=now
        )
        self.assertEqual(capped["effective_deadline_utc"],
                         (now + timedelta(seconds=900)).isoformat())
        approved = preflight.effective_deadline(
            (now + timedelta(seconds=60)).isoformat(), 900.0, now=now
        )
        self.assertEqual(approved["effective_deadline_utc"],
                         (now + timedelta(seconds=60)).isoformat())
        self.assertEqual(approved["selected_by"],
                         "min(approved_deadline, now + max_seconds)")
        with self.assertRaises(ValueError):
            preflight.effective_deadline("2026-01-01T00:00:00", 900.0, now=now)
        with self.assertRaises(ValueError):
            preflight.effective_deadline((now + timedelta(hours=1)).isoformat(), 0.0, now=now)

    def test_cpu_rss_monitor_is_bounded_and_observational(self):
        monitor = preflight._CpuRssMonitor(
            reader=lambda: 123456,
            source="synthetic",
            interval=0.01,
            max_samples=50,
        ).start()
        time.sleep(0.05)
        record = monitor.stop()
        self.assertTrue(record["available"])
        self.assertEqual(record["max_rss_bytes"], 123456)
        self.assertGreaterEqual(record["sample_count"], 1)
        self.assertLessEqual(record["sample_count"], 50)
        self.assertTrue(record["bounded"])
        self.assertTrue(record["observational_only"])
        self.assertFalse(record["hard_cap"])
        self.assertTrue(record["stopped_cleanly"])

        empty = preflight._CpuRssMonitor(
            reader=lambda: None, source="synthetic-empty",
            interval=0.01, max_samples=5,
        ).start()
        empty_record = empty.stop()
        self.assertFalse(empty_record["available"])
        self.assertTrue(empty_record["observational_only"])
        self.assertIsNone(empty_record["max_rss_bytes"])
        self.assertIsNotNone(empty_record["reason"])


class SyntheticExecutionTests(unittest.TestCase):
    def test_single_candidate_single_probe_completed_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            run = run_fake(directory)
            record = run["record"]
            self.assertTrue(record["synthetic_test_inputs"])
            self.assertEqual(record["status"], "completed")
            self.assertFalse(record["fatal"])
            self.assertEqual(record["execution"]["counts"], {
                "planned": 1, "attempted": 1, "completed": 1,
                "failed": 0, "not_attempted": 0,
            })
            self.assertEqual(record["execution"]["model_builds"], 1)
            self.assertEqual(record["execution"]["random_seed"], plan.SEED)
            self.assertEqual(record["execution"]["seeded_streams"], ["python", "numpy", "torch_cpu"])
            self.assertEqual(record["execution"]["episode_loads"], 1)
            self.assertEqual(record["execution"]["probe_attempts"], 1)
            self.assertEqual(record["execution"]["optimizer_updates"], 0)
            self.assertEqual(record["execution"]["bank_updates"], 0)
            self.assertFalse(record["execution"]["held_arrays_accessed"])
            self.assertFalse(record["execution"]["evaluation_manifest_accessed"])
            self.assertFalse(record["execution"]["scoring"])

            self.assertEqual(len(run["build_calls"]), 1)
            build = run["build_calls"][0]
            self.assertEqual(build["choices"], TARGET["choices"])
            self.assertIs(build["pcm_enabled"], True)
            self.assertIs(build["crr_enabled"], False)
            self.assertEqual(build["stage"], "gt")
            self.assertEqual(build["teacher"], str(plan.TEACHER_PATH))
            self.assertEqual(build["teacher_sha256"], plan.TEACHER_SHA256)
            self.assertEqual(build["teacher_state_key"], plan.TEACHER_STATE_KEY)
            self.assertEqual(build["coco_weights"], str(plan.COCO_PATH))
            self.assertEqual(build["coco_sha256"], plan.COCO_SHA256)
            self.assertEqual(build["initialization_seed"], plan.SEED)

            self.assertEqual(len(run["load_calls"]), 1)
            self.assertEqual(run["load_calls"][0]["index"], 0)
            self.assertEqual(run["load_calls"][0]["sha256"], plan.FROZEN_EPISODES[0]["sha256"])
            self.assertEqual(len(run["probe_calls"]), 1)
            self.assertEqual(run["probe_calls"][0]["candidate_id"], TARGET["candidate_id"])
            self.assertEqual(run["probe_calls"][0]["episode_index"], 0)
            self.assertEqual(run["probe_calls"][0]["sequence"], 1)
            self.assertEqual(len(run["verify_calls"]), 1)
            self.assertEqual(len(run["require_calls"]), 1)
            self.assertEqual(len(run["reset_calls"]), 1)
            self.assertEqual(
                run["trace"],
                [
                    "require_xpu", "verify_inputs", "reset_peak", "build_model",
                    "install_policy", "load_episode",
                ],
            )

            observed = record["guard"]["observed_stages"]
            for stage in preflight.REQUIRED_GUARD_STAGES:
                self.assertIn(stage, observed)
            self.assertIn("after_preflight", observed)
            self.assertTrue(record["guard"]["peak_reset_before_model"])
            self.assertEqual(record["guard"]["max_bytes"], plan.MAX_BYTES)
            self.assertEqual(record["execution"]["device"], "cpu")
            self.assertFalse(record["execution"]["cpu_model_fallback"])

            restoration = record["restoration"]
            self.assertTrue(restoration["parameter_unchanged"])
            self.assertTrue(restoration["state_restored"])
            self.assertTrue(restoration["rng_restored"])
            self.assertEqual(restoration["optimizer_updates"], 0)
            self.assertEqual(restoration["bank_updates"], 0)

            self.assertTrue(record["precision_policy"]["installed"])
            self.assertEqual(record["precision_policy"]["class"], "FakePolicy")
            self.assertTrue(record["precision_policy"]["factory_recipe_unchanged"])
            self.assertEqual(
                record["model"]["author_state_sha256"], EXPECTED_AUTHOR
            )
            self.assertTrue(record["model"]["author_state_matches_verified_teacher"])
            self.assertEqual(
                record["sources"]["teacher"]["author_state_sha256"], EXPECTED_AUTHOR
            )
            self.assertTrue(record["sources"]["teacher"]["verified"])
            self.assertEqual(
                record["sources"]["plan"]["sources_sha256"], "a" * 64
            )
            self.assertEqual(
                record["sources"]["preflight"]["sha256"],
                preflight.preflight_source_sha256(),
            )
            self.assertEqual(record["selection"]["candidate"]["matched_count"], 1)
            self.assertEqual(record["selection"]["episode"]["matched_count"], 1)
            self.assertEqual(record["selection"]["episode"]["index"], 0)
            self.assertEqual(
                record["selection"]["episode"]["sha256"],
                plan.FROZEN_EPISODES[0]["sha256"],
            )
            self.assertEqual(record["selection"]["counts"]["planned_probes"], 576)

            record_path = Path(record["outputs"]["record"])
            probe_path = Path(record["outputs"]["probe_row"])
            self.assertTrue(record_path.is_file())
            self.assertTrue(probe_path.is_file())
            self.assertEqual(
                record["probe"]["row_sha256"],
                hashlib.sha256(probe_path.read_bytes()).hexdigest(),
            )
            saved = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "completed")
            self.assertEqual(saved["execution"]["counts"]["completed"], 1)
            self.assertTrue(run["monitor"].started)
            self.assertTrue(run["monitor"].stopped)
            self.assertEqual(record["cpu_rss"]["max_rss_bytes"], 123456789)

    def test_execution_propagates_selected_energy_normalizer(self):
        candidates = plan.build_candidates()
        energy = preflight.select_candidate(candidates, normalizer=ENERGY)
        energy_id = energy["candidate"]["candidate_id"]
        self.assertNotEqual(energy_id, TARGET["candidate_id"])
        expected = dict(TARGET["choices"])
        expected["normalizer"] = ENERGY
        with tempfile.TemporaryDirectory() as directory:
            run = run_fake(directory, normalizer=ENERGY)
            record = run["record"]
            self.assertEqual(record["status"], "completed")
            self.assertFalse(record["fatal"])
            self.assertEqual(record["selection"]["normalizer"], ENERGY)
            self.assertEqual(
                record["selection"]["candidate"]["choices"]["normalizer"], ENERGY
            )
            self.assertEqual(
                record["selection"]["candidate"]["candidate_id"], energy_id
            )
            self.assertEqual(record["selection"]["episode"]["index"], 0)
            self.assertEqual(
                record["selection"]["episode"]["sha256"],
                plan.FROZEN_EPISODES[0]["sha256"],
            )

            self.assertEqual(len(run["build_calls"]), 1)
            choices = run["build_calls"][0]["choices"]
            self.assertEqual(choices, expected)
            self.assertEqual(choices["normalizer"], ENERGY)
            self.assertEqual(len(run["probe_calls"]), 1)
            self.assertEqual(run["probe_calls"][0]["candidate_id"], energy_id)
            self.assertEqual(run["probe_calls"][0]["episode_index"], 0)
            self.assertEqual(
                record["sources"]["preflight"]["sha256"],
                preflight.preflight_source_sha256(),
            )
            self.assertEqual(record["execution"]["counts"], {
                "planned": 1, "attempted": 1, "completed": 1,
                "failed": 0, "not_attempted": 0,
            })
            self.assertEqual(record["execution"]["optimizer_updates"], 0)
            self.assertEqual(record["execution"]["bank_updates"], 0)
            saved = json.loads(
                Path(record["outputs"]["record"]).read_text(encoding="utf-8")
            )
            self.assertEqual(saved["status"], "completed")
            self.assertEqual(saved["selection"]["normalizer"], ENERGY)
            self.assertEqual(saved["selection"]["candidate"]["choices"], expected)
            self.assertEqual(preflight.SELECTED_CHOICES["normalizer"], SOFTMAX)

    def test_probe_evidence_statuses_remain_distinct(self):
        for status in ("invalid_marginal", "solver_cap", "nonfinite", "unsupported"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                run = run_fake(directory, status=status)
                record = run["record"]
                self.assertEqual(record["status"], "failed")
                self.assertFalse(record["fatal"])
                self.assertEqual(record["probe"]["status"], status)
                self.assertEqual(record["failure"]["status"], status)
                self.assertEqual(record["execution"]["counts"], {
                    "planned": 1, "attempted": 1, "completed": 0,
                    "failed": 1, "not_attempted": 0,
                })
                self.assertFalse(record["failure"]["fatal"])

    def test_fatal_probe_statuses_abort_without_retry(self):
        for status in ("resource", "implementation", "provenance"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                run = run_fake(directory, raise_status=status)
                record = run["record"]
                self.assertEqual(record["status"], "aborted")
                self.assertTrue(record["fatal"])
                self.assertEqual(record["failure"]["status"], status)
                self.assertEqual(record["probe"]["status"], status)
                self.assertEqual(record["execution"]["counts"], {
                    "planned": 1, "attempted": 1, "completed": 0,
                    "failed": 1, "not_attempted": 0,
                })
                self.assertEqual(len(run["build_calls"]), 1)
                self.assertEqual(len(run["probe_calls"]), 1)

    def test_unknown_allocator_statistics_fail_closed_before_build(self):
        with tempfile.TemporaryDirectory() as directory:
            guard = FailingGuard()
            run = run_fake(directory, guard=guard)
            record = run["record"]
            self.assertEqual(record["status"], "aborted")
            self.assertTrue(record["fatal"])
            self.assertEqual(record["failure"]["status"], "resource")
            self.assertEqual(len(run["build_calls"]), 0)
            self.assertEqual(record["execution"]["counts"]["attempted"], 0)
            self.assertEqual(record["execution"]["counts"]["not_attempted"], 1)
            self.assertEqual(record["guard"]["samples"][0]["stage"], "before_model")
            self.assertIsNotNone(record["guard"]["samples"][0]["error"])

    def test_rng_and_model_mutation_are_detected_even_if_row_claims_success(self):
        with tempfile.TemporaryDirectory() as directory:
            run = run_fake(directory, restore_rng=False)
            record = run["record"]
            self.assertEqual(record["status"], "aborted")
            self.assertEqual(record["failure"]["status"], "implementation")
            self.assertFalse(record["restoration"]["rng_restored"])
            self.assertEqual(record["probe"]["status"], "completed")
            self.assertTrue(record["probe"]["invalidated_by_preflight"])
            self.assertEqual(record["execution"]["counts"]["completed"], 0)
            self.assertEqual(record["execution"]["counts"]["failed"], 1)

        with tempfile.TemporaryDirectory() as directory:
            run = run_fake(directory, mutate=True)
            record = run["record"]
            self.assertEqual(record["status"], "aborted")
            self.assertEqual(record["failure"]["status"], "implementation")
            self.assertFalse(record["restoration"]["parameter_unchanged"])
            self.assertFalse(record["restoration"]["state_restored"])
            self.assertTrue(record["probe"]["invalidated_by_preflight"])
            self.assertEqual(record["execution"]["counts"]["completed"], 0)
            self.assertEqual(record["execution"]["counts"]["failed"], 1)

    def test_built_author_state_mismatch_is_provenance_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            run = run_fake(directory, verify_author="f" * 64)
            record = run["record"]
            self.assertEqual(record["status"], "aborted")
            self.assertTrue(record["fatal"])
            self.assertEqual(record["failure"]["status"], "provenance")
            self.assertEqual(len(run["build_calls"]), 1)
            self.assertEqual(len(run["probe_calls"]), 0)
            self.assertEqual(record["execution"]["counts"]["attempted"], 0)

    def test_existing_outputs_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            verified = verified_document(directory)
            out = Path(directory) / "out"
            out.mkdir()
            (out / "preflight.json").write_text("existing\n", encoding="utf-8")
            called = []
            with self.assertRaises(FileExistsError):
                preflight._execute_preflight(
                    verified,
                    out,
                    guard=FakeGuard(),
                    build_model_fn=lambda **kwargs: called.append("build"),
                    install_policy_fn=lambda *args, **kwargs: called.append("install"),
                    probe_episode_fn=lambda *args, **kwargs: called.append("probe"),
                    episode_loader_fn=lambda *args, **kwargs: called.append("load"),
                    verify_inputs_fn=lambda payload: EXPECTED_AUTHOR,
                    require_xpu_fn=lambda: called.append("require"),
                    torch_mod=torch,
                    device="cpu",
                    reset_peak_fn=lambda: called.append("reset"),
                    rss_monitor=FakeMonitor(),
                    use_alarm=False,
                    _allow_test_inputs=True,
                )
            self.assertEqual(called, [])
            self.assertEqual((out / "preflight.json").read_text(encoding="utf-8"),
                             "existing\n")
            (out / "probe.json").write_text("existing probe\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                preflight._execute_preflight(
                    verified,
                    out,
                    guard=FakeGuard(),
                    build_model_fn=lambda **kwargs: called.append("build"),
                    install_policy_fn=lambda *args, **kwargs: called.append("install"),
                    probe_episode_fn=lambda *args, **kwargs: called.append("probe"),
                    episode_loader_fn=lambda *args, **kwargs: called.append("load"),
                    verify_inputs_fn=lambda payload: EXPECTED_AUTHOR,
                    require_xpu_fn=lambda: called.append("require"),
                    torch_mod=torch,
                    device="cpu",
                    reset_peak_fn=lambda: called.append("reset"),
                    rss_monitor=FakeMonitor(),
                    use_alarm=False,
                    _allow_test_inputs=True,
                )

    def test_output_directory_creation_refuses_existing_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            existing_dir = Path(directory) / "existing"
            existing_dir.mkdir()
            with self.assertRaises(FileExistsError):
                execute.create_output_root(existing_dir)
            existing_file = Path(directory) / "file"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                execute.create_output_root(existing_file)
            fresh = Path(directory) / "fresh"
            self.assertEqual(execute.create_output_root(fresh), fresh)
            self.assertTrue(fresh.is_dir())


if __name__ == "__main__":
    unittest.main()
