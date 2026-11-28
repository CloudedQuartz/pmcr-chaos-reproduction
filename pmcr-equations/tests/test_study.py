"""CPU-only tests for the plan/execute staged-study driver.

Children are mocked.  No Torch, XPU, clinical archive or checkpoint is loaded.
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import study

from equation_pmcr.registry import AXES

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _base_choices():
    return json.loads((ROOT / "examples" / "standard-sinkhorn.json").read_text())


class StudyFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / "batch"
        split = {
            "train_ids": ["train-a", "train-b"],
            "query_ids": ["query-a"],
            "support_id": "support-a",
            "train_classes": [1, 3, 4],
            "novel_classes": [2],
        }
        self.gt = self.base / "gt.json"
        self.ssl = self.base / "ssl.json"
        _write(self.gt, {"stage": "gt", "num_organs": 4, "split": split,
                         "episodes": ["gt.npz"]})
        _write(self.ssl, {"stage": "ssl", "num_organs": 4, "split": split,
                          "episodes": ["ssl.npz"]})
        self.auth = self.base / "authorization.json"
        _write(self.auth, {
            "wall_deadline_utc": "2099-01-01T00:00:00+00:00",
            "maximum_batch_seconds": 172800,
            "maximum_gt_optimizer_updates_per_arm": 1000,
        })
        self.weights = self.base / "coco.bin"
        self.weights.write_bytes(b"not-a-real-checkpoint")
        import hashlib
        self.sha = hashlib.sha256(self.weights.read_bytes()).hexdigest()

    def tearDown(self):
        self.temp.cleanup()

    def plan(self, **overrides):
        kwargs = dict(
            gt_manifest=self.gt,
            ssl_manifest=self.ssl,
            authorization=self.auth,
            coco_weights=self.weights,
            coco_sha256=self.sha,
            root=self.root,
            phase="all",
        )
        kwargs.update(overrides)
        return study.build_plan(**kwargs)


class FakeProcess:
    def __init__(self, pid, returncode=0):
        self.pid = pid
        self._returncode = returncode
        self.signals = []

    def wait(self, timeout=None):
        return self._returncode

    def send_signal(self, signum):
        self.signals.append(signum)


class FakePopen:
    """Writes success/failure evidence for the job named by ``--out``."""

    def __init__(self, behavior=None):
        self.commands = []
        self.behavior = behavior or (lambda job_id, command: ("success", None))

    def __call__(self, command, **kwargs):
        self.commands.append(list(command))
        out = Path(command[command.index("--out") + 1])
        job_id = out.name
        kind, detail = self.behavior(job_id, command)
        out.mkdir(parents=True)
        if kind == "success":
            stage = command[command.index("--stage") + 1]
            checkpoint = out / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint-" + job_id.encode())
            import hashlib
            summary = {
                "status": "completed",
                "stage": stage,
                "steps_requested": 1000,
                "steps_completed": 1000,
                "optimizer_steps": 1000,
                "samples": 1000,
                "bank_updates": 0,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
            _write(out / "summary.json", summary)
            _write(out / "source-integrity.json", {
                "local_sources_unchanged": True,
                "upstream_unchanged": True,
            })
            return FakeProcess(10000 + len(self.commands), 0)
        if kind == "failure":
            _write(out / "failure.json", {
                "status": "failed",
                "steps_completed": 0,
                "optimizer_steps": 0,
                "error": {"type": detail or "RuntimeError", "message": "recorded failure"},
            })
            return FakeProcess(10000 + len(self.commands), 1)
        raise AssertionError(f"unknown fake behavior {kind}")

    @property
    def started_ids(self):
        return [Path(c[c.index("--out") + 1]).name for c in self.commands]


def _free_usage(_path):
    return SimpleNamespace(free=10_000 * GIB, total=20_000 * GIB, used=0)


class PlanTests(StudyFixture):
    def test_exactly_54_jobs_and_48_registered_pcm_cells(self):
        plan = self.plan()
        jobs = plan["jobs"]
        self.assertEqual(len(jobs), 54)
        self.assertEqual(plan["counts"], {"jobs": 54, "baseline": 1, "teacher": 1,
                                          "controls": 4, "pcm": 48})
        self.assertEqual([j["kind"] for j in jobs[:6]],
                         ["baseline", "teacher", "control", "control", "control", "control"])
        controls = [j for j in jobs if j["kind"] == "control"]
        self.assertEqual([(j["factors"]["pcm"], j["factors"]["crr"], j["factors"]["dice"])
                          for j in controls],
                         [(False, False, False), (False, False, True),
                          (False, True, False), (False, True, True)])
        pcm = [j for j in jobs if j["kind"] == "pcm"]
        self.assertEqual(len({j["id"] for j in pcm}), 48)
        self.assertEqual(len({json.dumps(j["choices"], sort_keys=True) for j in pcm}), 48)
        for job in pcm:
            self.assertTrue(job["factors"]["pcm"])
            self.assertTrue(job["factors"]["crr"])
            self.assertTrue(job["factors"]["dice"])
            self.assertEqual(job["choices"]["lifecycle"], "ssl-to-gt")
            self.assertEqual(job["choices"]["transport"], "standard-sinkhorn")
            self.assertEqual(job["max_seconds"], 1800.0)
            self.assertEqual(job["steps"], 1000)
            self.assertEqual(job["dependencies"], ["coco-gt-baseline", "ssl-teacher"])
            for axis in study.PCM_AXES:
                self.assertIn(job["choices"][axis], {c.name for c in AXES[axis]})
        # All five registered axes really vary over the 48 cells.
        for axis, expected in zip(study.PCM_AXES, study.EXPECTED_PCM_AXIS_COUNTS):
            self.assertEqual(len({j["choices"][axis] for j in pcm}), expected)
        self.assertEqual(study.PCM_AXES,
                         ("normalizer", "head_init", "svd_convention",
                          "svd_gradient", "transport_gradient"))
        baseline = next(j for j in jobs if j["kind"] == "baseline")
        self.assertEqual(baseline["choices"]["lifecycle"], "coco-to-gt")
        self.assertEqual(baseline["dependencies"], [])
        teacher = next(j for j in jobs if j["kind"] == "teacher")
        self.assertEqual(teacher["stage"], "ssl")
        self.assertEqual(teacher["dependencies"], ["coco-gt-baseline"])
        for job in jobs:
            self.assertEqual(job["steps"], 1000)
            self.assertLessEqual(job["steps"], plan["authorization"][
                "maximum_gt_optimizer_updates_per_arm"])
            if job["kind"] == "pcm":
                self.assertEqual(job["max_seconds"], 1800.0)
            else:
                self.assertEqual(job["max_seconds"], 3600.0)

    def test_plan_imports_no_torch_and_spawns_no_children(self):
        code = (
            "import sys, json; import study; "
            "from pathlib import Path; "
            f"p=study.build_plan({str(self.gt)!r},{str(self.ssl)!r},{str(self.auth)!r},"
            f"{str(self.weights)!r},{self.sha!r},{str(self.root)!r}); "
            "assert len(p['jobs'])==54; "
            "assert 'torch' not in sys.modules and 'torchvision' not in sys.modules; "
            "print(json.dumps({'jobs': len(p['jobs'])}))"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["jobs"], 54)
        self.assertFalse(self.root.exists())

    def test_default_planner_uses_no_popen_and_main_prints_json(self):
        argv = ["--gt-manifest", str(self.gt), "--ssl-manifest", str(self.ssl),
                "--authorization", str(self.auth), "--coco-weights", str(self.weights),
                "--coco-sha256", self.sha, "--root", str(self.root)]
        with mock.patch.object(study, "execute_plan",
                               side_effect=AssertionError("child")):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(study.main(argv), 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["schema"], study.SCHEMA_PLAN)
        self.assertEqual(len(payload["jobs"]), 54)
        self.assertFalse(self.root.exists())

    def test_rejects_non_1000_steps_and_bad_authorization_cap(self):
        with self.assertRaises(ValueError):
            self.plan(steps=999)
        _write(self.auth, {
            "wall_deadline_utc": "2099-01-01T00:00:00+00:00",
            "maximum_batch_seconds": 172800,
            "maximum_gt_optimizer_updates_per_arm": 999,
        })
        with self.assertRaises(ValueError):
            self.plan()
        _write(self.auth, {
            "wall_deadline_utc": "2099-01-01T00:00:00+00:00",
            "maximum_batch_seconds": 172800,
            "maximum_gt_optimizer_updates_per_arm": 2000,
        })
        plan = self.plan(steps=999) if False else self.plan()
        self.assertEqual(plan["fixed"]["steps"], 1000)

    def test_coco_hash_and_manifest_stage_are_strict(self):
        with self.assertRaises(ValueError):
            self.plan(coco_sha256="0" * 64)
        _write(self.ssl, {"stage": "gt", "num_organs": 4,
                          "split": json.loads(self.gt.read_text())["split"],
                          "episodes": ["ssl.npz"]})
        with self.assertRaises(ValueError):
            self.plan()

    def test_frozen_hashes_cover_choices_protocol_manifests_and_sources(self):
        plan = self.plan()
        self.assertEqual(plan["authorization"]["sha256"], study._sha256_file(self.auth))
        self.assertEqual(plan["coco"]["sha256"], self.sha)
        self.assertEqual(plan["manifests"]["gt"]["sha256"], study._sha256_file(self.gt))
        self.assertEqual(plan["manifests"]["ssl"]["sha256"], study._sha256_file(self.ssl))
        self.assertIn("study.py", plan["source_manifest"])
        self.assertIn("equation_pmcr/cli.py", plan["source_manifest"])
        self.assertIn("tests/test_study.py", plan["test_manifest"])
        self.assertEqual(plan["defaults"]["choices_sha256"],
                         study._sha256_file(ROOT / "examples/standard-sinkhorn.json"))


class ExecutionTests(StudyFixture):
    def test_no_clobber_refuses_existing_outputs(self):
        self.root.mkdir()
        (self.root / "runs").mkdir()
        with self.assertRaises(FileExistsError):
            study.execute_plan(self.plan(), popen=FakePopen(), disk_usage=_free_usage)
        self.assertFalse((self.root / "execution-plan.json").exists())

    def test_baseline_phase_is_exclusive_durable_and_single_attempt(self):
        plan = self.plan(phase="baseline")
        fake = FakePopen()
        summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        self.assertEqual(fake.started_ids, ["coco-gt-baseline"])
        self.assertEqual(summary["status"], "partial")  # baseline phase only
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(summary["selected_jobs"], 1)
        baseline = next(j for j in summary["jobs"] if j["id"] == "coco-gt-baseline")
        self.assertEqual(baseline["status"], "complete")
        self.assertEqual(baseline["counts"]["optimizer_steps"], 1000)
        self.assertEqual(baseline["attempts"], 1)
        self.assertTrue((self.root / "execution-plan.json").is_file())
        self.assertTrue((self.root / "study-summary.json").is_file())
        self.assertTrue((self.root / "runs/coco-gt-baseline/summary.json").is_file())
        self.assertTrue((self.root / "logs/coco-gt-baseline.log").is_file())
        self.assertTrue((self.root / "coco-gt-baseline.pid").is_file())
        events = [json.loads(line) for line in
                  (self.root / "events.jsonl").read_text().splitlines()]
        self.assertEqual([e["event"] for e in events], ["start", "end"])
        self.assertEqual(events[0]["pid"], events[1]["pid"])
        self.assertEqual(events[1]["counts"]["optimizer_steps"], 1000)
        for job in summary["jobs"]:
            if job["id"] != "coco-gt-baseline":
                self.assertEqual(job["status"], "not-selected")
        # A second launch cannot reuse the immutable plan/run output.
        with self.assertRaises(FileExistsError):
            study.execute_plan(plan, popen=FakePopen(), disk_usage=_free_usage)

    def test_baseline_failure_blocks_all_remaining_jobs(self):
        plan = self.plan()
        fake = FakePopen(lambda job_id, command: ("failure", "RuntimeError"))
        summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        self.assertEqual(fake.started_ids, ["coco-gt-baseline"])
        self.assertEqual(summary["attempts"], 1)
        baseline = next(j for j in summary["jobs"] if j["id"] == "coco-gt-baseline")
        self.assertEqual(baseline["status"], "training-failure")
        blocked = [j for j in summary["jobs"] if j["id"] != "coco-gt-baseline"]
        self.assertEqual(len(blocked), 53)
        self.assertTrue(all(j["status"] == "blocked" for j in blocked))
        self.assertFalse(summary["baseline_validated"])

    def test_teacher_must_complete_1000_with_true_integrity(self):
        plan = self.plan()

        def behavior(job_id, command):
            if job_id == "coco-gt-baseline":
                return "success", None
            if job_id == "ssl-teacher":
                # Successful-looking summary with false source integrity.
                return "teacher_false_integrity", None
            return "success", None

        class TeacherBadPopen(FakePopen):
            def __call__(self, command, **kwargs):
                kind, detail = self.behavior(Path(command[command.index("--out") + 1]).name, command)
                if kind != "teacher_false_integrity":
                    return super().__call__(command, **kwargs)
                self.commands.append(list(command))
                out = Path(command[command.index("--out") + 1])
                out.mkdir(parents=True)
                checkpoint = out / "checkpoint.pt"
                checkpoint.write_bytes(b"bad-teacher")
                import hashlib
                _write(out / "summary.json", {
                    "status": "completed", "stage": "ssl",
                    "steps_requested": 1000, "steps_completed": 1000,
                    "optimizer_steps": 1000, "samples": 1000, "bank_updates": 0,
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                })
                _write(out / "source-integrity.json", {
                    "local_sources_unchanged": False,
                    "upstream_unchanged": True,
                })
                return FakeProcess(99999, 0)

        fake = TeacherBadPopen(behavior)
        summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        self.assertEqual(fake.started_ids, ["coco-gt-baseline", "ssl-teacher"])
        teacher = next(j for j in summary["jobs"] if j["id"] == "ssl-teacher")
        self.assertEqual(teacher["status"], "training-failure")
        self.assertIsNone(summary["teacher"])
        for job in summary["jobs"]:
            if job["kind"] in ("control", "pcm"):
                self.assertEqual(job["status"], "blocked")

    def test_teacher_failure_blocks_controls_but_not_baseline(self):
        plan = self.plan()
        fake = FakePopen(lambda job_id, command: (
            ("failure", "NotImplementedError") if job_id == "ssl-teacher" else ("success", None)
        ))
        summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        self.assertEqual(fake.started_ids, ["coco-gt-baseline", "ssl-teacher"])
        teacher = next(j for j in summary["jobs"] if j["id"] == "ssl-teacher")
        self.assertEqual(teacher["status"], "not-implemented")
        self.assertIsNone(summary["teacher"])

    def test_failed_control_does_not_eliminate_registered_pcm_jobs(self):
        plan = self.plan()

        def behavior(job_id, command):
            if job_id == "control-10":
                return "failure", "RuntimeError"
            return "success", None

        fake = FakePopen(behavior)
        summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        self.assertEqual(len(fake.started_ids), 54)
        self.assertIn("control-10", fake.started_ids)
        control = next(j for j in summary["jobs"] if j["id"] == "control-10")
        self.assertEqual(control["status"], "training-failure")
        pcm = [j for j in summary["jobs"] if j["kind"] == "pcm"]
        self.assertEqual(len(pcm), 48)
        self.assertTrue(all(j["status"] == "complete" for j in pcm))
        self.assertEqual(summary["attempts"], 54)
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["status_counts"]["complete"], 53)
        self.assertEqual(summary["status_counts"]["training-failure"], 1)
        # Controls receive the exact completed teacher binding.
        teacher = summary["teacher"]
        for command, job_id in zip(fake.commands, fake.started_ids):
            if job_id.startswith(("control-", "pcm-")):
                self.assertEqual(command[command.index("--teacher") + 1], teacher["path"])
                self.assertEqual(command[command.index("--teacher-sha256") + 1],
                                 teacher["sha256"])
                self.assertEqual(command[command.index("--teacher-state-key") + 1],
                                 "upstream_model")
                self.assertEqual(command[command.index("--steps") + 1], "1000")
                self.assertEqual(command[command.index("--authorization") + 1],
                                 str(self.auth.resolve()))

    def test_source_change_stops_queue_and_retains_no_new_launch(self):
        plan = self.plan(phase="baseline")
        expected = {"local_sources": plan["source_manifest"], "upstream": plan["upstream"]}
        changed = {"local_sources": {**plan["source_manifest"], "study.py": "0" * 64},
                   "upstream": plan["upstream"]}
        fake = FakePopen()
        with mock.patch.object(study, "_audit_snapshot", side_effect=[expected, changed]):
            summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        baseline = next(j for j in summary["jobs"] if j["id"] == "coco-gt-baseline")
        self.assertEqual(baseline["status"], "training-failure")
        self.assertIn("source audit changed", baseline["reason"])
        self.assertEqual(summary["stop_reason"], "source-changed")
        self.assertEqual(len(fake.started_ids), 1)

    def test_manifest_change_is_rejected_before_child(self):
        plan = self.plan(phase="baseline")
        self.gt.write_text(self.gt.read_text() + "\n", encoding="utf-8")
        fake = FakePopen()
        summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        self.assertEqual(fake.started_ids, [])
        baseline = next(j for j in summary["jobs"] if j["id"] == "coco-gt-baseline")
        self.assertEqual(baseline["status"], "input-invalid")
        self.assertEqual(summary["stop_reason"], "manifest-changed")

    def test_disk_guard_stops_before_launch(self):
        plan = self.plan(phase="baseline")
        fake = FakePopen()
        low = lambda _path: SimpleNamespace(free=GIB, total=100 * GIB, used=0)
        summary = study.execute_plan(plan, popen=fake, disk_usage=low)
        self.assertEqual(fake.started_ids, [])
        baseline = next(j for j in summary["jobs"] if j["id"] == "coco-gt-baseline")
        self.assertEqual(baseline["status"], "resource")
        self.assertEqual(summary["stop_reason"], "resource")

    def test_expired_authorization_launches_nothing(self):
        _write(self.auth, {
            "wall_deadline_utc": "2000-01-01T00:00:00+00:00",
            "maximum_batch_seconds": 172800,
            "maximum_gt_optimizer_updates_per_arm": 1000,
        })
        plan = self.plan(phase="baseline")
        fake = FakePopen()
        summary = study.execute_plan(plan, popen=fake, disk_usage=_free_usage)
        self.assertEqual(fake.started_ids, [])
        baseline = next(j for j in summary["jobs"] if j["id"] == "coco-gt-baseline")
        self.assertEqual(baseline["status"], "timeout")
        self.assertEqual(summary["stop_reason"], "authorization-deadline")


class UnitTests(unittest.TestCase):
    def test_teacher_validation_requires_exact_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.pt"
            checkpoint.write_bytes(b"teacher")
            import hashlib
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            good = {
                "status": "completed", "stage": "ssl", "steps_requested": 1000,
                "steps_completed": 1000, 'optimizer_steps': 1000, 'bank_updates': 0,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": digest,
            }
            binding = study.validate_teacher(good, True)
            self.assertEqual(binding["state_key"], "upstream_model")
            self.assertEqual(binding["sha256"], digest)
            self.assertIsNone(study.validate_teacher(good, False))
            self.assertIsNone(study.validate_teacher({**good, "steps_completed": 999}, True))
            self.assertIsNone(study.validate_teacher({**good, "stage": "gt"}, True))
            self.assertIsNone(study.validate_teacher(
                {**good, "checkpoint_sha256": "0" * 64}, True))

    def test_unknown_update_counts_are_not_fabricated_as_zero(self):
        self.assertIsNone(study._counts(None, None)['optimizer_steps'])
        self.assertIsNone(study._counts({'status': 'completed'}, None)['optimizer_steps'])
        self.assertEqual(study._counts(None, {'optimizer_steps': 0})['optimizer_steps'], 0)
        incomplete = {'status': 'completed', 'steps_requested': 1000, 'steps_completed': 1000}
        self.assertNotEqual(study.classify_result(returncode=0, summary=incomplete,
                             failure=None, integrity_ok=True)[0], 'complete')
        valid = {**incomplete, 'optimizer_steps': 1000}
        self.assertNotEqual(study.classify_result(returncode=1, summary=valid,
                             failure=None, integrity_ok=True)[0], 'complete')

    def test_classification_is_conservative_and_never_global_failure(self):
        classify = study.classify_result
        self.assertEqual(classify(returncode=0, summary={
            "status": "completed", "steps_requested": 1000,
            "steps_completed": 1000, 'optimizer_steps': 1000}, failure=None, integrity_ok=True)[0], "complete")
        self.assertEqual(classify(returncode=0, summary={"status": "max_seconds"},
                                  failure=None, integrity_ok=True)[0], "partial")
        self.assertEqual(classify(returncode=1, summary=None,
                                  failure={"error": {"type": "NotImplementedError",
                                                     "message": "unsupported"}},
                                  integrity_ok=True)[0], "not-implemented")
        self.assertEqual(classify(returncode=1, summary=None,
                                  failure={"error": {"type": "MemoryError",
                                                     "message": "out of memory"}},
                                  integrity_ok=True)[0], "resource")
        self.assertEqual(classify(returncode=1, summary=None,
                                  failure={"error": {"type": "ValueError",
                                                     "message": "bad manifest"}},
                                  integrity_ok=True)[0], "input-invalid")
        self.assertEqual(classify(returncode=1, summary=None, failure={},
                                  integrity_ok=True)[0], "training-failure")
        self.assertEqual(classify(returncode=-2, summary=None, failure=None,
                                  integrity_ok=True)[0], "timeout")
        self.assertNotIn("fail", {s for s in study.TERMINAL_STATUSES})


if __name__ == "__main__":
    unittest.main()
