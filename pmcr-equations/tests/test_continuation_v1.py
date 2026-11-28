"""CPU-only tests for the continuation-v1 driver.

No Torch, XPU, real dataset, checkpoint or child training process is used.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CONT = ROOT / "experiments" / "continuation-v1"
REGISTERED = ROOT / "experiments" / "staged-v1" / "execution-plan.json"
BASELINE = ROOT / "experiments" / "staged-v1" / "runs" / "coco-gt-baseline"
SSL_MANIFEST = ROOT / "experiments" / "staged-v1" / "episodes-ssl-v2" / "manifest.json"
GIB = 1024**3

spec = importlib.util.spec_from_file_location("continuation_v1", CONT / "continuation.py")
continuation = importlib.util.module_from_spec(spec)
sys.modules["continuation_v1"] = continuation
spec.loader.exec_module(continuation)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _free(_path):
    return SimpleNamespace(free=10_000 * GIB, total=20_000 * GIB, used=0)


class FakeProcess:
    def __init__(self, pid, returncode=0):
        self.pid = pid
        self.returncode = returncode

    def wait(self, timeout=None):
        return self.returncode

    def send_signal(self, _signal):
        return None


class FakePopen:
    def __init__(self, behavior=None):
        self.commands = []
        self.behavior = behavior or (lambda job_id, command: ("success", None))

    def __call__(self, command, **kwargs):
        self.commands.append(list(command))
        out = Path(command[command.index("--out") + 1])
        kind, detail = self.behavior(out.name, command)
        out.mkdir(parents=True)
        if kind == "failure":
            _write(out / "failure.json", {
                "status": "failed", "optimizer_steps": 0, "samples": 0,
                "error": {"type": detail or "RuntimeError", "message": "recorded failure"},
            })
            return FakeProcess(20000 + len(self.commands), 1)
        checkpoint = out / "checkpoint.pt"
        checkpoint.write_bytes(("checkpoint-" + out.name).encode())
        _write(out / "summary.json", {
            "status": "completed", "stage": "gt", "steps_requested": 1000,
            "steps_completed": 1000, "optimizer_steps": 1000, "samples": 1000,
            "bank_updates": 0, "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha(checkpoint),
        })
        _write(out / "source-integrity.json", {
            "local_sources_unchanged": True, "upstream_unchanged": True,
        })
        return FakeProcess(20000 + len(self.commands), 0)

    @property
    def started_ids(self):
        return [Path(c[c.index("--out") + 1]).name for c in self.commands]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / "continuation"
        self.baseline = self.base / "baseline"
        self.teacher = self.base / "teacher"
        self.gates = self.base / "gates.json"
        self.registered = _read(REGISTERED)
        self.source = self.registered["source_manifest"]
        self.upstream = self.registered["upstream"]
        self.baseline_job = next(j for j in self.registered["jobs"] if j["kind"] == "baseline")
        self.teacher_job = next(j for j in self.registered["jobs"] if j["kind"] == "teacher")
        self._write_baseline()
        self._write_teacher()
        _write(self.gates, {"schema": "pmcr-training-only-screens-v1",
                            "verified": False, "pcm_launch_authorized": False,
                            "held_out_used": False, "screens": []})

    def tearDown(self):
        self.temp.cleanup()

    def _write_baseline(self):
        self.baseline.mkdir()
        checkpoint = self.baseline / "checkpoint.pt"
        checkpoint.write_bytes(b"reused-baseline")
        _write(self.baseline / "summary.json", {
            "status": "completed", "stage": "gt", "steps_requested": 1000,
            "steps_completed": 1000, "optimizer_steps": 1000, "samples": 1000,
            "bank_updates": 0, "manifest_sha256": self.registered["manifests"]["gt"]["sha256"],
            "checkpoint": str(checkpoint), "checkpoint_sha256": _sha(checkpoint),
            "choices": {"choices": self.baseline_job["choices"],
                        "local_sources": {k: v for k, v in self.source.items() if k != "study.py"}, "upstream": self.upstream},
        })
        _write(self.baseline / "source-integrity.json", {
            "local_sources_unchanged": True, "upstream_unchanged": True,
        })

    def _write_teacher(self):
        self.teacher.mkdir(exist_ok=True)
        import shutil
        shutil.copyfile(SSL_MANIFEST, self.teacher / "episode-manifest.json")
        manifest_sha = _sha(self.teacher / "episode-manifest.json")
        checkpoint = self.teacher / "checkpoint.pt"
        checkpoint.write_bytes(b"fresh-teacher")
        _write(self.teacher / "summary.json", {
            "status": "completed", "stage": "ssl", "steps_requested": 1000,
            "steps_completed": 1000, "optimizer_steps": 1000, "samples": 1000,
            "bank_updates": 0, "manifest_sha256": manifest_sha,
            "checkpoint": str(checkpoint), "checkpoint_sha256": _sha(checkpoint),
            "choices": {"choices": self.teacher_job["choices"],
                        "local_sources": {k: v for k, v in self.source.items() if k != "study.py"}, "upstream": self.upstream},
        })
        _write(self.teacher / "recipe.json", {
            "stage": "ssl", "manifest_sha256": manifest_sha,
            "config": {"steps": 1000},
            "choices": {"choices": self.teacher_job["choices"]},
        })
        _write(self.teacher / "source-integrity.json", {
            "local_sources_unchanged": True, "upstream_unchanged": True,
        })

    def plan(self, **overrides):
        kwargs = dict(
            root=self.root, registered_plan_path=REGISTERED,
            baseline_dir=self.baseline,
            teacher_dir=self.teacher, gates_path=self.gates,
            authorization_path=CONT / "authorization.json",
            verify_current_sources=True,
        )
        kwargs.update(overrides)
        return continuation.build_plan(**kwargs)


class PlanTests(Fixture):
    def test_plan_is_4_controls_plus_48_pcm_and_never_duplicates_baseline(self):
        plan = self.plan()
        self.assertEqual(plan["schema"], continuation.SCHEMA_PLAN)
        self.assertEqual(plan["counts"]["jobs"], 52)
        self.assertEqual(plan["counts"]["baseline"], 0)
        self.assertEqual(plan["counts"]["teacher"], 0)
        self.assertEqual(plan["counts"]["controls"], 4)
        self.assertEqual(plan["counts"]["pcm"], 48)
        self.assertFalse(any(job["kind"] in ("baseline", "teacher") for job in plan["jobs"]))
        self.assertEqual(len({job["id"] for job in plan["jobs"]}), 52)
        for job in plan["jobs"]:
            self.assertEqual(job["steps"], 1000)
            self.assertEqual(job["seed"], 1234)
            self.assertEqual(job["choices"]["transport"], "standard-sinkhorn")
        controls = [j for j in plan["jobs"] if j["kind"] == "control"]
        self.assertEqual([j["id"] for j in controls],
                         ["control-00", "control-01", "control-10", "control-11"])
        self.assertTrue(all(j["status"] == "ready" for j in controls))
        pcm = [j for j in plan["jobs"] if j["kind"] == "pcm"]
        self.assertTrue(all(j["status"] == "blocked" for j in pcm))
        self.assertIn("unconditionally disabled", pcm[0]["reason"])
        self.assertFalse(plan["pcm_gates"]["verified"])

    def test_accounting_includes_prior_baseline_and_failed_teacher(self):
        plan = self.plan()
        self.assertEqual(plan["accounting"]["prior_baseline_gt_updates"], 1000)
        self.assertEqual(plan["accounting"]["prior_failed_teacher_ssl_updates"], 465)
        self.assertFalse(plan["accounting"]["baseline_rerun"])
        self.assertFalse(plan["accounting"]["teacher_resumed"])
        self.assertEqual(plan["accounting"]["maximum_new_gt_updates"], 4_000)
        self.assertEqual(plan["accounting"]["maximum_cumulative_gt_updates"], 5_000)
        self.assertTrue(plan["prior_failed_teacher"]["verified"])

    def test_plan_only_writes_nothing_and_spawns_nothing(self):
        snapshot = {"local_sources": self.source, "upstream": self.upstream}
        with mock.patch.object(continuation, "execute_plan",
                               side_effect=AssertionError("child")):
            with mock.patch.object(continuation.study, "_audit_snapshot",
                                   return_value=snapshot):
                with mock.patch.object(continuation.subprocess, "Popen",
                                       side_effect=AssertionError("child")):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = continuation.main([
                            "--root", str(self.root),
                            "--registered-plan", str(REGISTERED),
                            "--baseline-dir", str(self.baseline),
                            "--teacher-dir", str(self.teacher),
                            "--gates", str(self.gates),
                            "--authorization", str(CONT / "authorization.json"),
                        ])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(len(payload["jobs"]), 52)
        self.assertFalse(self.root.exists())

    def test_no_torch_is_imported_by_planning(self):
        code = (
            "import importlib.util, sys, json; "
            f"p={str(CONT / 'continuation.py')!r}; "
            "s=importlib.util.spec_from_file_location('c',p); m=importlib.util.module_from_spec(s); "
            "sys.modules['c']=m; s.loader.exec_module(m); "
            "plan=m.build_plan(); "
            "assert 'torch' not in sys.modules and 'torchvision' not in sys.modules; "
            "print(json.dumps({'jobs':len(plan['jobs']),'status':plan['teacher']['status']}))"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["jobs"], 52)
        # The live fresh teacher is still running; planning truthfully reports that.
        self.assertIn(payload["status"], ("pending", "complete", "invalid"))

    def test_bad_registered_plan_or_source_is_rejected(self):
        # The frozen SHA is a fixed constant and the plan must be the original file.
        import shutil
        copied = self.base / "execution-plan.json"
        shutil.copyfile(REGISTERED, copied)
        with self.assertRaises(ValueError):
            continuation._registered_plan(copied)
        with mock.patch.object(continuation, "REGISTERED_PLAN_SHA256", "0" * 64):
            with self.assertRaises(ValueError):
                continuation._registered_plan(REGISTERED)
        changed = {"local_sources": {**self.source, "study.py": "0" * 64},
                   "upstream": self.upstream}
        with mock.patch.object(continuation.study, "_audit_snapshot", return_value=changed):
            with self.assertRaises(ValueError):
                self.plan()
        with mock.patch.object(continuation.study, "_audit_snapshot",
                               return_value=changed):
            plan = self.plan(verify_current_sources=False)
        self.assertEqual(len(plan["jobs"]), 52)


class TeacherAndBaselineTests(Fixture):
    def test_missing_teacher_blocks_controls_without_launching(self):
        import shutil
        shutil.rmtree(self.teacher)
        self.teacher.mkdir()
        plan = self.plan()
        self.assertTrue(all(j["status"] == "blocked" for j in plan["jobs"]))
        self.assertEqual(plan["teacher"]["status"], "pending")
        fake = FakePopen()
        summary = continuation.execute_plan(plan, popen=fake, disk_usage=_free)
        self.assertEqual(fake.started_ids, [])
        self.assertEqual(summary["status"], "blocked")
        self.assertEqual(summary["attempts"], 0)
        self.assertTrue(all(j["status"] == "blocked" for j in summary["jobs"]))

    def test_teacher_checkpoint_or_integrity_mismatch_invalidates(self):
        plan = self.plan()
        (self.teacher / "checkpoint.pt").write_bytes(b"tampered")
        summary = continuation.execute_plan(plan, popen=FakePopen(), disk_usage=_free)
        self.assertEqual(summary["attempts"], 0)
        self.assertTrue(all(j["status"] == "blocked" for j in summary["jobs"]))
        self.assertIn("checkpoint", summary["precondition_failure"])

    def test_teacher_requires_true_source_integrity(self):
        _write(self.teacher / "source-integrity.json", {
            "local_sources_unchanged": False, "upstream_unchanged": True,
        })
        plan = self.plan()
        self.assertEqual(plan["teacher"]["status"], "invalid")
        self.assertTrue(all(j["status"] == "blocked" for j in plan["jobs"]))

    def test_teacher_bank_updates_and_checkpoint_path_are_validated(self):
        _write(self.teacher / "summary.json", {
            **_read(self.teacher / "summary.json"), "bank_updates": 465,
        })
        self.assertEqual(self.plan()["teacher"]["status"], "invalid")
        self._write_teacher()
        summary = _read(self.teacher / "summary.json")
        summary["checkpoint"] = str(self.base / "outside-checkpoint.pt")
        (self.base / "outside-checkpoint.pt").write_bytes(b"other")
        summary["checkpoint_sha256"] = _sha(self.base / "outside-checkpoint.pt")
        _write(self.teacher / "summary.json", summary)
        self.assertEqual(self.plan()["teacher"]["status"], "invalid")

    def test_baseline_summary_and_checkpoint_are_hash_bound(self):
        binding = continuation.validate_baseline(
            self.baseline, self.registered, self.registered["manifests"]["gt"],
            self.source,
        )
        self.assertTrue(binding["reused"])
        self.assertFalse(binding["rerun"])
        self.assertEqual(binding["optimizer_steps"], 1000)
        (self.baseline / "checkpoint.pt").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            continuation.validate_baseline(
                self.baseline, self.registered, self.registered["manifests"]["gt"],
                self.source,
            )


class ExecutionTests(Fixture):
    def test_execute_launches_only_controls_and_leaves_pcm_blocked(self):
        plan = self.plan()
        fake = FakePopen()
        summary = continuation.execute_plan(plan, popen=fake, disk_usage=_free)
        self.assertEqual(fake.started_ids,
                         ["control-00", "control-01", "control-10", "control-11"])
        self.assertTrue(all(not job_id.startswith("pcm-") for job_id in fake.started_ids))
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["attempts"], 4)
        self.assertEqual(summary["accounting"]["new_gt_optimizer_updates"], 4000)
        self.assertEqual(summary["accounting"]["cumulative_gt_optimizer_updates"], 5000)
        self.assertEqual(summary["accounting"]["prior_failed_teacher_ssl_updates"], 465)
        self.assertEqual(summary["status_counts"]["complete"], 4)
        self.assertEqual(summary["status_counts"]["blocked"], 48)
        self.assertTrue((self.root / "continuation-plan.json").is_file())
        self.assertTrue((self.root / "continuation-summary.json").is_file())
        self.assertTrue((self.root / "events.jsonl").is_file())
        for command in fake.commands:
            self.assertEqual(command[command.index("--steps") + 1], "1000")
            self.assertEqual(command[command.index("--teacher-state-key") + 1],
                             "upstream_model")
            self.assertEqual(command[command.index("--authorization") + 1],
                             str((CONT / "authorization.json").resolve()))
        for job_id in fake.started_ids:
            self.assertTrue((self.root / "logs" / f"{job_id}.log").is_file())
            self.assertTrue((self.root / f"{job_id}.pid").is_file())
        events = [json.loads(line) for line in
                  (self.root / "events.jsonl").read_text().splitlines()]
        self.assertEqual([event["event"] for event in events],
                         ["start", "end"] * 4)
        for start, end in zip(events[::2], events[1::2]):
            self.assertEqual(start["pid"], end["pid"])
            self.assertEqual(end["counts"]["optimizer_steps"], 1000)
        # No retry/resume: a second launch refuses the existing outputs.
        with self.assertRaises(FileExistsError):
            continuation.execute_plan(plan, popen=FakePopen(), disk_usage=_free)

    def test_source_change_before_execute_launches_nothing(self):
        plan = self.plan()
        changed = {"local_sources": {**self.source, "study.py": "0" * 64},
                   "upstream": self.upstream}
        with mock.patch.object(continuation.study, "_audit_snapshot", return_value=changed):
            summary = continuation.execute_plan(plan, popen=FakePopen(), disk_usage=_free)
        self.assertEqual(summary["attempts"], 0)
        self.assertTrue(all(j["status"] == "blocked" for j in summary["jobs"]))
        self.assertIn("source audit", summary["precondition_failure"])

    def test_failed_control_does_not_unlock_pcm_and_is_not_retried(self):
        def behavior(job_id, _command):
            return ("failure", "RuntimeError") if job_id == "control-10" else ("success", None)
        fake = FakePopen(behavior)
        summary = continuation.execute_plan(self.plan(), popen=fake, disk_usage=_free)
        self.assertEqual(len(fake.started_ids), 4)
        self.assertEqual(fake.started_ids.count("control-10"), 1)
        failed = next(j for j in summary["jobs"] if j["id"] == "control-10")
        self.assertEqual(failed["status"], "training-failure")
        self.assertTrue(all(j["status"] == "blocked" for j in summary["jobs"]
                            if j["kind"] == "pcm"))
        self.assertEqual(summary["status"], "partial")

    def test_verified_training_gates_cannot_enable_pcm(self):
        evidence = self.base / "screen.json"
        _write(evidence, {"finite": True})
        _write(self.gates, {
            "schema": "pmcr-training-only-screens-v1", "verified": True,
            "pcm_launch_authorized": True, "held_out_used": False,
            "screens": [
                {"name": "finite-loss", "training_only": True, "verified": True,
                 "evidence": {"path": "screen.json", "sha256": _sha(evidence)}},
                {"name": "finite-grad", "training_only": True, "verified": True,
                 "evidence": {"path": "screen.json", "sha256": _sha(evidence)}},
            ],
        })
        gates = continuation.validate_training_gates(self.gates)
        self.assertFalse(gates["verified"])
        self.assertIn("unconditionally disabled", gates["reason"])
        plan = self.plan()
        self.assertFalse(plan["pcm_gates"]["verified"])
        self.assertTrue(all(j["status"] == "blocked" for j in plan["jobs"]
                            if j["kind"] == "pcm"))
        fake = FakePopen()
        summary = continuation.execute_plan(plan, popen=fake, disk_usage=_free)
        self.assertEqual(fake.started_ids,
                         ["control-00", "control-01", "control-10", "control-11"])
        self.assertEqual(summary["attempts"], 4)
        self.assertTrue(all(j["status"] == "blocked" for j in summary["jobs"]
                            if j["kind"] == "pcm"))

    def test_forged_ready_pcm_jobs_are_still_refused(self):
        plan = self.plan()
        for job in plan["jobs"]:
            if job["kind"] == "pcm":
                job["status"] = "ready"
                job["reason"] = "forged ready"
        fake = FakePopen()
        summary = continuation.execute_plan(plan, popen=fake, disk_usage=_free)
        self.assertFalse(any(job_id.startswith("pcm-") for job_id in fake.started_ids))
        self.assertEqual(summary["attempts"], 4)
        pcm = [j for j in summary["jobs"] if j["kind"] == "pcm"]
        self.assertTrue(pcm and all(j["status"] == "blocked" for j in pcm))
        self.assertTrue(all("unconditionally disabled" in j["reason"] for j in pcm))

    def test_training_gates_are_not_needed_and_never_authorize(self):
        _write(self.gates, {"schema": "pmcr-training-only-screens-v1",
                            "verified": False, "pcm_launch_authorized": False,
                            "held_out_used": False, "screens": []})
        self.assertFalse(continuation.validate_training_gates(self.gates)["verified"])


if __name__ == "__main__":
    unittest.main()
