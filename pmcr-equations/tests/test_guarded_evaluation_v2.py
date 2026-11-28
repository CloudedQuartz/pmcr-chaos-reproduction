"""CPU-only, torch-free tests for the guarded continuation evaluation wrapper.

No real CLI evaluation, checkpoint, held array, XPU, neural model or weights is
used. Plan tests are torch-free and create no artifacts; execution tests use
in-memory fake module/XPU/guard objects and exercise only the wrapper protocol.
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "continuation-v1"
    / "evaluate_baseline_v2.py"
)
SPEC = importlib.util.spec_from_file_location("evaluate_baseline_v2", SCRIPT)
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)

NOW = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)
FUTURE = datetime(2100, 1, 1, tzinfo=timezone.utc)
METRICS = {
    "memory_allocated": 10,
    "memory_reserved": 20,
    "max_memory_allocated": 30,
    "max_memory_reserved": 40,
}


class ToyPMCR:
    def __init__(self, child=None):
        self.child = child

    def forward(self, value):
        if self.child is not None:
            return self.child.forward(value)
        return value + 1


class Plain:
    def forward(self, value):
        return value * 2


class RecordingGuard:
    def __init__(self, deadline, events):
        self.deadline = deadline
        self.events = events
        self.max_bytes = evaluate.MAX_BYTES
        self.checks = 0
        self.last_metrics = None
        self.last_stage = None
        self.last_step = None

    def __call__(self, stage, step):
        self.checks += 1
        self.last_stage = stage
        self.last_step = step
        self.last_metrics = dict(METRICS)
        self.events.append(("guard", stage, step))
        return self.last_metrics

    @contextlib.contextmanager
    def deadline_alarm(self):
        self.events.append("alarm_enter")
        try:
            yield self
        finally:
            self.events.append("alarm_exit")


class Handle:
    def __init__(self, hooks, hook):
        self.hooks = hooks
        self.hook = hook

    def remove(self):
        if self.hook in self.hooks:
            self.hooks.remove(self.hook)


class FakeRegistry:
    def __init__(self):
        self.pre = []
        self.post = []

    def register_module_forward_pre_hook(self, hook):
        self.pre.append(hook)
        return Handle(self.pre, hook)

    def register_module_forward_hook(self, hook):
        self.post.append(hook)
        return Handle(self.post, hook)


class FakeXPU:
    def __init__(self, events, available=True):
        self.events = events
        self.available = available

    def is_available(self):
        return self.available

    def reset_peak_memory_stats(self):
        self.events.append("reset_peak")


class FakeTorch:
    def __init__(self, events, available=True):
        self.registry = FakeRegistry()
        self.nn = SimpleNamespace(
            modules=SimpleNamespace(module=self.registry)
        )
        self.xpu = FakeXPU(events, available)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_authorization(directory: Path, overrides=None) -> Path:
    document = {
        "schema": evaluate.AUTH_SCHEMA,
        "authorized_scope": (
            "User directed continuation on 2026-10-27 including frozen evaluation; "
            "run as long as needed, preserve prior evidence."
        ),
        "wall_deadline_utc": FUTURE.isoformat(),
    }
    if overrides:
        document.update(overrides)
    path = directory / "authorization.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def make_paths(directory: Path):
    manifest = directory / "manifest.json"
    manifest.write_text('{"frozen": "evaluation"}\n', encoding="utf-8")
    return {
        "run": directory / "run",
        "episodes": manifest,
        "episodes_sha256": digest(manifest.read_bytes()),
        "output": directory / "baseline-evaluation-v2.json",
        "attempt": directory / "evaluation-attempt-v2.json",
        "safety": directory / "evaluation-safety-v2.json",
        "authorization": write_authorization(directory),
    }


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean_plan_process(paths):
    """Run the plan branch in a fresh interpreter and report Torch state.

    Earlier tests import Torch, so only a child process can show that planning
    itself stays torch-free; the child reuses the same minimal fixtures and
    writes nothing.
    """
    program = "\n".join((
        "import contextlib, importlib.util, io, json, sys",
        "script = sys.argv[1]",
        "spec = importlib.util.spec_from_file_location('evaluate_baseline_v2_clean', script)",
        "evaluate = importlib.util.module_from_spec(spec)",
        "sys.modules['evaluate_baseline_v2_clean'] = evaluate",
        "spec.loader.exec_module(evaluate)",
        "paths = {key: str(value) for key, value in json.load(sys.stdin).items()}",
        "start = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.'))",
        "assert not start, start",
        "evaluate.AUTHORIZATION = paths['authorization']",
        "evaluate.EPISODES = paths['episodes']",
        "evaluate.EPISODES_SHA256 = paths['episodes_sha256']",
        "evaluate.OUTPUT = paths['output']",
        "evaluate.ATTEMPT = paths['attempt']",
        "evaluate.SAFETY = paths['safety']",
        "out = io.StringIO()",
        "with contextlib.redirect_stdout(out):",
        "    code = evaluate.main([])",
        "end = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.'))",
        "assert not end, end",
        "print(json.dumps({'code': code, 'plan': json.loads(out.getvalue()),",
        "                  'torch_modules': end, 'torch_modules_at_start': start}))",
    ))
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, str(SCRIPT)],
        cwd=Path(__file__).resolve().parents[1],
        input=json.dumps({key: str(value) for key, value in paths.items()}),
        capture_output=True,
        text=True,
    )


def without_deadline(plan):
    return {key: value for key, value in plan.items() if key != "planned_deadline_utc"}


class PlanTests(unittest.TestCase):
    def test_plan_is_torch_free_and_creates_no_artifacts(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            output = io.StringIO()
            with mock.patch.object(evaluate, "AUTHORIZATION", paths["authorization"]), \
                 mock.patch.object(evaluate, "EPISODES", paths["episodes"]), \
                 mock.patch.object(evaluate, "EPISODES_SHA256", paths["episodes_sha256"]), \
                 mock.patch.object(evaluate, "OUTPUT", paths["output"]), \
                 mock.patch.object(evaluate, "ATTEMPT", paths["attempt"]), \
                 mock.patch.object(evaluate, "SAFETY", paths["safety"]), \
                 mock.patch.object(evaluate, "_load_torch") as loader, \
                 contextlib.redirect_stdout(output):
                self.assertEqual(evaluate.main([]), 0)
            plan = json.loads(output.getvalue())
            loader.assert_not_called()
            self.assertEqual(plan["execution"], "none")
            self.assertEqual(plan["seed"], 1234)
            self.assertEqual(plan["checkpoint_sha256"], evaluate.CHECKPOINT_SHA256)
            self.assertEqual(plan["manifest_sha256"], paths["episodes_sha256"])
            self.assertEqual(plan["max_bytes"], 4 * 1024**3)
            self.assertEqual(plan["peak_bytes_required"], 4 * 1024**3)
            self.assertIn("cannot preempt non-Python/native work", plan["guard"]["alarm_limitation"])
            self.assertIn("fail closed", plan["policy"])
            clean = clean_plan_process(paths)
            self.assertEqual(clean.returncode, 0, clean.stderr)
            clean_payload = json.loads(clean.stdout)
            self.assertEqual(clean_payload["torch_modules_at_start"], [])
            self.assertEqual(clean_payload["torch_modules"], [])
            self.assertEqual(clean_payload["code"], 0)
            self.assertEqual(without_deadline(clean_payload["plan"]), without_deadline(plan))
            self.assertFalse(paths["output"].exists())
            self.assertFalse(paths["attempt"].exists())
            self.assertFalse(paths["safety"].exists())

    def test_plan_fails_closed_on_manifest_mismatch(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            with mock.patch.object(evaluate, "AUTHORIZATION", paths["authorization"]), \
                 mock.patch.object(evaluate, "EPISODES", paths["episodes"]), \
                 mock.patch.object(evaluate, "EPISODES_SHA256", "0" * 64), \
                 mock.patch.object(evaluate, "OUTPUT", paths["output"]), \
                 mock.patch.object(evaluate, "ATTEMPT", paths["attempt"]), \
                 mock.patch.object(evaluate, "SAFETY", paths["safety"]):
                with self.assertRaises(evaluate.ManifestIntegrityError):
                    evaluate.main([])
            self.assertFalse(paths["output"].exists())
            self.assertFalse(paths["attempt"].exists())
            self.assertFalse(paths["safety"].exists())

    def test_plan_fails_closed_on_malformed_authorization(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            paths["authorization"].write_text("{", encoding="utf-8")
            with mock.patch.object(evaluate, "AUTHORIZATION", paths["authorization"]), \
                 mock.patch.object(evaluate, "EPISODES", paths["episodes"]), \
                 mock.patch.object(evaluate, "EPISODES_SHA256", paths["episodes_sha256"]), \
                 mock.patch.object(evaluate, "OUTPUT", paths["output"]), \
                 mock.patch.object(evaluate, "ATTEMPT", paths["attempt"]), \
                 mock.patch.object(evaluate, "SAFETY", paths["safety"]):
                with self.assertRaises(evaluate.AuthorizationError):
                    evaluate.main([])


class AuthorizationTests(unittest.TestCase):
    def test_malformed_authorizations_fail_before_torch_and_artifacts(self):
        cases = {
            "not-json": "{",
            "not-object": "[]",
            "wrong-schema": json.dumps({"schema": "other", "authorized_scope": "continuation", "wall_deadline_utc": FUTURE.isoformat()}),
            "missing-scope": json.dumps({"schema": evaluate.AUTH_SCHEMA, "wall_deadline_utc": FUTURE.isoformat()}),
            "unrelated-scope": json.dumps({"schema": evaluate.AUTH_SCHEMA, "authorized_scope": "something else", "wall_deadline_utc": FUTURE.isoformat()}),
            "missing-deadline": json.dumps({"schema": evaluate.AUTH_SCHEMA, "authorized_scope": "continuation"}),
            "naive-deadline": json.dumps({"schema": evaluate.AUTH_SCHEMA, "authorized_scope": "continuation", "wall_deadline_utc": "2100-01-01T00:00:00"}),
        }
        for label, text in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as raw:
                directory = Path(raw)
                paths = make_paths(directory)
                paths["authorization"].write_text(text, encoding="utf-8")
                with mock.patch.object(evaluate, "_load_torch") as loader:
                    with self.assertRaises(evaluate.AuthorizationError):
                        evaluate.execute(**paths, now=NOW, cli_runner=lambda argv: self.fail("ran"))
                loader.assert_not_called()
                self.assertFalse(paths["output"].exists())
                self.assertFalse(paths["attempt"].exists())
                self.assertFalse(paths["safety"].exists())

    def test_one_year_cap_is_a_finite_technical_bound(self):
        self.assertEqual(evaluate.MAX_SECONDS, 365.0 * 24.0 * 3600.0)
        self.assertEqual(
            evaluate._resolve_deadline(FUTURE, NOW),
            NOW + timedelta(seconds=evaluate.MAX_SECONDS),
        )
        near = NOW + timedelta(seconds=30)
        self.assertEqual(evaluate._resolve_deadline(near, NOW), near)


class ForwardHookTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.guard = RecordingGuard(NOW, self.events)
        self.torch = FakeTorch(self.events)

    def test_filters_to_pmcr_and_guards_only_root_forward(self):
        remove = evaluate._install_forward_guards(self.torch, ToyPMCR, self.guard)
        registry = self.torch.nn.modules.module
        try:
            self.assertEqual(len(registry.pre), 1)
            self.assertEqual(len(registry.post), 1)
            Plain().forward(1)
            self.assertEqual(self.events, [])
            root = ToyPMCR(ToyPMCR())
            registry.pre[0](root, ())
            registry.pre[0](root.child, ())
            registry.post[0](root.child, (), 2)
            self.assertEqual(self.events, [("guard", "before_root_forward", 0)])
            registry.post[0](root, (), 2)
            self.assertEqual(
                self.events,
                [
                    ("guard", "before_root_forward", 0),
                    ("guard", "after_root_forward", 0),
                ],
            )
        finally:
            remove()
        self.assertEqual(registry.pre, [])
        self.assertEqual(registry.post, [])


class ExecuteTests(unittest.TestCase):
    def run_success(self, directory, paths, events, seen, cli_runner=None):
        torch_module = FakeTorch(events)
        guard = RecordingGuard(FUTURE, events)

        def default_cli(argv):
            seen["argv"] = argv
            events.append("cli")
            registry = torch_module.nn.modules.module
            root = ToyPMCR()
            registry.pre[0](root, ())
            registry.post[0](root, (), 2)
            return None

        code = evaluate.execute(
            **paths,
            now=NOW,
            torch_loader=lambda: torch_module,
            cli_runner=cli_runner or default_cli,
            guard_factory=lambda deadline: guard,
            pmcr_type=lambda: ToyPMCR,
        )
        return code, torch_module, guard

    def test_success_guards_before_construction_and_after_cli(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            events, seen = [], {}
            code, torch_module, _ = self.run_success(directory, paths, events, seen)
            self.assertEqual(code, 0)
            self.assertEqual(
                events,
                [
                    "reset_peak",
                    ("guard", "before_cli", 0),
                    "alarm_enter",
                    "cli",
                    ("guard", "before_root_forward", 0),
                    ("guard", "after_root_forward", 0),
                    ("guard", "after_cli", 0),
                    "alarm_exit",
                ],
            )
            self.assertLess(events.index(("guard", "before_cli", 0)), events.index("cli"))
            self.assertLess(events.index("cli"), events.index(("guard", "after_cli", 0)))
            argv = seen["argv"]
            self.assertEqual(argv[0], "evaluate")
            self.assertIn("--execute", argv)
            self.assertEqual(argv[argv.index("--seed") + 1], "1234")
            self.assertEqual(argv[argv.index("--checkpoint-sha256") + 1], evaluate.CHECKPOINT_SHA256)
            self.assertEqual(argv[argv.index("--episodes") + 1], str(paths["episodes"]))
            self.assertEqual(argv[argv.index("--out") + 1], str(paths["output"]))

            attempt = read_json(paths["attempt"])
            self.assertEqual(attempt["status"], "claimed")
            self.assertEqual(attempt["manifest_sha256_before"], paths["episodes_sha256"])
            self.assertEqual(attempt["manifest_pinned_sha256"], paths["episodes_sha256"])
            self.assertEqual(attempt["checkpoint_sha256"], evaluate.CHECKPOINT_SHA256)
            self.assertEqual(attempt["max_seconds"], evaluate.MAX_SECONDS)
            self.assertEqual(attempt["peak_bytes_required"], 4 * 1024**3)
            self.assertIn("fail closed", attempt["policy"])
            self.assertEqual(
                attempt["deadline_utc"],
                (NOW + timedelta(seconds=evaluate.MAX_SECONDS)).isoformat(),
            )
            self.assertEqual(attempt["authorization"]["schema"], evaluate.AUTH_SCHEMA)

            safety = read_json(paths["safety"])
            self.assertEqual(safety["status"], "completed")
            self.assertEqual(safety["returncode"], 0)
            self.assertEqual(safety["manifest_sha256_before"], paths["episodes_sha256"])
            self.assertEqual(safety["manifest_sha256_after"], paths["episodes_sha256"])
            self.assertTrue(safety["manifest_verified_after"])
            self.assertEqual(safety["checks"], 4)
            self.assertEqual(safety["metrics"], METRICS)
            self.assertEqual(safety["max_bytes"], 4 * 1024**3)
            self.assertIn("cannot preempt non-Python/native work", safety["alarm_limitation"])
            self.assertEqual(torch_module.nn.modules.module.pre, [])
            self.assertEqual(torch_module.nn.modules.module.post, [])

            with self.assertRaises(FileExistsError):
                evaluate.execute(
                    **paths, now=NOW, torch_loader=lambda: self.fail("retried")
                )

    def test_manifest_change_during_cli_fails_after_cli_and_records_hashes(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            events, seen = [], {}
            changed = b'{"frozen": "tampered"}\n'

            def cli_runner(argv):
                events.append("cli")
                paths["episodes"].write_bytes(changed)
                return None

            with self.assertRaises(evaluate.ManifestIntegrityError):
                self.run_success(directory, paths, events, seen, cli_runner=cli_runner)
            self.assertIn("cli", events)
            self.assertIn(("guard", "after_cli", 0), events)
            safety = read_json(paths["safety"])
            self.assertEqual(safety["status"], "failed")
            self.assertEqual(safety["returncode"], 1)
            self.assertEqual(safety["manifest_sha256_before"], paths["episodes_sha256"])
            self.assertEqual(safety["manifest_sha256_after"], digest(changed))
            self.assertFalse(safety["manifest_verified_after"])
            self.assertEqual(safety["failure"]["type"], "ManifestIntegrityError")

    def test_manifest_mismatch_fails_before_cli_claim_or_torch(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            paths["episodes"].write_text("different", encoding="utf-8")
            with mock.patch.object(evaluate, "_load_torch") as loader:
                with self.assertRaises(evaluate.ManifestIntegrityError):
                    evaluate.execute(
                        **paths, now=NOW, cli_runner=lambda argv: self.fail("ran")
                    )
            loader.assert_not_called()
            self.assertFalse(paths["output"].exists())
            self.assertFalse(paths["attempt"].exists())
            self.assertFalse(paths["safety"].exists())

    def test_each_one_shot_path_is_exclusive(self):
        for key in ("output", "attempt", "safety"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as raw:
                directory = Path(raw)
                paths = make_paths(directory)
                paths[key].write_text("occupied", encoding="utf-8")
                with mock.patch.object(evaluate, "_load_torch") as loader:
                    with self.assertRaises(FileExistsError):
                        evaluate.execute(
                            **paths, now=NOW, cli_runner=lambda argv: self.fail("ran")
                        )
                loader.assert_not_called()
                for other in ("output", "attempt", "safety"):
                    if other != key:
                        self.assertFalse(paths[other].exists())

    def test_xpu_unavailable_fails_closed_and_records_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            events = []
            with self.assertRaisesRegex(RuntimeError, "XPU explicitly required"):
                evaluate.execute(
                    **paths,
                    now=NOW,
                    torch_loader=lambda: FakeTorch(events, available=False),
                    cli_runner=lambda argv: self.fail("ran"),
                    guard_factory=lambda deadline: self.fail("guard built"),
                )
            self.assertEqual(events, [])
            safety = read_json(paths["safety"])
            self.assertEqual(safety["status"], "failed")
            self.assertEqual(safety["returncode"], 1)
            self.assertEqual(safety["failure"]["type"], "RuntimeError")
            self.assertFalse(safety["manifest_verified_after"])

    def test_original_exception_survives_and_hooks_are_removed(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            events = []
            torch_module = FakeTorch(events)
            guard = RecordingGuard(FUTURE, events)
            with self.assertRaisesRegex(ValueError, "synthetic evaluation failure"):
                evaluate.execute(
                    **paths,
                    now=NOW,
                    torch_loader=lambda: torch_module,
                    cli_runner=lambda argv: (_ for _ in ()).throw(ValueError("synthetic evaluation failure")),
                    guard_factory=lambda deadline: guard,
                    pmcr_type=lambda: ToyPMCR,
                )
            safety = read_json(paths["safety"])
            self.assertEqual(safety["status"], "failed")
            self.assertEqual(safety["returncode"], 1)
            self.assertEqual(
                safety["failure"],
                {"type": "ValueError", "message": "synthetic evaluation failure"},
            )
            self.assertEqual(safety["checks"], 1)
            self.assertEqual(torch_module.nn.modules.module.pre, [])
            self.assertEqual(torch_module.nn.modules.module.post, [])

    def test_existing_safety_does_not_mask_original_exception(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            paths = make_paths(directory)
            paths["safety"].write_text("preserved", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                evaluate.execute(
                    **paths,
                    now=NOW,
                    torch_loader=lambda: self.fail("loaded"),
                    cli_runner=lambda argv: (_ for _ in ()).throw(ValueError("first failure")),
                )
            self.assertEqual(paths["safety"].read_text(encoding="utf-8"), "preserved")


if __name__ == "__main__":
    unittest.main()
