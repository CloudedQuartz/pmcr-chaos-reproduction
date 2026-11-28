"""CPU-only tests for the frozen control-00/control-01 evaluation wrapper.

No Torch, XPU, checkpoint weights, held-out arrays or real evaluation is used.
Checkpoint files are tiny placeholders whose bytes deliberately do not match the
pinned SHA, proving the wrapper trusts completed-summary metadata only.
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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CONT = ROOT / "experiments" / "continuation-v1"
RUNS = CONT / "runs"
GIB = 1024**3

spec = importlib.util.spec_from_file_location("evaluate_control00_v1", CONT / "evaluate_control00_v1.py")
control = importlib.util.module_from_spec(spec)
sys.modules["evaluate_control00_v1"] = control
spec.loader.exec_module(control)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _clean_plan_process(specs):
    """Build both control plans in a fresh interpreter and report Torch state.

    Earlier tests in a full discovery run import Torch, so an in-process
    ``sys.modules`` check cannot show whether this plan path is torch-free. The
    child process starts clean, reuses the same placeholder fixtures and only
    reads completed-summary metadata.
    """
    program = "\n".join((
        "import importlib.util, json, sys",
        "script = sys.argv[1]",
        "spec = importlib.util.spec_from_file_location('evaluate_control00_clean', script)",
        "control = importlib.util.module_from_spec(spec)",
        "sys.modules['evaluate_control00_clean'] = control",
        "spec.loader.exec_module(control)",
        "start = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.'))",
        "assert not start, start",
        "control.CONTROL_SPECS.clear()",
        "control.CONTROL_SPECS.update({item['id']: item for item in json.load(sys.stdin)})",
        "shared = control._load_shared()",
        "plans = {name: control.build_plan(name, shared=shared)"
        " for name in ('control-00', 'control-01')}",
        "end = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.'))",
        "assert not end, end",
        "print(json.dumps({'plans': plans, 'torch_modules': end,",
        "                  'torch_modules_at_start': start}))",
    ))
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, str(CONT / "evaluate_control00_v1.py")],
        cwd=ROOT,
        input=json.dumps([{key: str(value) for key, value in spec.items()}
                          for spec in specs.values()]),
        capture_output=True,
        text=True,
    )


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.shared = control._load_shared()
        self.specs = {
            name: self._make_spec(name) for name in ("control-00", "control-01")
        }

    def tearDown(self):
        self.temp.cleanup()

    def _make_spec(self, name):
        source = _read(RUNS / name / "summary.json")
        run = self.base / "runs" / name
        run.mkdir(parents=True)
        checkpoint = run / "checkpoint.pt"
        checkpoint.write_bytes(b"placeholder-not-a-real-checkpoint")
        source["checkpoint"] = str(checkpoint)
        summary = run / "summary.json"
        _write(summary, source)
        _write(run / "source-integrity.json", {
            "local_sources_unchanged": True,
            "upstream_unchanged": True,
        })
        return {
            "id": name,
            "run": run,
            "summary_sha256": _sha(summary),
            "checkpoint_sha256": source["checkpoint_sha256"],
            "output": self.base / f"{name}-evaluation-v1.json",
            "attempt": self.base / f"{name}-evaluation-attempt-v1.json",
            "safety": self.base / f"{name}-evaluation-safety-v1.json",
        }

    def _rewrite_summary(self, name, **changes):
        summary = self.specs[name]["run"] / "summary.json"
        payload = _read(summary)
        payload.update(changes)
        _write(summary, payload)
        self.specs[name]["summary_sha256"] = _sha(summary)

    def _plan(self, name="control-00"):
        with mock.patch.dict(control.CONTROL_SPECS, self.specs, clear=True):
            return control.build_plan(name, shared=self.shared)


class PlanTests(Fixture):
    def test_plan_reads_metadata_only_and_keeps_controls_distinct(self):
        with mock.patch.dict(control.CONTROL_SPECS, self.specs, clear=True):
            with mock.patch.object(self.shared, "execute", autospec=True,
                                   side_effect=AssertionError("evaluation must not run")):
                plan00 = control.build_plan("control-00", shared=self.shared)
                plan01 = control.build_plan("control-01", shared=self.shared)

        clean = _clean_plan_process(self.specs)
        self.assertEqual(clean.returncode, 0, clean.stderr)
        clean_payload = json.loads(clean.stdout)
        self.assertEqual(clean_payload["torch_modules_at_start"], [])
        self.assertEqual(clean_payload["torch_modules"], [])
        # The plan carries one tuple, so compare after a JSON round trip.
        self.assertEqual(clean_payload["plans"]["control-00"], json.loads(json.dumps(plan00)))
        self.assertEqual(clean_payload["plans"]["control-01"], json.loads(json.dumps(plan01)))
        self.assertEqual(plan00["execution"], "none")
        self.assertEqual(plan01["execution"], "none")
        self.assertEqual(plan00["control"], "control-00")
        self.assertEqual(plan01["control"], "control-01")
        self.assertNotEqual(plan00["deterministic_outputs"]["output"],
                            plan01["deterministic_outputs"]["output"])
        self.assertNotEqual(plan00["deterministic_outputs"]["attempt"],
                            plan01["deterministic_outputs"]["attempt"])
        self.assertNotEqual(plan00["deterministic_outputs"]["safety"],
                            plan01["deterministic_outputs"]["safety"])
        for plan, name in ((plan00, "control-00"), (plan01, "control-01")):
            self.assertEqual(plan["max_bytes"], 4 * GIB)
            self.assertEqual(plan["guard"]["scope"], "per process")
            self.assertIn("does not isolate or bound aggregate XPU memory",
                          plan["guard"]["concurrency_limitation"])
            self.assertEqual(plan["evaluation_manifest_sha256"],
                             control.EVAL_MANIFEST_SHA256)
            self.assertTrue(plan["same_manifest_as_baseline"])
            self.assertFalse(plan["deterministic_outputs"]["reuse"])
            self.assertEqual(plan["deterministic_outputs"]["retries"], 0)
            self.assertEqual(plan["evidence"]["checkpoint_sha256"],
                             self.specs[name]["checkpoint_sha256"])
            self.assertIn("not opened", plan["evidence"]["checkpoint_sha_source"])
            self.assertFalse(plan["existing_paths"]["output"])
            self.assertFalse(Path(self.specs[name]["output"]).exists())
            self.assertFalse(Path(self.specs[name]["attempt"]).exists())
            self.assertFalse(Path(self.specs[name]["safety"]).exists())

    def test_plan_cli_prints_and_never_evaluates_or_writes(self):
        before = {p for p in self.base.rglob("*") if p.is_file()}
        with mock.patch.dict(control.CONTROL_SPECS, self.specs, clear=True):
            with mock.patch.object(control, "_load_shared", return_value=self.shared):
                with mock.patch.object(self.shared, "execute", autospec=True,
                                       side_effect=AssertionError("evaluation must not run")):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = control.main(["--control", "control-01"])
        after = {p for p in self.base.rglob("*") if p.is_file()}
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["control"], "control-01")
        self.assertEqual(before, after)

    def test_closed_on_mismatched_summary_digest(self):
        self.specs["control-00"]["summary_sha256"] = "0" * 64
        with mock.patch.object(self.shared, "execute", autospec=True,
                               side_effect=AssertionError("evaluation must not run")):
            with self.assertRaises(control.EvidenceError):
                self._plan()

    def test_closed_on_mismatched_checkpoint_sha_metadata(self):
        self._rewrite_summary("control-00", checkpoint_sha256="0" * 64)
        with mock.patch.object(self.shared, "execute", autospec=True,
                               side_effect=AssertionError("evaluation must not run")):
            with self.assertRaises(control.EvidenceError):
                self._plan()

    def test_closed_when_source_integrity_is_not_trusted(self):
        integrity = self.specs["control-00"]["run"] / "source-integrity.json"
        _write(integrity, {"local_sources_unchanged": False, "upstream_unchanged": True})
        with self.assertRaises(control.EvidenceError):
            self._plan()

    def test_closed_on_wrong_split(self):
        summary = self.specs["control-00"]["run"] / "summary.json"
        payload = _read(summary)
        payload["choices"]["split"]["fold"] = 1
        _write(summary, payload)
        self.specs["control-00"]["summary_sha256"] = _sha(summary)
        with self.assertRaises(control.EvidenceError):
            self._plan()

    def test_closed_on_wrong_training_manifest(self):
        self._rewrite_summary("control-00", manifest_sha256="0" * 64)
        with self.assertRaises(control.EvidenceError):
            self._plan()

    def test_closed_on_untrusted_training_source_hashes(self):
        summary = self.specs["control-00"]["run"] / "summary.json"
        payload = _read(summary)
        payload["choices"]["local_sources"]["equation_pmcr/model.py"] = "0" * 64
        _write(summary, payload)
        self.specs["control-00"]["summary_sha256"] = _sha(summary)
        with self.assertRaises(control.EvidenceError):
            self._plan()


class ExecuteTests(Fixture):
    def test_execute_passes_explicit_fixed_arguments_to_shared_execute(self):
        expected = self.specs["control-01"]
        with mock.patch.dict(control.CONTROL_SPECS, self.specs, clear=True):
            with mock.patch.object(self.shared, "execute", autospec=True, return_value=0) as execute:
                code = control.execute("control-01", shared=self.shared)

        self.assertEqual(code, 0)
        kwargs = execute.call_args.kwargs
        self.assertEqual(kwargs["run"], expected["run"])
        self.assertEqual(kwargs["checkpoint_sha256"], expected["checkpoint_sha256"])
        self.assertEqual(kwargs["episodes"], control.EVAL_MANIFEST)
        self.assertEqual(kwargs["episodes_sha256"], control.EVAL_MANIFEST_SHA256)
        self.assertEqual(kwargs["output"], expected["output"])
        self.assertEqual(kwargs["attempt"], expected["attempt"])
        self.assertEqual(kwargs["safety"], expected["safety"])
        self.assertEqual(kwargs["authorization"], control.AUTHORIZATION)
        self.assertEqual(kwargs["seed"], 1234)
        self.assertTrue(callable(kwargs["guard_factory"]))
        self.assertFalse(Path(expected["output"]).exists())
        self.assertFalse(Path(expected["attempt"]).exists())
        self.assertFalse(Path(expected["safety"]).exists())

    def test_execute_refuses_existing_one_shot_path_before_shared_call(self):
        _write(self.specs["control-00"]["output"], {"stale": True})
        with mock.patch.dict(control.CONTROL_SPECS, self.specs, clear=True):
            with mock.patch.object(self.shared, "execute", autospec=True, return_value=0) as execute:
                with self.assertRaises(FileExistsError):
                    control.execute("control-00", shared=self.shared)
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
