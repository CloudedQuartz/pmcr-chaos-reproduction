"""CPU-only contract tests for the v6 strict harness.

All checks use fake controllers and temporary trees.  No XPU is queried and no
optimizer/loss/model step is run; the only torch use is tensor serialization.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import runpy
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

V4 = runpy.run_path(str(Path(__file__).with_name("run.py")), run_name="v6_driver_tests")
D = V4["D"]
ablation_loss = D["ablation_loss"]


def _write(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _fake_budget(phase="p"):
    return SimpleNamespace(phase=phase, summary=lambda: {"ok": True},
                           check_storage=lambda reserve=0: None)


class LedgerTests(unittest.TestCase):
    def test_file_path_counted_once_and_forecast(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp, "current")
            prior = Path(temp, "prior")
            _write(prior / "a.bin", b"12345")
            _write(root / "new.bin", b"123")
            ledger = V4["normalise_ledger"]({
                "kind": "test-ledger",
                "current": str(root),
                "artifact_paths": [str(prior)],
                "prior_updates": V4["PRIOR_UPDATES"],
                "prior_runtime_seconds": 251.02638911399663,
                "prior_bytes": 5,
            }, root)
            measured = V4["validate_ledger"](ledger, root)
            self.assertEqual(measured["prior"], 5)
            self.assertEqual(measured["new"], 3)
            self.assertEqual(measured["total"], 8)
            forecast = V4["storage_forecast"](ledger, 100)
            self.assertEqual(forecast["future_bytes"],
                             5 * V4["SNAPSHOT_RESERVE"] + V4["REPORT_RESERVE"] + V4["LOG_HEADROOM"])
            self.assertEqual(forecast["forecast_total_bytes"], 5 + 100 + forecast["future_bytes"])
            with self.assertRaises(ValueError):
                V4["storage_forecast"]({"prior_bytes": V4["MAX_BYTES"]}, 0)

    def test_preregistered_file_is_charged_and_verified(self):
        prereg = V4["PREREG"]
        self.assertTrue(prereg.is_file())
        data = V4["verify_preregistered"]()
        self.assertEqual(len(data["new_checkpoint_roles"]), 5)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp, "root")
            root.mkdir()
            pins = {str(prereg): hashlib.sha256(prereg.read_bytes()).hexdigest()}
            ledger = V4["normalise_ledger"]({
                "kind": "test",
                "current": str(root),
                "artifact_paths": [str(prereg)],
                "prior_report_pins": pins,
                "prior_updates": V4["PRIOR_UPDATES"],
                "prior_seconds": 251.02638911399663,
                "prior_artifact_bytes": prereg.stat().st_size,
            }, root)
            measured = V4["validate_ledger"](ledger, root)
            self.assertEqual(measured["prior"], prereg.stat().st_size)
            self.assertEqual(ledger["prior_report_pins"], pins)

    def test_parent_relative_schema_with_prior_and_new_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp, "R")
            root = base / "experimental-clip1-pilot-v6-strict"
            prior = base / "experimental-clip1-pilot-v2"
            proof = base / "diagnostic-ssl-composite-ce-v1"
            _write(prior / "checkpoint.pt", b"p" * 7)
            _write(proof / "report.json", b"new")
            _write(root / "run.py", b"src")
            report = _write(base / "diagnostic-deterministic-replay-xpu-v2" / "report.json", b"r")
            raw = {
                "kind": "preregistered-budget-preserving-strict-matched-pilot-v6-ledger",
                "artifact_paths": ["experimental-clip1-pilot-v2",
                                   "diagnostic-ssl-composite-ce-v1",
                                   "experimental-clip1-pilot-v6-strict"],
                "prior_artifact_paths": ["experimental-clip1-pilot-v2"],
                "prior_attempted_optimizer_calls": V4["PRIOR_UPDATES"],
                "prior_completed_optimizer_calls": V4["PRIOR_UPDATES"],
                "prior_elapsed_seconds": 251.02638911399663,
                "prior_reports": [{"path": "diagnostic-deterministic-replay-xpu-v2/report.json",
                                   "sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                                   "attempted_optimizer_calls": 16,
                                   "completed_optimizer_calls": 16,
                                   "elapsed_seconds": 251.02638911399663,
                                   "status": "passed"}],
                "future_reservation_bytes": (5 * V4["SNAPSHOT_RESERVE"] + V4["REPORT_RESERVE"]
                                             + V4["LOG_HEADROOM"]),
                "current_aggregate_bytes_at_preparation": 10,
                "forecast_remaining_bytes_before_ledger_publication": V4["MAX_BYTES"],
            }
            # pad prior_reports to the audited seven with zero-call entries
            del raw["prior_reports"][0]["attempted_optimizer_calls"]
            del raw["prior_reports"][0]["completed_optimizer_calls"]
            raw["prior_reports"][0]["attempted_optimizer_calls"] = 0
            raw["prior_reports"][0]["completed_optimizer_calls"] = 0
            raw["prior_reports"][0]["elapsed_seconds"] = 0.0
            for index in range(6):
                entry_report = _write(base / "diagnostics" / f"r{index}.json", b"x")
                raw["prior_reports"].append({
                    "path": f"diagnostics/r{index}.json",
                    "sha256": hashlib.sha256(entry_report.read_bytes()).hexdigest(),
                    "attempted_optimizer_calls": V4["PRIOR_UPDATES"] // 6 + (1 if index < V4["PRIOR_UPDATES"] % 6 else 0),
                    "completed_optimizer_calls": V4["PRIOR_UPDATES"] // 6 + (1 if index < V4["PRIOR_UPDATES"] % 6 else 0),
                    "elapsed_seconds": 251.02638911399663 / 6,
                    "status": "passed"})
            ledger = V4["normalise_ledger"](raw, root, base)
            measured = V4["validate_ledger"](ledger, root)
            self.assertEqual(measured["prior"], 7)
            self.assertEqual(measured["new"], len(b"new") + len(b"src"))
            self.assertEqual(ledger["prior_bytes"], 7)
            self.assertEqual(len(ledger["prior_report_pins"]), 7)

    def test_prior_pin_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp, "root")
            root.mkdir()
            pinned = _write(Path(temp, "pinned.json"), b"correct")
            pins = {str(pinned): hashlib.sha256(b"correct").hexdigest()}
            ledger = V4["normalise_ledger"]({
                "kind": "test", "current": str(root),
                "artifact_paths": [str(pinned)], "prior_report_pins": pins,
                "prior_updates": V4["PRIOR_UPDATES"], "prior_runtime_seconds": 300.0,
                "prior_bytes": pinned.stat().st_size,
            }, root)
            pinned.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                V4["validate_ledger"](ledger, root)


class BudgetTests(unittest.TestCase):
    def test_double_attach_and_single_use_counting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = V4["normalise_ledger"]({
                "kind": "test", "current": str(root), "artifact_paths": [],
                "prior_updates": V4["PRIOR_UPDATES"], "prior_runtime_seconds": 250.0, "prior_bytes": 0,
            }, root)
            budget = V4["Budget"](root, ledger, max_updates=1, seconds=10, clock=lambda: 0)
            controller = SimpleNamespace(optimizer=SimpleNamespace(step=lambda: None))
            with mock.patch.object(V4["shutil"], "disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)):
                budget.attach(controller)
                with self.assertRaises(RuntimeError):
                    budget.attach(controller)
                controller.optimizer.step()
                self.assertEqual((budget.attempted, budget.completed), (1, 1))
                with self.assertRaises(V4["BudgetStop"]):
                    controller.optimizer.step()

    def test_storage_cap_uses_aggregate_prior_and_current(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "root"
            prior = base / "prior"
            root.mkdir()
            prior.mkdir()
            _write(prior / "small.bin", b"1234")
            ledger = V4["normalise_ledger"]({
                "kind": "test", "current": str(root),
                "artifact_paths": [str(prior)],
                "prior_updates": V4["PRIOR_UPDATES"], "prior_runtime_seconds": 250.0,
                "prior_bytes": 4,
            }, root)
            self.assertEqual(V4["aggregate_breakdown"](ledger)["prior"], 4)
            limit = V4["REPORT_RESERVE"] + V4["LOG_HEADROOM"] + 3
            budget = V4["Budget"](root, ledger, max_bytes=limit, seconds=10,
                                  clock=lambda: 0)
            with mock.patch.object(V4["shutil"], "disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)):
                with self.assertRaises(V4["BudgetStop"]):
                    budget.check_storage()


class CloneTests(unittest.TestCase):
    def test_clone_overrides_only_ablation_loss_and_keeps_kwdefaults(self):
        order = []

        def prior(outputs, target, **kwargs):
            order.append(("prior", kwargs.get("ce_implementation")))
            return kwargs.get("ce_implementation")

        def body(controller, *, decomposition=False):
            return ablation_loss(None, None, pcm_enabled=True, dice_enabled=True)

        original = types.FunctionType(body.__code__, {"ablation_loss": prior}, "episode",
                                      None, None)
        original.__kwdefaults__ = {"decomposition": False}
        controller = SimpleNamespace(_require_execution=lambda: order.append("exec"))
        clone = V4["clone_with_ablation"](original, controller, prior)
        self.assertEqual(clone(None), V4["COMPOSITE_CE"])
        self.assertEqual(order, ["exec", ("prior", V4["COMPOSITE_CE"])])
        self.assertIs(original.__globals__["ablation_loss"], prior)
        self.assertEqual(clone.__kwdefaults__, {"decomposition": False})
        self.assertIsNot(clone.__kwdefaults__, original.__kwdefaults__)
        self.assertIsNot(clone.__globals__, original.__globals__)


class CertificateTests(unittest.TestCase):
    def _report(self):
        policy = {**V4["execution_policy_metadata"](V4["STRICT_EXECUTION_POLICY"]),
                  "objective_changed": False,
                  "cross_mode_bitwise_forward_identity_claimed": False}
        return {
            "kind": V4["CERT_KIND"], "status": V4["CERT_STATUS"],
            "checks": dict(V4["CERT_CHECKS"]), "integrity_checks": dict(V4["CERT_INTEGRITY"]),
            "budget": {"attempted_optimizer_calls": 8, "completed_optimizer_calls": 8,
                       "elapsed_seconds": V4["CERT_ELAPSED"]},
            "maximum_artifact_bytes": V4["CERT_MAX_BYTES"], "execution_policy": policy,
            "prior_failed_workflows_remain_closed": True, "held_query_access": False,
            "execution_flags_restored": True, "cleanup_errors": [],
        }

    def test_report_accept_and_reject(self):
        report = self._report()
        V4["verify_certificate_report"](report)
        bad = self._report()
        bad["checks"]["immediate_reload_exact"] = False
        with self.assertRaises(ValueError):
            V4["verify_certificate_report"](bad)
        bad = self._report()
        bad["budget"]["elapsed_seconds"] += 0.01
        with self.assertRaises(ValueError):
            V4["verify_certificate_report"](bad)
        bad = self._report()
        bad["held_query_access"] = True
        with self.assertRaises(ValueError):
            V4["verify_certificate_report"](bad)

    def test_source_manifest_accept_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            file = _write(repo / "pkg" / "a.py", b"a")
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            manifest = {"kind": "versioned-strict-execution-integration-source-v1",
                        "files": {"pkg/a.py": digest}}
            V4["verify_source_manifest"](manifest, repo=repo, expected_count=1)
            file.write_bytes(b"b")
            with self.assertRaises(ValueError):
                V4["verify_source_manifest"](manifest, repo=repo, expected_count=1)

    def _compare_payload(self):
        fit = D["fit"]
        config = fit.PMCRConfig(processed="p", run_dir="r", ssl_init="s", fold=0,
                                novel_class=2, setting=1, steps=100, seed=1234,
                                device="xpu", arm="both", dice_enabled=True, shots=1,
                                recipe=fit.EXPERIMENTAL_RECIPE,
                                execution_policy=V4["STRICT_EXECUTION_POLICY"],
                                snapshot_every=0, log_every=1)
        from dataclasses import asdict
        expected = {"config": asdict(config), "model_recipe": fit.model_recipe(config),
                    "protocol": {"fold": 0}, "source": {"path": "s", "sha256": V4["SSL_SHA"]}}
        payload = {
            "config": {**expected["config"], "run_dir": "other", "arm": "baseline", "steps": 96},
            "model_recipe": {**expected["model_recipe"], "arm": "baseline",
                             "pcm_enabled": False, "crr_enabled": False},
            "protocol": expected["protocol"],
            "source": {**expected["source"], "path": "other"},
            "source_sha256": V4["SSL_SHA"], "dataset_manifest_sha256": V4["MANIFEST_SHA"],
            "pcm_numerics": fit.EXPERIMENTAL_PCM_NUMERICS,
            "gradient_convention": expected["model_recipe"]["gradient_convention"],
            "execution_policy": V4["execution_policy_metadata"](V4["STRICT_EXECUTION_POLICY"]),
            "torch_version": str(torch.__version__),
            "device_properties": {"type": "xpu", "name": "fake", "total_memory_bytes": 1},
        }
        return payload, expected

    def test_environment_and_config_compat(self):
        payload, expected = self._compare_payload()
        V4["compare_certificate_checkpoint"](payload, expected, payload["device_properties"])
        payload["config"]["fold"] = 1
        with self.assertRaises(ValueError):
            V4["compare_certificate_checkpoint"](payload, expected)
        payload, expected = self._compare_payload()
        with self.assertRaises(ValueError):
            V4["compare_certificate_checkpoint"](payload, expected,
                                                  {"type": "xpu", "name": "other",
                                                   "total_memory_bytes": 1})

    def test_checkpoint_size_bound(self):
        payload = {"model": {"pcm.weight": torch.zeros(10, dtype=torch.float32),
                             "crr._extra_state": torch.zeros(3, dtype=torch.uint8)},
                   "optimizer": {"state": {"0": {"momentum_buffer": torch.zeros(10)}}}}
        result = V4["checkpoint_size_bound"](payload)
        self.assertLess(result["bound_bytes"], V4["SNAPSHOT_RESERVE"])
        self.assertEqual(result["model_tensor_bytes"], 43)


class FinalizationAndSaveTests(unittest.TestCase):
    def test_primary_failure_cannot_publish_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = {"status": "completed-fixed-pilot-v6-strict"}
            primary = V4["finalize_report"](root, report, _fake_budget(), lambda: {"ok": True},
                                            RuntimeError("earlier failure"))
            self.assertIsNotNone(primary)
            written = json.loads((root / "experimental_report.json").read_text())
            self.assertNotEqual(written["status"], "completed-fixed-pilot-v6-strict")
            self.assertIn(written["status"], {"stopped-failed-primary", "aborted-finalization"})

    def test_check_failure_converts_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = {"status": "completed-fixed-pilot-v6-strict"}
            primary = V4["finalize_report"](root, report, _fake_budget(), lambda: {"ok": False}, None)
            self.assertIsNotNone(primary)
            written = json.loads((root / "experimental_report.json").read_text())
            self.assertEqual(written["status"], "aborted-invariant")

    def test_publication_failure_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = {"status": "completed-fixed-pilot-v6-strict"}
            namespace = V4["finalize_report"].__globals__
            original = namespace["write_json"]
            namespace["write_json"] = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("write"))
            try:
                primary = V4["finalize_report"](root, report, _fake_budget(),
                                                lambda: {"ok": True}, None)
            finally:
                namespace["write_json"] = original
            self.assertIsNotNone(primary)
            self.assertEqual(report["status"], "aborted-report-publication")

    def test_pre_save_gates(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint-00000004.pt"
            controller = SimpleNamespace(step=4, model=SimpleNamespace(parameters=lambda: []),
                                         _require_execution=lambda: None)
            V4["check_pre_save"](controller, path, 4, "p", _fake_budget())
            with self.assertRaises(V4["GateFailure"]):
                V4["check_pre_save"](controller, path, 4, "p", _fake_budget("q"))
            with self.assertRaises(V4["GateFailure"]):
                V4["check_pre_save"](controller, path, 3, "p", _fake_budget())
            path.write_bytes(b"x")
            with self.assertRaises(ValueError):
                V4["check_pre_save"](controller, path, 4, "p", _fake_budget())
            controller.model = SimpleNamespace(
                parameters=lambda: [SimpleNamespace(grad=torch.zeros(1))])
            path.unlink()
            with self.assertRaises(V4["GateFailure"]):
                V4["check_pre_save"](controller, path, 4, "p", _fake_budget())


class DigestTests(unittest.TestCase):
    def test_initial_payload_digest_detects_mutation_and_own_copy(self):
        payload = {"a": torch.tensor([1.0, 2.0]), "b": {"c": [1, "x"]}}
        saved = V4["payload_digest"](payload)
        payload["a"][0] = 9.0
        self.assertNotEqual(saved, V4["payload_digest"](payload))
        copy = V4["cpu_copy"]({"a": torch.tensor([1.0])})
        copy["a"][0] = 7.0
        self.assertEqual(V4["payload_digest"]({"a": torch.tensor([1.0])}),
                         V4["payload_digest"]({"a": torch.tensor([1.0])}))
        self.assertNotEqual(copy["a"][0].item(), 1.0)


class ReviewRegressionTests(unittest.TestCase):
    def budget(self, root, clock=lambda: 0):
        ledger = V4["normalise_ledger"]({
            "kind": "test", "current": str(root), "artifact_paths": [],
            "prior_updates": V4["PRIOR_UPDATES"], "prior_runtime_seconds": 251.02638911399663,
        }, root)
        return V4["Budget"](root, ledger, max_updates=2, clock=clock)

    def test_attachment_is_object_owned_not_recyclable_integer_id(self):
        with tempfile.TemporaryDirectory() as temp:
            budget = self.budget(Path(temp))
            first = SimpleNamespace(optimizer=SimpleNamespace(step=lambda: None))
            second = SimpleNamespace(optimizer=SimpleNamespace(step=lambda: None))
            with mock.patch.dict(V4["Budget"].attach.__globals__, {"id": lambda obj: 7}):
                budget.attach(first)
                budget.attach(second)
                with self.assertRaises(RuntimeError):
                    budget.attach(first)
            self.assertIs(first.optimizer._pmcr_pilot_budget, budget)
            self.assertIs(second.optimizer._pmcr_pilot_budget, budget)

    def test_finalization_clock_uses_existing_budget_clock_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            now = [10.0]
            budget = self.budget(Path(temp), clock=lambda: now[0])
            now[0] = 13.25
            self.assertEqual(budget.elapsed_seconds, 3.25)
            self.assertEqual(budget.summary()["elapsed_seconds"], 3.25)

    def test_actual_final_checkpoint_expression_uses_saved_preflight_pin(self):
        tree = ast.parse(inspect.getsource(V4["run_experiment"]))
        function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                        and n.name == "final_checks")
        result = next(n for n in function.body if isinstance(n, ast.Return))
        assert isinstance(result.value, ast.Dict)
        expression = next(v for k, v in zip(result.value.keys, result.value.values)
                          if isinstance(k, ast.Constant) and k.value == "certificate_checkpoint_unchanged")
        code = compile(ast.Expression(body=expression), "actual-final-check", "eval")
        with tempfile.TemporaryDirectory() as temp:
            path = _write(Path(temp)/"checkpoint.pt", b"original")
            prep = {"checkpoint": path, "checkpoint_sha256": V4["_sha"](path)}
            self.assertTrue(eval(code, {"prep": prep, "_sha": V4["_sha"]}))
            path.write_bytes(b"changed")
            self.assertFalse(eval(code, {"prep": prep, "_sha": V4["_sha"]}))

    def test_successful_publication_has_no_post_publish_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"result.json"
            with mock.patch.object(V4["os"], "unlink", side_effect=OSError("cleanup forbidden")) as unlink:
                V4["write_json"](path, {"status": "completed"})
                unlink.assert_not_called()
            self.assertEqual(json.loads(path.read_text()), {"status": "completed"})
            self.assertEqual(list(Path(temp).iterdir()), [path])

    def test_existing_report_is_preserved_exclusively(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"result.json"
            V4["write_json"](path, {"status": "original"})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                V4["write_json"](path, {"status": "replacement"})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(temp).iterdir()), [path])

    def test_rename_failure_cannot_publish_completed_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"result.json"
            namespace = V4["write_json"].__globals__
            with mock.patch.dict(namespace, {"exclusive_publish": mock.Mock(side_effect=OSError("rename"))}):
                with self.assertRaisesRegex(OSError, "rename"):
                    V4["write_json"](path, {"status": "completed"})
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_prepublication_failure_preserves_primary_if_cleanup_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"result.json"
            with mock.patch.object(V4["os"], "fsync", side_effect=OSError("primary write")), \
                    mock.patch.object(V4["os"], "unlink", side_effect=OSError("cleanup")):
                with self.assertRaisesRegex(OSError, "primary write") as caught:
                    V4["write_json"](path, {"status": "completed"})
            self.assertFalse(path.exists())
            self.assertTrue(any("cleanup" in note for note in caught.exception.__notes__))


if __name__ == "__main__":
    unittest.main()
