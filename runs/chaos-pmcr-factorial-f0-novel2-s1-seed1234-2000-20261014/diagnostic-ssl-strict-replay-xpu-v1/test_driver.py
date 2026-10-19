"""CPU-only bookkeeping regressions for the strict SSL replay driver.

These tests exercise the real ``run.py`` helpers (imported with ``runpy`` but
without ``main``) against tiny strict-SSL CPU fixtures from
``tests/test_reproduction_training.py``: the 4 + 2 + 2 physical-SGD shape, the
one-attach-per-controller marker, whole-``StepLR`` progress, save-boundary
gradient cleanup, alias-free CPU midpoint payloads, RNG-restoring episode
probing, fail-closed unsupported inputs and the finalize override.  No
accelerator is queried and no real CHAOS volume is read.

    PYTHONPATH=. .venv-xpu212/bin/python runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/diagnostic-ssl-strict-replay-xpu-v1/test_driver.py
"""
from __future__ import annotations

import copy
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

from pmcr.reproduction import augment
from pmcr.reproduction.diagnose_history import _value_digest
from pmcr.reproduction.protocol import group_classes, patient_split
from pmcr.reproduction.ssl_execution import (
    STRICT_SSL_EXECUTION_POLICY,
    ssl_cross_entropy,
    ssl_execution_context,
)
from pmcr.reproduction.train import SSLController, TrainConfig, capture_rng_state
from tests.test_reproduction_training import SEED, _FakeVolumes, _ssl_volumes, _tiny_model

DRIVER = runpy.run_path(str(Path(__file__).resolve().parent / "run.py"),
                        run_name="ssl_strict_replay_cpu_tests")
PASSED = "passed_fresh_real_chaos_strict_ssl_model_replay"


class StrictSslReplayDriverTests(unittest.TestCase):
    def setUp(self):
        self.xpu = mock.patch.object(torch.xpu, "is_available", return_value=False)
        self.cuda = mock.patch.object(torch.cuda, "is_available", return_value=False)
        self.xpu.start()
        self.cuda.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "artifacts").mkdir()
        self.volumes = _FakeVolumes(_ssl_volumes(5))

    def tearDown(self):
        self.xpu.stop()
        self.cuda.stop()
        self.tmp.cleanup()

    def _budget(self, max_updates=8):
        return DRIVER["Budget"](self.root / "artifacts", max_updates=max_updates, seconds=200,
                                max_bytes=DRIVER["LIMIT"] - 1024**2)

    def _factory(self, seed=SEED):
        volumes = self.volumes

        def factory(directory, resume):
            directory.mkdir()
            config = TrainConfig(
                processed=str(self.root / "processed"), run_dir=str(directory), weights=None,
                fold=0, group=0, setting=1, steps=4, seed=seed, device="cpu", resume=None,
                snapshot_every=0, log_every=1, execution_policy=STRICT_SSL_EXECUTION_POLICY)
            augment.reseed(config.seed)
            model = _tiny_model(config.seed)
            split = patient_split(volumes.patient_ids, 0)
            train_classes, test_classes = group_classes(0)
            controller = SSLController(config, model, volumes, split=split,
                                       train_classes=train_classes, test_classes=test_classes,
                                       device="cpu")
            if resume is not None:
                controller._restore(resume)
            return controller

        return factory

    def _controller(self, name):
        return self._factory()(self.root / name, None)

    # -- the full 4 + 2 + 2 shape -----------------------------------------

    def test_cpu_mini_replay_counts_eight_and_whole_scheduler_progress(self):
        state = self.root / "state"
        state.mkdir()
        budget = self._budget()
        report: dict = {"kind": "cpu-fixture"}
        DRIVER["run_replay"](self._factory(), budget, state, report,
                             native=False, require_positive_alignment=False)
        self.assertEqual((budget.attempted, budget.completed), (8, 8))
        self.assertEqual(report["status"], PASSED)
        self.assertTrue(all(report["replay_checks"].values()), report["replay_checks"])
        self.assertEqual(report["positive_alignment_gate"], "disabled-cpu-fixture")
        self.assertEqual(report["checkpoint_steps"], [4, 2, 4])
        for name, step in DRIVER["STAGE_STEPS"].items():
            path = state / name / f"checkpoint-{step:08d}.pt"
            self.assertTrue(path.is_file(), path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(payload["scheduler_last_epoch"], step)
            self.assertEqual(payload["scheduler"]["last_epoch"], step)
            self.assertEqual(payload["scheduler"]["_step_count"], step + 1)
            self.assertEqual(payload["global_step"], step)
            self.assertEqual(payload["execution_policy"]["name"], STRICT_SSL_EXECUTION_POLICY)
        for name, count in (("a", 4), ("b", 2), ("resumed", 2)):
            lines = (state / name / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), count, name)
            self.assertEqual(int(json.loads(lines[-1])["step"]), count if name != "resumed" else 4)
        hashes = report["episode_hashes"]
        self.assertEqual(hashes["a_initial"], hashes["b_initial"])
        self.assertEqual(hashes["a_midpoint"], hashes["c_restored"])
        self.assertEqual(hashes["a_final"], hashes["c_final"])
        self.assertEqual(len(report["metrics"]["a"]), 4)
        json.dumps(report, sort_keys=True, allow_nan=False)  # publishable payload

    # -- budget bookkeeping ------------------------------------------------

    def test_do_updates_attaches_once_per_controller(self):
        budget = self._budget(max_updates=2)
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            controller = self._controller("attach")
            DRIVER["do_updates"](controller, 1, self.root / "attach", budget)
            self.assertEqual(budget.attempted, 1)
            with self.assertRaises(DRIVER["GateFailure"]):
                DRIVER["do_updates"](controller, 1, self.root / "attach", budget)
            self.assertEqual(budget.attempted, 1)

    def test_train_step_failure_propagates_without_commit_retry_or_snapshot(self):
        budget = self._budget(max_updates=2)
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            controller = self._controller("boom")

            def explode():
                raise RuntimeError("injected train_step failure")

            controller.train_step = explode
            with self.assertRaisesRegex(RuntimeError, "injected train_step failure"):
                DRIVER["do_updates"](controller, 1, self.root / "boom", budget)
            self.assertEqual(controller.step, 1)
            self.assertEqual((budget.attempted, budget.completed), (0, 0))
            self.assertFalse((self.root / "boom" / "checkpoint-00000001.pt").exists())
            self.assertFalse((self.root / "boom" / "metrics.jsonl").exists())

    # -- snapshots and CPU-owned state ------------------------------------

    def test_snapshot_clears_gradients_only_at_the_save_boundary(self):
        budget = self._budget(max_updates=2)
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            controller = self._controller("grad")
            DRIVER["do_updates"](controller, 1, self.root / "grad", budget)
            parameter = next(controller.model.parameters())
            parameter.grad = torch.ones_like(parameter)
            controller._checkpoint_payload()
            self.assertIsNotNone(parameter.grad)  # the payload observer never clears
            path = DRIVER["snapshot"](controller, self.root / "grad", budget)
            self.assertTrue(path.is_file())
            self.assertIsNone(parameter.grad)

    def test_cpu_copy_midpoint_payload_is_alias_free(self):
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            controller = self._controller("alias")
            frozen = DRIVER["cpu_copy"](controller._checkpoint_payload())
            live = controller.model.state_dict()
            key = next(iter(live))
            self.assertEqual(frozen["model"][key].device.type, "cpu")
            with torch.no_grad():
                live[key].add_(1.0)
            self.assertFalse(torch.equal(frozen["model"][key], live[key]))

    def test_episode_probe_restores_global_and_controller_rng(self):
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            controller = self._controller("probe")
            global_before = _value_digest(capture_rng_state())
            sampler_before = copy.deepcopy(controller.rng.get_state())
            first = DRIVER["episode_probe"](controller, 2)
            self.assertEqual(first, DRIVER["episode_probe"](controller, 2))
            self.assertEqual(_value_digest(capture_rng_state()), global_before)
            sampler_after = controller.rng.get_state()
            self.assertTrue(np.array_equal(sampler_before[1], sampler_after[1]))
            self.assertEqual((sampler_before[2], sampler_before[3], sampler_before[4]),
                             (sampler_after[2], sampler_after[3], sampler_after[4]))

    # -- fail-closed inputs and finalization -------------------------------

    def test_unsupported_policy_loss_device_and_implementation_fail_closed(self):
        with self.assertRaises(ValueError):
            TrainConfig(processed=str(self.root / "processed"), run_dir=str(self.root / "bad"),
                        weights=None, fold=0, group=0, setting=1, steps=1, seed=SEED,
                        device="cpu", execution_policy="unsupported-nll-policy-v1")
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            with self.assertRaises(ValueError):
                SSLController(
                    TrainConfig(processed=str(self.root / "processed"),
                                run_dir=str(self.root / "nll"), weights=None, fold=0, group=0,
                                setting=1, steps=4, seed=SEED, device="cpu",
                                execution_policy=STRICT_SSL_EXECUTION_POLICY),
                    _tiny_model(SEED), self.volumes,
                    split=patient_split(self.volumes.patient_ids, 0),
                    train_classes=(1, 4), test_classes=(2, 3), device="cpu", loss_fn=nn.NLLLoss())
            controller = self._controller("tamper")
            payload = controller._checkpoint_payload()
            tampered = copy.deepcopy(payload)
            tampered["execution_policy"] = {"name": "mutated"}
            with self.assertRaises(DRIVER["GateFailure"]):
                DRIVER["ssl_replay_fields"](payload, tampered)
        with self.assertRaises(ValueError):
            ssl_cross_entropy(torch.zeros(1, 2, 4, 4),
                              torch.zeros(1, 4, 4, dtype=torch.long),
                              implementation="unsupported-nll-implementation")
        with self.assertRaises(RuntimeError):
            DRIVER["require_native_device"](torch.device("cpu"))

    def test_finalize_blocks_pass_on_failed_check_or_cleanup(self):
        budget = self._budget()
        report = {"status": PASSED}
        primary = DRIVER["finalize"](report, budget, {"good": True, "bad": False}, None, [])
        self.assertIsNotNone(primary)
        self.assertEqual(report["status"], "failed_ssl_strict_replay_diagnostic")
        self.assertTrue(report["finalization_errors"])
        report = {"status": PASSED}
        self.assertIsNone(DRIVER["finalize"](report, budget, {"good": True}, None, []))
        self.assertEqual(report["status"], PASSED)
        report = {"status": PASSED}
        primary = DRIVER["finalize"](report, budget, {"good": True}, None, ["XPU sync failed"])
        self.assertIsNotNone(primary)
        self.assertEqual(report["status"], "failed_ssl_strict_replay_diagnostic")


if __name__ == "__main__":
    unittest.main()
