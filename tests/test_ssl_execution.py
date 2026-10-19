"""CPU regressions for the opt-in strict SSL execution policy and its checkpoint contract.

Everything runs on CPU with the tiny injected encoder from
``tests/test_reproduction_training.py``; no accelerator availability is queried and
no COCO weights or real CHAOS data are touched.  Run from the repository root::

    .venv-xpu212/bin/python -m unittest discover -s tests -p 'test_ssl_execution.py'
"""

import ast
import copy
import tempfile
import unittest
from functools import partial
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np
import torch
from torch import nn

from pmcr.reproduction import ssl_execution
from pmcr.reproduction.diagnose_history import _value_digest
from pmcr.reproduction.model import SSLALPNet, ssl_loss
from pmcr.reproduction.protocol import group_classes, patient_split
from pmcr.reproduction.ssl_execution import (
    LEGACY_SSL_EXECUTION_POLICY,
    SSL_ALIGNMENT_IGNORE_INDEX,
    SSL_COMPOSITE_CE,
    SSL_EXECUTION_POLICIES,
    STRICT_SSL_EXECUTION_POLICY,
    require_ssl_execution_policy,
    ssl_cross_entropy,
    ssl_execution_context,
    ssl_execution_policy_metadata,
    validate_ssl_checkpoint_execution_policy,
    validate_ssl_execution_policy,
    validate_ssl_model_state,
    validate_ssl_scheduler_state,
)
from pmcr.reproduction.train import (
    SSLController,
    TrainConfig,
    _numpy_rng_payload,
    build_optimizer,
    build_scheduler,
    capture_rng_state,
    reference_ssl_loss,
)
from tests.test_reproduction_training import SEED, _FakeVolumes, _ssl_volumes, _tiny_model

VERIFIED_SOURCE = (Path(__file__).resolve().parents[1] / "runs" /
                   "chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014" /
                   "diagnostic-ssl-composite-ce-v1" / "binary_ce.py")


def _config(run_dir, *, policy=LEGACY_SSL_EXECUTION_POLICY, steps=2, processed=None):
    return TrainConfig(
        processed=str(processed if processed is not None else Path(run_dir).parent / "processed"),
        run_dir=str(run_dir),
        weights=None,
        fold=0,
        group=0,
        setting=1,
        steps=steps,
        seed=SEED,
        device="cpu",
        resume=None,
        snapshot_every=1,
        log_every=1,
        execution_policy=policy,
    )


def _build_controller(volumes, run_dir, *, policy=LEGACY_SSL_EXECUTION_POLICY, steps=2,
                      model=None, loss_fn=None, processed=None):
    fake = _FakeVolumes(volumes)
    split = patient_split(fake.patient_ids, 0)
    train_classes, test_classes = group_classes(0)
    return SSLController(
        _config(run_dir, policy=policy, steps=steps, processed=processed),
        _tiny_model(SEED) if model is None else model,
        fake,
        split=split,
        train_classes=train_classes,
        test_classes=test_classes,
        device="cpu",
        loss_fn=loss_fn,
    )


def _digest(controller):
    return _value_digest({
        "model": controller.model.state_dict(),
        "optimizer": controller.optimizer.state_dict(),
        "scheduler": controller.scheduler.state_dict(),
        "rng": capture_rng_state(),
        "controller_rng": _numpy_rng_payload(controller.rng.get_state()),
    })


class SslPolicyMetadataTests(unittest.TestCase):
    def test_policy_names_metadata_and_public_api_are_locked(self):
        self.assertEqual(SSL_EXECUTION_POLICIES,
                         (LEGACY_SSL_EXECUTION_POLICY, STRICT_SSL_EXECUTION_POLICY))
        self.assertEqual(LEGACY_SSL_EXECUTION_POLICY, "legacy-unrecorded-flags-v1")
        self.assertEqual(STRICT_SSL_EXECUTION_POLICY,
                         "strict-deterministic-ssl-weighted-ignore-ce-v1")
        self.assertEqual(SSL_COMPOSITE_CE, "composite-weighted-ignore255-ce-v1")
        for value in ("unknown", None, False, 0, "strict-deterministic-composite-ce-v1"):
            with self.assertRaises(ValueError):
                validate_ssl_execution_policy(cast(Any, value))
        self.assertEqual(ssl_execution_policy_metadata(LEGACY_SSL_EXECUTION_POLICY),
                         {"name": LEGACY_SSL_EXECUTION_POLICY, "ce_implementation": "native"})
        self.assertEqual(ssl_execution_policy_metadata(STRICT_SSL_EXECUTION_POLICY), {
            "name": STRICT_SSL_EXECUTION_POLICY,
            "ce_implementation": SSL_COMPOSITE_CE,
            "deterministic_algorithms": True,
            "warn_only": False,
            "precision": "float32-float64-no-autocast",
            "query_weights": [0.05, 1.0],
            "alignment_ignore_index": 255,
            "alignment_reduction": "mean-over-valid-targets-per-shot",
        })
        # The metadata is a fresh payload: callers mutating their copy cannot
        # change the recorded identity.
        strict = ssl_execution_policy_metadata(STRICT_SSL_EXECUTION_POLICY)
        strict["warn_only"] = True
        strict["query_weights"].append(9.0)
        metadata = ssl_execution_policy_metadata(STRICT_SSL_EXECUTION_POLICY)
        self.assertFalse(metadata["warn_only"])
        self.assertEqual(metadata["query_weights"], [0.05, 1.0])
        self.assertEqual(
            set(ssl_execution.__all__),
            {"LEGACY_SSL_EXECUTION_POLICY", "STRICT_SSL_EXECUTION_POLICY", "SSL_COMPOSITE_CE",
             "SSL_EXECUTION_POLICIES", "validate_ssl_execution_policy",
             "ssl_execution_policy_metadata", "ssl_execution_context",
             "require_ssl_execution_policy", "configure_ssl_model",
             "validate_ssl_checkpoint_execution_policy", "validate_ssl_scheduler_state",
             "ssl_cross_entropy"},
        )

    def test_train_config_defaults_and_properties(self):
        config = TrainConfig(processed="unused", run_dir="unused", weights="unused")
        self.assertEqual(config.execution_policy, LEGACY_SSL_EXECUTION_POLICY)
        self.assertFalse(config.strict_execution)
        self.assertEqual(config.ce_implementation, "native")
        strict = TrainConfig(processed="unused", run_dir="unused", weights="unused",
                             execution_policy=STRICT_SSL_EXECUTION_POLICY)
        self.assertTrue(strict.strict_execution)
        self.assertEqual(strict.ce_implementation, SSL_COMPOSITE_CE)
        with self.assertRaises(ValueError):
            TrainConfig(processed="unused", run_dir="unused", weights="unused",
                        execution_policy="strict-deterministic-composite-ce-v1")
        with self.assertRaises(ValueError):
            TrainConfig(processed="unused", run_dir="unused", weights="unused",
                        execution_policy="unknown")


class SslRuntimeContextTests(unittest.TestCase):
    def setUp(self):
        self.flags = (torch.are_deterministic_algorithms_enabled(),
                      torch.is_deterministic_algorithms_warn_only_enabled())
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.numpy_state = np.random.get_state()
        self.torch_state = torch.get_rng_state()
        self.xpu = mock.patch.object(torch.xpu, "is_available", return_value=False)
        self.cuda = mock.patch.object(torch.cuda, "is_available", return_value=False)
        self.xpu.start()
        self.cuda.start()

    def tearDown(self):
        torch.use_deterministic_algorithms(self.flags[0], warn_only=self.flags[1])
        torch.set_num_threads(self.threads)
        np.random.set_state(self.numpy_state)
        torch.set_rng_state(self.torch_state)
        self.xpu.stop()
        self.cuda.stop()

    def test_legacy_context_does_not_switch_flags(self):
        for mode, warn in ((False, False), (True, True)):
            torch.use_deterministic_algorithms(mode, warn_only=warn)
            with ssl_execution_context(LEGACY_SSL_EXECUTION_POLICY):
                require_ssl_execution_policy(LEGACY_SSL_EXECUTION_POLICY)
                self.assertEqual(torch.are_deterministic_algorithms_enabled(), mode)
                self.assertEqual(torch.is_deterministic_algorithms_warn_only_enabled(), warn)

    def test_context_restores_nested_flags_and_exceptions(self):
        torch.use_deterministic_algorithms(False, warn_only=True)
        error = RuntimeError("primary failure")
        with (self.assertRaises(RuntimeError) as raised,
              ssl_execution_context(STRICT_SSL_EXECUTION_POLICY)):
            require_ssl_execution_policy(STRICT_SSL_EXECUTION_POLICY, "cpu")
            with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            require_ssl_execution_policy(STRICT_SSL_EXECUTION_POLICY, "cpu")
            raise error
        self.assertIs(raised.exception, error)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_require_policy_rejects_non_strict_and_autocast(self):
        for mode, warn in ((False, False), (True, True)):
            torch.use_deterministic_algorithms(mode, warn_only=warn)
            with self.assertRaises(RuntimeError):
                require_ssl_execution_policy(STRICT_SSL_EXECUTION_POLICY, "cpu")
        with (ssl_execution_context(STRICT_SSL_EXECUTION_POLICY),
              torch.autocast("cpu", dtype=torch.bfloat16),
              self.assertRaisesRegex(RuntimeError, "autocast")):
            require_ssl_execution_policy(STRICT_SSL_EXECUTION_POLICY, "cpu")

    def test_strict_controller_guard_precedes_rng_and_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            volumes = _ssl_volumes(5)
            model = _tiny_model(SEED)
            numpy_before = np.random.get_state()[1].tolist()
            torch_before = torch.get_rng_state().clone()
            with self.assertRaises(RuntimeError):
                _build_controller(volumes, Path(tmp) / "run",
                                  policy=STRICT_SSL_EXECUTION_POLICY, model=model)
            self.assertEqual(np.random.get_state()[1].tolist(), numpy_before)
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_before))
            with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
                controller = _build_controller(volumes, Path(tmp) / "run",
                                               policy=STRICT_SSL_EXECUTION_POLICY, model=model)
            self.assertEqual(controller.model.ssl_ce_implementation, SSL_COMPOSITE_CE)
            loss_fn = controller.loss_fn
            assert isinstance(loss_fn, partial)
            self.assertIs(loss_fn.func, reference_ssl_loss)
            self.assertEqual(loss_fn.keywords["ce_implementation"], SSL_COMPOSITE_CE)

    def test_strict_controller_rejects_autocast_and_low_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            volumes = _ssl_volumes(5)
            with (self.assertRaisesRegex(RuntimeError, "autocast"),
                  ssl_execution_context(STRICT_SSL_EXECUTION_POLICY),
                  torch.autocast("cpu", dtype=torch.bfloat16)):
                _build_controller(volumes, Path(tmp) / "run-a",
                                  policy=STRICT_SSL_EXECUTION_POLICY)
            with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
                with self.assertRaisesRegex(RuntimeError, "float32/float64"):
                    _build_controller(volumes, Path(tmp) / "run-b",
                                      policy=STRICT_SSL_EXECUTION_POLICY,
                                      model=_tiny_model(SEED).half())
                controller = _build_controller(volumes, Path(tmp) / "run-c",
                                               policy=STRICT_SSL_EXECUTION_POLICY,
                                               model=_tiny_model(SEED).double())
                self.assertEqual(next(controller.model.parameters()).dtype, torch.float64)

    def test_strict_controller_rejects_injected_loss_and_modified_forward(self):
        class _CustomForward(SSLALPNet):
            def forward(self, *args, **kwargs):
                return super().forward(*args, **kwargs)

        class _CustomAlignment(SSLALPNet):
            def alignment_loss(self, *args, **kwargs):
                return super().alignment_loss(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            volumes = _ssl_volumes(5)
            with (self.assertRaisesRegex(ValueError, "loss_fn"),
                  ssl_execution_context(STRICT_SSL_EXECUTION_POLICY)):
                _build_controller(volumes, Path(tmp) / "run-a",
                                  policy=STRICT_SSL_EXECUTION_POLICY,
                                  loss_fn=lambda outputs, mask: outputs["logits"].sum())
            for index, custom in enumerate((_CustomForward, _CustomAlignment)):
                encoder = _tiny_model(SEED).encoder
                with (self.assertRaisesRegex(ValueError, "reference SSLALPNet"),
                      ssl_execution_context(STRICT_SSL_EXECUTION_POLICY)):
                    _build_controller(volumes, Path(tmp) / f"run-{index}",
                                      policy=STRICT_SSL_EXECUTION_POLICY,
                                      model=custom(encoder, channels=4))

    def test_strict_model_forward_guard_precedes_the_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
                controller = _build_controller(_ssl_volumes(5), Path(tmp) / "run",
                                               policy=STRICT_SSL_EXECUTION_POLICY, steps=0)
            episode = controller.sample_episode()
            before = _value_digest(controller.model.state_dict())
            with self.assertRaises(RuntimeError):
                controller.model(episode["support_image"], episode["support_mask"],
                                 episode["query_image"])
            with (mock.patch.object(controller.model.encoder, "forward",
                                    side_effect=AssertionError("encoder was called before the guard")),
                  ssl_execution_context(STRICT_SSL_EXECUTION_POLICY),
                  torch.autocast("cpu", dtype=torch.bfloat16),
                  self.assertRaisesRegex(RuntimeError, "autocast")):
                controller.model(episode["support_image"], episode["support_mask"],
                                 episode["query_image"])
            with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
                outputs = controller.model(episode["support_image"], episode["support_mask"],
                                           episode["query_image"], compute_alignment=True)
            self.assertEqual(before, _value_digest(controller.model.state_dict()))
            self.assertIsNotNone(outputs["alignment_loss"])


class SslObjectiveTests(unittest.TestCase):
    def test_composite_matches_weighted_denominator_and_native(self):
        generator = torch.Generator().manual_seed(7)
        logits = torch.randn(1, 2, 4, 6, generator=generator, dtype=torch.float64)
        target = torch.tensor([[0, 1, 0, 1, 0, 1],
                               [1, 0, 1, 0, 1, 0],
                               [0, 0, 1, 1, 0, 0],
                               [1, 1, 0, 0, 1, 1]]).unsqueeze(0)
        weight = torch.tensor([0.05, 1.0], dtype=torch.float64)
        value = ssl_cross_entropy(logits, target, implementation=SSL_COMPOSITE_CE, weight=weight)
        log_probabilities = torch.log_softmax(logits, dim=1)
        selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
        selector = torch.where(target == 0, weight[0], weight[1])
        expected = -(selected * selector).sum() / selector.sum()
        torch.testing.assert_close(value, expected, rtol=1e-12, atol=1e-12)
        native = ssl_cross_entropy(logits, target, implementation="native", weight=weight)
        torch.testing.assert_close(value, native, rtol=1e-12, atol=1e-12)

    def test_ignored_targets_contribute_no_gradient_and_native_agrees(self):
        logits = torch.randn(1, 2, 3, 3, dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[[0, 1, 255],
                                [1, 255, 0],
                                [255, 1, 1]]])
        weight = torch.tensor([0.05, 1.0], dtype=torch.float64)
        value = ssl_cross_entropy(logits, target, implementation=SSL_COMPOSITE_CE,
                                  weight=weight, ignore_index=SSL_ALIGNMENT_IGNORE_INDEX)
        gradient = torch.autograd.grad(value, logits)[0]
        ignored = (target == SSL_ALIGNMENT_IGNORE_INDEX).expand_as(gradient)
        self.assertTrue(bool((gradient[ignored] == 0).all()))
        considered = target != SSL_ALIGNMENT_IGNORE_INDEX
        log_probabilities = torch.log_softmax(logits, dim=1)
        selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
        selector = torch.where(target == 0, weight[0], weight[1])
        expected = -(selected[considered] * selector[considered]).sum() / selector[considered].sum()
        torch.testing.assert_close(value, expected, rtol=1e-12, atol=1e-12)
        native = ssl_cross_entropy(logits, target, implementation="native", weight=weight,
                                   ignore_index=SSL_ALIGNMENT_IGNORE_INDEX)
        torch.testing.assert_close(value, native, rtol=1e-12, atol=1e-12)

    def test_all_ignored_unknown_implementation_and_native_passthrough(self):
        logits = torch.zeros(1, 2, 2, 2)
        ignored = torch.full((1, 2, 2), SSL_ALIGNMENT_IGNORE_INDEX, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "all-ignored"):
            ssl_cross_entropy(logits, ignored, implementation=SSL_COMPOSITE_CE, ignore_index=255)
        with self.assertRaises(ValueError):
            ssl_cross_entropy(logits, ignored, implementation="bogus")
        target = torch.zeros(1, 2, 2, dtype=torch.long)
        weight = torch.tensor([0.05, 1.0])
        sentinel = torch.tensor(3.0)
        with mock.patch.object(ssl_execution.F, "cross_entropy",
                               return_value=sentinel) as call:
            result = ssl_cross_entropy(logits, target, implementation="native",
                                       weight=weight, ignore_index=255)
        self.assertIs(result, sentinel)
        call.assert_called_once_with(logits, target, weight=weight, ignore_index=255)

    def _alignment_oracle(self, model, support_features, query_features, feature_logits,
                          support_masks, background):
        """Recompute the reference per-shot alignment from the recorded scores."""
        recorded = []

        class _Recorder(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, support, query, foreground, background_masks):
                scores = self.inner(support, query, foreground, background_masks)
                recorded.append(scores.detach())
                return scores

        model.classifier = _Recorder(model.classifier)
        value = model.alignment_loss(support_features, query_features, feature_logits,
                                     support_masks, background)
        shots = support_features.shape[0]
        manual = 0.0
        ignored_counts = []
        for shot, scores in enumerate(recorded):
            upsampled = torch.nn.functional.interpolate(scores, size=support_masks.shape[-2:],
                                                        mode="bilinear", align_corners=False)
            target = support_masks.new_full(support_masks.shape[-2:], 255, dtype=torch.long)
            target[support_masks[shot] == 1] = 1
            target[background[shot] == 1] = 0
            considered = (target != 255).unsqueeze(0)
            log_probabilities = torch.log_softmax(upsampled, dim=1)
            selected = torch.where(target == 0, log_probabilities[:, 0], log_probabilities[:, 1])
            manual += float(-selected[considered].sum() / considered.sum() / shots)
            ignored_counts.append(int((target == 255).sum()))
        return value, manual, ignored_counts

    def test_strict_alignment_keeps_coefficients_ignore_and_per_shot_reduction(self):
        model = _tiny_model(SEED).double()
        model.train()
        model.ssl_ce_implementation = SSL_COMPOSITE_CE
        support_features = torch.randn(2, 4, 4, 4, dtype=torch.float64)
        query_features = torch.randn(1, 4, 4, 4, dtype=torch.float64)
        feature_logits = torch.zeros(1, 2, 4, 4, dtype=torch.float64)
        feature_logits[:, 1, :2, :] = 1.0  # mixed prediction: both classes are present
        support_masks = torch.zeros(2, 32, 32, dtype=torch.float64)
        support_masks[0, 4:20, 4:20] = 1.0
        support_masks[1, 8:24, 8:24] = 1.0
        background = torch.zeros(2, 32, 32, dtype=torch.float64)
        value, manual, ignored = self._alignment_oracle(
            model, support_features, query_features, feature_logits, support_masks, background)
        self.assertGreater(max(ignored), 0)
        torch.testing.assert_close(value, torch.tensor(manual, dtype=torch.float64),
                                   rtol=1e-10, atol=1e-12)

    def test_alignment_skip_empty_prediction_is_exact_zero(self):
        model = _tiny_model(SEED)
        model.train()
        model.ssl_ce_implementation = SSL_COMPOSITE_CE
        feature_logits = torch.zeros(1, 2, 4, 4)
        feature_logits[:, 0] = 1.0  # background wins everywhere
        masks = torch.zeros(2, 32, 32)
        masks[:, 4:20, 4:20] = 1.0
        value = model.alignment_loss(torch.randn(2, 4, 4, 4), torch.randn(1, 4, 4, 4),
                                     feature_logits, masks)
        self.assertEqual(float(value), 0.0)

    def test_strict_step_routes_query_alignment_and_logging_through_composite(self):
        with tempfile.TemporaryDirectory() as tmp:
            volumes = _ssl_volumes(5)
            with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
                controller = _build_controller(volumes, Path(tmp) / "run",
                                               policy=STRICT_SSL_EXECUTION_POLICY, steps=1)
                episode = controller.sample_episode()
                outputs = controller.model(episode["support_image"], episode["support_mask"],
                                           episode["query_image"], compute_alignment=True)
                self.assertIsNotNone(outputs["alignment_loss"])
                strict_total = controller.loss_fn(outputs, episode["query_mask"])
                strict_logging = controller._query_ce(outputs["logits"], episode["query_mask"])
                strict_alignment = outputs["alignment_loss"].detach()
            legacy = _build_controller(volumes, Path(tmp) / "legacy",
                                       policy=LEGACY_SSL_EXECUTION_POLICY, steps=1,
                                       model=copy.deepcopy(controller.model))
            native_total = legacy.loss_fn(outputs, episode["query_mask"])
            native_logging = legacy._query_ce(outputs["logits"], episode["query_mask"])
            with ssl_execution_context(LEGACY_SSL_EXECUTION_POLICY):
                legacy_outputs = legacy.model(episode["support_image"], episode["support_mask"],
                                              episode["query_image"], compute_alignment=True)
            torch.testing.assert_close(strict_total, native_total, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(strict_logging, native_logging, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(strict_alignment, legacy_outputs["alignment_loss"],
                                       rtol=1e-6, atol=1e-7)
            with (mock.patch.object(ssl_execution.F, "cross_entropy",
                                    side_effect=RuntimeError("native CE must not be used")),
                  ssl_execution_context(STRICT_SSL_EXECUTION_POLICY)):
                record = controller.train_step()
                probe = controller.model(episode["support_image"], episode["support_mask"],
                                         episode["query_image"], compute_alignment=True)
                probe_loss = controller.loss_fn(probe, episode["query_mask"])
                probe_logging = controller._query_ce(probe["logits"], episode["query_mask"])
            self.assertTrue(np.isfinite(record["total"]))
            self.assertIsNotNone(probe["alignment_loss"])
            self.assertTrue(np.isfinite(float(probe_loss.detach())))
            self.assertTrue(np.isfinite(float(probe_logging.detach())))


class SslCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.flags = (torch.are_deterministic_algorithms_enabled(),
                      torch.is_deterministic_algorithms_warn_only_enabled())
        self.xpu = mock.patch.object(torch.xpu, "is_available", return_value=False)
        self.cuda = mock.patch.object(torch.cuda, "is_available", return_value=False)
        self.xpu.start()
        self.cuda.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        torch.use_deterministic_algorithms(self.flags[0], warn_only=self.flags[1])
        self.xpu.stop()
        self.cuda.stop()
        self.tmp.cleanup()

    def _strict_run(self, name="run", *, steps=2, model=None):
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            controller = _build_controller(_ssl_volumes(5), self.root / name,
                                           policy=STRICT_SSL_EXECUTION_POLICY, steps=steps,
                                           model=model)
            controller.run()
        return controller

    def _checkpoint_path(self, run_dir, controller):
        return self.root / run_dir / f"checkpoint-{controller.step:08d}.pt"

    def test_strict_checkpoint_roundtrip_continuation_and_whole_scheduler(self):
        controller = self._strict_run()
        checkpoint = self._checkpoint_path("run", controller)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        metadata = ssl_execution_policy_metadata(STRICT_SSL_EXECUTION_POLICY)
        self.assertEqual(payload["execution_policy"], metadata)
        self.assertEqual(payload["model_recipe"],
                         {"kind": "ssl-alpnet-reference-v1", "execution_policy": metadata})
        self.assertEqual(payload["config"]["execution_policy"], STRICT_SSL_EXECUTION_POLICY)
        self.assertEqual(payload["scheduler"], controller.scheduler.state_dict())
        self.assertEqual(payload["global_step"], 2)
        self.assertEqual(payload["scheduler_last_epoch"], 2)
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            resumed = _build_controller(_ssl_volumes(5), self.root / "resumed",
                                        policy=STRICT_SSL_EXECUTION_POLICY, steps=4)
            self.assertEqual(resumed._restore(checkpoint), 2)
            self.assertEqual(resumed.scheduler.last_epoch, 2)
            self.assertEqual(_digest(controller), _digest(resumed))
            left_records = []
            right_records = []
            for _ in range(2):
                controller._require_execution()
                controller.step += 1
                left_records.append(controller.train_step())
                resumed.step += 1
                right_records.append(resumed.train_step())
            left, right = left_records[-1], right_records[-1]
            self.assertEqual(left["provenance"], right["provenance"])
            self.assertEqual(left["lr"], right["lr"])
            torch.testing.assert_close(left["total"], right["total"], rtol=1e-6, atol=1e-7)
            self.assertEqual(_digest(controller), _digest(resumed))

    def test_strict_operations_fail_closed_when_flags_are_restored(self):
        controller = self._strict_run(name="guard")
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            payload = copy.deepcopy(controller._checkpoint_payload())
        before = _digest(controller)
        for operation in (controller.train_step, controller._checkpoint_payload,
                          lambda: controller._validate_resume(payload)):
            with self.assertRaises(RuntimeError):
                operation()
            self.assertEqual(before, _digest(controller))

    def test_legacy_checkpoint_keeps_shape_and_native_loss(self):
        controller = _build_controller(_ssl_volumes(5), self.root / "legacy",
                                       policy=LEGACY_SSL_EXECUTION_POLICY, steps=2)
        payload = controller._checkpoint_payload()
        self.assertNotIn("execution_policy", payload)
        self.assertNotIn("model_recipe", payload)
        self.assertNotIn("scheduler", payload)
        self.assertIn("scheduler_last_epoch", payload)
        self.assertEqual(payload["config"]["execution_policy"], LEGACY_SSL_EXECUTION_POLICY)
        validate_ssl_checkpoint_execution_policy(payload, LEGACY_SSL_EXECUTION_POLICY)
        self.assertIs(controller.loss_fn, reference_ssl_loss)
        self.assertEqual(controller.model.ssl_ce_implementation, "native")
        self.assertNotIn("ssl_ce_implementation", controller.model.state_dict())
        self.assertNotIn("ssl_ce_implementation", dict(controller.model.named_parameters()))
        self.assertNotIn("ssl_ce_implementation", dict(controller.model.named_buffers()))
        old = copy.deepcopy(payload)
        del old["config"]["execution_policy"]
        validate_ssl_checkpoint_execution_policy(old, LEGACY_SSL_EXECUTION_POLICY)
        with self.assertRaises(ValueError):
            validate_ssl_checkpoint_execution_policy(old, STRICT_SSL_EXECUTION_POLICY)
        episode = controller.sample_episode()
        outputs = controller.model(episode["support_image"], episode["support_mask"],
                                   episode["query_image"], compute_alignment=True)
        self.assertEqual(reference_ssl_loss(outputs, episode["query_mask"]),
                         ssl_loss(outputs, episode["query_mask"]))
        with tempfile.TemporaryDirectory() as tmp:
            controller.run()
            resumed = _build_controller(_ssl_volumes(5), Path(tmp) / "legacy-resumed",
                                        policy=LEGACY_SSL_EXECUTION_POLICY, steps=2)
            self.assertEqual(resumed._restore(self._checkpoint_path("legacy", controller)), 2)
            self.assertEqual(resumed.scheduler.last_epoch, 2)

    def test_checkpoint_policy_validator_rejects_mixing_and_downgrade(self):
        controller = self._strict_run(name="strict")
        payload = torch.load(self._checkpoint_path("strict", controller),
                             map_location="cpu", weights_only=True)
        validate_ssl_checkpoint_execution_policy(payload, STRICT_SSL_EXECUTION_POLICY)

        def rejected(mutate):
            candidate = copy.deepcopy(payload)
            mutate(candidate)
            with self.assertRaises(ValueError):
                validate_ssl_checkpoint_execution_policy(candidate, STRICT_SSL_EXECUTION_POLICY)

        rejected(lambda p: p["config"].__setitem__("execution_policy", LEGACY_SSL_EXECUTION_POLICY))
        rejected(lambda p: p["config"].pop("execution_policy"))
        rejected(lambda p: p["execution_policy"].__setitem__("warn_only", True))
        rejected(lambda p: p.pop("execution_policy"))
        rejected(lambda p: p.__setitem__(
            "execution_policy", ssl_execution_policy_metadata(LEGACY_SSL_EXECUTION_POLICY)))
        rejected(lambda p: p.__setitem__("model_recipe", {"kind": "ssl-alpnet-reference-v1"}))
        rejected(lambda p: p["model_recipe"].pop("execution_policy"))
        rejected(lambda p: p["model_recipe"].__setitem__(
            "kind", "ssl-alpnet-reference"))
        rejected(lambda p: p["model_recipe"].__setitem__("channels", 256))
        with self.assertRaises(ValueError):
            validate_ssl_checkpoint_execution_policy(payload, LEGACY_SSL_EXECUTION_POLICY)

    def test_strict_restore_rejects_every_tampered_state_before_mutation(self):
        controller = self._strict_run(name="strict")
        payload = torch.load(self._checkpoint_path("strict", controller),
                             map_location="cpu", weights_only=True)
        temper = self.root / "tampered"
        temper.mkdir()
        first_model_key = next(iter(payload["model"]))
        state_key = next(iter(payload["optimizer"]["state"]))
        big_model_key = next(key for key, tensor in payload["model"].items() if tensor.ndim > 1)

        def mutate_model_dtype(p):
            p["model"][first_model_key] = p["model"][first_model_key].to(torch.float16)

        def mutate_model_missing(p):
            p["model"].pop(first_model_key)

        def mutate_model_extra(p):
            p["model"]["bogus"] = torch.zeros(1)

        def mutate_model_shape(p):
            p["model"][big_model_key] = p["model"][big_model_key].reshape(-1)

        def mutate_param_id(p):
            p["optimizer"]["param_groups"][0]["params"][0] = 12345

        def mutate_foreach(p):
            p["optimizer"]["param_groups"][0]["foreach"] = True

        def mutate_fused(p):
            p["optimizer"]["param_groups"][0]["fused"] = True

        def mutate_differentiable(p):
            p["optimizer"]["param_groups"][0]["differentiable"] = True

        def mutate_param_order(p):
            ids = p["optimizer"]["param_groups"][0]["params"]
            if len(ids) > 1:
                ids[0], ids[1] = ids[1], ids[0]

        def mutate_negative_progress(p):
            p["scheduler"]["last_epoch"] = -1
            p["scheduler"]["_step_count"] = 0
            p["scheduler_last_epoch"] = -1
            p["global_step"] = -1

        def mutate_float_progress(p):
            p["global_step"] = float(p["global_step"])

        def mutate_duplicate_id(p):
            ids = p["optimizer"]["param_groups"][0]["params"]
            if len(ids) > 1:
                ids[1] = ids[0]

        def mutate_momentum_shape(p):
            p["optimizer"]["state"][state_key]["momentum_buffer"] = (
                p["optimizer"]["state"][state_key]["momentum_buffer"].reshape(-1))

        def mutate_momentum_nonfinite(p):
            buffer = p["optimizer"]["state"][state_key]["momentum_buffer"]
            p["optimizer"]["state"][state_key]["momentum_buffer"] = buffer.clone().fill_(float("inf"))

        def mutate_unknown_buffer(p):
            p["optimizer"]["state"][state_key]["extra"] = torch.zeros(1)

        def mutate_unknown_state(p):
            p["optimizer"]["state"][999999] = {"momentum_buffer": torch.zeros(1)}

        def mutate_missing_groups(p):
            p["optimizer"].pop("param_groups")

        def mutate_epoch(p):
            p["scheduler"]["last_epoch"] += 1

        def mutate_step_count(p):
            p["scheduler"]["_step_count"] += 1

        def mutate_scheduler_last_epoch(p):
            p["scheduler_last_epoch"] = 1

        def mutate_global_step(p):
            p["global_step"] = 1

        def mutate_step_size(p):
            p["scheduler"]["step_size"] = 999

        def mutate_gamma(p):
            p["scheduler"]["gamma"] = 0.9

        def mutate_base_lrs(p):
            p["scheduler"]["base_lrs"] = [0.002]

        def mutate_last_lr(p):
            p["scheduler"]["_last_lr"] = [0.002]

        def mutate_initial_flag(p):
            p["scheduler"]["_is_initial"] = True

        def mutate_policy(p):
            p["config"]["execution_policy"] = LEGACY_SSL_EXECUTION_POLICY

        def mutate_top_marker(p):
            p.pop("execution_policy")

        def mutate_recipe(p):
            p["model_recipe"]["kind"] = "other"

        tampering = (
            ("model-dtype", mutate_model_dtype), ("model-missing", mutate_model_missing),
            ("model-extra", mutate_model_extra), ("model-shape", mutate_model_shape),
            ("param-id", mutate_param_id), ("param-duplicate", mutate_duplicate_id),
            ("foreach", mutate_foreach), ("fused", mutate_fused),
            ("differentiable", mutate_differentiable), ("param-order", mutate_param_order),
            ("negative-progress", mutate_negative_progress), ("float-progress", mutate_float_progress),
            ("momentum-shape", mutate_momentum_shape),
            ("momentum-nonfinite", mutate_momentum_nonfinite),
            ("unknown-buffer", mutate_unknown_buffer), ("unknown-state", mutate_unknown_state),
            ("missing-groups", mutate_missing_groups), ("epoch", mutate_epoch),
            ("step-count", mutate_step_count),
            ("scheduler-last-epoch", mutate_scheduler_last_epoch),
            ("global-step", mutate_global_step), ("step-size", mutate_step_size),
            ("gamma", mutate_gamma), ("base-lrs", mutate_base_lrs), ("last-lr", mutate_last_lr),
            ("initial-flag", mutate_initial_flag),
            ("policy", mutate_policy), ("top-marker", mutate_top_marker), ("recipe", mutate_recipe),
        )
        for name, mutate in tampering:
            candidate = copy.deepcopy(payload)
            mutate(candidate)
            path = temper / f"{name}.pt"
            torch.save(candidate, path)
            with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
                target = _build_controller(_ssl_volumes(5), self.root / f"target-{name}",
                                           policy=STRICT_SSL_EXECUTION_POLICY, steps=4)
            before = _digest(target)
            with (self.assertRaises(ValueError, msg=name),
                  ssl_execution_context(STRICT_SSL_EXECUTION_POLICY)):
                target._restore(path)
            self.assertEqual(before, _digest(target), name)
            self.assertEqual(target.step, 0, name)

    def test_strict_progress_beyond_requested_steps_is_rejected_before_mutation(self):
        controller = self._strict_run(name="long", steps=4)
        checkpoint = self._checkpoint_path("long", controller)
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            target = _build_controller(_ssl_volumes(5), self.root / "short",
                                       policy=STRICT_SSL_EXECUTION_POLICY, steps=2)
        before = _digest(target)
        with self.assertRaisesRegex(ValueError, "beyond the requested"), \
                ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            target._restore(checkpoint)
        self.assertEqual(before, _digest(target))
        self.assertEqual(target.step, 0)
        self.assertEqual(target.scheduler.last_epoch, 0)

    def test_snapshot_clears_transient_gradients_only_at_strict_boundary(self):
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            controller = _build_controller(_ssl_volumes(5), self.root / "grad",
                                           policy=STRICT_SSL_EXECUTION_POLICY, steps=1)
            parameter = next(controller.model.parameters())
            parameter.grad = torch.ones_like(parameter)
            controller._checkpoint_payload()
            self.assertIsNotNone(parameter.grad)
            path = controller._snapshot(self.root / "grad")
            self.assertTrue(path.is_file())
            self.assertIsNone(parameter.grad)


class SslSchedulerValidatorTests(unittest.TestCase):
    def test_validator_uses_recursive_decay_not_closed_form(self):
        parameter = nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.SGD([parameter], lr=0.001, momentum=0.9, weight_decay=0.0005)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
        parameter.grad = torch.ones_like(parameter)
        for _ in range(6000):
            optimizer.step()
            scheduler.step()
        recursive = 0.001
        for _ in range(6):
            recursive = recursive * 0.95
        # The supervised reference validator's closed form is bitwise wrong here.
        self.assertNotEqual(recursive, 0.001 * 0.95 ** 6)
        self.assertEqual(optimizer.param_groups[0]["lr"], recursive)
        payload = {"scheduler": scheduler.state_dict(),
                   "scheduler_last_epoch": int(scheduler.last_epoch),
                   "global_step": int(scheduler.last_epoch),
                   "optimizer": optimizer.state_dict()}
        validate_ssl_scheduler_state(payload, scheduler, optimizer)
        closed_form_lr = 0.001 * 0.95 ** 6
        closed_form = copy.deepcopy(payload)
        # Tamper into an internally consistent closed-form state (scheduler rate and
        # optimizer group agree) so only the recursive expectation can reject it.
        closed_form["scheduler"]["_last_lr"] = [closed_form_lr]
        closed_form["optimizer"]["param_groups"][0]["lr"] = closed_form_lr
        with self.assertRaisesRegex(ValueError, "reference SGD policy differs"):
            validate_ssl_scheduler_state(closed_form, scheduler, optimizer)

    def test_reference_builders_keep_the_verified_optimizer_and_scheduler(self):
        model = _tiny_model(SEED)
        optimizer = build_optimizer(model)
        scheduler = build_scheduler(optimizer, 10)
        group = optimizer.param_groups[0]
        self.assertIsNone(group["foreach"])
        self.assertFalse(group["fused"])
        self.assertEqual((group["lr"], group["momentum"], group["weight_decay"]),
                         (0.001, 0.9, 0.0005))
        self.assertEqual((group["dampening"], group["nesterov"], group["maximize"]),
                         (0, False, False))
        self.assertEqual((scheduler.step_size, scheduler.gamma), (1000, 0.95))

    def test_model_state_validator_rejects_low_precision_and_schema_changes(self):
        model = _tiny_model(SEED)
        payload = {"model": model.state_dict()}
        validate_ssl_model_state(payload, model)
        key = next(iter(payload["model"]))
        for mutate in (lambda p: p["model"].__setitem__(key, p["model"][key].to(torch.float16)),
                       lambda p: p["model"].__setitem__(key, p["model"][key].to(torch.float64)),
                       lambda p: p["model"].pop(key),
                       lambda p: p["model"].__setitem__("bogus", torch.zeros(1))):
            candidate = copy.deepcopy(payload)
            mutate(candidate)
            with self.assertRaises(ValueError):
                validate_ssl_model_state(candidate, model)


class SslSourceBindingTests(unittest.TestCase):
    @staticmethod
    def _functions(path):
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

    @staticmethod
    def _constants(path):
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        found = {}
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                found[node.targets[0].id] = node
        return found

    def test_verified_operator_and_validators_are_copied_verbatim(self):
        self.assertTrue(VERIFIED_SOURCE.is_file(), f"missing verified source {VERIFIED_SOURCE}")
        verified = self._functions(VERIFIED_SOURCE)
        production = self._functions(ssl_execution.__file__)
        for name in ("_validate_logits", "_validate_ignore_index", "_validate_target",
                     "_validate_weight", "composite_binary_cross_entropy"):
            self.assertIn(name, verified)
            self.assertIn(name, production)
            self.assertEqual(
                ast.dump(ast.Module(body=[verified[name]], type_ignores=[])),
                ast.dump(ast.Module(body=[production[name]], type_ignores=[])),
                name,
            )
        verified_constants = self._constants(VERIFIED_SOURCE)
        production_constants = self._constants(ssl_execution.__file__)
        for name in ("_SUPPORTED_DTYPES", "_IGNORE_INDEX"):
            self.assertEqual(ast.dump(verified_constants[name]),
                             ast.dump(production_constants[name]), name)


if __name__ == "__main__":  # pragma: no cover - manual invocation convenience
    unittest.main()
