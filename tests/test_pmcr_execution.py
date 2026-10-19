"""CPU regressions for opt-in execution policy and canonical categorical CE."""
import ast
import copy
import inspect
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest import mock

import torch
from torch.nn import functional as F

from pmcr.reproduction import fit
from pmcr.reproduction.ablation_model import PMCRALPNet
from pmcr.reproduction.diagnose_history import _value_digest
from pmcr.reproduction.execution import (
    COMPOSITE_CE,
    LEGACY_EXECUTION_POLICY,
    STRICT_EXECUTION_POLICY,
    execution_context,
    execution_policy_metadata,
    require_execution_policy,
    validate_execution_policy,
)
from pmcr.reproduction.losses import (
    _categorical_cross_entropy,
    ablation_loss,
    full_pmcr_loss,
)
from tests.test_pmcr_fit import (
    _FakeEncoder,
    _FakeSampler,
    _FakeVolumes,
    _make_processed,
    _make_weights,
)


class ExecutionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.flags = (torch.are_deterministic_algorithms_enabled(),
                      torch.is_deterministic_algorithms_warn_only_enabled())
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.xpu = mock.patch.object(torch.xpu, 'is_available', return_value=False)
        self.cuda = mock.patch.object(torch.cuda, 'is_available', return_value=False)
        self.xpu.start()
        self.cuda.start()

    def tearDown(self):
        torch.use_deterministic_algorithms(self.flags[0], warn_only=self.flags[1])
        torch.set_num_threads(self.threads)
        self.xpu.stop()
        self.cuda.stop()

    def make(self, root, policy=STRICT_EXECUTION_POLICY, initialize=True):
        processed = _make_processed(root)
        weights = _make_weights(root)
        config = fit.PMCRConfig(processed=str(processed), run_dir=str(root/'run'),
                                weights=str(weights), device='cpu', arm='baseline', steps=10,
                                recipe=fit.EXPERIMENTAL_RECIPE, execution_policy=policy)
        model = PMCRALPNet(_FakeEncoder(), arm='baseline', channels=8, feature_size=(4, 4),
                          pcm_numerics=fit.EXPERIMENTAL_PCM_NUMERICS)
        controller = fit.PMCRController(config, model, _FakeVolumes(), _FakeSampler(class_id=1))
        if initialize:
            controller._initialize_source()
        return controller

    def digest(self, controller):
        return _value_digest({'model': controller.model.state_dict(),
                              'optimizer': controller.optimizer.state_dict(),
                              'scheduler': controller.scheduler.state_dict(),
                              'rng': fit.capture_rng_state(),
                              'sampler': fit._numpy_rng_payload(controller.sampler.rng.get_state())})

    def test_cli_exposes_recipe_and_execution_without_changing_defaults(self):
        from pmcr.reproduction.__main__ import build_parser

        parser = build_parser()
        defaults = parser.parse_args(['fit', '--weights', 'unused', '--run-dir', 'unused'])
        self.assertEqual(defaults.recipe, fit.LEGACY_RECIPE)
        self.assertEqual(defaults.execution_policy, LEGACY_EXECUTION_POLICY)
        explicit = parser.parse_args(['fit', '--weights', 'unused', '--run-dir', 'unused',
                                      '--recipe', fit.EXPERIMENTAL_RECIPE,
                                      '--execution-policy', STRICT_EXECUTION_POLICY])
        self.assertEqual(explicit.recipe, fit.EXPERIMENTAL_RECIPE)
        self.assertEqual(explicit.execution_policy, STRICT_EXECUTION_POLICY)

    def test_train_entry_restores_flags_when_source_validation_fails(self):
        torch.use_deterministic_algorithms(False, warn_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            config = fit.PMCRConfig(processed=tmp, run_dir=str(Path(tmp)/'run'),
                                    weights=str(Path(tmp)/'absent.pt'), device='cpu',
                                    execution_policy=STRICT_EXECUTION_POLICY)
            with self.assertRaises(FileNotFoundError):
                fit.train(config)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_evaluation_uses_declared_raw_recipe_and_guards_strict_forward(self):
        from pmcr.reproduction.__main__ import (
            load_pmcr_evaluation_model,
            resolve_pmcr_evaluation_config,
        )

        torch.use_deterministic_algorithms(False)
        with tempfile.TemporaryDirectory() as tmp:
            with execution_context(STRICT_EXECUTION_POLICY):
                controller = self.make(Path(tmp))
                payload = copy.deepcopy(controller._checkpoint_payload())
                path = Path(tmp)/'evaluation.pt'
                torch.save(payload, path)
                config = resolve_pmcr_evaluation_config(payload)
                self.assertEqual(config['pcm_numerics'], fit.EXPERIMENTAL_PCM_NUMERICS)
                self.assertEqual(config['execution_policy'], STRICT_EXECUTION_POLICY)
                def factory(weights, device):
                    self.assertIsNone(weights)
                    return PMCRALPNet(_FakeEncoder(), arm='baseline', channels=8, feature_size=(4, 4),
                                      pcm_numerics=fit.EXPERIMENTAL_PCM_NUMERICS)
                model, _ = load_pmcr_evaluation_model(path, processed=controller.config.processed,
                                                      volumes=_FakeVolumes(), device='cpu', model_factory=factory)
                episode = controller.sampler.sample()
                before = _value_digest(model.state_dict())
                model(episode.support_images, episode.support_masks, episode.query_image)
                self.assertEqual(before, _value_digest(model.state_dict()))
            with self.assertRaises(RuntimeError):
                model(episode.support_images, episode.support_masks, episode.query_image)
            self.assertEqual(before, _value_digest(model.state_dict()))
            with self.assertRaises(RuntimeError):
                load_pmcr_evaluation_model(path, device='cpu', model_factory=factory)

    def test_evaluation_guard_uses_actual_device_not_load_time_hint(self):
        from pmcr.reproduction.__main__ import load_pmcr_evaluation_model

        with tempfile.TemporaryDirectory() as tmp, execution_context(STRICT_EXECUTION_POLICY):
            controller = self.make(Path(tmp))
            path = Path(tmp)/'actual-device.pt'
            torch.save(controller._checkpoint_payload(), path)
            def cpu_factory(weights, requested_device):
                # Explicit test double mimics a model moved from requested XPU
                # to CPU, without making any accelerator call or fallback.
                self.assertEqual(requested_device, 'xpu')
                return PMCRALPNet(_FakeEncoder(), arm='baseline', channels=8, feature_size=(4, 4),
                                  pcm_numerics=fit.EXPERIMENTAL_PCM_NUMERICS)
            model, _ = load_pmcr_evaluation_model(path, device='xpu', model_factory=cpu_factory)
            episode = controller.sampler.sample()
            before = _value_digest(model.state_dict())
            with torch.autocast('cpu', dtype=torch.bfloat16), self.assertRaisesRegex(RuntimeError, 'autocast'):
                model(episode.support_images, episode.support_masks, episode.query_image)
            self.assertEqual(before, _value_digest(model.state_dict()))

    def test_context_keeps_primary_exception_if_flag_restoration_fails(self):
        original = torch.use_deterministic_algorithms
        calls = []
        primary = RuntimeError('primary execution failure')
        def change_then_fail(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                return original(*args, **kwargs)
            raise OSError('secondary flag restoration failure')
        with (
            mock.patch.object(torch, 'use_deterministic_algorithms', side_effect=change_then_fail),
            self.assertRaises(RuntimeError) as raised,
            execution_context(STRICT_EXECUTION_POLICY),
        ):
            raise primary
        self.assertIs(raised.exception, primary)
        self.assertTrue(any('secondary flag restoration failure' in note for note in primary.__notes__))

    def test_names_and_metadata_are_explicit(self):
        for value in ('unknown', None, False, 0):
            with self.assertRaises(ValueError):
                validate_execution_policy(cast(Any, value))
        legacy = execution_policy_metadata(LEGACY_EXECUTION_POLICY)
        strict = execution_policy_metadata(STRICT_EXECUTION_POLICY)
        self.assertEqual(legacy['ce_implementation'], 'native')
        self.assertEqual(strict['ce_implementation'], COMPOSITE_CE)
        strict['warn_only'] = True
        self.assertFalse(execution_policy_metadata(STRICT_EXECUTION_POLICY)['warn_only'])

    def test_context_restores_nested_flags_and_exceptions(self):
        torch.use_deterministic_algorithms(False, warn_only=True)
        error = RuntimeError('primary failure')
        with self.assertRaises(RuntimeError) as raised, execution_context(STRICT_EXECUTION_POLICY):
            require_execution_policy(STRICT_EXECUTION_POLICY, 'cpu')
            with execution_context(STRICT_EXECUTION_POLICY):
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            require_execution_policy(STRICT_EXECUTION_POLICY, 'cpu')
            raise error
        self.assertIs(raised.exception, error)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_legacy_context_does_not_switch_flags(self):
        for mode, warn in ((False, False), (True, True)):
            torch.use_deterministic_algorithms(mode, warn_only=warn)
            with execution_context(LEGACY_EXECUTION_POLICY):
                require_execution_policy(LEGACY_EXECUTION_POLICY)
                self.assertEqual(torch.are_deterministic_algorithms_enabled(), mode)
                self.assertEqual(torch.is_deterministic_algorithms_warn_only_enabled(), warn)

    def test_runtime_rejects_non_strict_and_autocast(self):
        for mode, warn in ((False, False), (True, True)):
            torch.use_deterministic_algorithms(mode, warn_only=warn)
            with self.assertRaises(RuntimeError):
                require_execution_policy(STRICT_EXECUTION_POLICY, 'cpu')
        with (execution_context(STRICT_EXECUTION_POLICY),
              torch.autocast('cpu', dtype=torch.bfloat16),
              self.assertRaisesRegex(RuntimeError, 'autocast')):
            require_execution_policy(STRICT_EXECUTION_POLICY, 'cpu')

    def test_config_defaults_preserve_legacy(self):
        config = fit.PMCRConfig(processed='unused', run_dir='unused', weights='unused')
        self.assertEqual(config.execution_policy, LEGACY_EXECUTION_POLICY)
        self.assertEqual(config.ce_implementation, 'native')
        with self.assertRaises(ValueError):
            fit.PMCRConfig(processed='unused', run_dir='unused', weights='unused', execution_policy='unknown')

    def test_strict_controller_requires_context_before_mutation(self):
        torch.use_deterministic_algorithms(False)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, 'deterministic'):
            self.make(Path(tmp))

    def test_strict_checkpoint_roundtrip_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp, execution_context(STRICT_EXECUTION_POLICY):
            controller = self.make(Path(tmp))
            controller.train_step()
            payload = copy.deepcopy(controller._checkpoint_payload())
            expected = execution_policy_metadata(STRICT_EXECUTION_POLICY)
            self.assertEqual(payload['execution_policy'], expected)
            self.assertEqual(payload['model_recipe']['execution_policy'], expected)
            self.assertEqual(payload['config']['execution_policy'], STRICT_EXECUTION_POLICY)
            path = Path(tmp)/'strict.pt'
            torch.save(payload, path)
            controller._restore(path)
            self.assertEqual(_value_digest(payload), _value_digest(controller._checkpoint_payload()))

    def test_partial_missing_or_conflicting_metadata_rejected_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp, execution_context(STRICT_EXECUTION_POLICY):
            controller = self.make(Path(tmp))
            payload = copy.deepcopy(controller._checkpoint_payload())
            cases = []
            bad = copy.deepcopy(payload)
            del bad['execution_policy']
            cases.append(bad)
            bad = copy.deepcopy(payload)
            del bad['config']['execution_policy']
            cases.append(bad)
            bad = copy.deepcopy(payload)
            del bad['model_recipe']['execution_policy']
            cases.append(bad)
            bad = copy.deepcopy(payload)
            bad['execution_policy']['warn_only'] = True
            cases.append(bad)
            bad = copy.deepcopy(payload)
            bad['model_recipe']['execution_policy']['ce_implementation'] = 'native'
            cases.append(bad)
            for index, bad in enumerate(cases):
                with self.subTest(index=index):
                    path = Path(tmp)/f'bad-{index}.pt'
                    torch.save(bad, path)
                    before = self.digest(controller)
                    with self.assertRaises(ValueError):
                        controller._restore(path)
                    self.assertEqual(before, self.digest(controller))

    def test_strict_identity_cannot_downgrade_to_legacy(self):
        with tempfile.TemporaryDirectory() as tmp, execution_context(STRICT_EXECUTION_POLICY):
            root = Path(tmp)
            strict = self.make(root)
            payload = copy.deepcopy(strict._checkpoint_payload())
            del payload['config']['execution_policy']
            legacy_config = replace(strict.config, execution_policy=LEGACY_EXECUTION_POLICY, run_dir=str(root/'legacy'))
            legacy = fit.PMCRController(legacy_config, strict.model, _FakeVolumes(), _FakeSampler(class_id=1))
            for remove_top in (False, True):
                bad = copy.deepcopy(payload)
                if remove_top:
                    del bad['execution_policy']
                with self.assertRaises(ValueError):
                    legacy._validate_resume(bad)

    def test_old_checkpoint_without_execution_field_remains_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = self.make(Path(tmp), policy=LEGACY_EXECUTION_POLICY)
            payload = copy.deepcopy(controller._checkpoint_payload())
            self.assertNotIn('execution_policy', payload)
            self.assertNotIn('execution_policy', payload['model_recipe'])
            del payload['config']['execution_policy']
            controller._validate_resume(payload)

    def test_runtime_flip_rejects_step_snapshot_restore_before_rng_or_state_moves(self):
        with tempfile.TemporaryDirectory() as tmp:
            with execution_context(STRICT_EXECUTION_POLICY):
                controller = self.make(Path(tmp))
                payload = copy.deepcopy(controller._checkpoint_payload())
            torch.use_deterministic_algorithms(False)
            before = self.digest(controller)
            for operation in (controller.train_step, controller._checkpoint_payload,
                              lambda: controller._validate_resume(payload)):
                with self.assertRaises(RuntimeError):
                    operation()
                self.assertEqual(before, self.digest(controller))

    def test_parameter_precision_rejected_at_execution_boundary(self):
        with tempfile.TemporaryDirectory() as tmp, execution_context(STRICT_EXECUTION_POLICY):
            controller = self.make(Path(tmp))
            controller.model.half()
            before = _value_digest(fit._numpy_rng_payload(controller.sampler.rng.get_state()))
            with self.assertRaisesRegex(RuntimeError, 'float32/float64'):
                controller.train_step()
            self.assertEqual(before, _value_digest(fit._numpy_rng_payload(controller.sampler.rng.get_state())))


class CompositeLossTests(unittest.TestCase):
    def test_production_formula_matches_native_verified_artifact_ast(self):
        artifact = (Path(__file__).resolve().parents[1]/'runs'/
                    'chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014'/
                    'diagnostic-composite-ce-v1'/'binary_ce.py')
        verified = next(node for node in ast.parse(artifact.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'composite_binary_cross_entropy')
        production = ast.parse(inspect.getsource(_categorical_cross_entropy)).body[0]
        assert isinstance(production, ast.FunctionDef)
        self.assertEqual(ast.dump(ast.Module(body=verified.body[-3:], type_ignores=[])),
                         ast.dump(ast.Module(body=production.body[-3:], type_ignores=[])))

    def test_default_and_composite_preserve_class_division_and_gradient(self):
        for dtype in (torch.float32, torch.float64):
            g = torch.Generator().manual_seed(123)
            x = torch.randn(2, 2, 3, 4, generator=g, dtype=dtype, requires_grad=True)
            y = torch.randint(0, 2, (2, 3, 4), generator=g)
            default = ablation_loss({'logits': x}, y)['segmentation']
            composite = ablation_loss({'logits': x}, y, ce_implementation=COMPOSITE_CE)['segmentation']
            oracle = F.cross_entropy(x, y)/2
            self.assertTrue(torch.equal(default, oracle))
            torch.testing.assert_close(composite, oracle, rtol=1e-6, atol=1e-7)
            left = torch.autograd.grad(composite, x, retain_graph=True)[0]
            right = torch.autograd.grad(oracle, x)[0]
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
            self.assertIsNone(x.grad)

    def test_full_loss_coefficients_unchanged(self):
        x = torch.tensor([[[[1000., -1000., 0.]], [[-1000., 1000., 0.]]]], requires_grad=True)
        y = torch.tensor([[[1, 0, 1]]])
        be = torch.tensor(4., requires_grad=True)
        native = full_pmcr_loss({'logits': x, 'loss_be': be}, y)
        composite = full_pmcr_loss({'logits': x, 'loss_be': be}, y, ce_implementation=COMPOSITE_CE)
        for name in ('segmentation', 'pcm', 'dice', 'total'):
            torch.testing.assert_close(composite[name], native[name])
        self.assertEqual(float(torch.autograd.grad(composite['total'], be)[0]), .5)

    def test_invalid_impl_empty_low_precision_and_autocast_reject(self):
        x = torch.zeros(1, 2, 2, 2)
        y = torch.zeros(1, 2, 2, dtype=torch.int64)
        with self.assertRaises(ValueError):
            ablation_loss({'logits': x}, y, ce_implementation='unknown')
        with self.assertRaises(ValueError):
            ablation_loss({'logits': x.half()}, y, ce_implementation=COMPOSITE_CE)
        with self.assertRaises(ValueError):
            ablation_loss({'logits': torch.empty(0, 2, 2, 2)}, torch.empty(0, 2, 2, dtype=torch.int64), ce_implementation=COMPOSITE_CE)
        with torch.autocast('cpu', dtype=torch.bfloat16), self.assertRaises(ValueError):
            ablation_loss({'logits': x}, y, ce_implementation=COMPOSITE_CE)


if __name__ == '__main__':
    unittest.main()
