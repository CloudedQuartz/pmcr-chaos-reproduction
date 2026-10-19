"""CPU regression for the actual readonly chain's strict diagnostic CE."""
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch.nn import functional as F

V5 = runpy.run_path(str(Path(__file__).with_name('run.py')), run_name='strict_logging_tests')
from pmcr.reproduction.execution import STRICT_EXECUTION_POLICY, execution_context
from tests import test_pmcr_execution as fixtures


class StrictLoggingTests(unittest.TestCase):
    def test_original_metric_expressions_and_outer_division_unchanged(self):
        generator = torch.Generator(device='cpu').manual_seed(1729)
        logits = torch.randn(1, 2, 5, 7, generator=generator, device='cpu')
        target = torch.randint(0, 2, (1, 5, 7), generator=generator, device='cpu')
        original = V5['D']['diag'].foreground_metrics
        original_functional = original.__globals__['F']
        expected = original(logits, target)
        with mock.patch.object(F, 'cross_entropy', side_effect=AssertionError('native NLL forbidden')):
            actual = V5['strict_diagnostic_metrics'](logits, target)
        self.assertIs(original.__globals__['F'], original_functional)
        for key in expected:
            if key == 'cross_entropy_over_classes':
                self.assertAlmostEqual(actual[key], expected[key], delta=1e-6)
            else:
                self.assertEqual(actual[key], expected[key], key)
        canonical = V5['_categorical_cross_entropy'](logits, target, V5['COMPOSITE_CE'])
        self.assertEqual(actual['cross_entropy_over_classes'], float(canonical)/2)

    def test_actual_readonly_call_chain_never_uses_native_ce(self):
        namespace = V5['_load_v3'].__globals__
        namespace['_V3_SHAS'] = {'run': V5['_sha'](V5['V3_PATH']),
                                 'diagnostics': V5['_sha'](V5['V3_DIAG'])}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(torch.xpu, 'is_available', return_value=False), \
                mock.patch.object(torch.cuda, 'is_available', return_value=False), \
                execution_context(STRICT_EXECUTION_POLICY):
            factory = fixtures.ExecutionPolicyTests()
            controller = factory.make(Path(tmp))
            episode = controller.sampler.sample()
            spec = {'fingerprint': 'cpu-logging-regression', 'class_id': 1,
                    'support_images': episode.support_images, 'support_masks': episode.support_masks,
                    'query_image': episode.query_image, 'query_mask': episode.query_mask}
            prior = V5['_load_v3']()['readonly_episode']
            original_diag = prior.__globals__['diag']
            original_ablation = prior.__globals__['ablation_loss']
            original_metrics = original_diag.foreground_metrics
            initial_step = controller.step
            with mock.patch.object(F, 'cross_entropy', side_effect=AssertionError('native NLL forbidden')), \
                    mock.patch.object(controller.optimizer, 'step', side_effect=AssertionError('optimizer forbidden')):
                result = V5['strict_readonly'](controller, spec, SimpleNamespace(check=lambda: None),
                                              decomposition=False, gradients=True)
            self.assertTrue(all(result['checks'].values()))
            self.assertEqual(result['cleanup_errors'], [])
            self.assertEqual(initial_step, controller.step)
            self.assertIn('cross_entropy_over_classes', result['metrics'])
            self.assertIs(prior.__globals__['diag'], original_diag)
            self.assertIs(prior.__globals__['ablation_loss'], original_ablation)
            self.assertIs(original_diag.foreground_metrics, original_metrics)
            self.assertTrue(all(parameter.grad is None for parameter in controller.model.parameters()))


if __name__ == '__main__':
    unittest.main()
