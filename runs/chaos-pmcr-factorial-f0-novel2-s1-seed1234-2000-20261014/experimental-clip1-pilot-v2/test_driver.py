"""CPU integration checks; no real data, accelerator work or production edits."""
import hashlib
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pmcr.reproduction import fit
from pmcr.reproduction.ablation_model import PMCRALPNet
from tests.test_pmcr_fit import _FakeEncoder, _FakeSampler, _FakeVolumes, _make_processed, _make_weights

D = runpy.run_path(str(Path(__file__).with_name('run.py')), run_name='v2_driver_tests')
FREE = SimpleNamespace(free=100*1024**3)


class V2DriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def make(self, root, arm):
        processed, weights = _make_processed(root), _make_weights(root)
        torch.manual_seed(1234)
        model = PMCRALPNet(_FakeEncoder(), arm=arm, channels=8,
                          feature_size=(4, 4), pcm_numerics=fit.EXPERIMENTAL_PCM_NUMERICS).eval()
        config = fit.PMCRConfig(processed=str(processed), run_dir=str(root/'unused'),
                               weights=str(weights), device='cpu', arm=arm, steps=100,
                               recipe=fit.EXPERIMENTAL_RECIPE)
        controller = fit.PMCRController(config, model, _FakeVolumes(), _FakeSampler(class_id=1))
        controller._initialize_source()
        return controller, D['diag'].freeze_episodes([controller.sampler.sample()])[0]

    def test_reused_pilot_resolves_to_v2_readonly_without_mutating_v1_file(self):
        self.assertIs(D['pilot'].__globals__['readonly_episode'], D['readonly_episode'])
        self.assertIs(D['replay_preflight'].__globals__, D['pilot'].__globals__)
        source = D['V1_PATH'].read_text()
        self.assertIn("raise GateFailure('total loss reverses positive segmentation foreground direction')", source)

    def test_actual_tiny_readonly_preserves_state_and_records_rejections(self):
        for arm in ('baseline', 'both'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
                controller, spec = self.make(Path(tmp), arm)
                before = D['history']._value_digest(controller.model.state_dict())
                budget = D['Budget'](tmp)
                try:
                    result = D['readonly_episode'](controller, spec, budget, decomposition=arm == 'both')
                except D['GateFailure'] as error:
                    result = error.report
                self.assertIsNotNone(result)
                self.assertTrue(all(result['checks'].values()))
                self.assertEqual(before, D['history']._value_digest(controller.model.state_dict()))
                self.assertEqual(budget.completed, 0)
                self.assertFalse(controller.optimizer.state)
                if arm == 'both' and 'exact_node_capture' in result:
                    self.assertTrue(result['exact_node_capture']['one_shot_loss_be_equal'])
                    self.assertTrue(result['exact_node_capture']['profiler_restored'])

    def test_foreground_reversal_is_logged_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            controller, spec = self.make(Path(tmp), 'baseline')
            with mock.patch.object(D['history'], '_dot', side_effect=[-1., 1.]):
                try:
                    result = D['readonly_episode'](controller, spec, D['Budget'](tmp))
                except D['GateFailure'] as error:
                    result = error.report
                    self.assertNotIn('reverses', str(error))
            self.assertTrue(result['foreground_direction']['reversal'])
            self.assertIn('record only', result['foreground_direction']['policy'])
            self.assertTrue(all(result['checks'].values()))

    def test_unexpected_error_restores_state_and_original_exception(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            controller, spec = self.make(Path(tmp), 'both')
            before = D['history']._value_digest(controller.model.state_dict())
            modes = {n: m.training for n, m in controller.model.named_modules()}
            error = torch.OutOfMemoryError('synthetic read-only failure')
            with mock.patch.dict(D['readonly_episode'].__globals__, {'ablation_loss': mock.Mock(side_effect=error)}):
                with self.assertRaises(torch.OutOfMemoryError) as raised:
                    D['readonly_episode'](controller, spec, D['Budget'](tmp), decomposition=True)
            self.assertIs(raised.exception, error)
            self.assertEqual(before, D['history']._value_digest(controller.model.state_dict()))
            self.assertEqual(modes, {n: m.training for n, m in controller.model.named_modules()})
            self.assertTrue(all(p.grad is None for p in controller.model.parameters()))
            self.assertIsNone(sys.getprofile())

    def test_gradient_cleanup_failure_still_restores_model_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            controller, spec = self.make(Path(tmp), 'baseline')
            before = D['history']._value_digest(controller.model.state_dict())
            rng_before = D['history']._value_digest(D['capture_rng_state']())
            error = RuntimeError('synthetic zero_grad failure')
            with mock.patch.object(controller.optimizer, 'zero_grad', side_effect=error):
                with self.assertRaises(RuntimeError) as raised:
                    D['readonly_episode'](controller, spec, D['Budget'](tmp))
            self.assertIs(raised.exception, error)
            self.assertEqual(before, D['history']._value_digest(controller.model.state_dict()))
            self.assertEqual(rng_before, D['history']._value_digest(D['capture_rng_state']()))
            self.assertTrue(all(p.grad is None for p in controller.model.parameters()))
            self.assertIn('optimizer gradient cleanup', str(getattr(error, 'readonly_report')['cleanup_errors']))

    def test_secondary_restoration_failure_does_not_replace_primary(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            controller, spec = self.make(Path(tmp), 'both')
            before = D['history']._value_digest(controller.model.state_dict())
            primary = torch.OutOfMemoryError('original synthetic failure')
            restore = D['diag'].restore_state
            def restore_then_fail(*args):
                restore(*args)
                raise RuntimeError('secondary restoration failure')
            with mock.patch.dict(D['readonly_episode'].__globals__, {'ablation_loss': mock.Mock(side_effect=primary)}), \
                    mock.patch.object(D['diag'], 'restore_state', side_effect=restore_then_fail):
                with self.assertRaises(torch.OutOfMemoryError) as raised:
                    D['readonly_episode'](controller, spec, D['Budget'](tmp), decomposition=True)
            self.assertIs(raised.exception, primary)
            self.assertEqual(before, D['history']._value_digest(controller.model.state_dict()))
            self.assertIn('model state restoration', str(getattr(primary, 'readonly_report')['cleanup_errors']))
            self.assertTrue(any('secondary restoration failure' in note for note in primary.__notes__))

    def test_rng_audit_failure_does_not_skip_model_restoration(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            controller, spec = self.make(Path(tmp), 'baseline')
            before = D['history']._value_digest(controller.model.state_dict())
            capture = D['capture_rng_state']
            values = [capture(), RuntimeError('synthetic RNG audit failure'), capture()]
            with mock.patch.dict(D['readonly_episode'].__globals__, {'capture_rng_state': mock.Mock(side_effect=values)}):
                with self.assertRaisesRegex(RuntimeError, 'synthetic RNG audit failure'):
                    D['readonly_episode'](controller, spec, D['Budget'](tmp))
            self.assertEqual(before, D['history']._value_digest(controller.model.state_dict()))
            self.assertTrue(all(p.grad is None for p in controller.model.parameters()))

    def test_exact_source_inventory_rejects_partial_and_tampered_pins(self):
        files = {name: hashlib.sha256((D['REPO']/name).read_bytes()).hexdigest()
                 for name in D['source_inventory']()}
        self.assertEqual(D['validate_sources']({'files': files}), files)
        with self.assertRaises(ValueError):
            D['validate_sources']({'files': {}})
        changed = dict(files)
        changed[next(iter(changed))] = '0'*64
        with self.assertRaises(ValueError):
            D['validate_sources']({'files': changed})

    def test_existing_report_root_cannot_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'experimental_report.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'not fresh'):
                D['run_experiment'](tmp)


if __name__ == '__main__':
    unittest.main()
