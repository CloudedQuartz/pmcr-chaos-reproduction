"""Strict SSL CLI/evaluation controls; all model fixtures are CPU-only."""
import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from pmcr.reproduction import __main__ as cli
from pmcr.reproduction.ssl_execution import (
    LEGACY_SSL_EXECUTION_POLICY,
    STRICT_SSL_EXECUTION_POLICY,
    ssl_execution_context,
    ssl_execution_policy_metadata,
)
from tests.test_reproduction_training import _tiny_model


class SSLExecutionCLITests(unittest.TestCase):
    def payload(self):
        model = _tiny_model()
        metadata = ssl_execution_policy_metadata(STRICT_SSL_EXECUTION_POLICY)
        return {'format': cli.CHECKPOINT_FORMAT, 'global_step': 0,
                'config': {'fold': 0, 'group': 0, 'setting': 1, 'novel_class': None,
                           'execution_policy': STRICT_SSL_EXECUTION_POLICY},
                'model': copy.deepcopy(model.state_dict()), 'execution_policy': metadata,
                'model_recipe': {'kind': 'ssl-alpnet-reference-v1', 'execution_policy': metadata}}

    def test_ssl_training_flag_is_explicit_and_legacy_default_stays(self):
        parser = cli.build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            common = ['train', '--weights', str(Path(tmp)/'weights.pt'), '--run-dir', str(Path(tmp)/'run')]
            default = cli._training_config(parser.parse_args(common))
            self.assertEqual(default.execution_policy, LEGACY_SSL_EXECUTION_POLICY)
            strict = cli._training_config(parser.parse_args(common+['--execution-policy', STRICT_SSL_EXECUTION_POLICY]))
            self.assertEqual(strict.execution_policy, STRICT_SSL_EXECUTION_POLICY)

    def test_eval_metadata_conflict_rejected_before_factory(self):
        payload = self.payload()
        payload['execution_policy'] = {'name': LEGACY_SSL_EXECUTION_POLICY}
        factory = mock.Mock()
        with self.assertRaises(ValueError):
            cli.resolve_evaluation_config(payload)
        with self.assertRaises(ValueError):
            cli.build_evaluation_model(payload, {'fold': 0}, device='cpu', model_factory=factory)
        factory.assert_not_called()

    def test_direct_strict_loader_requires_context_before_factory(self):
        payload = self.payload()
        config = cli.resolve_evaluation_config(payload)
        factory = mock.Mock()
        old = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        try:
            torch.use_deterministic_algorithms(False)
            with self.assertRaises(RuntimeError):
                cli.build_evaluation_model(payload, config, device='cpu', model_factory=factory)
            factory.assert_not_called()
        finally:
            torch.use_deterministic_algorithms(old[0], warn_only=old[1])

    def test_strict_loader_rejects_low_precision_state_before_loading(self):
        payload = self.payload()
        key = next(k for k, v in payload['model'].items() if v.is_floating_point())
        payload['model'][key] = payload['model'][key].half()
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY), \
                self.assertRaises((ValueError, RuntimeError, TypeError)):
            cli.build_evaluation_model(payload, {'fold': 0}, device='cpu', model_factory=lambda *_: _tiny_model())

    def test_loaded_model_checks_actual_device_autocast_and_runtime_flags(self):
        payload = self.payload()
        with ssl_execution_context(STRICT_SSL_EXECUTION_POLICY):
            model = cli.build_evaluation_model(payload, {'fold': 0}, device='xpu',
                                               model_factory=lambda *_: _tiny_model())
            # Explicit CPU factory mimics relocation; no XPU query or fallback.
            images = torch.randn(1, 3, 16, 16, device='cpu')
            mask = torch.zeros(1, 16, 16, device='cpu')
            mask[:, 4:12, 4:12] = 1
            with torch.autocast('cpu', dtype=torch.bfloat16), self.assertRaises((ValueError, RuntimeError)):
                model(images, mask, images, compute_alignment=False)
            torch.use_deterministic_algorithms(False)
            with self.assertRaises(RuntimeError):
                model(images, mask, images, compute_alignment=False)

    def test_strict_evaluation_file_records_profile_and_never_overwrites(self):
        payload = self.payload()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'evaluation'
            args = SimpleNamespace(device='cpu', checkpoint='mock-checkpoint', fold=None, group=None,
                                   setting=None, novel_class=None, output_dir=str(output), processed='mock-data')
            def evaluate(*args, **kwargs):
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertIsNone(kwargs['output_dir'])
                return {'mock_score': .5}
            with mock.patch.object(cli, 'read_checkpoint', return_value=payload), \
                    mock.patch.object(cli._train, 'resolve_device', return_value=torch.device('cpu')), \
                    mock.patch.object(cli._train, '_sha256_file', return_value='mock-sha'), \
                    mock.patch('pmcr.reproduction.data.ChaosVolumes', return_value=object()), \
                    mock.patch.object(cli, 'build_evaluation_model', return_value=object()) as build, \
                    mock.patch.object(cli, 'evaluate_fold', side_effect=evaluate) as score, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(cli.run_evaluate(args), 0)
                target = output/'eval_fold0_group0.json'
                before = target.read_bytes()
                import json
                written = json.loads(before)
                self.assertEqual(written['execution_policy'], ssl_execution_policy_metadata(STRICT_SSL_EXECUTION_POLICY))
                self.assertEqual(written['model_recipe'], payload['model_recipe'])
                self.assertEqual(written['checkpoint_sha256'], 'mock-sha')
                build.reset_mock()
                score.reset_mock()
                with self.assertRaises(FileExistsError):
                    cli.run_evaluate(args)
                build.assert_not_called()
                score.assert_not_called()
                self.assertEqual(target.read_bytes(), before)

    def test_evaluation_runner_scopes_flags_and_restores_on_exception(self):
        payload = self.payload()
        args = SimpleNamespace(device='cpu', checkpoint='mock-checkpoint', fold=None, group=None,
                               setting=None, novel_class=None, output_dir=None, processed='mock-data')
        old = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        def fail(*args, **kwargs):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            raise RuntimeError('evaluation failed')
        with mock.patch.object(cli, 'read_checkpoint', return_value=payload), \
                mock.patch.object(cli._train, 'resolve_device', return_value=torch.device('cpu')), \
                mock.patch('pmcr.reproduction.data.ChaosVolumes', return_value=object()), \
                mock.patch.object(cli, 'build_evaluation_model', side_effect=fail), \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
            cli.run_evaluate(args)
        self.assertEqual(old, (torch.are_deterministic_algorithms_enabled(),
                               torch.is_deterministic_algorithms_warn_only_enabled()))


if __name__ == '__main__':
    unittest.main()
