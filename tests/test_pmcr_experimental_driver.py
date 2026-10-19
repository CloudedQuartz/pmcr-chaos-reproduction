"""CPU contracts for the single-use, archived experimental pilot driver."""

import copy
import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from pmcr.reproduction import fit
from pmcr.reproduction.ablation_model import PMCRALPNet
from tests.test_pmcr_fit import (
    _FakeEncoder,
    _FakeSampler,
    _FakeVolumes,
    _make_processed,
    _make_weights,
)

DRIVER = Path(__file__).resolve().parents[1]/'runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/experimental-clip1-pilot-v1/run.py'
D = runpy.run_path(str(DRIVER), run_name='experimental_driver_cpu_tests')
FREE = SimpleNamespace(free=100*1024**3)


class ExperimentalDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_exact_and_numerical_state_comparisons(self):
        value = {'tensor': torch.tensor([1., 2.]), 'extra': {'rng': torch.tensor([1, 2], dtype=torch.uint8)},
                 'sequence': [1, ('tag', None)]}
        D['compare_state'](value, copy.deepcopy(value))
        changed = copy.deepcopy(value)
        changed['tensor'][0] += 1e-7
        with self.assertRaises(D['GateFailure']):
            D['compare_state'](value, changed)
        D['compare_state'](value, changed, numerical=True)
        changed['extra']['rng'][0] = 3
        with self.assertRaises(D['GateFailure']):
            D['compare_state'](value, changed, numerical=True)

    def test_zero_reference_cannot_hide_nonzero_replay(self):
        for reference, replay in ((torch.zeros(2), torch.full((2,), 1e-30)),
                                  (torch.full((2,), 1e-30), torch.zeros(2))):
            with self.assertRaises(D['GateFailure']):
                D['compare_state'](reference, replay, numerical=True)
        D['compare_state'](torch.zeros(2), torch.zeros(2), numerical=True)
        with self.assertRaises(D['GateFailure']):
            D['compare_state'](torch.ones(2), torch.full((2,), float('nan')), numerical=True)

    def test_budget_counts_physical_calls_and_preserves_scheduler_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            budget = D['Budget'](tmp, max_updates=2)
            parameter = torch.nn.Parameter(torch.tensor([1.]))
            optimizer = torch.optim.SGD([parameter], lr=.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000)
            controller = SimpleNamespace(optimizer=optimizer)
            budget.attach(controller)
            for _ in range(2):
                parameter.grad = torch.ones_like(parameter)
                optimizer.step()
                scheduler.step()
            with self.assertRaises(D['BudgetStop']):
                optimizer.step()
            self.assertEqual((budget.attempted, budget.completed), (2, 2))
            self.assertTrue(getattr(optimizer.step, '_wrapped_by_lr_sched', False))
            torch.testing.assert_close(parameter.detach(), torch.tensor([.98]))

    def test_budget_reserves_even_if_optimizer_raises(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            budget = D['Budget'](tmp)
            controller = SimpleNamespace(optimizer=SimpleNamespace(step=mock.Mock(side_effect=RuntimeError('step failed'))))
            budget.attach(controller)
            with self.assertRaisesRegex(RuntimeError, 'step failed'):
                controller.optimizer.step()
            self.assertEqual((budget.attempted, budget.completed), (1, 0))

    def test_deadline_storage_and_interrupt_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            clock = [0.]
            budget = D['Budget'](tmp, seconds=1, max_bytes=1, clock=lambda: clock[0])
            clock[0] = 1
            with self.assertRaisesRegex(D['BudgetStop'], 'wall-time'):
                budget.check()
            clock[0] = 0
            Path(tmp, 'two-bytes').write_bytes(b'ab')
            with self.assertRaisesRegex(D['BudgetStop'], 'storage'):
                budget.check()
            budget.interrupted = True
            with self.assertRaisesRegex(D['BudgetStop'], 'SIGINT'):
                budget.check()

    def test_safe_completed_interrupt_is_saved_without_advancement(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            root = Path(tmp)
            budget = D['Budget'](root)
            p = torch.nn.Parameter(torch.ones(1))
            controller = SimpleNamespace(step=0, optimizer=torch.optim.SGD([p], lr=.01))

            def train_step():
                p.grad = torch.ones_like(p)
                controller.optimizer.step()
                controller.step += 1
                budget.interrupted = True
                return {'step': controller.step}

            def save(directory):
                path = directory/f'checkpoint-{controller.step:08d}.pt'
                path.write_bytes(b'synthetic-completed-state')
                return path

            controller.train_step, controller._snapshot = train_step, save
            with self.assertRaises(D['BudgetStop']):
                D['updates'](controller, 4, root, budget)
            self.assertEqual(controller.step, 1)
            self.assertEqual(budget.completed, 1)
            self.assertTrue((root/'checkpoint-00000001.pt').is_file())
            self.assertEqual(len((root/'metrics.jsonl').read_text().splitlines()), 1)

    def test_existing_checkpoint_and_root_are_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'experimental_report.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'not fresh'):
                D['run_experiment'](root)
            (root/'checkpoint-00000000.pt').write_bytes(b'old')
            controller = SimpleNamespace(step=0)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                D['snapshot'](controller, root, D['Budget'](root))

    def test_json_reports_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            D['write_json'](path, {'status': 'original'})
            with self.assertRaises(FileExistsError):
                D['write_json'](path, {'status': 'replacement'})
            self.assertEqual(json.loads(path.read_text()), {'status': 'original'})

    def test_real_controller_baseline_replay_executes_eight_physical_updates(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
            root = Path(tmp)
            processed, weights = _make_processed(root), _make_weights(root)
            volumes = _FakeVolumes()
            budget = D['Budget'](root)

            def make(common, dataset, directory, arm, *, resume=None):
                if directory.exists():
                    raise ValueError('not fresh')
                directory.mkdir()
                D['augment'].reseed(1234)
                model = PMCRALPNet(_FakeEncoder(), arm=arm, channels=8,
                    feature_size=(4, 4), pcm_numerics=fit.EXPERIMENTAL_PCM_NUMERICS)
                config = fit.PMCRConfig(processed=str(processed), run_dir=str(directory),
                    weights=str(weights), device='cpu', arm=arm, steps=100,
                    recipe=fit.EXPERIMENTAL_RECIPE, resume=None if resume is None else str(resume))
                controller = fit.PMCRController(config, model, dataset, _FakeSampler(class_id=1))
                if resume is None:
                    controller._initialize_source()
                else:
                    controller._restore(resume)
                return controller

            with (
                mock.patch.dict(D['replay_preflight'].__globals__, {'fresh_controller': make}),
                mock.patch.object(torch.xpu, 'empty_cache'),
            ):
                report = D['replay_preflight']({}, volumes, root, 'baseline', budget)
            self.assertTrue(report['passed'])
            self.assertEqual((budget.attempted, budget.completed), (8, 8))
            self.assertTrue(Path(report['midpoint']).is_file())
            self.assertTrue(Path(report['resumed']).is_file())

    def test_finalization_never_masks_the_primary_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = D['Budget'](tmp)
            primary = torch.OutOfMemoryError('original failure')
            report = {'status': 'aborted', 'error': str(primary)}
            def broken_checks():
                raise OSError('hash traversal failed')
            with mock.patch.dict(D['finalize_report'].__globals__, {
                'write_json': mock.Mock(side_effect=OSError('publication failed')),
            }):
                result = D['finalize_report'](tmp, report, budget, broken_checks, primary)
            self.assertIs(result, primary)
            self.assertEqual(report['error'], 'original failure')
            self.assertEqual(len(report['finalization_errors']), 2)

    def test_source_inventory_cannot_be_empty_partial_or_cwd_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo/'pmcr').mkdir()
            (repo/'tests').mkdir()
            files = [repo/'pmcr'/'a.py', repo/'tests'/'b.py', repo/'README.md', repo/'driver.py']
            for path in files:
                path.write_bytes(b'synthetic-source')
            pins = {p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            self.assertEqual(D['validate_source_manifest']({'files': pins}, repo, repo/'driver.py'), pins)
            for bad in ({}, {'README.md': pins['README.md']}, {str(files[0]): pins['pmcr/a.py']}):
                with self.assertRaises(ValueError):
                    D['validate_source_manifest']({'files': bad}, repo, repo/'driver.py')
            (repo/'pmcr'/'a.py').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                D['validate_source_manifest']({'files': pins}, repo, repo/'driver.py')

    def test_training_byte_checks_never_open_held_out_volumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            processed = Path(tmp)
            (processed/'image10.npz').write_bytes(b'synthetic-image')
            (processed/'pseudo10.npz').write_bytes(b'synthetic-pseudo')
            D['write_json'](processed/'manifest.json', {'subjects': [
                {'patient_id': '1', 'npz': 'missing-held-image', 'pseudo_npz': 'missing-held-pseudo'},
                {'patient_id': '10', 'npz': 'image10.npz', 'pseudo_npz': 'pseudo10.npz'},
            ]})
            pins = D['training_source_hashes'](processed, ['10'])
            self.assertEqual(len(pins), 2)
            self.assertTrue(all('10.npz' in name for name in pins))
            with self.assertRaisesRegex(ValueError, 'held-out'):
                D['training_source_hashes'](processed, ['1'])

    def test_actual_tiny_models_readonly_state_and_error_restoration(self):
        for arm in ('baseline', 'both'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp, mock.patch.object(D['shutil'], 'disk_usage', return_value=FREE):
                root = Path(tmp)
                processed, weights = _make_processed(root), _make_weights(root)
                torch.manual_seed(1234)
                model = PMCRALPNet(_FakeEncoder(), arm=arm, channels=8,
                    feature_size=(4, 4), pcm_numerics=fit.EXPERIMENTAL_PCM_NUMERICS).eval()
                config = fit.PMCRConfig(processed=str(processed), run_dir=str(root/'unused'),
                    weights=str(weights), device='cpu', arm=arm, steps=100,
                    recipe=fit.EXPERIMENTAL_RECIPE)
                controller = fit.PMCRController(config, model, _FakeVolumes(), _FakeSampler(class_id=1))
                controller._initialize_source()
                episode = controller.sampler.sample()
                spec = D['diag'].freeze_episodes([episode])[0]
                before = D['history']._value_digest(model.state_dict())
                flags = {n: p.requires_grad for n, p in model.named_parameters()}
                budget = D['Budget'](root)
                try:
                    result = D['readonly_episode'](controller, spec, budget, decomposition=arm == 'both')
                except D['GateFailure'] as error:
                    # Synthetic 16x16 masks can have a single CRR centroid and
                    # genuinely zero graph-head gradients; this is a gate result.
                    result = error.report
                    self.assertIsNotNone(result)
                self.assertTrue(all(result['checks'].values()))
                self.assertEqual(before, D['history']._value_digest(model.state_dict()))
                self.assertEqual(flags, {n: p.requires_grad for n, p in model.named_parameters()})
                self.assertEqual(budget.completed, 0)
                self.assertFalse(controller.optimizer.state)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                with (
                    mock.patch.object(model, 'forward', side_effect=torch.OutOfMemoryError('injected')),
                    self.assertRaises(torch.OutOfMemoryError),
                ):
                    D['readonly_episode'](controller, spec, budget)
                self.assertEqual(before, D['history']._value_digest(model.state_dict()))
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertFalse(model.training)
                if arm == 'baseline':
                    def partial_assignment(parameters, gradients):
                        self.assertIsNotNone(gradients[0])
                        parameters[0].grad = gradients[0].detach().clone()
                        raise torch.OutOfMemoryError('injected after one gradient assignment')
                    with (
                        mock.patch.dict(D['readonly_episode'].__globals__, {'install_probe_gradients': partial_assignment}),
                        self.assertRaisesRegex(torch.OutOfMemoryError, 'after one gradient'),
                    ):
                        D['readonly_episode'](controller, spec, budget)
                    self.assertTrue(all(p.grad is None for p in model.parameters()))
                    self.assertEqual(before, D['history']._value_digest(model.state_dict()))
                    with (
                        mock.patch.object(budget, 'check', side_effect=[None, D['BudgetStop']('late deadline')]),
                        self.assertRaisesRegex(D['BudgetStop'], 'late deadline'),
                    ):
                        D['readonly_episode'](controller, spec, budget)
                    self.assertEqual(before, D['history']._value_digest(model.state_dict()))
                    self.assertFalse(model.training)


if __name__ == '__main__':
    unittest.main()
