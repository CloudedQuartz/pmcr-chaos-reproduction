"""One synthetic CPU training step exercises the real save/reload boundary."""
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

V6 = runpy.run_path(str(Path(__file__).with_name('run.py')), run_name='snapshot_cleanup_tests')
from pmcr.reproduction.execution import STRICT_EXECUTION_POLICY, execution_context
from tests import test_pmcr_execution as fixtures


class SnapshotCleanupTests(unittest.TestCase):
    def test_committed_step_gradients_clear_without_changing_checkpoint_state(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(torch.xpu, 'is_available', return_value=False), \
                mock.patch.object(torch.cuda, 'is_available', return_value=False), \
                execution_context(STRICT_EXECUTION_POLICY):
            root = Path(tmp)
            controller = fixtures.ExecutionPolicyTests().make(root)
            controller.train_step()  # Explicit CPU-only synthetic fixture, not MRI or XPU.
            self.assertEqual(controller.step, 1)
            self.assertTrue(any(p.grad is not None for p in controller.model.parameters()))
            before = V6['cpu_copy'](controller._checkpoint_payload())
            versions = {name: parameter._version for name, parameter in controller.model.named_parameters()}
            directory = root/'committed'
            directory.mkdir()
            ledger = V6['normalise_ledger']({'kind': 'synthetic-test', 'current': str(root),
                'artifact_paths': [], 'prior_updates': V6['PRIOR_UPDATES'],
                'prior_runtime_seconds': 402.59089762199983}, root)
            budget = V6['Budget'](root, ledger)
            budget.phase = 'synthetic-save'
            path = V6['snapshot_checked'](controller, directory, budget, expected_step=1,
                phase='synthetic-save', schema=V6['model_schema'](before['model']))
            self.assertTrue(path.is_file())
            self.assertTrue(all(p.grad is None for p in controller.model.parameters()))
            self.assertEqual(versions, {name: p._version for name, p in controller.model.named_parameters()})
            V6['strict_replay_fields'](before, controller._checkpoint_payload())
            V6['strict_replay_fields'](before, V6['D']['fit'].read_checkpoint(path))
            controller._restore(path)
            V6['strict_replay_fields'](before, controller._checkpoint_payload())
            self.assertTrue(all(p.grad is None for p in controller.model.parameters()))
            self.assertEqual((budget.attempted, budget.completed), (0, 0))

    def test_invalid_execution_rejects_before_gradient_cleanup(self):
        budget = object()
        controller = mock.Mock()
        controller._require_execution.side_effect = RuntimeError('strict policy required')
        with self.assertRaisesRegex(RuntimeError, 'strict policy required'):
            V6['snapshot_checked'](controller, Path('unused'), budget,
                expected_step=1, phase='unused', schema={})
        controller.optimizer.zero_grad.assert_not_called()


if __name__ == '__main__':
    unittest.main()
