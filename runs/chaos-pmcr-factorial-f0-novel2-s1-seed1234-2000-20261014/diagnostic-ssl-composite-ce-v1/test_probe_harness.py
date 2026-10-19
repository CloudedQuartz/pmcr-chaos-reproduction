"""CPU-only checks of probe indexing, counters and immutable proof prerequisites."""
import runpy
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

PROBE = runpy.run_path(str(Path(__file__).with_name('run_xpu.py')), run_name='operator_harness_cpu_tests')


class ProbeHarnessTests(unittest.TestCase):
    def report(self):
        return {'oracle_gradient_calls': 0, 'resource_counts': {'forwards': 0, 'autograd_grad_calls': 0}, 'cases': {}}

    def test_actual_case_code_on_cpu_handles_per_sample_ignored_mask(self):
        before = torch.get_rng_state().clone()
        a, ay, b, by, weight = PROBE['_fixtures']()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        report = self.report()
        # This mock labels CPU fixtures only within this unit test. No native
        # report is published and no accelerator query/allocation is performed.
        namespace = PROBE['_probe_case'].__globals__
        with mock.patch.dict(namespace, {'_native_xpu_0': lambda tensor: True}):
            PROBE['_probe_case'](report, time.monotonic(), 'query', a, ay, weight, None, torch.device('cpu'))
            PROBE['_probe_case'](report, time.monotonic(), 'alignment', b, by, None, 255, torch.device('cpu'))
        self.assertEqual(report['resource_counts'], {'forwards': 4, 'autograd_grad_calls': 4})
        self.assertEqual(report['oracle_gradient_calls'], 2)
        self.assertTrue(all(all(case['checks'].values()) for case in report['cases'].values()))
        self.assertGreater(report['cases']['alignment']['ignored_pixels'], 0)
        self.assertTrue(report['cases']['alignment']['checks']['ignored_gradients_exactly_zero'])

    def test_failed_operator_attempt_is_still_counted(self):
        a, target, _, _, weight = PROBE['_fixtures']()
        report = self.report()
        namespace = PROBE['_probe_case'].__globals__
        with mock.patch.dict(namespace, {'composite_binary_cross_entropy': mock.Mock(side_effect=RuntimeError('operator'))}):
            with self.assertRaisesRegex(RuntimeError, 'operator'):
                PROBE['_probe_case'](report, time.monotonic(), 'query', a, target, weight, None, torch.device('cpu'))
        self.assertEqual(report['resource_counts'], {'forwards': 1, 'autograd_grad_calls': 0})

    def test_actual_cpu_proof_and_production_pins_match(self):
        proof = PROBE['_validate_cpu_proof']()
        self.assertTrue(all(proof['checks'].values()))


if __name__ == '__main__':
    unittest.main()
