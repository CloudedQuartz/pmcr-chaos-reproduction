"""Reporting-only v2 regression tests; no real episodes or accelerator calls."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import tarfile
import unittest
from pathlib import Path

import torch

from pmcr.reproduction import diagnose_be as current


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/diagnostic-reporting-fix-v2/source-before.tar.gz'


class BEReportingV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compare source ASTs without executing archived code. This establishes
        # that the successful path, mathematics and check construction are unchanged.
        with tarfile.open(ARCHIVE, 'r:gz') as archive:
            stream = archive.extractfile('pmcr/reproduction/diagnose_be.py')
            if stream is None:
                raise AssertionError('archived baseline module missing')
            source = stream.read().decode()
        metadata = json.loads((ARCHIVE.parent / 'source-before.json').read_text())
        if hashlib.sha256(source.encode()).hexdigest() != metadata['files']['pmcr/reproduction/diagnose_be.py']:
            raise AssertionError('archived baseline source hash differs')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'decomposition_summary')
        cls.previous_source = ast.get_source_segment(source, function)
        cls.previous_module = source

    def fixture(self, function, *, mismatch=False):
        parameter = torch.tensor([2.0, -1.0], dtype=torch.float64, requires_grad=True)
        version = parameter._version
        native = parameter.square().sum()
        components = {'reference': 0.5 * native, 'coupled': 0.5 * native}
        if mismatch:
            components['cross'] = 0.25 * parameter.sum()
        try:
            return function(components, native,
                            {'foreground': parameter.sum(), 'background': None},
                            [('pcm.test', parameter)], groups={'pcm_heads': ['pcm.test']})
        finally:
            self.assertIsNone(parameter.grad)
            self.assertEqual(parameter._version, version)
            torch.testing.assert_close(parameter.detach(), torch.tensor([2.0, -1.0], dtype=torch.float64),
                                       rtol=0, atol=0)

    def test_only_failure_raise_changed_in_decomposition_function(self):
        self.assertIsNotNone(self.previous_source)
        before = self.previous_source
        assert before is not None
        after = inspect.getsource(current.decomposition_summary).strip()
        expected = before.replace(
            'raise RuntimeError(f"BE decomposition additivity failed: {sorted(failures)}")',
            'raise DecompositionAdditivityError(report, failures)')
        self.assertNotEqual(before, expected)
        self.assertEqual(ast.dump(ast.parse(expected)), ast.dump(ast.parse(after)))
        for name in ('BE_WEIGHT', '_COMPONENT_ATOL', '_COMPONENT_RTOL', '_ADD_ATOL', '_ADD_RTOL'):
            old_assignment = next(node for node in ast.parse(self.previous_module).body
                                  if isinstance(node, ast.Assign)
                                  and any(isinstance(target, ast.Name) and target.id == name
                                          for target in node.targets))
            self.assertEqual(ast.literal_eval(old_assignment.value), getattr(current, name))

    def test_passing_report_remains_valid_and_tensor_free(self):
        report = self.fixture(current.decomposition_summary)
        self.assertEqual(report['native_be'], 5.0)
        self.assertTrue(report['checks']['scalar_additivity']['ok'])
        self.assertTrue(report['checks']['gradient_additivity']['ok'])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_failure_remains_runtime_error_with_identical_message(self):
        with self.assertRaises(current.DecompositionAdditivityError) as improved:
            self.fixture(current.decomposition_summary, mismatch=True)
        self.assertIsInstance(improved.exception, RuntimeError)
        expected_failures = [
            'directional_additivity[foreground]',
            'gradient_additivity',
            'groups[pcm_heads].directional_additivity[foreground]',
            'groups[pcm_heads].gradient_additivity',
            'scalar_additivity',
        ]
        self.assertEqual(improved.exception.failures, tuple(expected_failures))
        self.assertEqual(str(improved.exception),
                         f'BE decomposition additivity failed: {expected_failures}')
        self.assertEqual(improved.exception.diagnostic_version, 2)

    def test_failed_report_is_complete_tensor_free_and_json_serializable(self):
        with self.assertRaises(current.DecompositionAdditivityError) as raised:
            self.fixture(current.decomposition_summary, mismatch=True)
        error = raised.exception
        serialized = json.dumps(error.report, allow_nan=False)
        self.assertEqual(json.loads(serialized), error.report)
        self.assertFalse(error.report['checks']['gradient_additivity']['ok'])
        self.assertFalse(error.report['groups']['pcm_heads']['checks']['gradient_additivity']['ok'])
        self.assertGreater(error.report['checks']['gradient_additivity']['absolute_error'],
                           error.report['checks']['gradient_additivity']['tolerance'])
        self.assertIn('groups[pcm_heads].gradient_additivity', error.failures)
        self.assertIn('scalar_additivity', error.failures)
        self.assertEqual(error.failures, tuple(sorted(error.failures)))

    def test_nonfinite_input_still_rejects_before_additivity_report(self):
        parameter = torch.tensor(float('nan'), requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, 'non-finite weighted native BE') as raised:
            current.decomposition_summary({'reference': parameter}, parameter, {}, [('p', parameter)])
        self.assertNotIsInstance(raised.exception, current.DecompositionAdditivityError)
        self.assertIsNone(parameter.grad)


if __name__ == '__main__':
    unittest.main()
