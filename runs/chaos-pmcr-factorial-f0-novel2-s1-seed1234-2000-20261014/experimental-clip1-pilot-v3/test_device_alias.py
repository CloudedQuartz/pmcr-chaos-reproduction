"""Behavioral regression of the exact production device comparison; CPU only."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class DeviceAliasTests(unittest.TestCase):
    def predicate(self):
        source = ast.parse(Path(__file__).with_name('run.py').read_text())
        candidates = [node for node in ast.walk(source) if isinstance(node, ast.Compare)
                      and isinstance(node.left, ast.Attribute) and node.left.attr == 'device'
                      and isinstance(node.left.value, ast.Name) and node.left.value.id == 'transport']
        self.assertEqual(len(candidates), 1)
        return compile(ast.Expression(body=candidates[0]), '<actual transport device predicate>', 'eval')

    def compare(self, transport_device, parameter_device, requested='xpu'):
        model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device(parameter_device))]))
        return eval(self.predicate(), {'next': next},
                    {'transport': SimpleNamespace(device=torch.device(transport_device)),
                     'model': model, 'device': torch.device(requested)})

    def test_unindexed_request_does_not_reject_correct_concrete_xpu(self):
        self.assertNotEqual(torch.device('xpu'), torch.device('xpu:0'))
        self.assertFalse(self.compare('xpu:0', 'xpu:0'))

    def test_real_device_mismatch_is_rejected(self):
        self.assertTrue(self.compare('cpu', 'xpu:0'))
        self.assertTrue(self.compare('xpu:1', 'xpu:0'))
        self.assertTrue(self.compare('cuda:0', 'xpu:0'))

    def test_explicit_cpu_fixture_remains_valid(self):
        self.assertFalse(self.compare('cpu', 'cpu', requested='cpu'))


if __name__ == '__main__':
    unittest.main()
