"""CPU operator equivalence, gradient and negative controls; no training."""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from binary_ce import composite_binary_cross_entropy as ce


def oracle(logits, target):
    # Independent stable two-class logaddexp identity, from actual input values.
    delta = logits[:, 1]-logits[:, 0]
    signed = torch.where(target == 0, delta, -delta)
    return torch.logaddexp(torch.zeros_like(signed), signed).mean()


class CompositeCETests(unittest.TestCase):
    def cases(self, dtype):
        g = torch.Generator().manual_seed(12345)
        random = torch.randn(2, 2, 3, 4, generator=g, dtype=dtype)
        target = torch.randint(0, 2, (2, 3, 4), generator=g)
        extreme = torch.tensor([[[[-1000., 1000., 0., 1e4]], [[1000., -1000., 0., 1e4+.01]]]], dtype=dtype)
        return [(random, target), (random, torch.zeros_like(target)), (random, torch.ones_like(target)),
                (random.transpose(2, 3), target.transpose(1, 2)),
                (extreme, torch.tensor([[[0, 1, 0, 1]]])),
                (random+10000., target)]

    def test_native_and_independent_oracle_value_and_gradient_float64(self):
        for raw, target in self.cases(torch.float64):
            logits = raw.detach().requires_grad_()
            value = ce(logits, target)
            native = F.cross_entropy(logits, target)
            ref = oracle(logits, target)
            torch.testing.assert_close(value, native, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(value, ref, rtol=1e-12, atol=1e-12)
            grad = torch.autograd.grad(value, logits, retain_graph=True)[0]
            for alternate in (native, ref):
                expected = torch.autograd.grad(alternate, logits, retain_graph=True)[0]
                torch.testing.assert_close(grad, expected, rtol=1e-12, atol=1e-12)
            self.assertIsNone(logits.grad)

    def test_float32_values_and_gradients_from_actual_float32_inputs(self):
        for raw, target in self.cases(torch.float32):
            logits = raw.detach().requires_grad_()
            value = ce(logits, target)
            native = F.cross_entropy(logits, target)
            reference = raw.double().requires_grad_()
            ref = oracle(reference, target)
            grad = torch.autograd.grad(value, logits)[0]
            ref_grad = torch.autograd.grad(ref, reference)[0]
            torch.testing.assert_close(value.double(), ref, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(value, native, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(grad.double(), ref_grad, rtol=1e-5, atol=1e-6)
            self.assertIsNone(logits.grad)

    def test_gradcheck_and_gradgradcheck(self):
        g = torch.Generator().manual_seed(41)
        x = torch.randn(1, 2, 2, 2, generator=g, dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[[0, 1], [1, 0]]])
        self.assertTrue(torch.autograd.gradcheck(lambda z: ce(z, target), (x,)))
        self.assertTrue(torch.autograd.gradgradcheck(lambda z: ce(z, target), (x,)))

    def test_outer_class_division_exactly_once(self):
        x = torch.tensor([[[[0.]], [[0.]]]], dtype=torch.float64, requires_grad=True)
        target = torch.zeros(1, 1, 1, dtype=torch.int64)
        torch.testing.assert_close(ce(x, target)/2, F.cross_entropy(x, target)/2, rtol=0, atol=0)
        self.assertGreater(float(ce(x, target).detach()), .69)

    def test_reject_bad_targets_and_empty_inputs(self):
        logits = torch.zeros(1, 2, 2, 2)
        with self.assertRaises(TypeError):
            ce(logits, torch.zeros(1, 2, 2))
        for value in (-1, 2):
            with self.assertRaises(ValueError):
                ce(logits, torch.full((1, 2, 2), value, dtype=torch.int64))
        with self.assertRaises(ValueError):
            ce(torch.empty(0, 2, 2, 2), torch.empty(0, 2, 2, dtype=torch.int64))
        # Background-only targets are legitimate, not an invalid-zero case.
        self.assertTrue(torch.isfinite(ce(logits, torch.zeros(1, 2, 2, dtype=torch.int64))))

    def test_reject_nonfinite_and_nonbinary_class_count(self):
        target = torch.zeros(1, 2, 2, dtype=torch.int64)
        with self.assertRaises(ValueError):
            ce(torch.zeros(1, 3, 2, 2), target)
        with self.assertRaises(ValueError):
            ce(torch.full((1, 2, 2, 2), float('nan')), target)

    def test_no_input_mutation_and_same_device_dtype(self):
        x = torch.randn(1, 2, 2, 2, generator=torch.Generator().manual_seed(3), requires_grad=True)
        y = torch.zeros(1, 2, 2, dtype=torch.int64)
        before = x.detach().clone(), y.clone(), x._version, y._version
        out = ce(x, y)
        self.assertEqual((out.dtype, out.device), (x.dtype, x.device))
        self.assertTrue(torch.equal(x, before[0]) and torch.equal(y, before[1]))
        self.assertEqual((x._version, y._version), before[2:])
        self.assertIsNone(x.grad)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
