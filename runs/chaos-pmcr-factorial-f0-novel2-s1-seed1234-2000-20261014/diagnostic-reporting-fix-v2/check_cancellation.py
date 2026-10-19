"""Synthetic cancellation illustration, not attribution of the failed episode."""
from pathlib import Path
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / 'synthetic_cancellation.json'
    if output.exists():
        raise FileExistsError('preserve the existing synthetic result')
    torch.set_num_threads(2)
    rng = np.random.default_rng(12345)
    z0 = rng.standard_normal((16, 32), dtype=np.float32)
    b0 = rng.standard_normal((32, 16), dtype=np.float32)
    a0 = torch.tensor(z0) @ torch.tensor(b0)
    reference = (a0 + 1e-5 * torch.tensor(rng.standard_normal(a0.shape), dtype=torch.float32)).numpy()
    report = {'scope': 'synthetic matrices only; no actual failed-case attribution',
              'seed': 12345, 'device': 'cpu', 'real_optimizer_calls': 0,
              'absolute_tolerance': 1e-5, 'relative_tolerance': 1e-4, 'results': {}}
    for dtype in (torch.float32, torch.float64):
        z = torch.tensor(z0, dtype=dtype, requires_grad=True)
        b = torch.tensor(b0, dtype=dtype)
        r = torch.tensor(reference, dtype=dtype)
        a = z @ b
        native = 0.5 * (a - r).square().sum()
        g_native = torch.autograd.grad(native, z, retain_graph=True)[0]
        g_coupled = torch.autograd.grad(0.5 * a.square().sum(), z, retain_graph=True)[0]
        g_cross = torch.autograd.grad(-(a * r).sum(), z)[0]
        expanded = g_coupled + g_cross
        error = float((g_native.double() - expanded.double()).norm())
        native_norm = float(g_native.double().norm())
        bound = 1e-5 + 1e-4 * native_norm
        error_double_sum = float((g_native.double() -
                                (g_coupled.double() + g_cross.double())).norm())
        label = str(dtype)
        report['results'][label] = {
            'native_gradient_l2': native_norm,
            'component_gradient_l2_sum': float(g_coupled.double().norm() + g_cross.double().norm()),
            'gradient_reconstruction_error_l2': error,
            'error_with_float64_component_accumulation': error_double_sum,
            'unchanged_l2_additivity_bound': bound,
            'additivity_check_passes': error <= bound,
            'parameter_grad_untouched': z.grad is None,
        }
        assert z.grad is None
    assert not report['results']['torch.float32']['additivity_check_passes']
    assert report['results']['torch.float64']['additivity_check_passes']
    report['conclusion'] = ('Legitimate float32 expanded differentiation can fail the existing L2 '
                            'check while float64 passes; this does not establish the cause of '
                            'the actual-case CPU additivity failure or waive any prior gate.')
    with open(output, 'x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
