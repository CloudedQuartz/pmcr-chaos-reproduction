"""One native strict-mode CE operator validation: no model/data/optimizer."""
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from binary_ce import composite_binary_cross_entropy
from test_binary_ce import oracle
from pmcr.reproduction.train import capture_rng_state, restore_rng_state, resolve_device
from pmcr.reproduction.diagnose_history import _value_digest


def main():
    if not {p.name for p in ROOT.iterdir()} <= {'binary_ce.py', 'test_binary_ce.py', 'run_xpu.py', '__pycache__'}:
        raise ValueError('composite CE operator probe is single-use')
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}
    start = time.monotonic()
    old_mode, old_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    handler = signal.getsignal(signal.SIGALRM)
    def timeout(signum, frame):
        raise TimeoutError('composite CE operator probe exhausted 60 seconds')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(60)
    report = {'kind': 'strict-XPU-composite-binary-categorical-CE-operator-validation',
              'source_sha256': pins, 'maximum_seconds': 60, 'maximum_new_bytes': 10*1024**2,
              'deadline_enforcement': 'cooperative Python/native-return boundaries plus SIGALRM; no blocked-native-call preemption guarantee',
              'optimizer_steps': 0, 'real_model_forwards': 0, 'dataset_reads': 0,
              'forwards': 0, 'autograd_grad_calls': 0,
              'equivalence_scope': 'unweighted binary CE mean; outer CE/2 unchanged and not included here',
              'thresholds': {'value_gradient_rtol': 1e-5, 'value_gradient_atol': 1e-6,
                             'gradient_relative_l2_max': 1e-6, 'repeat_loss_and_gradient': 'bitwise exact'}}
    saved_rng = None
    failure = None
    try:
        device = resolve_device('xpu')
        if device.type != 'xpu':
            raise RuntimeError('native XPU required, no fallback')
        saved_rng = capture_rng_state()
        torch.use_deterministic_algorithms(True, warn_only=False)
        if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError('strict execution policy was not enabled')
        generator = torch.Generator().manual_seed(12345)
        cpu_x = 3*torch.randn(3, 2, 32, 32, generator=generator, dtype=torch.float32)
        target = torch.randint(0, 2, (3, 32, 32), generator=generator)
        target[0].zero_()
        target[1].fill_(1)
        cpu_x[0, :, :8, :8] += 10000.
        cpu_x[1, 1, :8, :8] = cpu_x[1, 0, :8, :8] + 1e-5
        cpu_x[2, :, 0, 0] = torch.tensor([-1000., 1000.], dtype=torch.float32)
        target[2, 0, 0] = 0
        cpu_x[2, :, 0, 1] = torch.tensor([1000., -1000.], dtype=torch.float32)
        target[2, 0, 1] = 1
        ref_x = cpu_x.double().requires_grad_()
        ref_loss = oracle(ref_x, target)
        ref_grad = torch.autograd.grad(ref_loss, ref_x)[0]
        x = cpu_x.to(device).requires_grad_()
        y = target.to(device)
        inputs_before = x.detach().clone(), y.clone()
        losses, gradients = [], []
        for _ in range(3):
            if time.monotonic()-start >= 60:
                raise TimeoutError('composite CE probe exhausted its cooperative allowance')
            value = composite_binary_cross_entropy(x, y)
            report['forwards'] += 1
            grad = torch.autograd.grad(value, x)[0]
            report['autograd_grad_calls'] += 1
            if value.device != x.device or grad.device != x.device:
                raise RuntimeError('operator left native XPU')
            if not bool(torch.isfinite(value) and torch.isfinite(grad).all()):
                raise RuntimeError('nonfinite operator result')
            losses.append(value.detach())
            gradients.append(grad.detach())
        value_cpu, grad_cpu = losses[0].cpu().double(), gradients[0].cpu().double()
        difference = (grad_cpu-ref_grad).abs()
        relative = float(difference.norm()/ref_grad.norm())
        report['measurements'] = {'oracle_value': float(ref_loss.detach()), 'native_value': float(value_cpu),
                                  'value_absolute_error': float((value_cpu-ref_loss.detach()).abs()),
                                  'gradient_absolute_max': float(difference.max()), 'gradient_relative_l2': relative}
        checks = {'value_vs_independent_oracle': bool(torch.allclose(value_cpu, ref_loss.detach(), rtol=1e-5, atol=1e-6)),
                  'gradient_vs_independent_oracle': bool(torch.allclose(grad_cpu, ref_grad, rtol=1e-5, atol=1e-6)),
                  'gradient_relative_l2': relative <= 1e-6,
                  'repeat_losses_exact': all(torch.equal(losses[0].contiguous().view(torch.int32), value.contiguous().view(torch.int32)) for value in losses[1:]),
                  'repeat_gradients_exact': all(torch.equal(gradients[0].contiguous().view(torch.int32), grad.contiguous().view(torch.int32)) for grad in gradients[1:]),
                  'input_target_unchanged': torch.equal(x.detach(), inputs_before[0]) and torch.equal(y, inputs_before[1]),
                  'no_gradient_accumulation': x.grad is None,
                  'global_rng_unchanged': _value_digest(capture_rng_state()) == _value_digest(saved_rng)}
        report['checks'] = checks
        if not all(checks.values()):
            raise RuntimeError(f'composite CE operator validation failed: {checks}')
        torch.xpu.synchronize()
        if time.monotonic()-start > 60:
            raise TimeoutError('composite CE probe exceeded 60 seconds')
        report['status'] = 'passed_tested_strict_composite_ce_operator'
    except BaseException as error:
        failure = error
        report.update(status='stopped_composite_ce_operator_probe', error=f'{type(error).__name__}: {error}')
    finally:
        # Deadline delivery must not interrupt restoration halfway through.
        signal.alarm(0)
        cleanup = []
        try:
            torch.use_deterministic_algorithms(old_mode, warn_only=old_warn)
        except BaseException as error:
            cleanup.append(f'execution policy restore: {error}')
            if failure is None:
                failure = error
        if saved_rng is not None:
            try:
                restore_rng_state(saved_rng)
                report['rng_restored'] = _value_digest(capture_rng_state()) == _value_digest(saved_rng)
            except BaseException as error:
                cleanup.append(f'RNG restore: {error}')
                if failure is None:
                    failure = error
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
        report['execution_flags_restored'] = (torch.are_deterministic_algorithms_enabled() == old_mode
                                               and torch.is_deterministic_algorithms_warn_only_enabled() == old_warn)
        report['sources_unchanged'] = all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in pins.items())
        report['cleanup_errors'] = cleanup
        report['elapsed_seconds'] = time.monotonic()-start
        if report['elapsed_seconds'] > 60 and failure is None:
            failure = TimeoutError('operator probe exceeded its cooperative allowance during cleanup')
        if (not report['execution_flags_restored'] or not report['sources_unchanged']
                or (saved_rng is not None and not report.get('rng_restored', False))):
            if failure is None:
                failure = RuntimeError('operator probe restoration/integrity failure')
        if failure is not None:
            report.update(status='stopped_composite_ce_operator_probe', error=f'{type(failure).__name__}: {failure}')
        data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if len(data.encode()) > 10*1024**2:
            raise RuntimeError('operator report exceeds 10 MiB') from failure
        with open(ROOT/'composite_ce_report.json', 'x') as stream:
            stream.write(data)
        print(data, flush=True)
    if failure is not None:
        raise failure


if __name__ == '__main__':
    main()
