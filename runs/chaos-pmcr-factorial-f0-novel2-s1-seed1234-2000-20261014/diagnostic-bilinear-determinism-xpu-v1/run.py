"""Single bounded synthetic XPU operator probe, not a model/training retry.

Two bilinear forwards, six autograd.grad calls; no optimizer or backward
accumulation. Same fixed input/cotangent in both numerical execution modes.
Unsupported deterministic operation stops; no alternate operator is substituted.
"""
import json
from pathlib import Path
import signal
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from pmcr.reproduction.train import capture_rng_state, restore_rng_state, resolve_device
from pmcr.reproduction.diagnose_history import _value_digest


def comparison(left, right):
    if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
        raise RuntimeError('nonfinite interpolation gradient')
    error = (left.double()-right.double()).abs()
    norm = float(left.double().norm())
    return {'exact': bool(torch.equal(left, right)), 'absolute_l2': float(error.norm()),
            'relative_l2': float(error.norm())/norm if norm else None,
            'max_absolute': float(error.max()),
            'old_elementwise_bound_pass': bool((error <= 1e-7+1e-6*left.double().abs()).all())}


def main():
    if {p.name for p in ROOT.iterdir()} != {'run.py'}:
        raise ValueError('operator probe is single-use')
    start = time.monotonic()
    original_mode = torch.are_deterministic_algorithms_enabled()
    original_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    old_handler = signal.getsignal(signal.SIGALRM)
    def timeout(signum, frame):
        raise TimeoutError('single operator probe exhausted 60 seconds')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(60)
    report = {'kind': 'single-synthetic-bilinear-XPU-determinism-probe',
              'maximum_seconds': 60, 'maximum_artifact_bytes': 10*1024**2,
              'optimizer_steps': 0, 'backward_accumulations': 0,
              'real_model_forwards': 0, 'dataset_reads': 0, 'forwards': 0, 'autograd_grad_calls': 0,
              'detached_reference_or_other_method_variant': False,
              'seed': 12345, 'input_shape': [1, 2, 32, 32], 'output_shape': [1, 2, 256, 256]}
    saved_rng = None
    failure = None
    try:
        device = resolve_device('xpu')
        if device.type != 'xpu':
            raise RuntimeError('native XPU required; no fallback')
        saved_rng = capture_rng_state()
        rng_sha = _value_digest(saved_rng)
        generator = torch.Generator(device='cpu').manual_seed(12345)
        x = torch.randn(1, 2, 32, 32, generator=generator).to(device).requires_grad_()
        cotangent = torch.randn(1, 2, 256, 256, generator=generator).to(device)
        input_before, cotangent_before = x.detach().clone(), cotangent.clone()
        outputs, gradients = [], []
        for deterministic in (False, True):
            torch.use_deterministic_algorithms(deterministic, warn_only=False)
            label = 'deterministic' if deterministic else 'native_default'
            if torch.are_deterministic_algorithms_enabled() is not deterministic:
                raise RuntimeError('execution mode did not change as declared')
            output = F.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
            report['forwards'] += 1
            if output.device != x.device or not output.requires_grad:
                raise RuntimeError('bilinear output left native gradient graph')
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError('nonfinite interpolation output')
            outputs.append(output.detach())
            repeats = []
            for _ in range(3):
                gradient = torch.autograd.grad(output, x, grad_outputs=cotangent, retain_graph=True)[0]
                report['autograd_grad_calls'] += 1
                if gradient.device != x.device:
                    raise RuntimeError('gradient device fallback')
                repeats.append(gradient)
            gradients.append(repeats)
            report[label] = {'enabled': torch.are_deterministic_algorithms_enabled(),
                             'warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
                             'repeat_comparisons': [comparison(repeats[0], value) for value in repeats[1:]]}
            if deterministic and not all(entry['exact'] for entry in report[label]['repeat_comparisons']):
                report['status'] = 'deterministic_flag_not_sufficient_for_operator'
                break
        report['forward_bitwise_unchanged'] = bool(torch.equal(outputs[0], outputs[1]))
        report['input_and_cotangent_unchanged'] = bool(torch.equal(x.detach(), input_before) and torch.equal(cotangent, cotangent_before))
        report['no_gradient_accumulation'] = x.grad is None
        report['gradient_cross_mode'] = comparison(gradients[0][0], gradients[1][0])
        if not report['forward_bitwise_unchanged'] or not report['input_and_cotangent_unchanged']:
            raise RuntimeError('mode probe changed fixed forward/input values')
        if 'status' not in report:
            native_exact = all(entry['exact'] for entry in report['native_default']['repeat_comparisons'])
            report['status'] = 'operator_nondeterminism_removed' if not native_exact else 'inconclusive_native_repeats_were_exact'
        report['rng_unchanged_before_restoration'] = _value_digest(capture_rng_state()) == rng_sha
    except BaseException as error:
        report['status'] = 'aborted_operator_probe'
        report['error'] = f'{type(error).__name__}: {error}'
        failure = error
    finally:
        cleanup = []
        try:
            torch.use_deterministic_algorithms(original_mode, warn_only=original_warn)
        except BaseException as error:
            cleanup.append(f'mode restoration: {error}')
            if failure is None:
                failure = error
        if saved_rng is not None:
            try:
                restore_rng_state(saved_rng)
                report['rng_restored'] = _value_digest(capture_rng_state()) == _value_digest(saved_rng)
            except BaseException as error:
                cleanup.append(f'RNG restoration: {error}')
                if failure is None:
                    failure = error
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        report['mode_restored'] = (torch.are_deterministic_algorithms_enabled() == original_mode
                                   and torch.is_deterministic_algorithms_warn_only_enabled() == original_warn)
        report['cleanup_errors'] = cleanup
        report['elapsed_seconds'] = time.monotonic()-start
        data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if len(data.encode()) > 10*1024**2:
            raise RuntimeError('operator report exceeds artifact cap') from failure
        with open(ROOT/'operator_report.json', 'x') as stream:
            stream.write(data)
        print(data, flush=True)
    if failure is not None:
        raise failure


if __name__ == '__main__':
    main()
