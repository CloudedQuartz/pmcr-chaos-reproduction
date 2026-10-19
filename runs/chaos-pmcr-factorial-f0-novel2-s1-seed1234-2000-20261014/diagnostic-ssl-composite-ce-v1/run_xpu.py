"""One strict-mode native XPU validation of the SSL weighted/ignored binary CE operator.

Four native operator calls (two cases, each repeated twice) compared against an
independent float64 logaddexp/one-hot CPU oracle on the same float32 inputs and
weights.  No model, data, optimizer or backward pass; one new JSON artifact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import signal
import sys
import time

sys.dont_write_bytecode = True

import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[2]
sys.path.insert(0, str(BASE))

from binary_ce import composite_binary_cross_entropy
from test_binary_ce import oracle
from pmcr.reproduction.train import capture_rng_state, restore_rng_state, resolve_device
from pmcr.reproduction.diagnose_history import _value_digest

PROOF_REPORT = ROOT / 'ssl_composite_ce_report.json'
REPORT_PATH = ROOT / 'native_report.json'
PUBLISH_SOURCE = ROOT.parent / 'experimental-clip1-pilot-v6-strict' / 'run.py'
PROOF_SOURCES = ('binary_ce.py', 'test_binary_ce.py')
PRODUCTION_SOURCES = ('pmcr/reproduction/model.py', 'pmcr/reproduction/train.py', 'pmcr/reproduction/losses.py')
MAX_SECONDS = 60
MAX_NEW_BYTES = 10 * 1024 ** 2
N, C, H, W = 2, 2, 17, 19
MARGIN = 3
SEED = 20261014
REPEATS = 2
THRESHOLDS = {'value_gradient_rtol': 1e-5, 'value_gradient_atol': 1e-6, 'gradient_relative_l2_max': 1e-6,
              'repeat_loss_and_gradient': 'bitwise exact via .contiguous().view(torch.int32)'}


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _native_xpu_0(tensor: torch.Tensor) -> bool:
    return tensor.device.type == 'xpu' and tensor.device.index == 0


def _bitwise_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    return bool(torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32)))


def _validate_cpu_proof() -> dict:
    proof = json.loads(PROOF_REPORT.read_text())
    sources = proof.get('source_sha256') or {}
    production = (proof.get('production_pins') or {}).get('reference_files') or {}
    checks = {
        'status_passed': proof.get('status') == 'passed_cpu_ssl_composite_ce_operator_proof',
        'test_errors_zero': (proof.get('test_run') or {}).get('errors') == 0,
        'test_failures_zero': (proof.get('test_run') or {}).get('failures') == 0,
        'accelerator_unused': proof.get('accelerator_used') is False,
        'proof_source_hashes_match': bool(sources) and all(_sha256(p) == d for p, d in sources.items()),
        'production_hashes_match': bool(production) and all(_sha256(p) == d for p, d in production.items()),
    }
    if not all(checks.values()):
        raise RuntimeError(f'CPU proof report is not a valid passed proof: {checks}')
    return {'checks': checks, 'status': proof['status'], 'production_pins': production}


def _fixtures():
    """Seeded CPU fixtures from a local generator; noncontiguous views plus ignored rows."""
    generator = torch.Generator().manual_seed(SEED)
    rows, columns = slice(1, H + 1), slice(2, W + 2)
    logits_a = 3.0 * torch.randn(N, C, H + MARGIN, W + MARGIN, generator=generator, dtype=torch.float32)
    logits_b = 3.0 * torch.randn(N, C, H + MARGIN, W + MARGIN, generator=generator, dtype=torch.float32)
    targets_a = torch.randint(0, 2, (N, H + MARGIN, W + MARGIN), generator=generator, dtype=torch.long)
    targets_b = torch.randint(0, 2, (N, H + MARGIN, W + MARGIN), generator=generator, dtype=torch.long)
    target_a = targets_a[:, rows, columns]
    target_b = targets_b[:, rows, columns]
    target_b[0, 0:3, :] = 255
    target_b[1, 4:6, :] = 255
    target_b[1, 9, 3:11] = 255
    weight = torch.tensor([0.05, 1.0], dtype=torch.float32)
    return logits_a[:, :, rows, columns], target_a, logits_b[:, :, rows, columns], target_b, weight


def _probe_case(report: dict, start: float, name: str, logits: torch.Tensor, target: torch.Tensor,
                weight: torch.Tensor | None, ignore_index: int | None, device: torch.device) -> None:
    if time.monotonic() - start >= MAX_SECONDS:
        raise TimeoutError(f'{name} exhausted the cooperative allowance')
    valid = torch.ones(target.shape, dtype=torch.bool) if ignore_index is None else target != ignore_index
    ref_x = logits.to(torch.float64).requires_grad_()
    ref_weight = None if weight is None else weight.to(torch.float64)
    reference = oracle(ref_x, target, weight=ref_weight, ignore_index=ignore_index)
    ref_grad = torch.autograd.grad(reference, ref_x)[0]
    report['oracle_gradient_calls'] = int(report['oracle_gradient_calls']) + 1
    # .to() can compact a sliced view; allocate with the actual fixture strides.
    x = torch.empty_strided(logits.shape, logits.stride(), dtype=logits.dtype, device=device)
    x.copy_(logits)
    x.requires_grad_()
    y = torch.empty_strided(target.shape, target.stride(), dtype=target.dtype, device=device)
    y.copy_(target)
    w = None if weight is None else weight.to(device)
    frozen = (x.detach().clone(), y.clone(), None if w is None else w.clone())
    values, gradients = [], []
    counts = report['resource_counts']
    for _ in range(REPEATS):
        if time.monotonic() - start >= MAX_SECONDS:
            raise TimeoutError(f'{name} exhausted the cooperative allowance')
        counts['forwards'] += 1
        value = composite_binary_cross_entropy(x, y, weight=w, ignore_index=ignore_index)
        counts['autograd_grad_calls'] += 1
        grad = torch.autograd.grad(value, x)[0]
        values.append(value.detach())
        gradients.append(grad.detach())
    value_cpu, grad_cpu = values[0].cpu().double(), gradients[0].cpu().double()
    difference = (grad_cpu - ref_grad).abs()
    norm = float(ref_grad.norm())
    relative = float(difference.norm() / norm) if norm > 0 else float('inf')
    if ignore_index is None:
        ignored_pixels = ignored_nonzero = 0
    else:
        ignored = gradients[0].cpu().movedim(1, -1)[~valid]
        ignored_pixels, ignored_nonzero = int(ignored.numel()), int(torch.count_nonzero(ignored))
    unchanged = bool(torch.equal(x.detach(), frozen[0]) and torch.equal(y, frozen[1]))
    if w is not None and frozen[2] is not None:
        unchanged = unchanged and bool(torch.equal(w, frozen[2]))
    report['cases'][name] = {
        'ignore_index': ignore_index, 'weighted': weight is not None,
        'weight': None if weight is None else [float(weight[0]), float(weight[1])],
        'ignored_pixels': ignored_pixels, 'oracle_value': float(reference.detach()),
        'native_value': float(value_cpu), 'value_absolute_error': float((value_cpu - reference.detach()).abs()),
        'gradient_absolute_max': float(difference.max()), 'gradient_relative_l2': relative,
        'checks': {
            'value_matches_independent_f64_oracle': bool(torch.allclose(value_cpu, reference.detach(), rtol=1e-5, atol=1e-6)),
            'gradient_matches_independent_f64_oracle': bool(torch.allclose(grad_cpu, ref_grad, rtol=1e-5, atol=1e-6)),
            'gradient_relative_l2_within_limit': relative <= 1e-6,
            'repeat_values_bitwise_exact': _bitwise_equal(values[0], values[1]),
            'repeat_gradients_bitwise_exact': _bitwise_equal(gradients[0], gradients[1]),
            'results_finite': bool(torch.isfinite(values[0]) and torch.isfinite(gradients[0]).all()
                                   and torch.isfinite(reference) and torch.isfinite(ref_grad).all()),
            'actual_tensors_and_gradient_on_xpu_0': (_native_xpu_0(x) and _native_xpu_0(y)
                                                     and _native_xpu_0(values[0]) and _native_xpu_0(gradients[0])),
            'inputs_target_and_weight_unchanged': unchanged,
            'actual_native_logits_and_targets_noncontiguous': not x.is_contiguous() and not y.is_contiguous(),
            'no_gradient_accumulation': x.grad is None,
            'ignored_gradients_exactly_zero': ignored_nonzero == 0,
        },
    }


def main() -> None:
    if REPORT_PATH.exists():
        raise RuntimeError(f'{REPORT_PATH.name} already exists; this probe only runs into a fresh directory')
    before_entries = {path.name for path in ROOT.iterdir()}
    pins = {str(path): _sha256(path) for path in
            (Path(__file__).resolve(), PUBLISH_SOURCE, *(ROOT / n for n in PROOF_SOURCES), PROOF_REPORT,
             *(BASE / n for n in PRODUCTION_SOURCES))}
    start = time.monotonic()
    old_mode = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    handler = signal.getsignal(signal.SIGALRM)

    def timeout(signum, frame):
        raise TimeoutError('SSL composite CE XPU probe exhausted 60 seconds')

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(MAX_SECONDS)
    report: dict = {
        'kind': 'strict-XPU-ssl-composite-binary-categorical-CE-operator-validation',
        'operator_identity': {'callable': 'composite_binary_cross_entropy',
                              'contract_version': 'ssl-composite-binary-categorical-ce-v1',
                              'weighted_denominator': 'sum of selected target weights over valid targets',
                              'unweighted_denominator': 'valid target pixel count', 'ignore_index': 255,
                              'weighted_case_weight': [0.05, 1.0]},
        'source_sha256': pins, 'cpu_proof_report': str(PROOF_REPORT),
        'maximum_seconds': MAX_SECONDS, 'maximum_new_bytes': MAX_NEW_BYTES,
        'new_artifact_scope': 'native_report.json only; prior CPU proof files are pinned, not re-counted',
        'deadline_enforcement': 'cooperative monotonic checks plus SIGALRM; no blocked-native-call preemption guarantee',
        'resource_counts': {'forwards': 0, 'autograd_grad_calls': 0, 'backward_calls': 0, 'optimizer_steps': 0,
                            'dataset_reads': 0, 'real_model_forwards': 0, 'checkpoint_writes': 0},
        'oracle_gradient_calls': 0, 'thresholds': THRESHOLDS, 'repeats_per_case': REPEATS, 'cases': {},
        'notes': ['strict-mode native XPU operator probe only; gradients come from autograd.grad and no .grad ever accumulated',
                  'no production loss, model, data, optimizer or backward pass was executed'],
    }
    saved_rng = None
    failure: BaseException | None = None
    published = False
    try:
        resolved = resolve_device('xpu')
        if resolved.type != 'xpu':
            raise RuntimeError('native XPU required, no fallback')
        device = resolved if resolved.index is not None else torch.device('xpu', 0)
        if device.index != 0:
            raise RuntimeError(f'native XPU index 0 required, got {device}')
        if not torch.__version__.split('+', 1)[0].startswith('2.12'):
            raise RuntimeError(f'XPU torch 2.12 required, got {torch.__version__}')
        if not torch.xpu.is_available():
            raise RuntimeError('torch.xpu reports no available XPU, no fallback')
        report['torch_version'] = torch.__version__
        report['torch_xpu_version'] = str(getattr(torch.version, 'xpu', None))
        properties = torch.xpu.get_device_properties(device.index)
        report['device_properties'] = {key: str(getattr(properties, key)) for key in
                                       ('name', 'total_memory', 'multi_processor_count') if hasattr(properties, key)}
        report['cpu_proof_validation'] = _validate_cpu_proof()['checks']
        saved_rng = capture_rng_state()
        torch.use_deterministic_algorithms(True, warn_only=False)
        if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError('strict deterministic execution policy was not enabled')
        logits_a, target_a, logits_b, target_b, weight = _fixtures()
        noncontiguous = bool(not logits_a.is_contiguous() and not logits_b.is_contiguous()
                             and not target_a.is_contiguous() and not target_b.is_contiguous())
        report['fixtures'] = {'shape': [N, C, H, W], 'seed': SEED,
                              'generator': 'local torch.Generator; global RNG not consumed',
                              'noncontiguous_logits_and_targets': noncontiguous,
                              'ignored_pixels_case_b': int((target_b == 255).sum())}
        if not noncontiguous:
            raise RuntimeError('fixtures lost their noncontiguous layout')
        _probe_case(report, start, 'ssl_weighted_query_no_ignore', logits_a, target_a, weight, None, device)
        _probe_case(report, start, 'unweighted_alignment_ignore_mixed', logits_b, target_b, None, 255, device)
        counts = report['resource_counts']
        checks = {
            'both_cases_passed': all(all(case['checks'].values()) for case in report['cases'].values()),
            'exactly_four_native_forwards': counts['forwards'] == 4,
            'exactly_four_native_autograd_grad_calls': counts['autograd_grad_calls'] == 4,
            'zero_backward_optimizer_dataset_model_checkpoint': (counts['backward_calls'] == 0 and counts['optimizer_steps'] == 0
                                                                 and counts['dataset_reads'] == 0 and counts['real_model_forwards'] == 0
                                                                 and counts['checkpoint_writes'] == 0),
        }
        report['checks'] = checks
        if not all(checks.values()):
            raise RuntimeError(f'SSL composite CE XPU operator validation failed: {checks}')
        torch.xpu.synchronize()
        if time.monotonic() - start > MAX_SECONDS:
            raise TimeoutError('SSL composite CE XPU probe exceeded 60 seconds')
        report['status'] = 'passed_strict_xpu_ssl_composite_ce_operator'
    except BaseException as error:
        failure = error
        report.update(status='stopped_ssl_composite_ce_xpu_probe', error=f'{type(error).__name__}: {error}')
    finally:
        signal.alarm(0)
        cleanup: list[str] = []
        restored = {'execution_flags': False, 'rng': None, 'device_synchronized': False}
        try:
            torch.use_deterministic_algorithms(old_mode, warn_only=old_warn)
            restored['execution_flags'] = (torch.are_deterministic_algorithms_enabled() == old_mode
                                           and torch.is_deterministic_algorithms_warn_only_enabled() == old_warn)
        except BaseException as error:
            cleanup.append(f'execution policy restore: {error}')
        if saved_rng is not None:
            try:
                restore_rng_state(saved_rng)
                restored['rng'] = _value_digest(capture_rng_state()) == _value_digest(saved_rng)
            except BaseException as error:
                cleanup.append(f'global RNG restore: {error}')
        try:
            torch.xpu.synchronize()
            restored['device_synchronized'] = True
        except BaseException as error:
            cleanup.append(f'device synchronize: {error}')
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
        report['restoration'] = restored
        if not restored['execution_flags']:
            cleanup.append('deterministic flags were not restored')
        if restored['rng'] is False:
            cleanup.append('global RNG was not restored')
        report['sources_unchanged'] = all(_sha256(p) == d for p, d in pins.items())
        if not report['sources_unchanged']:
            cleanup.append('pinned source or report hash changed during the run')
        new_entries = sorted({path.name for path in ROOT.iterdir()} - before_entries)
        report['new_artifacts'] = new_entries
        unexpected = [name for name in new_entries if name != REPORT_PATH.name]
        if unexpected:
            cleanup.append(f'unexpected new artifacts before publication: {unexpected}')
        report['cleanup_errors'] = cleanup
        report['elapsed_seconds'] = time.monotonic() - start
        if failure is None and cleanup:
            failure = RuntimeError('restoration or integrity failure; PASS suppressed')
        if failure is not None:
            report.update(status='stopped_ssl_composite_ce_xpu_probe', error=f'{type(failure).__name__}: {failure}')
        elif time.monotonic() - start > MAX_SECONDS:
            failure = TimeoutError('SSL composite CE XPU probe exceeded 60 seconds before publication')
            report.update(status='stopped_ssl_composite_ce_xpu_probe', error=f'{type(failure).__name__}: {failure}')
        try:
            data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        except BaseException as error:
            if failure is None:
                failure = error
            report.update(status='stopped_ssl_composite_ce_xpu_probe', error=f'{type(failure).__name__}: {failure}')
            data = json.dumps({'kind': report['kind'], 'status': report['status'], 'error': report['error']}, sort_keys=True)
        if len(data.encode()) > MAX_NEW_BYTES:
            failure = RuntimeError('native report exceeds 10 MiB')
            data = json.dumps({'kind': report['kind'], 'status': 'stopped_ssl_composite_ce_xpu_probe',
                               'error': str(failure)}, sort_keys=True)
        try:
            publisher = runpy.run_path(str(PUBLISH_SOURCE), run_name='reuse_exclusive_report_publication')['write_json']
            publisher(REPORT_PATH, json.loads(data))
            published = True
        except BaseException as error:
            if failure is None:
                failure = error
            report.update(status='stopped_ssl_composite_ce_xpu_probe', error=f'{type(failure).__name__}: {failure}')
        print(json.dumps({'status': report['status'], 'error': report.get('error'), 'checks': report.get('checks'),
                          'resource_counts': report['resource_counts'], 'elapsed_seconds': report['elapsed_seconds'],
                          'report_written': published, 'report_path': str(REPORT_PATH)}, sort_keys=True), flush=True)
    if failure is not None:
        raise failure


if __name__ == '__main__':
    main()
