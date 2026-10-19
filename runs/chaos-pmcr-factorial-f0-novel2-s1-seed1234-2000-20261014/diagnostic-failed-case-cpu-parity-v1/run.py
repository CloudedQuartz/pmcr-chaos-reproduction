"""One explicit CPU-only parity probe of the already-failed class-3 episode.

No optimizer steps, gate changes, new model variant, or XPU fallback. The archived
read-only probe is reused with CPU-only global-RNG capture in this process.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import random
import runpy
import signal
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from pmcr.reproduction import diagnose as diag, diagnose_history as history, fit
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.train import _sha256_file

ARCHIVE = PARENT / 'experimental-clip1-pilot-v1'
REPORT_SHA = 'd1be3261c076c78bdb1a67f314346eb6e58910e36734ef8a3fec65683dd4d48b'
SOURCE_SHA = '6c72751fe947b3b42105a3677caebfa067107311be74ad3165781f48bb3204a0'
FAILED = '31c3384b01ae5a6ca15d5ac443a2e1fe42e46d0509aaf3697eb83557db7033dd'


def capture_cpu():
    numpy = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': {'name': numpy[0], 'keys': numpy[1].tolist(), 'pos': numpy[2],
                      'has_gauss': numpy[3], 'cached_gaussian': numpy[4]},
            'torch_cpu': torch.get_rng_state().clone()}


def restore_cpu(state):
    random.setstate(state['python'])
    numpy = state['numpy']
    np.random.set_state((numpy['name'], np.asarray(numpy['keys'], dtype=np.uint32),
                         numpy['pos'], numpy['has_gauss'], numpy['cached_gaussian']))
    torch.set_rng_state(state['torch_cpu'])


def seed_cpu():
    random.seed(1234)
    np.random.seed(1234)
    torch.default_generator.manual_seed(1234)


class CPUBudget:
    def __init__(self):
        self.start = time.monotonic()

    def check(self):
        if time.monotonic() - self.start >= 120:
            raise TimeoutError('120-second CPU parity allowance exhausted')
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) > 1024**3:
            raise RuntimeError('1-GiB artifact cap exceeded')


def main():
    if {p.name for p in ROOT.iterdir()} != {'run.py'}:
        raise ValueError('single-use CPU parity directory is not fresh')
    budget = CPUBudget()
    original_rng = capture_cpu()
    old_threads = torch.get_num_threads()
    old_alarm = signal.getsignal(signal.SIGALRM)
    old_int = signal.getsignal(signal.SIGINT)
    report = {'kind': 'failed-case-explicit-cpu-parity-v1', 'device': 'cpu',
              'pid': os.getpid(), 'real_optimizer_calls': 0, 'real_forward_calls': 0,
              'limits': {'seconds': 120, 'new_artifact_bytes': 1024**3,
                         'deadline': 'SIGALRM plus cooperative checks; no C-kernel preemption'},
              'interpretation': 'CPU-local attribution, not a native-XPU reproduction or a method repair',
              'rng_scope': 'Python/NumPy/CPU torch plus model private RNG; no accelerator state queried'}
    failure = None
    pins = {}
    specs = None
    controller = None
    try:
        def timeout(signum, frame):
            raise TimeoutError('CPU parity interrupted or deadline reached; no retry')
        signal.signal(signal.SIGALRM, timeout)
        signal.signal(signal.SIGINT, timeout)
        signal.setitimer(signal.ITIMER_REAL, 120)
        torch.set_num_threads(2)
        available = next(int(line.split()[1]) * 1024 for line in
                         Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        report['available_memory_before_bytes'] = available
        report['probe_source_sha256'] = _sha256_file(Path(__file__).resolve())
        pins[str(Path(__file__).resolve())] = report['probe_source_sha256']
        if available < 12 * 1024**3:
            raise MemoryError('requires at least 12 GiB available memory')
        if _sha256_file(ARCHIVE/'source-after.json') != SOURCE_SHA:
            raise ValueError('frozen source manifest changed')
        if _sha256_file(ARCHIVE/'experimental_report.json') != REPORT_SHA:
            raise ValueError('original failed report changed')
        archive = runpy.run_path(str(ARCHIVE/'run.py'), run_name='import_cpu_parity_helpers')
        sources = archive['validate_source_manifest'](json.loads((ARCHIVE/'source-after.json').read_text()))
        pins.update({str(REPO/name): sha for name, sha in sources.items()})
        pins[str(ARCHIVE/'experimental_report.json')] = REPORT_SHA
        pins[str(ARCHIVE/'source-after.json')] = SOURCE_SHA
        native = json.loads((ARCHIVE/'experimental_report.json').read_text())
        if native['failed_episode']['fingerprint'] != FAILED or native['failed_episode']['class_id'] != 3:
            raise ValueError('not the recorded failed class-3 episode')
        if native['budget']['attempted_optimizer_calls'] != 0:
            raise ValueError('reference is not a zero-update diagnostic')
        common = dict(history._validate_experiment_spec(json.loads((PARENT/'experiment_spec.json').read_text())))
        for key in ('processed', 'ssl_init'):
            path = Path(common[key])
            common[key] = str((REPO/path if not path.is_absolute() else path).resolve())
        pins[common['ssl_init']] = archive['SSL_SHA']
        pins[str(Path(common['processed'])/'manifest.json')] = archive['MANIFEST_SHA']
        pins.update(native['training_file_sha256'])
        if any(_sha256_file(path) != sha for path, sha in pins.items()):
            raise ValueError('source, training data or SSL pin mismatch')
        volumes = diag._VolumeGuard(ChaosVolumes(common['processed']),
                                   diag.HELD_QUERY_IDS + (diag.HELD_SUPPORT_ID,))
        _, episodes = diag.build_diagnostic_episodes(volumes, fold=0, novel_class=2, setting=1, seed=1234)
        specs = diag.freeze_episodes(episodes)
        tensor_sha = diag.sampler_tensors_hash(specs)
        reference_path = PARENT/'diagnostic-history-gradients-20261015-attempt1'/'pmcr_diagnose_history.json'
        if _sha256_file(reference_path) != history.HISTORY_REFERENCE_SHA:
            raise ValueError('frozen episode reference changed')
        reference = json.loads(reference_path.read_text())
        if len(specs) != 6 or tensor_sha != reference['sampler']['tensors_sha256']:
            raise ValueError('six frozen episode tensors differ')
        spec = specs[1]
        if spec['fingerprint'] != FAILED or spec['class_id'] != 3:
            raise ValueError('second episode is not the recorded failed episode')
        report['episode_fingerprint'] = FAILED
        report['episode_tensors_sha256'] = tensor_sha
        config = fit.PMCRConfig(processed=common['processed'], run_dir=str(ROOT/'unused-controller-directory'),
                    ssl_init=common['ssl_init'], device='cpu', fold=0, novel_class=2, setting=1,
                    steps=100, seed=1234, arm='both', dice_enabled=True, shots=1,
                    recipe=fit.EXPERIMENTAL_RECIPE, snapshot_every=0, log_every=1)
        seed_cpu()
        model = fit._default_model_factory(config, torch.device('cpu'))
        controller = fit.PMCRController(config, model, volumes, sampler=fit._build_sampler(config, volumes))
        controller._initialize_source()
        legacy_path = PARENT/'cell-111'/'checkpoint-00000000.pt'
        legacy_sha = _sha256_file(legacy_path)
        legacy = fit.read_checkpoint(legacy_path)
        if legacy['global_step'] != 0 or legacy['config']['arm'] != 'both':
            raise ValueError('legacy initialization is not full-model step zero')
        expected = legacy['model']
        for name, divisor in (('pcm.v_support.weight', 1024), ('pcm.v_query.weight', 1024),
                              ('pcm.v_joint.weight', 32)):
            expected[name].mul_(1 / math.sqrt(divisor))
        archive['compare_state'](expected, model.state_dict(), label='exact experimental initialization')
        report['exact_initial_state_matched'] = True
        report['legacy_initial_checkpoint_sha256_observed'] = legacy_sha
        pins[str(legacy_path)] = legacy_sha
        del expected, legacy
        gc.collect()
        if any(p.device.type != 'cpu' for p in model.parameters()):
            raise RuntimeError('CPU-only placement violated')
        if controller.step != 0 or bool(model.crr.valid.any()):
            raise ValueError('initial step or semantic memory differs')
        before_state = history._value_digest(model.state_dict())
        def forbidden_step(*args, **kwargs):
            report['real_optimizer_calls'] += 1
            raise RuntimeError('optimizer step is forbidden in CPU parity probe')
        controller.optimizer.step = forbidden_step
        budget.check()
        probe = archive['readonly_episode']
        original_forward = model.forward
        def counted_forward(*args, **kwargs):
            report['real_forward_calls'] += 1
            if report['real_forward_calls'] != 1:
                raise RuntimeError('only one CPU model forward is permitted')
            return original_forward(*args, **kwargs)
        with patch.object(model, 'forward', side_effect=counted_forward), patch.dict(
                probe.__globals__, {'capture_rng_state': capture_cpu, 'restore_rng_state': restore_cpu}):
            try:
                result = probe(controller, spec, budget, decomposition=True)
                report['cpu_gate_status'] = 'passed'
            except archive['GateFailure'] as error:
                if not isinstance(error.report, dict):
                    raise
                result = error.report
                report['cpu_gate_status'] = 'stopped_failed_gate'
                report['cpu_gate_error'] = str(error)
        report['cpu_episode'] = result
        report['native_episode'] = native['failed_episode']
        differences = {}
        unavailable = []
        for family, keys in (('foreground_direction', ('segmentation', 'total')),
                             ('losses', ('segmentation', 'dice', 'pcm', 'total'))):
            differences[family] = {}
            for key in keys:
                left = result.get(family, {}).get(key)
                right = native['failed_episode'].get(family, {}).get(key)
                if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                    differences[family][key] = left - right
                else:
                    unavailable.append(f'{family}.{key}')
        report['backend_differences'] = differences
        report['unavailable_backend_comparisons'] = unavailable
        budget.check()
        report['checks'] = {
            'whole_model_unchanged': history._value_digest(model.state_dict()) == before_state,
            'episode_tensors_unchanged': diag.sampler_tensors_hash(specs) == tensor_sha,
            'no_held_reads': not volumes.held_get_calls,
            'zero_optimizer_calls': report['real_optimizer_calls'] == 0 and controller.step == 0,
            'semantic_memory_unchanged': not bool(model.crr.valid.any()),
            'sources_inputs_checkpoints_unchanged': all(_sha256_file(path) == sha for path, sha in pins.items())}
        if not all(report['checks'].values()):
            raise RuntimeError(f'CPU parity invariant failure: {report["checks"]}')
        report['status'] = ('completed_cpu_attribution' if result.get('be_decomposition')
                            else 'completed_cpu_probe_without_attribution')
    except BaseException as error:
        failure = error
        report['status'] = 'aborted_cpu_attribution'
        report['error'] = f'{type(error).__name__}: {error}'
    finally:
        cleanup_errors = []
        for label, operation in (
                ('cancel alarm', lambda: signal.setitimer(signal.ITIMER_REAL, 0)),
                ('restore CPU RNG', lambda: restore_cpu(original_rng)),
                ('restore threads', lambda: torch.set_num_threads(old_threads)),
                ('restore alarm handler', lambda: signal.signal(signal.SIGALRM, old_alarm)),
                ('restore SIGINT handler', lambda: signal.signal(signal.SIGINT, old_int))):
            try:
                operation()
            except BaseException as error:
                cleanup_errors.append(f'{label}: {type(error).__name__}: {error}')
                if failure is None:
                    failure = error
        report['elapsed_seconds'] = time.monotonic() - budget.start
        try:
            restored = history._value_digest(capture_cpu()) == history._value_digest(original_rng)
            report['cpu_global_rng_restored'] = restored
            if not restored:
                raise RuntimeError('CPU global RNG restoration failed')
        except BaseException as error:
            cleanup_errors.append(f'RNG verification: {type(error).__name__}: {error}')
            if failure is None:
                failure = error
        report['cleanup_errors'] = cleanup_errors
        if cleanup_errors:
            report['status'] = 'aborted_cpu_attribution'
        try:
            with open(ROOT/'cpu_parity_report.json', 'x', encoding='utf-8') as stream:
                json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        except BaseException as error:
            cleanup_errors.append(f'report publication: {type(error).__name__}: {error}')
            report['status'] = 'aborted_cpu_attribution'
            if failure is None:
                failure = error
        try:
            print(json.dumps({k: report.get(k) for k in ('status', 'error', 'cpu_gate_status',
                             'elapsed_seconds', 'checks', 'backend_differences', 'cleanup_errors')},
                             indent=2), flush=True)
        except BaseException as error:
            if failure is None:
                failure = error
    if failure is not None:
        raise failure


if __name__ == '__main__':
    main()
