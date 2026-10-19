"""One fresh strict deterministic baseline replay, not a resumed failed pilot.

Fixed budget: eight SGD calls, 120 cooperative XPU seconds, 1.2 GiB artifacts.
No algorithm flag variants, tolerance changes or automatic continuation. The
execution contract can change float32 forward arithmetic relative to defaults;
this is disclosed and is not author-identical or oracle-accuracy evidence.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from pmcr.reproduction import diagnose as diag, diagnose_history as history, fit
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.execution import STRICT_EXECUTION_POLICY, execution_policy_metadata

V1_PATH = PARENT/'experimental-clip1-pilot-v1'/'run.py'
D = runpy.run_path(str(V1_PATH), run_name='deterministic_replay_reuse')
LIMIT = 1288490188  # floor(1.2 GiB)
POLICY = {**execution_policy_metadata(STRICT_EXECUTION_POLICY),
          'objective_changed': False, 'cross_mode_bitwise_forward_identity_claimed': False}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def cpu_copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def extra_state(controller):
    return {'modes': {name: module.training for name, module in controller.model.named_modules()},
            'trainability': {name: parameter.requires_grad for name, parameter in controller.model.named_parameters()},
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'warn_only': torch.is_deterministic_algorithms_warn_only_enabled()}


def strict_fresh_controller(common, volumes, directory, arm, *, resume=None):
    if directory.exists():
        raise ValueError(f'stage directory is not fresh: {directory}')
    directory.mkdir()
    config = fit.PMCRConfig(processed=common['processed'], run_dir=str(directory),
        ssl_init=common['ssl_init'], fold=0, novel_class=2, setting=1, steps=100,
        seed=1234, device='xpu', arm=arm, dice_enabled=True, shots=1,
        recipe=fit.EXPERIMENTAL_RECIPE, execution_policy=STRICT_EXECUTION_POLICY,
        snapshot_every=0, log_every=1, resume=None if resume is None else str(resume))
    D['augment'].reseed(config.seed)
    device = fit.resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('native XPU required; no fallback')
    sampler = fit._build_sampler(config, volumes)
    model = fit._default_model_factory(config, device)
    controller = fit.PMCRController(config, model, volumes, sampler=sampler)
    if resume is None:
        controller._initialize_source()
        label = '001' if arm == 'baseline' else '111'
        legacy = fit.read_checkpoint(PARENT/f'cell-{label}'/'checkpoint-00000000.pt')
        changed = {'pcm.v_support.weight', 'pcm.v_query.weight', 'pcm.v_joint.weight'}
        D['compare_state']({n: v for n, v in legacy['model'].items() if n not in changed},
                           {n: v for n, v in model.state_dict().items() if n not in changed},
                           label='unchanged initial source weights')
        del legacy
    else:
        controller._restore(resume)
    expected = {'baseline': (False, False), 'both': (True, True)}[arm]
    if (model.pcm_enabled, model.crr_enabled) != expected:
        raise D['GateFailure']('incorrect model arm')
    if model.pcm.channels != 256 or model.pcm.prototypes != 16:
        raise D['GateFailure']('reduced architecture is prohibited')
    for name, parameter in model.named_parameters():
        active = not ((name.startswith('pcm.') and not expected[0])
                      or (name.startswith('crr.') and not expected[1]))
        if parameter.requires_grad != active:
            raise D['GateFailure'](f'incorrect trainability: {name}')
    return controller


def strict_replay_fields(left, right, *, continuation=False):
    D['compare_state'](left['execution_policy'], right['execution_policy'], label='execution policy')
    D['replay_fields'](left, right, continuation=continuation)


def main():
    if {p.name for p in ROOT.iterdir()} != {'run.py'}:
        raise ValueError('deterministic replay diagnostic is single-use')
    source_paths = [p for folder in ('pmcr', 'tests') for p in (REPO/folder).rglob('*.py') if '__pycache__' not in p.parts]
    source_paths += [REPO/'README.md', V1_PATH, Path(__file__).resolve()]
    pins = {str(path): sha(path) for path in source_paths}
    prior_paths = [PARENT/'diagnostic-deterministic-replay-xpu-v1'/'deterministic_replay_report.json',
                   PARENT/'diagnostic-composite-ce-v1'/'composite_ce_report.json',
                   PARENT/'experimental-clip1-pilot-v3'/'experimental_report.json',
                   PARENT/'diagnostic-bilinear-determinism-xpu-v1'/'operator_report.json']
    pins.update({str(path): sha(path) for path in prior_paths})
    common = dict(history._validate_experiment_spec(json.loads((PARENT/'experiment_spec.json').read_text())))
    for key in ('processed', 'ssl_init'):
        common[key] = str((REPO/common[key]).resolve())
    if sha(common['ssl_init']) != D['SSL_SHA'] or sha(Path(common['processed'])/'manifest.json') != D['MANIFEST_SHA']:
        raise ValueError('initial data/source pin changed')
    manifest = json.loads((Path(common['processed'])/'manifest.json').read_text())
    split = fit.patient_split(manifest['patient_ids'], 0)
    data_pins = D['training_source_hashes'](common['processed'], split['train_ids'])
    budget = D['Budget'](ROOT, max_updates=8, seconds=120, max_bytes=LIMIT-1024**2)
    old_mode = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    old_handler = signal.getsignal(signal.SIGINT)
    report = {'kind': 'fresh-versioned-strict-composite-ce-baseline-replay-v2',
              'execution_policy': POLICY, 'pid': os.getpid(), 'maximum_artifact_bytes': LIMIT,
              'prior_failed_workflows_remain_closed': True, 'held_query_access': False,
              'source_sha256': pins, 'training_file_sha256': data_pins,
              'checks': {}, 'earliest_phase': 'setup'}
    primary = None
    volumes = None
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        signal.signal(signal.SIGINT, lambda signum, frame: setattr(budget, 'interrupted', True))
        device = fit.resolve_device('xpu')
        if device.type != 'xpu':
            raise RuntimeError('native XPU required; no fallback')
        volumes = diag._VolumeGuard(ChaosVolumes(common['processed']), diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,))
        print(json.dumps({'pid': os.getpid(), 'policy': POLICY, 'caps': budget.summary()}), flush=True)
        budget.phase = 'uninterrupted-start'
        report['earliest_phase'] = budget.phase
        a = strict_fresh_controller(common, volumes, ROOT/'a', 'baseline')
        initial = cpu_copy(a._checkpoint_payload())
        initial_extra = extra_state(a)
        initial_next = D['next_episode_identity'](a)
        saved = {}
        original_train = a.train_step
        def observe_midpoint():
            result = original_train()
            if a.step == 2:
                saved['mid'] = cpu_copy(a._checkpoint_payload())
                saved['extra'] = extra_state(a)
            return result
        a.train_step = observe_midpoint
        budget.phase = 'uninterrupted-four-updates'
        report['earliest_phase'] = budget.phase
        D['updates'](a, 4, ROOT/'a', budget)
        a_path = D['snapshot'](a, ROOT/'a', budget)
        final_next = D['next_episode_identity'](a)
        report['uninterrupted_checkpoint'] = str(a_path)
        del a, original_train
        gc.collect()
        torch.xpu.empty_cache()
        budget.phase = 'independent-start-exact-comparison'
        report['earliest_phase'] = budget.phase
        b = strict_fresh_controller(common, volumes, ROOT/'b', 'baseline')
        strict_replay_fields(initial, b._checkpoint_payload())
        D['compare_state'](initial_extra, extra_state(b), label='initial modes/trainability/execution')
        if initial_next != D['next_episode_identity'](b):
            raise RuntimeError('initial complete augmented episode identity differs')
        report['checks']['initial_model_optimizer_scheduler_rng_modes_inputs_exact'] = True
        del initial, initial_extra
        budget.phase = 'split-two-updates'
        report['earliest_phase'] = budget.phase
        D['updates'](b, 2, ROOT/'b', budget)
        mid = cpu_copy(b._checkpoint_payload())
        report['midpoint_exact_digest_equal'] = history._value_digest(saved['mid']['model']) == history._value_digest(mid['model'])
        strict_replay_fields(saved['mid'], mid, continuation=True)
        D['compare_state'](saved['extra'], extra_state(b), label='midpoint modes/trainability/execution')
        report['checks']['pre_serialization_trajectory_matches_original_tolerances'] = True
        saved.clear()
        b_path = D['snapshot'](b, ROOT/'b', budget)
        report['midpoint_checkpoint'] = str(b_path)
        del b
        gc.collect()
        torch.xpu.empty_cache()
        budget.phase = 'immediate-restore-exact-comparison'
        report['earliest_phase'] = budget.phase
        c = strict_fresh_controller(common, volumes, ROOT/'resumed', 'baseline', resume=b_path)
        strict_replay_fields(mid, c._checkpoint_payload())
        report['checks']['immediate_reload_exact'] = True
        del mid
        budget.phase = 'resumed-two-updates'
        report['earliest_phase'] = budget.phase
        D['updates'](c, 2, ROOT/'resumed', budget)
        c_path = D['snapshot'](c, ROOT/'resumed', budget)
        c_next = D['next_episode_identity'](c)
        report['resumed_checkpoint'] = str(c_path)
        del c
        gc.collect()
        torch.xpu.empty_cache()
        budget.phase = 'strict-final-continuation-comparison'
        report['earliest_phase'] = budget.phase
        strict_replay_fields(fit.read_checkpoint(a_path), fit.read_checkpoint(c_path), continuation=True)
        if final_next != c_next:
            raise RuntimeError('next complete augmented episode identity differs')
        report['checks']['strict_final_model_optimizer_scheduler_rng_replay'] = True
        report['checks']['next_episode_identity_exact'] = True
        if budget.attempted != 8 or budget.completed != 8:
            raise RuntimeError('unexpected physical optimizer count')
        torch.xpu.synchronize()
        budget.check()
        report['status'] = 'passed_tested_deterministic_baseline_replay'
    except BaseException as error:
        primary = error
        report.update(status='stopped_deterministic_replay_diagnostic', error=f'{type(error).__name__}: {error}')
    finally:
        cleanup = []
        try:
            torch.xpu.synchronize()
        except BaseException as error:
            cleanup.append(f'XPU final synchronization: {error}')
            if primary is None:
                primary = error
        try:
            torch.use_deterministic_algorithms(old_mode, warn_only=old_warn)
            signal.signal(signal.SIGINT, old_handler)
        except BaseException as error:
            cleanup.append(f'execution flag/signal restoration: {error}')
            if primary is None:
                primary = error
        report['budget'] = budget.summary()
        report['cleanup_errors'] = cleanup
        report['execution_flags_restored'] = (torch.are_deterministic_algorithms_enabled() == old_mode
                                               and torch.is_deterministic_algorithms_warn_only_enabled() == old_warn)
        try:
            checks = {'source_and_prior_failures_unchanged': all(sha(path) == digest for path, digest in pins.items()),
                      'training_data_unchanged': all(sha(path) == digest for path, digest in data_pins.items()),
                      'no_held_reads': volumes is None or not volumes.held_get_calls,
                      'optimizer_cap': budget.attempted <= 8,
                      'execution_flags_restored': report['execution_flags_restored']}
            report['integrity_checks'] = checks
            if not all(checks.values()):
                raise RuntimeError(f'deterministic replay integrity failure: {checks}')
        except BaseException as error:
            report['integrity_error'] = str(error)
            if primary is None:
                primary = error
        if primary is not None:
            report.update(status='stopped_deterministic_replay_diagnostic',
                          error=f'{type(primary).__name__}: {primary}')
        data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode()
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+len(data) > LIMIT:
            raise RuntimeError('diagnostic publication exceeds 1.2 GiB') from primary
        with open(ROOT/'deterministic_replay_report.json', 'xb') as stream:
            stream.write(data)
        print(json.dumps({key: report.get(key) for key in ('status', 'error', 'earliest_phase', 'checks', 'integrity_checks', 'budget')}, indent=2), flush=True)
    if primary is not None:
        raise primary


if __name__ == '__main__':
    main()
