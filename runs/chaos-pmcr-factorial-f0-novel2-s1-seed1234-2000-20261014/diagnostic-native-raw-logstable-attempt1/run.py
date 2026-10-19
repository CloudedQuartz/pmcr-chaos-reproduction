"""One frozen-episode verification of objective-preserving raw OT arithmetic.

No optimizer, bank updates or checkpoint writes. The only allowed source delta
from the failed native-raw probe is pinned explicitly below. Historical runners,
reports and checkpoints remain immutable. Finite gradients do not imply safe
updates: the same hypothetical fresh-SGD group-update gate remains in force.
"""
import json
import runpy
from pathlib import Path
from unittest import mock

import torch

from pmcr.reproduction import diagnose as diag
from pmcr.reproduction import diagnose_history as history
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.train import _sha256_file, capture_rng_state, resolve_device, restore_rng_state

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT/'diagnostic-native-raw-20261015-attempt1'/'pmcr_diagnose_native_raw.json'
BASELINE_SHA = 'b0008848b6a27f48ef0b243e66faee9f42bf1904b7c6ca3c4ea8006274c32938'
OLD_RUNNER = BASELINE.parent/'run.py'
FIX_PINS = {
    '/home/ayanp/courseWork/project-1/base/pmcr/reproduction/pcm.py':
        '834c5b0a948c578f020986c68dec438719d07d89b99273059520500f483fcdbf',
    '/home/ayanp/courseWork/project-1/base/pmcr/reproduction/diagnose.py':
        '85ab919e27cac03722c6c58ce764165b1d776d6e4fe05acc605405082fa690cc',
}
LR, WEIGHT_DECAY = 0.001, 0.0005


def audit_episode(model, spec, device, expected, stable_norm, tensor_stats):
    state = diag.snapshot_state(model)
    before = history._value_digest(model.state_dict())
    rng = capture_rng_state()
    rng_hash = history._value_digest(rng)
    versions = {n: int(p._version) for n, p in model.named_parameters()}
    old_mode, old_solver = model.pcm.numerics, model.pcm._sinkhorn
    had_solver = '_sinkhorn' in vars(model.pcm)
    trace = {}
    record = {'fingerprint': spec['fingerprint'], 'class_id': spec['class_id'],
              'provenance': spec['provenance'], 'solver': trace}
    phase = 'forward'

    def observed_solver(cost, row, col, **kwargs):
        trace.update(cost=tensor_stats(cost), row=tensor_stats(row), col=tensor_stats(col))
        if cost.device.type != torch.device(device).type:
            raise RuntimeError('transport input device invariant failed')
        logs = kwargs.get('log_marginals')
        if logs is None or any(not value.requires_grad for value in logs):
            raise RuntimeError('live log marginal invariant failed')
        trace['log_row'], trace['log_col'] = (tensor_stats(value) for value in logs)
        transport = old_solver(cost, row, col, **kwargs)
        trace['transport'] = tensor_stats(transport)
        trace['combined_marginal_l1'] = float(((transport.sum(1)-row).abs().sum()
                                              +(transport.sum(0)-col).abs().sum()).detach())
        if not transport.requires_grad:
            raise RuntimeError('live transport invariant failed')
        return transport

    try:
        model.train()
        with (mock.patch.object(model.pcm, 'numerics', 'raw'),
              mock.patch.object(model.pcm, '_sinkhorn', observed_solver)):
            outputs = model(spec['support_images'].to(device), spec['support_masks'].to(device),
                            spec['query_image'].to(device), bank_class_id=spec['class_id']-1,
                            compute_auxiliary=True)
            losses = ablation_loss(outputs, spec['query_mask'].to(device),
                                   pcm_enabled=True, dice_enabled=True)
            if any(not bool(torch.isfinite(value)) for value in losses.values()):
                raise RuntimeError('non-finite native loss')
            record['losses'] = {key: float(value.detach()) for key, value in losses.items()}
            record['metrics'] = diag.foreground_metrics(outputs['logits'].detach(),
                                                        spec['query_mask'].to(device))
            history._assert_native_replay(record['metrics'], expected['metrics'], 'metrics')
            history._assert_native_replay(
                {'ce': record['losses']['segmentation'], 'dice': record['losses']['dice']},
                {'ce': expected['losses']['ce'], 'dice': expected['losses']['dice']}, 'classification')
            phase = 'autograd'
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            gradients = torch.autograd.grad(losses['total'], [p for _, p in named], allow_unused=True)
            phase = 'pre_update_measurement'
            record['gradient_nonfinite_counts'] = {
                label: sum(int((~torch.isfinite(g)).sum()) for (name, _), g in zip(named, gradients)
                           if g is not None and name.startswith(prefix))
                for label, prefix in (('encoder', 'encoder.'), ('pcm_heads', 'pcm.'))}
            measures = {}
            for label, prefix in (('all', ''), ('encoder', 'encoder.'), ('pcm_heads', 'pcm.')):
                selected = [(p, g) for (name, p), g in zip(named, gradients) if name.startswith(prefix)]
                parameter_norm = stable_norm([p for p, _ in selected])
                gradient_norm = stable_norm([g for _, g in selected])
                directions = [g.detach()+WEIGHT_DECAY*p.detach() if g is not None else None
                              for p, g in selected]
                update_norm = LR*stable_norm(directions)
                measures[label] = {'parameter_l2': parameter_norm, 'gradient_l2': gradient_norm,
                    'hypothetical_update_l2': update_norm,
                    'relative_update': update_norm/parameter_norm if parameter_norm else None,
                    'unsafe': update_norm > parameter_norm}
            record['hypothetical_fresh_sgd'] = measures
            record['status'] = ('stopped_unsafe_update' if any(x['unsafe'] for x in measures.values())
                                else 'bounded_checks_passed')
    except torch.OutOfMemoryError:
        raise
    except RuntimeError as error:
        prefixes = ('Sinkhorn transport is non-finite', 'Sinkhorn marginal residual is non-finite',
                    'Sinkhorn failed to converge:', 'Sinkhorn cost is non-finite',
                    'Sinkhorn log marginals are non-finite', 'non-finite native loss',
                    'non-finite gradient or parameter tensor', 'non-finite scaled L2 reduction')
        if not str(error).startswith(prefixes):
            raise
        record.update(status='stopped_numerical_or_forward_failure', phase=phase,
                      error_type=type(error).__name__, error=str(error))
    finally:
        try:
            rng_unchanged = history._value_digest(capture_rng_state()) == rng_hash
            diag.restore_state(model, state)
        finally:
            restore_rng_state(rng)
    checks = {
        'persistent_model_state_unchanged': history._value_digest(model.state_dict()) == before,
        'parameter_versions_unchanged': versions == {n: int(p._version) for n, p in model.named_parameters()},
        'no_parameter_grad_accumulation': all(p.grad is None for p in model.parameters()),
        'training_flags_restored': state['training'] == {n: m.training for n, m in model.named_modules()},
        'global_rng_unchanged_and_restored': rng_unchanged and history._value_digest(capture_rng_state()) == rng_hash,
        'numerics_attribute_restored': model.pcm.numerics == old_mode,
        'solver_attribute_restored': ('_sinkhorn' in vars(model.pcm)) == had_solver and model.pcm._sinkhorn == old_solver,
    }
    if not all(checks.values()):
        raise RuntimeError(f'state invariant failure: {checks}')
    record['checks'] = checks
    return record


def main():
    target = Path(__file__).resolve().parent
    if set(p.name for p in target.iterdir()) != {'run.py'}:
        raise ValueError('requires fresh runner-only output directory')
    if _sha256_file(BASELINE) != BASELINE_SHA:
        raise ValueError('failed raw report pin mismatch')
    baseline = json.loads(BASELINE.read_text())
    if not all(value is True for value in baseline['checks'].values()):
        raise ValueError('failed raw probe did not preserve state')
    if _sha256_file(OLD_RUNNER) != baseline['source_sha256'][str(OLD_RUNNER)]:
        raise ValueError('historical runner changed')
    # Reuse only the immutable norm/stat helpers; never execute its old main/audit.
    old_helpers = runpy.run_path(str(OLD_RUNNER), run_name='archived_common_helpers')
    source_paths = [*diag._core_source_paths(), Path(history.__file__).resolve(),
                    Path(__file__).resolve(), OLD_RUNNER, BASELINE]
    source_shas = diag.hash_paths(source_paths)
    delta = {}
    for path, old_sha in baseline['source_sha256'].items():
        current = source_shas.get(path)
        if path in FIX_PINS:
            if current != FIX_PINS[path]:
                raise ValueError(f'arithmetic fix source pin mismatch: {path}')
            delta[path] = {'before': old_sha, 'after': current}
        elif current != old_sha:
            raise ValueError(f'unapproved source delta: {path}')
    if set(delta) != set(FIX_PINS):
        raise ValueError('arithmetic source delta is incomplete')
    reference_file = ROOT/'diagnostic-history-gradients-20261015-attempt1'/'pmcr_diagnose_history.json'
    if _sha256_file(reference_file) != history.HISTORY_REFERENCE_SHA:
        raise ValueError('native history pin mismatch')
    reference = json.loads(reference_file.read_text())
    spec_file = ROOT/'experiment_spec.json'
    common = history._validate_experiment_spec(json.loads(spec_file.read_text()))
    spec_sha = _sha256_file(spec_file)
    if common != reference['common_config'] or spec_sha != reference['experiment_spec']['sha256']:
        raise ValueError('specification differs from native history')
    checkpoint = ROOT/'cell-101'/'checkpoint-00000000.pt'
    expected_stage = reference['models']['pcm_101']['0']
    if _sha256_file(checkpoint) != expected_stage['checkpoint_sha256']:
        raise ValueError('initial checkpoint pin mismatch')
    manifest = Path(common['processed'])/'manifest.json'
    if _sha256_file(manifest) != common['dataset_manifest_sha256']:
        raise ValueError('dataset manifest pin mismatch')
    volumes = diag._VolumeGuard(ChaosVolumes(common['processed']), diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,))
    _, episodes = diag.build_diagnostic_episodes(volumes, fold=common['fold'],
        novel_class=common['novel_class'], setting=common['setting'], seed=common['seed'])
    specs = diag.freeze_episodes(episodes)
    inputs_sha = diag.sampler_tensors_hash(specs)
    if (inputs_sha != reference['sampler']['tensors_sha256'] or
            [s['fingerprint'] for s in specs] != reference['sampler']['fingerprints']):
        raise ValueError('frozen episode inputs differ')
    if specs[0]['fingerprint'] != baseline['episodes'][0]['fingerprint']:
        raise ValueError('not the failed raw episode')
    device = resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('XPU required; no fallback')
    model, provenance = history._load_history_model(checkpoint, 'pcm_101', 0, common, volumes, device)
    if history._value_digest(model.state_dict()) != expected_stage['persistent_state_sha256']:
        raise ValueError('restored model differs from native history')
    print('log-stable native raw: one frozen episode, zero updates', flush=True)
    record = audit_episode(model, specs[0], device, expected_stage['episodes'][0],
                           old_helpers['stable_norm'], old_helpers['tensor_stats'])
    print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)
    volumes.assert_no_held()
    checks = {
        'exactly_one_forward': True,
        'source_sha256_unchanged': diag.hash_paths(source_paths) == source_shas,
        'baseline_raw_report_unchanged': _sha256_file(BASELINE) == BASELINE_SHA,
        'native_history_unchanged': _sha256_file(reference_file) == history.HISTORY_REFERENCE_SHA,
        'checkpoint_sha256_unchanged': _sha256_file(checkpoint) == expected_stage['checkpoint_sha256'],
        'spec_sha256_unchanged': _sha256_file(spec_file) == spec_sha,
        'manifest_sha256_unchanged': _sha256_file(manifest) == common['dataset_manifest_sha256'],
        'episode_tensors_unchanged': diag.sampler_tensors_hash(specs) == inputs_sha,
        'held_volume_get_absent': not volumes.held_get_calls,
        'all_episode_state_invariants': all(record['checks'].values()),
    }
    if not all(checks.values()):
        raise RuntimeError(f'raw verification invariant failed: {checks}')
    report = {'kind': 'native-raw-logstable-zero-update-diagnostic', 'status': record['status'],
        'scope': {'forwards': 1, 'optimizer_steps': 0, 'bank_updates': 0,
                  'checkpoint_writes': 0, 'held_query_access': False},
        'arithmetic_fix': {'source_delta': delta, 'live_log_softmax_marginals': True,
                          'global_cost_gauge_only': True, 'epsilon': 0.1,
                          'iterations': 100, 'tolerance': 0.001,
                          'original_unshifted_similarity_in_loss': True},
        'baseline_raw_report': {'path': str(BASELINE), 'sha256': BASELINE_SHA},
        'checkpoint': {'path': str(checkpoint), 'sha256': expected_stage['checkpoint_sha256'],
                       'provenance': provenance},
        'source_sha256': source_shas, 'episode_tensors_sha256': inputs_sha,
        'episodes': [record], 'checks': checks,
        'limits': 'Raw remains diagnostic-only. Same chosen marginal function, detached SVD and initialization; no safe-training or causality claim.'}
    with open(target/'pmcr_diagnose_native_raw.json', 'x', encoding='utf-8') as handle:
        handle.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps({'status': report['status'], 'checks': checks,
                      'report_path': str(target/'pmcr_diagnose_native_raw.json')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
