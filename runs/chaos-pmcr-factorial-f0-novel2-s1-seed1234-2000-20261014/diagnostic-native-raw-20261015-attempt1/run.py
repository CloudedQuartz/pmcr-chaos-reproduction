"""Archived native raw-reference diagnostic. No optimizer or checkpoint writes.

Uses existing production PCM raw branch, live XPU Sinkhorn and its chosen
raw-dot pixel-mean/softmax marginals. SVD bases remain explicitly detached CPU
bases: this is the implemented derivative, not differentiation through SVD.
Stops at the first numerical/invariant failure or hypothetical fresh-SGD
relative group update above one. This threshold is a diagnostic warning, not
proof of inevitable divergence. This artifact does not promote a new recipe.
"""
import json
import math
from pathlib import Path
from unittest import mock

import torch

from pmcr.reproduction import diagnose as diag
from pmcr.reproduction import diagnose_history as history
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.train import (
    _sha256_file,
    capture_rng_state,
    resolve_device,
    restore_rng_state,
)

LR = 0.001
WEIGHT_DECAY = 0.0005
MAX_RELATIVE_UPDATE = 1.0


def stable_norm(tensors):
    values = [tensor.detach() for tensor in tensors if tensor is not None]
    if any(not bool(torch.isfinite(tensor).all()) for tensor in values):
        raise RuntimeError('non-finite gradient or parameter tensor')
    scale = max((float(tensor.abs().max()) for tensor in values if tensor.numel()), default=0.0)
    if scale == 0:
        return 0.0
    norm = scale * math.sqrt(sum(float((tensor / scale).square().sum()) for tensor in values))
    if not math.isfinite(norm):
        raise RuntimeError('non-finite scaled L2 reduction')
    return norm


def tensor_stats(tensor):
    value = tensor.detach()
    finite = bool(torch.isfinite(value).all())
    return {'shape': list(value.shape), 'dtype': str(value.dtype), 'device': str(value.device),
            'finite': finite, 'zero_count': int((value == 0).sum()),
            'min': float(value.min()) if finite else None,
            'max': float(value.max()) if finite else None,
            'sum': float(value.sum()) if finite else None,
            'requires_grad': bool(tensor.requires_grad)}


def audit_episode(model, spec, device, expected=None):
    state = diag.snapshot_state(model)
    before = history._value_digest(model.state_dict())
    rng = capture_rng_state()
    rng_before = history._value_digest(rng)
    versions = {name: int(parameter._version) for name, parameter in model.named_parameters()}
    original_mode = model.pcm.numerics
    original_solver = model.pcm._sinkhorn
    had_solver_attribute = '_sinkhorn' in vars(model.pcm)
    trace = {}
    record = {'fingerprint': spec['fingerprint'], 'class_id': spec['class_id'],
              'provenance': spec['provenance'], 'solver': trace}
    phase = 'forward'

    def observed_solver(cost, row, col):
        trace.update(cost=tensor_stats(cost), row=tensor_stats(row), col=tensor_stats(col))
        if cost.device.type != torch.device(device).type:
            raise RuntimeError('transport input is not on the requested device')
        transport = original_solver(cost, row, col)
        trace['transport'] = tensor_stats(transport)
        trace['combined_marginal_l1'] = float(((transport.sum(1)-row).abs().sum()
                                              + (transport.sum(0)-col).abs().sum()).detach())
        if not transport.requires_grad:
            raise RuntimeError('native transport lost its live gradient dependency')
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
            if expected is not None:
                history._assert_native_replay(record['metrics'], expected['metrics'], 'metrics')
                history._assert_native_replay(
                    {'ce': record['losses']['segmentation'], 'dice': record['losses']['dice']},
                    {'ce': expected['losses']['ce'], 'dice': expected['losses']['dice']}, 'classification')
            phase = 'autograd'
            named = [(name, parameter) for name, parameter in model.named_parameters()
                     if parameter.requires_grad]
            gradients = torch.autograd.grad(losses['total'], [p for _, p in named], allow_unused=True)
            phase = 'pre_update_measurement'
            measures = {}
            for label, prefix in (('all', ''), ('encoder', 'encoder.'), ('pcm_heads', 'pcm.')):
                selected = [(parameter, gradient) for (name, parameter), gradient in zip(named, gradients)
                            if name.startswith(prefix)]
                parameters = [p for p, _ in selected]
                grads = [g for _, g in selected]
                # Fresh SGD, zero momentum history; PyTorch skips parameters with no gradient.
                directions = [g.detach() + WEIGHT_DECAY*p.detach() if g is not None else None
                              for p, g in selected]
                parameter_norm = stable_norm(parameters)
                gradient_norm = stable_norm(grads)
                update_norm = LR * stable_norm(directions)
                measures[label] = {'parameter_l2': parameter_norm, 'gradient_l2': gradient_norm,
                                   'hypothetical_update_l2': update_norm,
                                   'relative_update': update_norm/parameter_norm if parameter_norm else None,
                                   'unsafe': update_norm > MAX_RELATIVE_UPDATE*parameter_norm}
            record['hypothetical_fresh_sgd'] = measures
            record['status'] = ('stopped_unsafe_update' if any(v['unsafe'] for v in measures.values())
                                else 'bounded_checks_passed')
    except torch.OutOfMemoryError:
        raise
    except RuntimeError as error:
        # Only recognized numerical failures are diagnostic outcomes. Replay,
        # device/dependency invariants and unexpected backend errors must abort.
        numerical_prefixes = (
            'Sinkhorn transport is non-finite',
            'Sinkhorn marginal residual is non-finite',
            'Sinkhorn failed to converge:',
            'non-finite native loss',
            'non-finite gradient or parameter tensor',
            'non-finite scaled L2 reduction',
        )
        if not str(error).startswith(numerical_prefixes):
            raise
        record.update(status='stopped_numerical_or_forward_failure', phase=phase,
                      error_type=type(error).__name__, error=str(error))
    finally:
        try:
            rng_unchanged = history._value_digest(capture_rng_state()) == rng_before
            diag.restore_state(model, state)
        finally:
            restore_rng_state(rng)
    checks = {
        'persistent_model_state_unchanged': history._value_digest(model.state_dict()) == before,
        'parameter_versions_unchanged': versions == {n: int(p._version) for n, p in model.named_parameters()},
        'no_parameter_grad_accumulation': all(p.grad is None for p in model.parameters()),
        'training_flags_restored': state['training'] == {n: m.training for n, m in model.named_modules()},
        'global_rng_unchanged_and_restored': rng_unchanged and history._value_digest(capture_rng_state()) == rng_before,
        'numerics_attribute_restored': model.pcm.numerics == original_mode,
        'solver_attribute_restored': ('_sinkhorn' in vars(model.pcm)) == had_solver_attribute
                                     and model.pcm._sinkhorn == original_solver,
    }
    if not all(checks.values()):
        raise RuntimeError(f'state invariant failure: {checks}')
    record['checks'] = checks
    return record


def main():
    target = Path(__file__).resolve().parent
    if set(p.name for p in target.iterdir()) != {'run.py'}:
        raise ValueError('raw diagnostic requires the fresh runner-only output directory')
    root = target.parent
    spec_file = root/'experiment_spec.json'
    reference_file = root/'diagnostic-history-gradients-20261015-attempt1'/'pmcr_diagnose_history.json'
    reference_sha = _sha256_file(reference_file)
    if reference_sha != history.HISTORY_REFERENCE_SHA:
        raise ValueError('native history reference pin mismatch')
    reference = json.loads(reference_file.read_text())
    common = history._validate_experiment_spec(json.loads(spec_file.read_text()))
    spec_sha = _sha256_file(spec_file)
    if common != reference['common_config'] or spec_sha != reference['experiment_spec']['sha256']:
        raise ValueError('experiment specification differs from native history')
    if not all(value is True for value in reference['checks'].values()):
        raise ValueError('native history reference did not pass all checks')
    checkpoint = root/'cell-101'/'checkpoint-00000000.pt'
    checkpoint_sha = _sha256_file(checkpoint)
    expected_stage = reference['models']['pcm_101']['0']
    if checkpoint_sha != expected_stage['checkpoint_sha256']:
        raise ValueError('initial checkpoint pin mismatch')
    source_paths = [*diag._core_source_paths(), Path(history.__file__).resolve(), Path(__file__).resolve()]
    source_shas = diag.hash_paths(source_paths)
    for path, sha in reference['runtime_source_sha256'].items():
        if Path(path).name not in ('diagnose.py', 'diagnose_history.py') and source_shas.get(path) != sha:
            raise ValueError(f'production source changed: {path}')
    manifest = Path(common['processed'])/'manifest.json'
    manifest_sha = _sha256_file(manifest)
    if manifest_sha != common['dataset_manifest_sha256']:
        raise ValueError('dataset manifest differs from specification')
    volumes = diag._VolumeGuard(ChaosVolumes(common['processed']),
                               diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,))
    _, episodes = diag.build_diagnostic_episodes(volumes, fold=common['fold'],
        novel_class=common['novel_class'], setting=common['setting'], seed=common['seed'])
    specs = diag.freeze_episodes(episodes)
    inputs_sha = diag.sampler_tensors_hash(specs)
    if (inputs_sha != reference['sampler']['tensors_sha256'] or
            [s['fingerprint'] for s in specs] != reference['sampler']['fingerprints']):
        raise ValueError('fixed diagnostic episodes differ from native history')
    device = resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('XPU required; no fallback')
    model, provenance = history._load_history_model(checkpoint, 'pcm_101', 0, common, volumes, device)
    if history._value_digest(model.state_dict()) != expected_stage['persistent_state_sha256']:
        raise ValueError('restored checkpoint state differs from native history')
    records = []
    for index, spec in enumerate(specs):
        print(f'native raw episode {index+1}/6: start', flush=True)
        record = audit_episode(model, spec, device, expected_stage['episodes'][index])
        records.append(record)
        print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)
        if record['status'] != 'bounded_checks_passed':
            break
    volumes.assert_no_held()
    checks = {
        'one_to_six_forwards': 1 <= len(records) <= 6,
        'stopped_at_first_failed_episode': all(r['status']=='bounded_checks_passed' for r in records[:-1]),
        'checkpoint_sha256_unchanged': _sha256_file(checkpoint)==checkpoint_sha,
        'reference_sha256_unchanged': _sha256_file(reference_file)==reference_sha,
        'spec_sha256_unchanged': _sha256_file(spec_file)==spec_sha,
        'source_sha256_unchanged': diag.hash_paths(source_paths)==source_shas,
        'manifest_sha256_unchanged': _sha256_file(manifest)==manifest_sha,
        'episode_tensors_unchanged': diag.sampler_tensors_hash(specs)==inputs_sha,
        'held_volume_get_absent': not volumes.held_get_calls,
        'all_episode_state_invariants': all(all(r['checks'].values()) for r in records),
    }
    if not all(checks.values()):
        raise RuntimeError(f'raw diagnostic invariant failed: {checks}')
    report = {
        'kind': 'native-raw-reference-zero-update-diagnostic',
        'status': records[-1]['status'], 'scope': {'max_forwards': 6, 'forwards': len(records),
            'optimizer_steps': 0, 'bank_updates': 0, 'checkpoint_writes': 0, 'held_query_access': False},
        'recipe': {'pcm_numerics': 'raw', 'original_saved_numerics': 'rms_cosine',
            'bn': 'training batch statistics, buffers restored after autograd',
            'transport': 'native live XPU log-Sinkhorn; raw-dot pixel-mean softmax marginals',
            'svd': 'native explicit detached CPU bases', 'lr': LR, 'weight_decay': WEIGHT_DECAY,
            'max_relative_update': MAX_RELATIVE_UPDATE,
            'limits': 'Chosen marginals and detached bases remain reconstruction conventions; no convergence or causality claim'},
        'checkpoint': {'path': str(checkpoint), 'sha256': checkpoint_sha, 'provenance': provenance},
        'native_history_reference': {'path': str(reference_file), 'sha256': reference_sha},
        'experiment_spec_sha256': spec_sha, 'manifest_sha256': manifest_sha,
        'source_sha256': source_shas, 'episode_tensors_sha256': inputs_sha,
        'episodes': records, 'checks': checks,
    }
    with open(target/'pmcr_diagnose_native_raw.json', 'x', encoding='utf-8') as handle:
        handle.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps({'status': report['status'], 'forwards': len(records), 'checks': checks,
                      'report_path': str(target/'pmcr_diagnose_native_raw.json')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
