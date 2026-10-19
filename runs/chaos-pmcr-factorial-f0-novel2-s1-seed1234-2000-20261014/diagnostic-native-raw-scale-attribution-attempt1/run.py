"""One-episode observational raw-scale attribution. No parameter updates.

Encoder outputs are cached and detached into differentiable feature leaves.
Gradients below concern those leaves and the nine PCM matrices, NOT encoder
parameters. Live-vs-frozen transport is attribution only, not a training change.
"""
import json
import math
import runpy
from pathlib import Path
from unittest import mock

import torch
from torch.nn import functional as F

from pmcr.reproduction import diagnose as diag
from pmcr.reproduction import diagnose_be as be
from pmcr.reproduction import diagnose_history as history
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.train import _sha256_file, capture_rng_state, resolve_device, restore_rng_state

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT/'diagnostic-native-raw-logstable-attempt1'/'pmcr_diagnose_native_raw.json'
G1_SHA = '22b043d10ec032e4c4f3eaacfd874c7dcd93a6288f7a21c624358bb379a151d1'


def moments(value, norm):
    tensor = value.detach()
    if not bool(torch.isfinite(tensor).all()):
        raise RuntimeError('non-finite observed activation')
    return {'shape': list(tensor.shape), 'mean': float(tensor.mean()),
            'rms': float(tensor.square().mean().sqrt()), 'l2': norm([tensor]),
            'minimum': float(tensor.min()), 'maximum': float(tensor.max())}


def difference_norm(target, parts, indices, norm):
    difference = []
    for i in indices:
        total = None
        for part in parts:
            if part[i] is not None:
                total = part[i] if total is None else total+part[i]
        if target[i] is None:
            difference.append(-total if total is not None else None)
        else:
            difference.append(target[i] if total is None else target[i]-total)
    return norm(difference)


def observe(model, spec, device, expected, g1_episode, norm):
    state = diag.snapshot_state(model)
    before = history._value_digest(model.state_dict())
    rng = capture_rng_state()
    rng_hash = history._value_digest(rng)
    versions = {n: int(p._version) for n, p in model.named_parameters()}
    old_mode = model.pcm.numerics
    old_attributes = {name: name in vars(model.pcm) for name in ('_attention', '_sinkhorn', '_pixel_bases')}
    activation_records, log_inputs = [], {}
    original_attention = model.pcm._attention

    def attention(prototypes, tokens, lin_q, lin_k, lin_v):
        result = original_attention(prototypes, tokens, lin_q, lin_k, lin_v)
        with torch.no_grad():
            q, k, v = lin_q(prototypes.detach()), lin_k(tokens.detach()), lin_v(tokens.detach())
            scores = (q@k.T)/math.sqrt(model.pcm.channels)
            weights = scores.sigmoid()
            constant = (0.5*v.sum(0, keepdim=True)).expand_as(result)
            remainder = result.detach()-constant
            denominator = float(result.detach().square().sum())
            activation_records.append({
                'stage': ('support', 'query', 'joint')[len(activation_records)],
                'prototypes': moments(prototypes, norm), 'tokens': moments(tokens, norm),
                'q': moments(q, norm), 'k': moments(k, norm), 'v': moments(v, norm),
                'scores': moments(scores, norm), 'output': moments(result, norm),
                'sigmoid_below_001': float((weights < .01).float().mean()),
                'sigmoid_above_099': float((weights > .99).float().mean()),
                'constant_half_value_sum': moments(constant, norm),
                'centered_weight_remainder': moments(remainder, norm),
                'constant_signed_projection_on_output': (float((constant*result.detach()).sum())/denominator
                                                          if denominator else None),
            })
        return result

    try:
        if model.crr_enabled:
            raise ValueError('this attribution is the fixed PCM-only control')
        model.train()
        cached = model(spec['support_images'].to(device), spec['support_masks'].to(device),
                       spec['query_image'].to(device), bank_class_id=spec['class_id']-1,
                       compute_auxiliary=False)
        original_logits = cached['logits'].detach()
        support = cached['support_features'].detach().requires_grad_(True)
        query = cached['query_features'].detach().requires_grad_(True)
        del cached  # free the original encoder graph; no encoder gradient is requested below
        mask = spec['support_masks'].to(device)
        foreground = F.interpolate(mask[:, None].to(support.dtype), size=support.shape[-2:],
                                   mode='bilinear', align_corners=False)[:, 0]
        logits = F.interpolate(model.classifier(support, query, foreground, 1-foreground),
                               size=spec['query_mask'].shape[-2:], mode='bilinear', align_corners=False)
        torch.testing.assert_close(logits.detach(), original_logits, atol=1e-5, rtol=1e-5)
        metrics = diag.foreground_metrics(logits.detach(), spec['query_mask'].to(device))
        history._assert_native_replay(metrics, expected['metrics'], 'cached metrics')
        with mock.patch.object(model.pcm, 'numerics', 'raw'):
            with diag._method_capture(model.pcm) as basis, be.capture_live_sinkhorn(model.pcm) as live:
                captured_solver = model.pcm._sinkhorn

                def solver(cost, row, col, **kwargs):
                    log_inputs['row'], log_inputs['col'] = kwargs['log_marginals']
                    return captured_solver(cost, row, col, **kwargs)

                with (mock.patch.object(model.pcm, '_attention', attention),
                      mock.patch.object(model.pcm, '_sinkhorn', solver)):
                    native = model.pcm(support, query, mask)
            if (basis['bases_calls'] != 1 or basis['sinkhorn_calls'] != 1
                    or live['calls'] != 1 or len(activation_records) != 3):
                raise RuntimeError('unexpected PCM replay or attention call count')
            channels = support.shape[1]
            selected = model.pcm._foreground_mask(mask[0], support.shape[-2:])
            fs = support[0].reshape(channels, -1)[:, selected]
            fq = query[0].reshape(channels, -1)
            effective, _ = model.pcm._effective_rank(basis['s'], (fq.shape[1], fs.shape[1]),
                                                      fs.shape[1], fq.shape[1])
            ps = basis['vh'][:effective]@fs.T
            pq = basis['u'][:, :effective].T@fq.T
            reference = ps@pq.T
            mb, transport = 1-live['cost'], live['transport']
            weighted = mb*transport
            components = {'reference': .5*reference.square().sum(),
                          'coupled': .5*weighted.square().sum(),
                          'cross': -(weighted*reference).sum()}
            native_be = .5*native['loss_be']
            torch.testing.assert_close(sum(components.values()), native_be, atol=1e-4, rtol=1e-5)
            history._assert_native_replay(float(native['loss_be'].detach()),
                                          g1_episode['losses']['pcm'], 'raw auxiliary loss')
            losses = ablation_loss({'logits': logits, 'loss_be': native['loss_be']},
                                   spec['query_mask'].to(device), pcm_enabled=True, dice_enabled=True)
            history._assert_native_replay(
                {'ce': float(losses['segmentation'].detach()), 'dice': float(losses['dice'].detach())},
                {'ce': expected['losses']['ce'], 'dice': expected['losses']['dice']}, 'cached classification')
            named = [('cached_support', support), ('cached_query', query),
                     *[('pcm.'+n, p) for n, p in model.pcm.named_parameters()]]
            groups = {'cached_features': ['cached_support', 'cached_query'],
                      'pcm_heads': [n for n, _ in named if n.startswith('pcm.')]}
            groups.update({n: [n] for n, _ in named if n.startswith('pcm.')})
            margins = history._margin_losses(logits, spec['query_mask'].to(device))
            decomposition = be.decomposition_summary(components, native_be, margins, named, groups=groups)
            params = [p for _, p in named]
            g_live = torch.autograd.grad(native_be, params, retain_graph=True, allow_unused=True)
            frozen_loss = .5*(mb*transport.detach()-reference).square().sum()
            transport_loss = .5*(mb.detach()*transport-reference.detach()).square().sum()
            g_frozen = torch.autograd.grad(frozen_loss, params, retain_graph=True, allow_unused=True)
            g_transport = torch.autograd.grad(transport_loss, params, retain_graph=True, allow_unused=True)
            transport_partials = torch.autograd.grad(transport_loss,
                (live['cost'], log_inputs['row'], log_inputs['col']), retain_graph=True, allow_unused=True)
            split = {}
            for name, members in {'all': [n for n, _ in named], **groups}.items():
                indices = [i for i, (n, _) in enumerate(named) if n in members]
                native_norm = norm([g_live[i] for i in indices])
                error = difference_norm(g_live, (g_frozen, g_transport), indices, norm)
                if error > 1e-5+1e-4*native_norm:
                    raise RuntimeError(f'transport derivative chain additivity failed: {name}')
                projection = history._dot(g_transport, g_live, indices)
                split[name] = {'native_be_gradient_l2': native_norm,
                    'frozen_transport_gradient_l2': norm([g_frozen[i] for i in indices]),
                    'transport_only_gradient_l2': norm([g_transport[i] for i in indices]),
                    'transport_signed_projection_on_native': projection/native_norm**2 if native_norm else None,
                    'chain_additivity_l2_error': error,
                    'live_minus_frozen_l2': difference_norm(g_live, (g_frozen,), indices, norm)}
            history._assert_native_replay(split['pcm_heads']['native_be_gradient_l2'],
                g1_episode['hypothetical_fresh_sgd']['pcm_heads']['gradient_l2'], 'cached head gradient', rtol=1e-4)
            # This is last: it frees the retained graph before any BN restoration.
            native_summary = history.gradient_summary(history._native_terms(losses, True), margins,
                                                       named, groups=groups)
            report = {'metrics': metrics, 'weighted_be': float(native_be.detach()),
                'activation_stages': activation_records,
                'feature_moments': {'support': moments(support, norm), 'query': moments(query, norm)},
                'qkv_weight_moments': {n: moments(p, norm) for n, p in model.pcm.named_parameters()},
                'raw_geometry': {'reference': moments(reference, norm), 'mb': moments(mb, norm),
                    'weighted': moments(weighted, norm), 'singular_values': [float(v) for v in basis['s'][:effective]]},
                'decomposition': decomposition, 'transport_split': split,
                'transport_partials_l2': {n: norm([g]) for n, g in zip(('cost', 'log_row', 'log_col'), transport_partials)},
                'native_cached_coordinate_gradients': native_summary,
                'pcm_diagnostics': native['diagnostics']}
    finally:
        try:
            rng_unchanged = history._value_digest(capture_rng_state()) == rng_hash
            diag.restore_state(model, state)
        finally:
            restore_rng_state(rng)
    checks = {'state_unchanged': history._value_digest(model.state_dict()) == before,
        'parameter_versions_unchanged': versions == {n: int(p._version) for n, p in model.named_parameters()},
        'no_parameter_grad_accumulation': all(p.grad is None for p in model.parameters()),
        'training_flags_restored': state['training'] == {n: m.training for n, m in model.named_modules()},
        'rng_unchanged_and_restored': rng_unchanged and history._value_digest(capture_rng_state()) == rng_hash,
        'raw_attribute_restored': model.pcm.numerics == old_mode,
        'hooks_restored': old_attributes == {n: n in vars(model.pcm) for n in old_attributes}}
    if not all(checks.values()):
        raise RuntimeError(f'attribution state invariant failed: {checks}')
    scan = history._scan_report(report)
    if scan['tensors'] or scan['non_finite']:
        raise RuntimeError(f'invalid attribution report: {scan}')
    report['checks'] = checks
    return report


def main():
    target = Path(__file__).resolve().parent
    if set(p.name for p in target.iterdir()) != {'run.py'}:
        raise ValueError('requires fresh runner-only directory')
    if _sha256_file(G1) != G1_SHA:
        raise ValueError('G1 report pin mismatch')
    g1 = json.loads(G1.read_text())
    if g1['status'] != 'stopped_unsafe_update' or not all(v is True for v in g1['checks'].values()):
        raise ValueError('G1 outcome/state is not the verified unsafe baseline')
    for path, sha in g1['source_sha256'].items():
        if _sha256_file(path) != sha:
            raise ValueError(f'source changed since G1: {path}')
    old_runner = ROOT/'diagnostic-native-raw-20261015-attempt1'/'run.py'
    helpers = runpy.run_path(str(old_runner), run_name='archived_norm_helper_only')
    source_paths = [*[Path(p) for p in g1['source_sha256']], Path(be.__file__).resolve(),
                    Path(__file__).resolve(), G1]
    source_shas = diag.hash_paths(source_paths)
    hist_file = ROOT/'diagnostic-history-gradients-20261015-attempt1'/'pmcr_diagnose_history.json'
    if _sha256_file(hist_file) != history.HISTORY_REFERENCE_SHA:
        raise ValueError('native history pin mismatch')
    reference = json.loads(hist_file.read_text())
    common = reference['common_config']
    spec_file = ROOT/'experiment_spec.json'
    spec_sha = _sha256_file(spec_file)
    if (history._validate_experiment_spec(json.loads(spec_file.read_text())) != common
            or spec_sha != reference['experiment_spec']['sha256']):
        raise ValueError('specification mismatch')
    checkpoint = ROOT/'cell-101'/'checkpoint-00000000.pt'
    manifest = Path(common['processed'])/'manifest.json'
    if (_sha256_file(checkpoint) != g1['checkpoint']['sha256']
            or _sha256_file(manifest) != common['dataset_manifest_sha256']):
        raise ValueError('checkpoint/dataset mismatch')
    volumes = diag._VolumeGuard(ChaosVolumes(common['processed']), diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,))
    _, episodes = diag.build_diagnostic_episodes(volumes, fold=common['fold'],
        novel_class=common['novel_class'], setting=common['setting'], seed=common['seed'])
    specs = diag.freeze_episodes(episodes)
    tensor_sha = diag.sampler_tensors_hash(specs)
    if tensor_sha != g1['episode_tensors_sha256'] or specs[0]['fingerprint'] != g1['episodes'][0]['fingerprint']:
        raise ValueError('cached episode mismatch')
    device = resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('XPU required; no fallback')
    model, _ = history._load_history_model(checkpoint, 'pcm_101', 0, common, volumes, device)
    expected_stage = reference['models']['pcm_101']['0']
    if history._value_digest(model.state_dict()) != expected_stage['persistent_state_sha256']:
        raise ValueError('restored model state mismatch')
    print('raw scale attribution: one encoder cache and one native PCM replay; zero updates', flush=True)
    episode = observe(model, specs[0], device, expected_stage['episodes'][0], g1['episodes'][0], helpers['stable_norm'])
    volumes.assert_no_held()
    checks = {'source_unchanged': diag.hash_paths(source_paths) == source_shas,
        'g1_report_unchanged': _sha256_file(G1) == G1_SHA,
        'history_unchanged': _sha256_file(hist_file) == history.HISTORY_REFERENCE_SHA,
        'checkpoint_unchanged': _sha256_file(checkpoint) == g1['checkpoint']['sha256'],
        'manifest_unchanged': _sha256_file(manifest) == common['dataset_manifest_sha256'],
        'spec_unchanged': _sha256_file(spec_file) == spec_sha,
        'episode_inputs_unchanged': diag.sampler_tensors_hash(specs) == tensor_sha,
        'held_get_absent': not volumes.held_get_calls,
        'all_episode_checks': all(episode['checks'].values())}
    if not all(checks.values()):
        raise RuntimeError(f'attribution invariant failed: {checks}')
    report = {'kind': 'raw-cached-feature-scale-attribution',
        'scope': {'encoder_forwards': 1, 'pcm_replays': 1, 'optimizer_steps': 0,
            'bank_updates': 0, 'checkpoint_writes': 0, 'held_query_access': False,
            'gradients': 'cached support/query feature leaves and nine PCM weights, NOT encoder parameters'},
        'limits': ['known-unsafe initialization; observation only',
            'frozen T is an attribution counterfactual, not a training proposal',
            'same chosen marginal function and detached SVD bases', 'no historical causality claim'],
        'g1_reference': {'path': str(G1), 'sha256': G1_SHA}, 'source_sha256': source_shas,
        'episode_fingerprint': specs[0]['fingerprint'], 'episode': episode, 'checks': checks}
    with open(target/'pmcr_diagnose_raw_scale.json', 'x', encoding='utf-8') as handle:
        handle.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps({'checks': checks, 'report_path': str(target/'pmcr_diagnose_raw_scale.json')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
