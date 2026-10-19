"""Single predeclared counterfactual, never a production recipe or training job.

Only three initial value matrices and the unspecified marginal N differ.
Raw attention sums, MB/reference dots, encoder and losses remain native. The
native raw-marginal diagnostic is intentionally omitted: this wrapper substitutes
N at the solver boundary and records the actual substituted marginals instead.
"""
import json
import math
import runpy
from pathlib import Path
from unittest import mock

import torch
from torch.nn import functional as F

from pmcr.reproduction import diagnose as diag
from pmcr.reproduction import diagnose_history as history
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.pcm import RealPCM
from pmcr.reproduction.train import _sha256_file, capture_rng_state, resolve_device, restore_rng_state

ROOT = Path(__file__).resolve().parent.parent
SPEC_SHA = '6a9d10d41680f48c58383d58707dcddb257b3cca174385ad4c0a48fe6a725db4'
G1_SHA = '22b043d10ec032e4c4f3eaacfd874c7dcd93a6288f7a21c624358bb379a151d1'
G2_SHA = 'd54b50beb96dbb12e7e1b376fef8e5da4e02e4d450006bd68a2a229a322afbdb'
OLD_RUNNER = ROOT/'diagnostic-raw-conditioning-candidate1'/'run.py'
OLD_RUNNER_SHA = '030b247ee361c99b44ab26d4ecd00ab826e340ac182418b36c0783836ba99f8c'
LR, WEIGHT_DECAY, UPDATE_LIMIT = .001, .0005, .1


def initialize_values(model, grid_tokens, joint_tokens):
    """Change only the declared ephemeral initial weights, before audit snapshots."""
    scales = {'pcm.v_support.weight': 1/math.sqrt(grid_tokens),
              'pcm.v_query.weight': 1/math.sqrt(grid_tokens),
              'pcm.v_joint.weight': 1/math.sqrt(joint_tokens)}
    before = history._value_digest({n: v for n, v in model.state_dict().items() if n not in scales})
    params = dict(model.named_parameters())
    originals = {n: params[n].detach().clone() for n in scales}
    with torch.no_grad():
        for name, scale in scales.items():
            params[name].mul_(scale)
    if before != history._value_digest({n: v for n, v in model.state_dict().items() if n not in scales}):
        raise RuntimeError('initialization changed an undeclared state entry')
    if not all(torch.equal(params[n].detach(), originals[n]*scale) for n, scale in scales.items()):
        raise RuntimeError('initialization does not match frozen value scales')
    return {'multipliers': scales, 'other_state_unchanged': True,
            'post_initialization_state_sha256': history._value_digest(model.state_dict())}


def validate_trainability(model) -> dict:
    """Enforce the PCM-only trainability contract without touching parameters."""
    if not model.pcm_enabled:
        raise ValueError(f'requires PCM enabled: pcm_enabled={model.pcm_enabled!r}')
    if model.crr_enabled:
        raise ValueError(f'requires CRR disabled: crr_enabled={model.crr_enabled!r}')
    named = list(model.named_parameters())
    prefixes = ('encoder.', 'classifier.', 'pcm.', 'crr.')
    unknown = [n for n, _ in named if not n.startswith(prefixes)]
    if unknown:
        raise ValueError(f'parameters outside known prefixes: {sorted(unknown)!r}')
    crr = [(n, p) for n, p in named if n.startswith('crr.')]
    non_crr = [(n, p) for n, p in named if not n.startswith('crr.')]
    if not crr or not non_crr:
        raise ValueError(f'requires both CRR and non-CRR parameter sets: crr={len(crr)} non_crr={len(non_crr)}')
    encoder = [(n, p) for n, p in non_crr if n.startswith('encoder.')]
    pcm = [(n, p) for n, p in non_crr if n.startswith('pcm.')]
    if not encoder or not pcm:
        raise ValueError(f'requires non-empty encoder and PCM sets: encoder={len(encoder)} pcm={len(pcm)}')
    frozen = [n for n, p in non_crr if not p.requires_grad]
    if frozen:
        raise ValueError(f'non-CRR parameters must all be trainable, frozen: {sorted(frozen)!r}')
    trainable_crr = [n for n, p in crr if p.requires_grad]
    if trainable_crr:
        raise ValueError(f'disabled CRR parameters must all be frozen, trainable: {sorted(trainable_crr)!r}')
    non_bias_pcm = [(n, p) for n, p in pcm if not n.endswith('.bias')]
    if len(non_bias_pcm) != 9:
        raise ValueError(f'requires nine non-bias PCM matrices, got {len(non_bias_pcm)}: '
                         f'{[n for n, _ in non_bias_pcm]!r}')
    return {'pcm_enabled': bool(model.pcm_enabled), 'crr_enabled': bool(model.crr_enabled),
            'named_parameters': len(named), 'non_crr_parameters': len(non_crr), 'crr_parameters': len(crr),
            'encoder_parameters': len(encoder), 'pcm_parameters': len(pcm),
            'pcm_non_bias_parameters': len(non_bias_pcm),
            'crr_frozen_names': sorted(n for n, _ in crr)}


def audit_episode(model, spec, device, expected, norm, stats, expected_pixels):
    """Full encoder-parameter gradients, with no optimizer or bank update."""
    state = diag.snapshot_state(model)
    before = history._value_digest(model.state_dict())
    rng = capture_rng_state()
    rng_sha = history._value_digest(rng)
    versions = {n: int(p._version) for n, p in model.named_parameters()}
    names = ('forward', '_sinkhorn', '_pixel_bases')
    old_attrs = {n: n in vars(model.pcm) for n in names}
    old_methods = {n: getattr(model.pcm, n) for n in names}
    old_mode = model.pcm.numerics
    inputs, trace = {}, {}
    gates: dict[str, bool | None] = {'finite_losses_and_gradients': None, 'all_nine_head_gradients_nonzero': None,
             'positive_marginals': None, 'transport_not_one_cell': None,
             'transport_residual': None, 'predicted_update': None,
             'classification_replay': None, 'foreground_direction': None}
    record = {'fingerprint': spec['fingerprint'], 'class_id': spec['class_id'],
              'provenance': spec['provenance'], 'solver': trace, 'gates': gates,
              'native_raw_marginal_diagnostics': 'omitted: actual N is substituted and reported here'}
    phase = 'forward'

    def forward(support, query, mask):
        inputs.update(support=support, query=query, mask=mask)
        return old_methods['forward'](support, query, mask)

    try:
        record['trainability_contract'] = validate_trainability(model)
        model.train()
        with mock.patch.object(model.pcm, 'numerics', 'raw'), diag._method_capture(model.pcm) as basis:
            native_solver = model.pcm._sinkhorn

            def cosine_solver(cost, unused_row, unused_col, **unused_kwargs):
                support, query, mask = inputs['support'], inputs['query'], inputs['mask']
                channels, height, width = support.shape[1:]
                if support.shape[0] != 1 or height*width != expected_pixels:
                    raise RuntimeError('unexpected counterfactual episode shape')
                selected = model.pcm._foreground_mask(mask[0], (height, width))
                fs = support[0].reshape(channels, -1)[:, selected]
                fq = query[0].reshape(channels, -1)
                effective, _ = model.pcm._effective_rank(basis['s'], (fq.shape[1], fs.shape[1]),
                                                        fs.shape[1], fq.shape[1])
                ps = basis['vh'][:effective]@fs.T
                pq = basis['u'][:, :effective].T@fq.T
                log_row = F.log_softmax((F.normalize(ps, dim=1, eps=1e-6)
                    @ F.normalize(fs.T, dim=1, eps=1e-6).T).mean(1), dim=0)
                log_col = F.log_softmax((F.normalize(pq, dim=1, eps=1e-6)
                    @ F.normalize(fq.T, dim=1, eps=1e-6).T).mean(1), dim=0)
                row, col = log_row.exp(), log_col.exp()
                if cost.device.type != torch.device(device).type:
                    raise RuntimeError('transport device invariant failed')
                if not all(t.requires_grad for t in (cost, log_row, log_col)):
                    raise RuntimeError('counterfactual detached a live input')
                trace.update(cost=stats(cost), row=stats(row), col=stats(col),
                             log_row=stats(log_row), log_col=stats(log_col))
                transport = native_solver(cost, row, col, log_marginals=(log_row, log_col))
                if not transport.requires_grad:
                    raise RuntimeError('counterfactual detached transport')
                residual = float(((transport.sum(1)-row).abs().sum()
                                  +(transport.sum(0)-col).abs().sum()).detach())
                trace.update(transport=stats(transport), combined_marginal_l1=residual)
                gates['positive_marginals'] = bool((row > 0).all() and (col > 0).all())
                gates['transport_not_one_cell'] = bool(transport.detach().max() < .5)
                gates['transport_residual'] = residual <= .001
                return transport

            with (mock.patch.object(model.pcm, 'forward', forward),
                  mock.patch.object(model.pcm, '_sinkhorn', cosine_solver)):
                outputs = model(spec['support_images'].to(device), spec['support_masks'].to(device),
                                spec['query_image'].to(device), bank_class_id=spec['class_id']-1,
                                compute_auxiliary=True)
            if basis['bases_calls'] != 1 or basis['sinkhorn_calls'] != 1:
                raise RuntimeError('unexpected native PCM call count')
            losses = ablation_loss(outputs, spec['query_mask'].to(device),
                                   pcm_enabled=True, dice_enabled=True)
            if any(not bool(torch.isfinite(v)) for v in losses.values()):
                raise RuntimeError('non-finite native loss')
            record['losses'] = {n: float(v.detach()) for n, v in losses.items()}
            record['metrics'] = diag.foreground_metrics(outputs['logits'].detach(), spec['query_mask'].to(device))
            history._assert_native_replay(record['metrics'], expected['metrics'], 'metrics')
            history._assert_native_replay(
                {'ce': record['losses']['segmentation'], 'dice': record['losses']['dice']},
                {'ce': expected['losses']['ce'], 'dice': expected['losses']['dice']}, 'classification')
            gates['classification_replay'] = True
            phase = 'autograd'
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            params = [p for _, p in named]
            gradients = torch.autograd.grad(losses['total'], params, retain_graph=True, allow_unused=True)
            norm(gradients)  # strict finite check, including all encoder parameters
            gates['finite_losses_and_gradients'] = True
            indices = {'all': list(range(len(named))),
                       'encoder': [i for i, (n, _) in enumerate(named) if n.startswith('encoder.')],
                       'pcm_heads': [i for i, (n, _) in enumerate(named) if n.startswith('pcm.')]}
            heads = indices['pcm_heads']
            if len(heads) != 9:
                raise RuntimeError('expected all nine dense projection matrices')
            indices.update({named[i][0]: [i] for i in heads})
            gates['all_nine_head_gradients_nonzero'] = all(norm([gradients[i]]) > 0 for i in heads)
            phase = 'pre_update_measurement'
            measures = {}
            for label, group in indices.items():
                pnorm = norm([params[i] for i in group])
                gnorm = norm([gradients[i] for i in group])
                unorm = LR*norm([gradients[i].detach()+WEIGHT_DECAY*params[i].detach()
                                 if gradients[i] is not None else None for i in group])
                measures[label] = {'parameter_l2': pnorm, 'gradient_l2': gnorm,
                    'hypothetical_update_l2': unorm, 'relative_update': unorm/pnorm if pnorm else None,
                    'passed': pnorm > 0 and unorm <= UPDATE_LIMIT*pnorm}
            record['hypothetical_fresh_sgd'] = measures
            gates['predicted_update'] = all(v['passed'] for v in measures.values())
            if all(value is True for key, value in gates.items() if key != 'foreground_direction'):
                phase = 'foreground_direction'
                foreground = history._margin_losses(outputs['logits'], spec['query_mask'].to(device))['foreground']
                if foreground is None:
                    raise ValueError('positive episode has no foreground margin')
                g_seg = torch.autograd.grad(losses['segmentation']+losses['dice'], params,
                                            retain_graph=True, allow_unused=True)
                g_margin = torch.autograd.grad(foreground, params, allow_unused=True)
                seg_direction = -history._dot(g_margin, g_seg, indices['all'])
                total_direction = -history._dot(g_margin, gradients, indices['all'])
                record['foreground_direction'] = {'segmentation': seg_direction, 'total': total_direction,
                    'meaning': 'local implemented negative-loss-gradient direction, no momentum/decay trajectory claim'}
                gates['foreground_direction'] = seg_direction <= 0 or total_direction >= 0
            record['status'] = ('candidate_gates_passed' if all(v is True for v in gates.values())
                                else 'stopped_failed_gate')
    except torch.OutOfMemoryError:
        raise
    except RuntimeError as error:
        prefixes = ('Sinkhorn transport is non-finite', 'Sinkhorn marginal residual is non-finite',
                    'Sinkhorn failed to converge:', 'Sinkhorn cost is non-finite',
                    'Sinkhorn log marginals are non-finite', 'non-finite native loss',
                    'non-finite gradient or parameter tensor', 'non-finite scaled L2 reduction',
                    'non-finite gradient reduction')
        if not str(error).startswith(prefixes):
            raise
        record.update(status='stopped_numerical_failure', phase=phase,
                      error_type=type(error).__name__, error=str(error))
        gates['finite_losses_and_gradients'] = False
    finally:
        inputs.clear()
        try:
            rng_unchanged = history._value_digest(capture_rng_state()) == rng_sha
            diag.restore_state(model, state)
        finally:
            restore_rng_state(rng)
    checks = {'post_initialization_state_unchanged': history._value_digest(model.state_dict()) == before,
        'parameter_versions_unchanged': versions == {n: int(p._version) for n, p in model.named_parameters()},
        'no_grad_accumulation': all(p.grad is None for p in model.parameters()),
        'training_flags_restored': state['training'] == {n: m.training for n, m in model.named_modules()},
        'rng_unchanged_and_restored': rng_unchanged and history._value_digest(capture_rng_state()) == rng_sha,
        'numerics_restored': model.pcm.numerics == old_mode,
        'methods_restored': old_attrs == {n: n in vars(model.pcm) for n in names}
                            and all(getattr(model.pcm, n) == old_methods[n] for n in names)}
    if not all(checks.values()):
        raise RuntimeError(f'counterfactual state invariant failed: {checks}')
    scan = history._scan_report(record)
    if scan['tensors'] or scan['non_finite']:
        raise RuntimeError(f'invalid counterfactual report: {scan}')
    record['checks'] = checks
    return record


def run_episodes(model, specs, expected, device, norm, stats, expected_pixels):
    records = []
    for spec, reference in zip(specs, expected):
        record = audit_episode(model, spec, device, reference, norm, stats, expected_pixels)
        records.append(record)
        print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)
        if record['status'] != 'candidate_gates_passed':
            break
    return records


def main():
    target = Path(__file__).resolve().parent
    spec_path = target/'candidate_spec.json'
    if set(p.name for p in target.iterdir()) != {'run.py', 'candidate_spec.json'}:
        raise ValueError('requires fresh specification-and-runner-only directory')
    if _sha256_file(spec_path) != SPEC_SHA:
        raise ValueError('frozen candidate specification changed')
    if _sha256_file(OLD_RUNNER) != OLD_RUNNER_SHA:
        raise ValueError('original pre-correction runner changed')
    policy = json.loads(spec_path.read_text())
    reports = []
    for name, sha in (('diagnostic-native-raw-logstable-attempt1', G1_SHA),
                      ('diagnostic-native-raw-scale-attribution-attempt1', G2_SHA)):
        filename = 'pmcr_diagnose_native_raw.json' if 'logstable' in name else 'pmcr_diagnose_raw_scale.json'
        path = ROOT/name/filename
        if _sha256_file(path) != sha:
            raise ValueError(f'native reference pin mismatch: {name}')
        report = json.loads(path.read_text())
        if not all(v is True for v in report['checks'].values()):
            raise ValueError('reference did not preserve invariants')
        for source, pin in report['source_sha256'].items():
            if _sha256_file(source) != pin:
                raise ValueError(f'native reference source changed: {source}')
        reports.append((path, report))
    sources = [*[Path(p) for _, report in reports for p in report['source_sha256']],
               *[p for p, _ in reports], spec_path, Path(__file__).resolve(), OLD_RUNNER]
    source_shas = diag.hash_paths(sources)
    history_path = ROOT/'diagnostic-history-gradients-20261015-attempt1'/'pmcr_diagnose_history.json'
    if _sha256_file(history_path) != history.HISTORY_REFERENCE_SHA:
        raise ValueError('native history changed')
    reference = json.loads(history_path.read_text())
    common = reference['common_config']
    experiment = ROOT/'experiment_spec.json'
    if (history._validate_experiment_spec(json.loads(experiment.read_text())) != common
            or _sha256_file(experiment) != reference['experiment_spec']['sha256']):
        raise ValueError('original experiment differs')
    checkpoint = ROOT/'cell-101'/'checkpoint-00000000.pt'
    stage = reference['models']['pcm_101']['0']
    manifest = Path(common['processed'])/'manifest.json'
    if (_sha256_file(checkpoint) != stage['checkpoint_sha256']
            or _sha256_file(manifest) != common['dataset_manifest_sha256']):
        raise ValueError('checkpoint or dataset differs')
    volumes = diag._VolumeGuard(ChaosVolumes(common['processed']), diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,))
    _, episodes = diag.build_diagnostic_episodes(volumes, fold=common['fold'], novel_class=common['novel_class'],
                                                setting=common['setting'], seed=common['seed'])
    specs = diag.freeze_episodes(episodes)
    input_sha = diag.sampler_tensors_hash(specs)
    if (len(specs) != 6 or input_sha != reference['sampler']['tensors_sha256']
            or [s['fingerprint'] for s in specs] != reference['sampler']['fingerprints']):
        raise ValueError('fixed six-episode stream differs')
    device = resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('XPU required; no fallback')
    model, _ = history._load_history_model(checkpoint, 'pcm_101', 0, common, volumes, device)
    if history._value_digest(model.state_dict()) != stage['persistent_state_sha256']:
        raise ValueError('pre-initialization model differs from pinned checkpoint')
    if not isinstance(model.pcm, RealPCM) or model.pcm.channels != 256 or model.pcm.prototypes != 16:
        raise ValueError('unexpected architecture')
    initialization = initialize_values(model, 1024, 32)
    helpers = runpy.run_path(str(ROOT/'diagnostic-native-raw-20261015-attempt1'/'run.py'),
                             run_name='immutable_norm_helpers_only')
    print('one predeclared counterfactual; max six episodes, first failure stops; zero updates', flush=True)
    records = run_episodes(model, specs, stage['episodes'], device,
                           helpers['stable_norm'], helpers['tensor_stats'], 1024)
    volumes.assert_no_held()
    checks = {'source_and_policy_unchanged': diag.hash_paths(sources) == source_shas,
        'history_unchanged': _sha256_file(history_path) == history.HISTORY_REFERENCE_SHA,
        'checkpoint_unchanged': _sha256_file(checkpoint) == stage['checkpoint_sha256'],
        'manifest_unchanged': _sha256_file(manifest) == common['dataset_manifest_sha256'],
        'experiment_unchanged': _sha256_file(experiment) == reference['experiment_spec']['sha256'],
        'inputs_unchanged': diag.sampler_tensors_hash(specs) == input_sha,
        'held_get_absent': not volumes.held_get_calls,
        'post_initialization_state_unchanged': history._value_digest(model.state_dict()) == initialization['post_initialization_state_sha256'],
        'all_episode_invariants': all(all(r['checks'].values()) for r in records),
        'first_failure_stopped': all(r['status'] == 'candidate_gates_passed' for r in records[:-1])}
    if not all(checks.values()):
        raise RuntimeError(f'counterfactual completion invariant failed: {checks}')
    passed = len(records) == 6 and all(r['status'] == 'candidate_gates_passed' for r in records)
    output = {'kind': 'single-counterfactual-conditioning-study',
        'status': 'candidate_gates_passed' if passed else records[-1]['status'],
        'scope': {'forwards': len(records), 'optimizer_steps': 0, 'bank_updates': 0,
                  'checkpoint_writes': 0, 'held_query_access': False, 'gradients': 'full native encoder and PCM parameters'},
        'candidate_spec': policy, 'initialization': initialization, 'source_sha256': source_shas,
        'harness_correction': {'old_runner_path': str(OLD_RUNNER), 'old_runner_sha256': OLD_RUNNER_SHA,
            'reason': 'disabled CRR frozen by design; original incorrect assertion stopped before any audited forward; numerical candidate unchanged'},
        'episodes': records, 'checks': checks,
        'limits': 'Not author initialization, not a production recipe, no training approval or convergence claim. No follow-on candidate.'}
    with open(target/'pmcr_conditioning_candidate.json', 'x', encoding='utf-8') as handle:
        handle.write(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps({'status': output['status'], 'checks': checks,
                      'report_path': str(target/'pmcr_conditioning_candidate.json')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
