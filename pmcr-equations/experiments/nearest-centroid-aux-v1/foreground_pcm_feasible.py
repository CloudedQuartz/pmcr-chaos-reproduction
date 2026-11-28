"""Fresh 400-step matched CHAOS comparison with prospective mask preflight.

The four arms are independent runs selected by ``--arm``.  Every run reuses the
step-1000 GT checkpoint, original ALP inference, development cohort, optimizer,
RNG and schedule.  The PCM head is initialized exactly as in the historical
foreground ladder and is trained only by the two transport arms, with the same
25% primary-parameter gradient matching.

Episode selection is frozen prospectively: the first 400 manifest-order
nondevelopment episodes whose archive masks satisfy the original 32x32
projection prerequisites are bound in the plan.  Excluded candidates and their
reasons are recorded in the plan before execution.  Execution never skips or
repairs an episode.

CLI example::

    python foreground_pcm_feasible.py --plan foreground-pcm-feasible-plan-v1.json --freeze
    python foreground_pcm_feasible.py --plan foreground-pcm-feasible-plan-v1.json \
        --plan-digest <digest printed by --freeze> --arm transport \
        --output foreground-pcm-feasible-transport-v1.json

The plan file and each result file are created exclusively and are never
overwritten.
"""

import argparse
import copy
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from long_auxiliary_pilot import UPDATES
from long_auxiliary_pilot import frozen_plan as auxiliary_plan
from one_step import HERE, PLAN_SHA, ROOT, V1, load
from pilot import DEVELOPMENT
from support_mix import MANIFEST, MANIFEST_SHA

ARMS = ('primary', 'foreground_ce', 'transport', 'transport_sham')
RANK = 16
FEATURE_HW = 32
AUX_GRADIENT_RATIO = 0.25
CHECKPOINT_STATE_SHA = '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'
EPISODE_FIELDS = ('index', 'sha256', 'class_id', 'support_patient', 'query_patient')


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def projected_prerequisites(mask, target, size):
    """Apply the historical support/query projection and return its gate.

    This is the same operation used by the training step: support is projected
    bilinearly and thresholded at 0.5, while query labels are projected with
    nearest-neighbour sampling.  No repair or fallback is applied.
    """
    from torch.nn.functional import interpolate

    support_fg = interpolate(mask[:, None].float(), size=tuple(size), mode='bilinear').flatten() > 0.5
    query_fg = interpolate(target[:, None].float(), size=tuple(size), mode='nearest').flatten().bool()
    reasons = []
    if not bool(support_fg.any()):
        reasons.append('support_foreground_empty')
    if not bool(query_fg.any()) or bool(query_fg.all()):
        reasons.append('query_not_mixed')
    return support_fg, query_fg, reasons


def training_protocol(probe):
    telemetry = json.loads(probe.TELEMETRY.read_text())
    protocol = dict(telemetry['paired_plan']['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    if int(protocol['feature_hw']) != FEATURE_HW:
        raise ValueError(f'original projection is {FEATURE_HW}x{FEATURE_HW}; protocol feature_hw differs')
    return protocol


def describe(rows):
    return [{key: row[key] for key in EPISODE_FIELDS} for row in rows]


def select_updates(probe, protocol):
    """Freeze the accepted update stream and every rejected candidate reason."""
    sys.path[:0] = [str(ROOT), str(V1), str(HERE)]
    training = load('foreground_pcm_feasible_preflight_training', probe.PAIR / 'training.py')
    feature_hw = int(protocol['feature_hw'])
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest['episode_records']
    patients = lambda row: {row['support_patient'], row['query_patient']}
    updates, excluded, scanned = [], [], 0
    for row in rows:
        if patients(row) & DEVELOPMENT:
            continue
        scanned += 1
        binding = dict(row, resolved_path=str(MANIFEST.parent / row['path']))
        _, _, mask, target = training.load_episode_tensors(binding, 'cpu')
        support_fg, query_fg, reasons = projected_prerequisites(mask, target, (feature_hw, feature_hw))
        if reasons:
            excluded.append({
                **{key: row[key] for key in EPISODE_FIELDS},
                'path': row['path'],
                'bytes': int(row['bytes']),
                'reasons': reasons,
                'support_foreground_pixels': int(support_fg.sum()),
                'query_foreground_pixels': int(query_fg.sum()),
                'query_pixels': int(query_fg.numel()),
            })
            continue
        updates.append(row)
        if len(updates) == UPDATES:
            break
    if len(updates) != UPDATES:
        raise ValueError(f'manifest supplies only {len(updates)} qualifying nondevelopment episodes')
    return updates, excluded, scanned


def sources(probe):
    own = Path(__file__).resolve()
    ablation = HERE / 'foreground_pcm_ablation.py'
    return {
        **auxiliary_plan(probe)['sources'],
        str(ablation.relative_to(ROOT)): probe.sha(ablation),
        str(own.relative_to(ROOT)): probe.sha(own),
    }


def frozen_plan(probe):
    sys.path[:0] = [str(ROOT), str(V1), str(HERE)]
    protocol = training_protocol(probe)
    manifest = json.loads(MANIFEST.read_text())
    if not DEVELOPMENT < set(manifest['split']['train_ids']):
        raise ValueError('development patients outside old training split')
    rows = manifest['episode_records']
    patients = lambda row: {row['support_patient'], row['query_patient']}
    dev = sorted([row for cls in (1, 3, 4) for row in [r for r in rows if patients(r) <= DEVELOPMENT and r['class_id'] == cls][:4]],
                 key=lambda row: row['index'])
    if len(dev) != 12:
        raise ValueError('manifest does not meet the fixed development cohort')
    updates, excluded, scanned = select_updates(probe, protocol)
    plan = {
        'schema': 'pmcr-foreground-pcm-feasible-plan-v1',
        'arms': list(ARMS),
        'updates': describe(updates),
        'development': describe(dev),
        'excluded': excluded,
        'selection': {
            'policy': 'first 400 manifest-order nondevelopment episodes passing both frozen projection gates',
            'scanned_nondevelopment': scanned,
            'accepted': len(updates),
            'excluded': len(excluded),
            'stopped_at_index': int(updates[-1]['index']),
        },
        'projection': {
            'feature_hw': int(protocol['feature_hw']),
            'support': 'bilinear align_corners=False then > 0.5',
            'query': 'nearest',
            'prerequisites': ['support_foreground_nonempty', 'query_labels_mixed'],
            'preflight': 'actual archive tensors loaded on CPU and projected with the same operations as training',
        },
        'sources': sources(probe),
        'checkpoint_sha256': probe.CHECKPOINT_SHA,
        'manifest_sha256': MANIFEST_SHA,
        'protocol_sha256': PLAN_SHA,
        'aux_gradient_ratio': AUX_GRADIENT_RATIO,
        'rank': RANK,
        'foreground_policy': 'raw paired SVD; detached query foreground shares; live cosine; detached CPU64 cosine-cost Sinkhorn plan; original sigmoid attention',
        'sham_policy': 'cyclic target shift; report unchanged controls on rank-one or identical targets',
        'seed_policy': 'restore checkpoint RNG, optimizer, scheduler for each arm; factory seed 1234',
        'endpoint': 'fixed update 400; development-only 2D Dice, CE/C, TP/FN/FP and signed ALP margins on starting ALP error groups',
        'failure_policy': 'stop each independent arm at first failed gate; record the failed gate and completed prefix; no skipping, repair or retry',
        'arm_policies': {
            'primary': 'CE/C only; no PCM head update',
            'foreground_ce': 'CE/C plus 25% gradient-matched foreground-only CE',
            'transport': 'CE/C plus 25% gradient-matched foreground PCM transport',
            'transport_sham': 'CE/C plus 25% gradient-matched foreground PCM transport with cyclic target shift',
        },
        'independent_arms': True,
    }
    plan['run_id'] = canonical_sha256(plan)
    return plan


def execute(record, probe, plan):
    import torch
    from equation_pmcr.factory import ExecutionProtocol, build_model

    from foreground_control import foreground_mean_ce
    from foreground_pcm_ablation import foreground_pcm_loss

    state = {'gate': 'xpu_check', 'episode': None}
    def set_gate(name, row=None):
        state['gate'] = name
        state['episode'] = int(row['index']) if row is not None else None
    try:
        if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
            raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
        torch.set_num_threads(1)
        set_gate('setup')
        training = load('foreground_pcm_feasible_training', probe.PAIR / 'training.py')
        protocol = training_protocol(probe)
        model = build_model(json.loads(probe.TELEMETRY.read_text())['paired_plan']['choices_on'],
                            ExecutionProtocol(**protocol), pcm_enabled=True, crr_enabled=False, stage='gt',
                            architecture_only_for_restore=True, initialization_seed=1234)
        pcm = model.few_shot_seg.encoder.pcm
        if pcm is None:
            raise ValueError('PCM head was not constructed')
        # Bind the same initial PCM head on every arm; only transport arms train it.
        pcm_initial_state = copy.deepcopy(pcm.state_dict())
        model.few_shot_seg.encoder.pcm = None
        saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'], strict=True)
        if (saved['step'], saved['arm'], training.full_state_sha256(model)) != (1000, 'off', CHECKPOINT_STATE_SHA):
            raise ValueError('unexpected checkpoint state')
        set_gate('optimizer_recipe')
        model.to('xpu')
        pcm.to('xpu').train()
        _, optimizer_recipe = training.make_optimizer(model)
        if optimizer_recipe['author_parameter_names'] != saved['recipe']['optimizer']['author_parameter_names']:
            raise ValueError('saved optimizer parameter order differs')
        params = tuple(p for p in model.parameters() if p.requires_grad)
        torch.xpu.reset_peak_memory_stats()
        set_gate('cohort_binding')
        manifest = json.loads(MANIFEST.read_text())
        rows = manifest['episode_records']
        bindings = {row['index']: row for row in rows}
        updates = [dict(bindings[item['index']], resolved_path=str(MANIFEST.parent / bindings[item['index']]['path']))
                   for item in plan['updates']]
        dev = [dict(bindings[item['index']], resolved_path=str(MANIFEST.parent / bindings[item['index']]['path']))
               for item in plan['development']]
        if describe(updates) != plan['updates'] or describe(dev) != plan['development']:
            raise ValueError('manifest rows differ from the frozen plan')
        if record['updates'] != plan['updates'] or record['development'] != plan['development']:
            raise ValueError('executing episodes differ from frozen plan')

        def batch(row):
            return training.load_episode_tensors(row, 'xpu')

        def primary(out, target):
            return training.combined_loss(out['logits'], target, None, arm='off', coefficient=0)['total']

        baseline_groups = {}

        @torch.no_grad()
        def score(*, capture=False, phase):
            model.eval()
            results = []
            for row in dev:
                set_gate(phase, row)
                s, q, m, y = batch(row)
                set_gate(phase + '_forward', row)
                out = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
                set_gate(phase + '_metrics', row)
                pred = out['logits'].argmax(dim=1).bool()
                fg = y.bool()
                tp, fn, fp = (int(mask.sum()) for mask in (fg & pred, fg & ~pred, ~fg & pred))
                denom = 2 * tp + fn + fp
                if capture:
                    baseline_groups[row['index']] = (fg & ~pred, ~fg & pred)
                miss, alarm = baseline_groups[row['index']]
                margin = (out['logits'][:, 1] - out['logits'][:, 0]) * (2 * fg.float() - 1)
                groups = {'foreground': fg, 'background': ~fg, 'baseline_fn': miss, 'baseline_fp': alarm}
                results.append({'episode': row['index'], 'ce_per_class': primary(out, y).item(),
                                'tp': tp, 'fn': fn, 'fp': fp, 'slice_dice': 2 * tp / denom if denom else 1.0,
                                'signed_alp_margin': {key: float(margin[pixels].mean()) if pixels.any() else None
                                                      for key, pixels in groups.items()}})
            return results

        def grad_norm(loss):
            grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            return torch.stack([g.norm().square() for g in grads if g is not None]).sum().sqrt().item()

        set_gate('before_scoring')
        record['before'] = score(capture=True, phase='before_scoring')

        arm = record['selected_arm']
        model.load_state_dict(saved['model'], strict=True)
        pcm.load_state_dict(pcm_initial_state)
        training.rng_restore(saved['rng'])
        model.train()
        pcm.train()
        optimizer, _ = training.make_optimizer(model)
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
        scheduler, _ = training.make_scheduler(optimizer)
        scheduler.load_state_dict(copy.deepcopy(saved['scheduler']))
        trainable = (*params, *pcm.parameters()) if arm in ('transport', 'transport_sham') else params
        head = None
        if arm in ('transport', 'transport_sham'):
            head = torch.optim.SGD(pcm.parameters(), lr=optimizer.param_groups[0]['lr'],
                                   momentum=optimizer.param_groups[0]['momentum'],
                                   weight_decay=optimizer.param_groups[0]['weight_decay'])
        trace = {'steps': [], 'completed': False,
                 'initial_model_sha256': training.full_state_sha256(model),
                 'initial_head_sha256': training.state_dict_sha256(pcm.state_dict())}
        record['arms'][arm] = trace
        for row in updates:
            entry = {'episode': row['index'], 'optimizer_step': False, 'lr': optimizer.param_groups[0]['lr']}
            trace['steps'].append(entry)
            set_gate('batch_load', row)
            s, q, m, y = batch(row)
            optimizer.zero_grad(set_to_none=True)
            if head is not None:
                head.zero_grad(set_to_none=True)
            torch.xpu.synchronize()
            start = perf_counter()
            set_gate('forward', row)
            out = model(s, q, m, class_id=row['class_id'], isval=False, val_wsize=None)
            set_gate('primary_loss', row)
            seg = primary(out, y)
            entry['ce_per_class'] = seg.item()
            total = seg
            if arm != 'primary':
                if arm == 'foreground_ce':
                    set_gate('foreground_ce_loss', row)
                    aux = foreground_mean_ce(out['logits'], y)
                else:
                    set_gate('feature_projection', row)
                    sf, qf = (out['features'][key][0] for key in ('support', 'refined_query'))
                    if tuple(sf.shape[-2:]) != (FEATURE_HW, FEATURE_HW) or tuple(qf.shape[-2:]) != (FEATURE_HW, FEATURE_HW):
                        raise ValueError('feature grid differs from the frozen 32x32 projection')
                    mask, target, reasons = projected_prerequisites(m, y, tuple(sf.shape[-2:]))
                    if reasons:
                        raise ValueError(f'episode violates frozen projection prerequisites: {reasons}')
                    set_gate('auxiliary_loss', row)
                    aux, stats = foreground_pcm_loss(pcm, sf.flatten(1), qf.flatten(1), mask, target, arm, protocol)
                    entry.update(stats)
                set_gate('gradient_matching', row)
                sn, an = grad_norm(seg), grad_norm(aux)
                if not (0 < sn < float('inf') and 0 < an < float('inf')):
                    raise ValueError('nonfinite or zero gradient norm; cannot match this update')
                coefficient = AUX_GRADIENT_RATIO * sn / an
                entry.update(auxiliary=aux.item(), primary_gradient_norm=sn, auxiliary_gradient_norm=an,
                             coefficient=coefficient, weighted_gradient_ratio=coefficient * an / sn)
                total = seg + coefficient * aux
            set_gate('total_loss', row)
            if not torch.isfinite(total):
                raise ValueError('nonfinite loss')
            set_gate('backward', row)
            total.backward()
            set_gate('gradient_finiteness', row)
            finite = [torch.isfinite(p.grad).all() for p in trainable if p.grad is not None]
            if not finite or not bool(torch.stack(finite).all()):
                raise ValueError('absent or nonfinite gradients')
            set_gate('optimizer_step', row)
            optimizer.step()
            if head is not None:
                set_gate('head_step', row)
                head.param_groups[0]['lr'] = optimizer.param_groups[0]['lr']
                head.step()
            entry['optimizer_step'] = True
            set_gate('parameter_finiteness', row)
            if not bool(torch.stack([torch.isfinite(p).all() for p in trainable]).all()):
                raise ValueError('nonfinite trainable parameters')
            set_gate('scheduler_step', row)
            scheduler.step()
            torch.xpu.synchronize()
            entry['step_seconds'] = perf_counter() - start
            if len(trace['steps']) % 100 == 0:
                print(f"{arm}: {len(trace['steps'])}/{UPDATES}", flush=True)
            del out, seg, total
        set_gate('after_scoring')
        trace['after'] = score(phase='after_scoring')
        set_gate('terminal_hash')
        trace['terminal_model_sha256'] = training.full_state_sha256(model)
        trace['completed'] = True
        record['prefix_updates'] = sum(bool(step['optimizer_step']) for step in trace['steps'])
        del optimizer, scheduler, head
        record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
        record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()
        record['xpu'] = {'torch_version': torch.__version__, 'available': True,
                         'device': torch.xpu.current_device(),
                         'peak_allocated_bytes': record['xpu_peak_allocated_bytes'],
                         'peak_reserved_bytes': record['xpu_peak_reserved_bytes']}
    except Exception as error:
        record['first_failed_gate'] = {'arm': record.get('selected_arm'), 'gate': state['gate'],
                                       'episode': state['episode'],
                                       'error': f'{type(error).__name__}: {error}'}
        current = record['arms'].get(record.get('selected_arm'))
        completed = sum(bool(step.get('optimizer_step')) for step in current['steps']) if current else 0
        record['prefix_updates'] = completed
        if current is not None:
            current['failed_gate'] = dict(record['first_failed_gate'])
            current['completed_updates'] = completed
        raise


def check_inputs(probe, plan):
    if (probe.sha(MANIFEST), probe.sha(probe.CHECKPOINT), probe.sha(probe.TELEMETRY)) != (MANIFEST_SHA, probe.CHECKPOINT_SHA, PLAN_SHA):
        raise ValueError('input digest mismatch')
    if sources(probe) != plan['sources']:
        raise ValueError('source digest mismatch')
    bindings = {row['index']: row for row in json.loads(MANIFEST.read_text())['episode_records']}
    for item in (*plan['updates'], *plan['development'], *plan['excluded']):
        row = bindings.get(item['index'])
        if row is None or row['sha256'] != item['sha256']:
            raise ValueError(f"archive binding differs: {item['index']}")
        if 'path' in item and item['path'] != row['path']:
            raise ValueError(f"archive path binding differs: {item['index']}")
        if 'bytes' in item and int(item['bytes']) != int(row['bytes']):
            raise ValueError(f"archive size binding differs: {item['index']}")
        path = MANIFEST.parent / row['path']
        if not path.is_file() or path.stat().st_size != int(row['bytes']) or probe.sha(path) != row['sha256']:
            raise ValueError(f"archive digest differs: {item['index']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-digest')
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(V1), str(HERE)]
    probe = load('frozen_probe', V1 / 'probe.py')
    plan = frozen_plan(probe)
    locked = plan['sources']
    check_inputs(probe, plan)
    if args.freeze:
        with args.plan.open('x') as file:
            json.dump(plan, file, indent=2)
            file.write('\n')
        print(probe.sha(args.plan))
        return
    if args.output is None or args.arm is None or args.plan_digest is None:
        raise ValueError('execution requires --output, --plan-digest and --arm')
    if probe.sha(args.plan) != args.plan_digest or json.loads(args.plan.read_text()) != plan:
        raise ValueError('frozen execution plan mismatch')
    record = {'schema': 'pmcr-foreground-pcm-feasible-result-v1', 'status': 'failed', 'arms': {},
              'selected_arm': args.arm, 'held_out': False, 'rank': plan['rank'],
              'svd_policy': 'explicit live CPU64 bases and detached foreground share',
              'run_id': plan['run_id'], 'frozen_plan': plan, 'frozen_plan_sha256': args.plan_digest,
              'sources': locked, 'checkpoint_sha256': probe.CHECKPOINT_SHA, 'manifest_sha256': MANIFEST_SHA,
              'protocol_sha256': PLAN_SHA, 'updates_per_arm': UPDATES,
              'updates': plan['updates'], 'development': plan['development'], 'excluded': plan['excluded'],
              'projection': plan['projection'],
              'auxiliary_scale_policy': 'per_update_primary_parameter_gradient_norm',
              'target_auxiliary_gradient_ratio': plan['aux_gradient_ratio']}
    run_start = perf_counter()
    with args.output.open('x') as file:
        try:
            execute(record, probe, plan)
            check_inputs(probe, plan)
            if probe.sha(args.plan) != args.plan_digest:
                raise ValueError('frozen plan digest changed during execution')
            if sources(probe) != locked:
                raise ValueError('source changed during execution')
            record['status'] = 'completed'
        except Exception as error:
            record.setdefault('first_failed_gate', {'arm': args.arm, 'gate': 'post_execution_verification',
                                                    'episode': None,
                                                    'error': f'{type(error).__name__}: {error}'})
            record.setdefault('prefix_updates', 0)
            record['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            record['host_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            record['resources'] = {'host_peak_rss_kib': record['host_peak_rss_kib'],
                                   'wall_seconds': perf_counter() - run_start}
            json.dump(record, file, indent=2, allow_nan=False)
            file.write('\n')


if __name__ == '__main__':
    main()
