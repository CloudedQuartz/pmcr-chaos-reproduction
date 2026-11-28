"""Predeclared 1600-update durability comparison: primary ALP versus foreground-only CE.

This is a fresh, longer replication of the only auxiliary direction with repeated
positive matched evidence.  It extends the frozen feasible-cohort selection
(first manifest-order nondevelopment episodes passing the unchanged 32x32
projection gates) from 400 to 1600 updates, keeps every policy identical to
``foreground_pcm_feasible.py`` (step-1000 GT checkpoint, restored RNG, optimizer
and scheduler, original ALP inference, 25% gradient-matched foreground CE,
development-cohort 2D scoring on the fixed 12 slices), and adds two things:

- milestone scoring every 400 updates, reported as trajectory evidence;
- an exclusively created terminal checkpoint per arm (model, optimizer,
  scheduler, RNG) so a patient-volume evaluation can later be bound without
  rerunning training.

No hyperparameter, rank, scale, checkpoint or projection is tuned against any
comparison data.  The horizon is fixed before execution.  Arms are independent
runs; the first failed gate stops an arm with its completed prefix preserved.

CLI example::

    python foreground_durability.py --plan foreground-durability-plan-v1.json --freeze
    python foreground_durability.py --plan foreground-durability-plan-v1.json \
        --plan-digest <digest printed by --freeze> --arm primary \
        --output foreground-durability-primary-v1.json
"""

import argparse
import copy
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foreground_pcm_feasible import (
    AUX_GRADIENT_RATIO,
    CHECKPOINT_STATE_SHA,
    EPISODE_FIELDS,
    canonical_sha256,
    describe,
    projected_prerequisites,
    training_protocol,
)
from one_step import HERE, PLAN_SHA, ROOT, V1, load
from pilot import DEVELOPMENT
from support_mix import MANIFEST, MANIFEST_SHA

ARMS = ('primary', 'foreground_ce')
HORIZON = 1600
MILESTONE_EVERY = 400


def select_updates(probe, protocol, limit):
    """All gate-eligible nondevelopment episodes in manifest order, then cycled to ``limit``.

    Cycling follows the precedent of the late original-PCM run: the eligible
    pool is repeated in a fixed manifest order.  The policy is preregistered and
    identical for every arm; nothing is tuned against comparison data.
    """
    sys.path[:0] = [str(ROOT), str(V1), str(HERE)]
    training = load('foreground_durability_preflight_training', probe.PAIR / 'training.py')
    feature_hw = int(protocol['feature_hw'])
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest['episode_records']
    patients = lambda row: {row['support_patient'], row['query_patient']}
    eligible, excluded, scanned = [], [], 0
    for row in rows:
        if patients(row) & DEVELOPMENT:
            continue
        scanned += 1
        binding = dict(row, resolved_path=str(MANIFEST.parent / row['path']))
        _, _, mask, target = training.load_episode_tensors(binding, 'cpu')
        _, _, reasons = projected_prerequisites(mask, target, (feature_hw, feature_hw))
        if reasons:
            excluded.append({
                **{key: row[key] for key in EPISODE_FIELDS},
                'path': row['path'],
                'bytes': int(row['bytes']),
                'reasons': reasons,
            })
            continue
        eligible.append(row)
    if not eligible:
        raise ValueError('manifest supplies no qualifying nondevelopment episodes')
    updates = [eligible[i % len(eligible)] for i in range(limit)]
    return updates, excluded, scanned, len(eligible)


def sources(probe):
    own = Path(__file__).resolve()
    feasible = HERE / 'foreground_pcm_feasible.py'
    from long_auxiliary_pilot import frozen_plan as auxiliary_plan
    return {
        **auxiliary_plan(probe)['sources'],
        str(feasible.relative_to(ROOT)): probe.sha(feasible),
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
    updates, excluded, scanned, eligible = select_updates(probe, protocol, HORIZON)
    plan = {
        'schema': 'pmcr-foreground-durability-plan-v1',
        'arms': list(ARMS),
        'horizon': HORIZON,
        'milestone_every': MILESTONE_EVERY,
        'updates': describe(updates),
        'development': describe(dev),
        'excluded': excluded,
        'selection': {
            'policy': f'all gate-eligible nondevelopment episodes in manifest order, cycled to {HORIZON} (late-run cycling precedent)',
            'scanned_nondevelopment': scanned,
            'eligible': eligible,
            'accepted': len(updates),
            'excluded': len(excluded),
            'cycles': HORIZON // eligible + (1 if HORIZON % eligible else 0),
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
        'seed_policy': 'restore checkpoint RNG, optimizer, scheduler for each arm; factory seed 1234',
        'endpoint': f'fixed update {HORIZON}; development-only 2D Dice, CE/C, TP/FN/FP and signed ALP margins on starting ALP error groups; milestones every {MILESTONE_EVERY} updates',
        'failure_policy': 'stop each independent arm at first failed gate; record the failed gate and completed prefix; no skipping, repair or retry',
        'arm_policies': {
            'primary': 'CE/C only',
            'foreground_ce': 'CE/C plus 25% gradient-matched foreground-only CE',
        },
        'checkpoint_policy': 'exclusively created terminal state per arm: model, optimizer, scheduler and XPU RNG snapshot; saved after the final milestone only',
        'independent_arms': True,
    }
    plan['run_id'] = canonical_sha256(plan)
    return plan


def execute(record, probe, plan):
    import torch
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from foreground_control import foreground_mean_ce

    state = {'gate': 'xpu_check', 'episode': None}
    def set_gate(name, row=None):
        state['gate'] = name
        state['episode'] = int(row['index']) if row is not None else None
    try:
        if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
            raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
        torch.set_num_threads(1)
        set_gate('setup')
        training = load('foreground_durability_training', probe.PAIR / 'training.py')
        protocol = training_protocol(probe)
        model = build_model(json.loads(probe.TELEMETRY.read_text())['paired_plan']['choices_on'],
                            ExecutionProtocol(**protocol), pcm_enabled=False, crr_enabled=False, stage='gt',
                            architecture_only_for_restore=True, initialization_seed=1234)
        saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'], strict=True)
        if (saved['step'], saved['arm'], training.full_state_sha256(model)) != (1000, 'off', CHECKPOINT_STATE_SHA):
            raise ValueError('unexpected checkpoint state')
        set_gate('optimizer_recipe')
        model.to('xpu')
        _, optimizer_recipe = training.make_optimizer(model)
        if optimizer_recipe['author_parameter_names'] != saved['recipe']['optimizer']['author_parameter_names']:
            raise ValueError('saved optimizer parameter order differs')
        params = tuple(p for p in model.parameters() if p.requires_grad)
        torch.xpu.reset_peak_memory_stats()
        set_gate('cohort_binding')
        manifest = json.loads(MANIFEST.read_text())
        bindings = {row['index']: row for row in manifest['episode_records']}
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
        def score(*, capture=False):
            model.eval()
            results = []
            for row in dev:
                set_gate('scoring', row)
                s, q, m, y = batch(row)
                out = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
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

        set_gate('before_scoring')
        record['before'] = score(capture=True)

        arm = record['selected_arm']
        model.load_state_dict(saved['model'], strict=True)
        training.rng_restore(saved['rng'])
        model.train()
        optimizer, _ = training.make_optimizer(model)
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
        scheduler, _ = training.make_scheduler(optimizer)
        scheduler.load_state_dict(copy.deepcopy(saved['scheduler']))
        trace = {'steps': [], 'milestones': [], 'completed': False,
                 'initial_model_sha256': training.full_state_sha256(model)}
        record['arms'][arm] = trace
        for position, row in enumerate(updates, start=1):
            entry = {'episode': row['index'], 'optimizer_step': False, 'lr': optimizer.param_groups[0]['lr']}
            trace['steps'].append(entry)
            set_gate('batch_load', row)
            s, q, m, y = batch(row)
            optimizer.zero_grad(set_to_none=True)
            torch.xpu.synchronize()
            start = perf_counter()
            set_gate('forward', row)
            out = model(s, q, m, class_id=row['class_id'], isval=False, val_wsize=None)
            seg = primary(out, y)
            entry['ce_per_class'] = seg.item()
            total = seg
            if arm != 'primary':
                set_gate('foreground_ce_loss', row)
                aux = foreground_mean_ce(out['logits'], y)
                grads = torch.autograd.grad(seg, params, retain_graph=True, allow_unused=True)
                sn = torch.stack([g.norm().square() for g in grads if g is not None]).sum().sqrt().item()
                grads = torch.autograd.grad(aux, params, retain_graph=True, allow_unused=True)
                an = torch.stack([g.norm().square() for g in grads if g is not None]).sum().sqrt().item()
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
            finite = [torch.isfinite(p.grad).all() for p in params if p.grad is not None]
            if not finite or not bool(torch.stack(finite).all()):
                raise ValueError('absent or nonfinite gradients')
            set_gate('optimizer_step', row)
            optimizer.step()
            entry['optimizer_step'] = True
            set_gate('parameter_finiteness', row)
            if not bool(torch.stack([torch.isfinite(p).all() for p in params]).all()):
                raise ValueError('nonfinite trainable parameters')
            set_gate('scheduler_step', row)
            scheduler.step()
            torch.xpu.synchronize()
            entry['step_seconds'] = perf_counter() - start
            if position % 100 == 0:
                print(f"{arm}: {position}/{HORIZON}", flush=True)
            del out, seg, total
            if position % MILESTONE_EVERY == 0:
                set_gate('milestone_scoring')
                trace['milestones'].append({'update': position, 'after': score()})
                model.train()
        set_gate('terminal_checkpoint')
        model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        terminal = {'model': model_state, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'rng': training.rng_snapshot('xpu', require_xpu=True), 'arm': arm,
                    'step': 1000 + HORIZON, 'horizon': HORIZON,
                    'model_sha256': training.state_dict_sha256(model_state)}
        output = Path(record['output_path'])
        ckpt_path = output.with_name(output.stem + '-endpoint.pt')
        with ckpt_path.open('xb') as file:
            torch.save(terminal, file)
        record['endpoint_checkpoint'] = {'name': ckpt_path.name, 'sha256': probe.sha(ckpt_path),
                                          'model_sha256': terminal['model_sha256']}
        trace['terminal_model_sha256'] = training.full_state_sha256(model)
        trace['completed'] = True
        record['prefix_updates'] = sum(bool(step['optimizer_step']) for step in trace['steps'])
        del optimizer, scheduler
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
    record = {'schema': 'pmcr-foreground-durability-result-v1', 'status': 'failed', 'arms': {},
              'selected_arm': args.arm, 'held_out': False,
              'run_id': plan['run_id'], 'frozen_plan': plan, 'frozen_plan_sha256': args.plan_digest,
              'sources': locked, 'checkpoint_sha256': probe.CHECKPOINT_SHA, 'manifest_sha256': MANIFEST_SHA,
              'protocol_sha256': PLAN_SHA, 'horizon': HORIZON, 'milestone_every': MILESTONE_EVERY,
              'updates': plan['updates'], 'development': plan['development'], 'excluded': plan['excluded'],
              'projection': plan['projection'], 'output_path': str(args.output.resolve()),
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
            file.write(json.dumps(record, indent=2, allow_nan=False))
            file.write('\n')
            file.flush()


if __name__ == '__main__':
    main()
