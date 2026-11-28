"""Longer matched affinity, centroid, and foreground-emphasis continuations."""

import argparse
import copy
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import DEVELOPMENT
from affinity_pilot import affinity_loss, sources as short_sources, RANK, LOGIT_SCALE
from one_step import HERE, PLAN_SHA, ROOT, V1, load
from support_mix import MANIFEST, MANIFEST_SHA

ARMS = ('primary', 'foreground_ce', 'full_affinity', 'rank16_affinity', 'adaptive_distance')
UPDATES = 400


def execute(record, probe):
    import torch
    from torch.nn.functional import interpolate
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from foreground_control import foreground_mean_ce
    from adaptive_centers import adaptive_foreground_centers
    from adaptive_probe import RADIUS
    from objective import nearest_foreground_distance

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    training = load('adaptive_pilot_training', probe.PAIR / 'training.py')
    plan = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(plan['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(plan['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=False,
                        crr_enabled=False, stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'], strict=True)
    if (saved['step'], saved['arm'], training.full_state_sha256(model)) != (
        1000, 'off', '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'
    ):
        raise ValueError('unexpected checkpoint state')
    model.to('xpu')
    _, optimizer_recipe = training.make_optimizer(model)
    if optimizer_recipe['author_parameter_names'] != saved['recipe']['optimizer']['author_parameter_names']:
        raise ValueError('saved optimizer parameter order differs')
    params = tuple(p for p in model.parameters() if p.requires_grad)
    torch.xpu.reset_peak_memory_stats()
    manifest = json.loads(MANIFEST.read_text())
    if not DEVELOPMENT < set(manifest['split']['train_ids']):
        raise ValueError('development patients outside old training split')
    rows = manifest['episode_records']
    def patients(row):
        return {row['support_patient'], row['query_patient']}
    updates = [row for row in rows if not patients(row) & DEVELOPMENT][:UPDATES]
    dev = sorted([row for cls in (1,3,4) for row in [r for r in rows if patients(r) <= DEVELOPMENT and r['class_id'] == cls][:4]],
                 key=lambda row: row['index'])
    if len(updates) != UPDATES or len(dev) != 12:
        raise ValueError('manifest cannot supply the declared sample')
    record['updates'], record['development'] = [[{key: row[key] for key in ('index','sha256','class_id','support_patient','query_patient')} for row in seq]
                                                for seq in (updates, dev)]

    def batch(row):
        return training.load_episode_tensors(dict(row, resolved_path=str(MANIFEST.parent / row['path'])), 'xpu')

    def primary(out, target):
        return training.combined_loss(out['logits'], target, None, arm='off', coefficient=0)['total']

    baseline_groups = {}

    @torch.no_grad()
    def score(*, capture=False):
        model.eval()
        results = []
        for row in dev:
            s, q, m, y = batch(row)
            out = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
            pred = out['logits'].argmax(dim=1).bool()
            fg = y.bool()
            tp, fn, fp = (int(mask.sum()) for mask in (fg & pred, fg & ~pred, ~fg & pred))
            denom = 2 * tp + fn + fp
            if capture:
                baseline_groups[row['index']] = (fg & ~pred, ~fg & pred)
            miss, alarm = baseline_groups[row['index']]
            margin = (out['logits'][:,1] - out['logits'][:,0]) * (2 * fg.float() - 1)
            groups = {'foreground':fg, 'background':~fg, 'baseline_fn':miss, 'baseline_fp':alarm}
            results.append({'episode': row['index'], 'ce_per_class': primary(out, y).item(),
                            'tp': tp, 'fn': fn, 'fp': fp, 'slice_dice': 2 * tp / denom if denom else 1.0,
                            'signed_alp_margin': {key:float(margin[pixels].mean()) if pixels.any() else None
                                                  for key,pixels in groups.items()}})
        return results

    def grad_norm(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.stack([g.norm().square() for g in grads if g is not None]).sum().sqrt().item()

    if record['updates'] != record['frozen_plan']['updates'] or record['development'] != record['frozen_plan']['development']:
        raise ValueError('executing episodes differ from frozen plan')
    record['before'] = score(capture=True)
    for arm in ARMS:
        model.load_state_dict(saved['model'], strict=True)
        training.rng_restore(saved['rng'])
        model.train()
        optimizer, _ = training.make_optimizer(model)
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
        scheduler, _ = training.make_scheduler(optimizer)
        scheduler.load_state_dict(copy.deepcopy(saved['scheduler']))
        trace = {'steps': [], 'completed': False, 'initial_model_sha256': training.full_state_sha256(model)}
        record['arms'][arm] = trace
        for row in updates:
            entry = {'episode': row['index'], 'optimizer_step': False, 'lr': optimizer.param_groups[0]['lr']}
            trace['steps'].append(entry)
            s, q, m, y = batch(row)
            optimizer.zero_grad(set_to_none=True)
            torch.xpu.synchronize()
            start = perf_counter()
            out = model(s, q, m, class_id=row['class_id'], isval=False, val_wsize=None)
            seg = primary(out, y)
            entry['ce_per_class'] = seg.item()
            total = seg
            if arm != 'primary':
                if arm == 'foreground_ce':
                    aux = foreground_mean_ce(out['logits'], y)
                else:
                    sf, qf = (out['features'][key][0] for key in ('support','refined_query'))
                    mask = interpolate(m[:,None].float(), size=sf.shape[-2:], mode='bilinear').flatten() > 0.5
                    target = interpolate(y[:,None].float(), size=qf.shape[-2:], mode='nearest').flatten().bool()
                    if arm == 'adaptive_distance':
                        with torch.no_grad():
                            centers, stats = adaptive_foreground_centers(sf.flatten(1).T[mask].cpu().double(), radius=RADIUS)
                            centers = centers.to(device=qf.device, dtype=qf.dtype)
                        aux = nearest_foreground_distance(qf.flatten(1).T, target, centers)
                        entry.update(stats, centers=len(centers), query_foreground_rows=int(target.sum()))
                    else:
                        aux, stats = affinity_loss(sf.flatten(1).T, qf.flatten(1).T, mask, target,
                                                   rank=RANK if arm == 'rank16_affinity' else None)
                        entry.update(stats)
                sn, an = grad_norm(seg), grad_norm(aux)
                if not (0 < sn < float('inf') and 0 < an < float('inf')):
                    raise ValueError('nonfinite or zero gradient norm; cannot match this update')
                coefficient = record['target_auxiliary_gradient_ratio'] * sn / an
                entry.update(auxiliary=aux.item(), primary_gradient_norm=sn, auxiliary_gradient_norm=an,
                             coefficient=coefficient, weighted_gradient_ratio=coefficient * an / sn)
                total = seg + coefficient * aux
            if not torch.isfinite(total):
                raise ValueError('nonfinite loss')
            total.backward()
            finite = [torch.isfinite(p.grad).all() for p in params if p.grad is not None]
            if not finite or not bool(torch.stack(finite).all()):
                raise ValueError('absent or nonfinite gradients')
            optimizer.step()
            entry['optimizer_step'] = True
            if not bool(torch.stack([torch.isfinite(p).all() for p in params]).all()):
                raise ValueError('nonfinite trainable parameters')
            scheduler.step()
            torch.xpu.synchronize()
            entry['step_seconds'] = perf_counter() - start
            if len(trace['steps']) % 100 == 0:
                print(f"{arm}: {len(trace['steps'])}/{UPDATES}", flush=True)
            del out, seg, total
        trace['after'] = score()
        trace['terminal_model_sha256'] = training.full_state_sha256(model)
        trace['completed'] = True
        del optimizer, scheduler
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def sources(probe):
    return {**short_sources(probe), **{str(p.relative_to(ROOT)): probe.sha(p)
            for p in (HERE/'long_auxiliary_pilot.py', HERE/'adaptive_centers.py', HERE/'adaptive_probe.py',
                      HERE/'objective.py', V1/'geometry.py')}}


def frozen_plan(probe):
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest['episode_records']
    fields = ('index','sha256','class_id','support_patient','query_patient')
    patients = lambda row: {row['support_patient'],row['query_patient']}
    updates = [row for row in rows if not patients(row) & DEVELOPMENT][:UPDATES]
    dev = sorted([row for cls in (1,3,4) for row in [r for r in rows if patients(r) <= DEVELOPMENT and r['class_id']==cls][:4]], key=lambda row:row['index'])
    if len(updates) != UPDATES or len(dev) != 12:
        raise ValueError('manifest does not meet fixed cohort size')
    describe = lambda seq: [{key:row[key] for key in fields} for row in seq]
    return {'arms':list(ARMS), 'updates':describe(updates),'development':describe(dev),
            'sources':sources(probe),'checkpoint_sha256':probe.CHECKPOINT_SHA,'manifest_sha256':MANIFEST_SHA,
            'protocol_sha256':PLAN_SHA,'aux_gradient_ratio':0.25,'rank':RANK,'logit_scale':LOGIT_SCALE,
            'seed_policy':'restore checkpoint RNG, optimizer, scheduler for each arm; factory seed 1234',
            'endpoint':'fixed update 400; development-only 2D Dice, CE/C, TP/FN/FP and signed ALP margins on starting ALP error groups',
            'failure_policy':'stop at first failed gate; record partial execution without skipping, repair or retry'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-digest')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(V1)]
    probe = load('frozen_probe', V1 / 'probe.py')
    plan = frozen_plan(probe)
    locked = plan['sources']
    def check_inputs():
        if (probe.sha(MANIFEST), probe.sha(probe.CHECKPOINT), probe.sha(probe.TELEMETRY)) != (MANIFEST_SHA, probe.CHECKPOINT_SHA, PLAN_SHA):
            raise ValueError('input digest mismatch')
    check_inputs()
    if args.freeze:
        with args.plan.open('x') as file:
            json.dump(plan,file,indent=2)
            file.write('\n')
        print(probe.sha(args.plan))
        return
    if args.output is None or probe.sha(args.plan) != args.plan_digest or json.loads(args.plan.read_text()) != plan:
        raise ValueError('frozen execution plan mismatch')
    record = {'status': 'failed', 'arms': {}, 'held_out': False, 'rank': RANK, 'logit_scale': LOGIT_SCALE,
              'svd_policy': 'explicit live CPU64; bypass when cutoff is shape-nonbinding', 'updates_per_arm': UPDATES,
              'sources': locked, 'frozen_plan':plan, 'frozen_plan_sha256':args.plan_digest, 'checkpoint_sha256': probe.CHECKPOINT_SHA,
              'manifest_sha256': MANIFEST_SHA, 'protocol_sha256': PLAN_SHA,
              'auxiliary_scale_policy': 'per_update_primary_parameter_gradient_norm',
              'target_auxiliary_gradient_ratio': plan['aux_gradient_ratio']}
    with args.output.open('x') as file:
        try:
            execute(record, probe)
            check_inputs()
            bindings = {row['index']:row for row in json.loads(MANIFEST.read_text())['episode_records']}
            if sources(probe) != locked or any(probe.sha(MANIFEST.parent / bindings[row['index']]['path']) != row['sha256']
                    for rows in (record['updates'],record['development']) for row in rows):
                raise ValueError('source or episode changed')
            record['status'] = 'completed'
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            record['host_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(record, file, indent=2, allow_nan=False)
            file.write('\n')


if __name__ == '__main__':
    main()
