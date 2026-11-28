"""Warm CRR once, then branch a matched ablation and save prediction panels."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptive_probe import RADIUS, sources as probe_sources
from pilot import DEVELOPMENT, UPDATES
from one_step import HERE, PLAN_SHA, ROOT, V1, load
from support_mix import MANIFEST, MANIFEST_SHA

ARMS = ('primary', 'foreground_ce', 'adaptive_distance')
WARMUP_PASSES = 4


def execute(record, probe, output):
    import numpy as np
    import torch
    from torch.nn.functional import interpolate
    from adaptive_centers import adaptive_foreground_centers
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from foreground_control import foreground_mean_ce
    from objective import nearest_foreground_distance, normalized_rows

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    training = load('adaptive_pilot_training', probe.PAIR / 'training.py')
    plan = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(plan['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(plan['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=False,
                        crr_enabled=True, stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    shared = saved['model']
    if (saved['step'], saved['arm'], training.state_dict_sha256(shared)) != (
        1000, 'off', '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'
    ):
        raise ValueError('unexpected checkpoint state')
    fresh_crr = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(training.CRR_PREFIX)}
    if not fresh_crr or set(shared) & set(fresh_crr):
        raise ValueError('missing CRR initialization or overlapping names')
    initial = {**shared, **fresh_crr}
    model.load_state_dict(initial, strict=True)
    record['initial_crr_sha256'] = training.state_dict_sha256(fresh_crr)
    record['initial_model_sha256'] = training.full_state_sha256(model)
    model.to('xpu')
    named = dict(model.named_parameters())
    author_names = [name for name in named if not name.startswith(training.CRR_PREFIX)]
    if author_names != saved['recipe']['optimizer']['author_parameter_names']:
        raise ValueError('saved optimizer parameter order differs')
    added = [name for name in named if name.startswith(training.CRR_PREFIX)]
    optimizer_state = saved['optimizer']
    if len(optimizer_state['param_groups']) != 1 or not added:
        raise ValueError('unexpected optimizer group structure')
    old_ids = optimizer_state['param_groups'][0]['params']
    if old_ids != list(range(len(author_names))) or not set(optimizer_state['state']) <= set(old_ids):
        raise ValueError('saved SGD states do not index author parameter order')
    optimizer_state['param_groups'][0]['params'] = list(range(len(named)))
    params = tuple(named[name] for name in author_names + added)
    record['fresh_crr_parameter_count'] = len(added)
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

    panels = {'episode': np.array([row['index'] for row in dev])}

    @torch.no_grad()
    def score(panel=None, *, include_inputs=False):
        model.eval()
        results, masks, images, labels = [], [], [], []
        for row in dev:
            s, q, m, y = batch(row)
            out = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
            pred = out['logits'].argmax(dim=1).bool()
            fg = y.bool()
            tp, fn, fp = (int(mask.sum()) for mask in (fg & pred, fg & ~pred, ~fg & pred))
            denom = 2 * tp + fn + fp
            results.append({'episode': row['index'], 'ce_per_class': primary(out, y).item(),
                            'tp': tp, 'fn': fn, 'fp': fp, 'slice_dice': 2 * tp / denom if denom else 1.0})
            if panel is not None:
                masks.append(pred[0].cpu().numpy())
            if include_inputs:
                images.append(q[0, 0].cpu().numpy())
                labels.append(fg[0].cpu().numpy())
        if panel is not None:
            panels[panel] = np.stack(masks)
        if include_inputs:
            panels['query'], panels['target'] = np.stack(images), np.stack(labels)
        return results

    def grad_norm(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.stack([g.norm().square() for g in grads if g is not None]).sum().sqrt().item()

    start_state = {'model': initial, 'optimizer': optimizer_state, 'scheduler': saved['scheduler'], 'rng': saved['rng']}
    record['cold_start'] = score()
    for arm in ('warmup', *ARMS):
        model.load_state_dict(start_state['model'], strict=True)
        training.rng_restore(start_state['rng'])
        model.train()
        optimizer = torch.optim.SGD(params, lr=start_state['optimizer']['param_groups'][0]['lr'])
        optimizer.load_state_dict(copy.deepcopy(start_state['optimizer']))
        if arm == 'warmup' and any(p in optimizer.state for p in params[len(author_names):]):
            raise ValueError('new CRR parameters should have no inherited optimizer state')
        scheduler, _ = training.make_scheduler(optimizer)
        scheduler.load_state_dict(copy.deepcopy(start_state['scheduler']))
        trace = {'steps': [], 'completed': False, 'initial_model_sha256': training.full_state_sha256(model)}
        if arm == 'warmup':
            record['warmup'] = trace
        else:
            record['arms'][arm] = trace
        for row in updates * (WARMUP_PASSES if arm == 'warmup' else 1):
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
            if arm in ('foreground_ce', 'adaptive_distance'):
                if arm == 'foreground_ce':
                    aux = foreground_mean_ce(out['logits'], y)
                else:
                    sf, qf = (out['features'][key][0] for key in ('support','refined_query'))
                    with torch.no_grad():
                        torch.xpu.synchronize()
                        t0 = perf_counter()
                        mask = interpolate(m[:, None].float(), size=sf.shape[-2:], mode='bilinear').flatten() > 0.5
                        host = sf.flatten(1).T[mask].cpu().double()
                        t1 = perf_counter()
                        entry['support_fg_rows'] = len(host)
                        centers, report = adaptive_foreground_centers(host, radius=RADIUS)
                        t2 = perf_counter()
                        centers = centers.to(device='xpu', dtype=sf.dtype)
                        torch.xpu.synchronize()
                        t3 = perf_counter()
                        entry.update(report, centers=len(centers), linkage_merges=len(host)-1,
                                     fit_ms=1000*(t2-t1), select_and_transfer_ms=1000*(t1-t0+t3-t2))
                        fg = interpolate(y[:, None].float(), size=qf.shape[-2:], mode='nearest').flatten().bool()
                        entry['query_fg_rows'] = int(fg.sum())
                        if fg.any():
                            assigned = (normalized_rows(qf.flatten(1).T[fg]) @ centers.T).argmax(1)
                            entry['query_fg_occupancy'] = torch.bincount(assigned.cpu(), minlength=len(centers)).tolist()
                    aux = nearest_foreground_distance(qf.flatten(1).T, fg, centers)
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
            if not model.bank_update_enabled:
                raise ValueError('no CRR support centroids to update the bank')
            model.update_bank(row['class_id'])
            entry['bank_update'] = True
            scheduler.step()
            torch.xpu.synchronize()
            entry['step_seconds'] = perf_counter() - start
            del out, seg, total
        trace['terminal_model_sha256'] = training.full_state_sha256(model)
        if arm == 'warmup':
            optim = optimizer.state_dict()
            for state in optim['state'].values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.detach().cpu()
            start_state = {'model': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                           'optimizer': optim, 'scheduler': scheduler.state_dict(),
                           'rng': training.rng_snapshot('xpu', require_xpu=True)}
            anchor = output.with_name(output.stem + '-shared.pt')
            with anchor.open('xb') as stream:
                torch.save({**start_state, 'warmup_steps': UPDATES * WARMUP_PASSES,
                            'model_sha256': trace['terminal_model_sha256'],
                            'episode_indices': [row['index'] for row in updates],
                            'source_digest': record['source_digest']}, stream)
            record['shared_checkpoint'] = {'name': anchor.name, 'sha256': probe.sha(anchor)}
            record['before'] = trace['after'] = score('shared_crr', include_inputs=True)
        else:
            trace['after'] = score(arm)
        if training.full_state_sha256(model) != trace['terminal_model_sha256'] or model.bank_update_enabled:
            raise RuntimeError('scoring changed the model or left a pending CRR bank update')
        trace['completed'] = True
        del optimizer, scheduler
    panel_path = output.with_name(output.stem + '-predictions.npz')
    with panel_path.open('xb') as stream:
        np.savez_compressed(stream, **panels)
    record['prediction_archive'] = {'name': panel_path.name, 'sha256': probe.sha(panel_path)}
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def sources(probe):
    return {**probe_sources(probe), **{str(p.relative_to(ROOT)): probe.sha(p)
                                       for p in (HERE/'mature_crr_ablation.py', HERE/'foreground_control.py')}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-digest', required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(V1)]
    probe = load('frozen_probe', V1 / 'probe.py')
    locked = sources(probe)
    if hashlib.sha256(json.dumps(locked, sort_keys=True).encode()).hexdigest() != args.source_digest:
        raise ValueError('source digest mismatch')
    def check_inputs():
        if (probe.sha(MANIFEST), probe.sha(probe.CHECKPOINT), probe.sha(probe.TELEMETRY)) != (MANIFEST_SHA, probe.CHECKPOINT_SHA, PLAN_SHA):
            raise ValueError('input digest mismatch')
    check_inputs()
    record = {'status': 'failed', 'arms': {}, 'held_out': False, 'radius': RADIUS, 'updates_per_arm': UPDATES,
              'sources': locked, 'source_digest': args.source_digest, 'checkpoint_sha256': probe.CHECKPOINT_SHA,
              'manifest_sha256': MANIFEST_SHA, 'protocol_sha256': PLAN_SHA,
              'auxiliary_scale_policy': 'per_update_primary_parameter_gradient_norm',
              'target_auxiliary_gradient_ratio': 0.25, 'crr_enabled': True,
              'warmup_passes': WARMUP_PASSES}
    with args.output.open('x') as file:
        try:
            execute(record, probe, args.output)
            check_inputs()
            if sources(probe) != locked:
                raise ValueError('source changed')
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
