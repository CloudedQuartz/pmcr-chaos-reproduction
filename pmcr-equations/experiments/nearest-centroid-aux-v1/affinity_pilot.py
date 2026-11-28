"""Compare full and rank-16 affinity supervision without PCM attention or OT."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import DEVELOPMENT, UPDATES
from one_step import HERE, PLAN_SHA, ROOT, V1, load
from support_mix import MANIFEST, MANIFEST_SHA

ARMS = ('primary', 'foreground_ce', 'full_affinity', 'rank16_affinity')
RANK, LOGIT_SCALE = 16, 20.0


def affinity_loss(support, query, support_fg, target, *, rank):
    import torch
    from torch.nn.functional import cross_entropy, normalize

    if not support_fg.any() or support_fg.all():
        raise ValueError('native grid must contain foreground and background support')
    s = normalize(support, dim=1, eps=1e-4)
    q = normalize(query, dim=1, eps=1e-4)
    fg = q @ s[support_fg].T
    bg = (q @ s[~support_fg].T).amax(dim=1)
    stats = {'foreground_rows': int(support_fg.sum()), 'query_foreground_rows': int(target.sum()),
             'cutoff_binds_by_shape': rank is not None and rank < min(fg.shape)}
    if stats['cutoff_binds_by_shape']:
        # The model stays on XPU; SVD and its derivative run explicitly in CPU64.
        u, sigma, vh = torch.linalg.svd(fg.cpu().double(), full_matrices=False)
        fg = ((u[:, :rank] * sigma[:rank]) @ vh[:rank]).to(device=q.device, dtype=q.dtype)
        energy = sigma.detach().square()
        if not energy.sum() > 0:
            raise ValueError('zero foreground affinity energy; no spectral diagnostic')
        stats.update(retained_energy_fraction=float(energy[:rank].sum()/energy.sum()),
                     relative_cutoff_gap=float(((sigma[rank-1]-sigma[rank])/sigma[0]).detach()))
    logits = LOGIT_SCALE * torch.stack((bg, fg.amax(dim=1)),dim=1)
    return cross_entropy(logits, target.long()) / 2, stats


def execute(record, probe):
    import torch
    from torch.nn.functional import interpolate
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from foreground_control import foreground_mean_ce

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

    @torch.no_grad()
    def score():
        model.eval()
        results = []
        for row in dev:
            s, q, m, y = batch(row)
            out = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
            pred = out['logits'].argmax(dim=1).bool()
            fg = y.bool()
            tp, fn, fp = (int(mask.sum()) for mask in (fg & pred, fg & ~pred, ~fg & pred))
            denom = 2 * tp + fn + fp
            results.append({'episode': row['index'], 'ce_per_class': primary(out, y).item(),
                            'tp': tp, 'fn': fn, 'fp': fp, 'slice_dice': 2 * tp / denom if denom else 1.0})
        return results

    def grad_norm(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.stack([g.norm().square() for g in grads if g is not None]).sum().sqrt().item()

    record['before'] = score()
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
            del out, seg, total
        trace['after'] = score()
        trace['terminal_model_sha256'] = training.full_state_sha256(model)
        trace['completed'] = True
        del optimizer, scheduler
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def sources(probe):
    return {**probe.source_hashes(), **{str(p.relative_to(ROOT)): probe.sha(p)
            for p in (HERE/'affinity_pilot.py', HERE/'foreground_control.py', HERE/'one_step.py',
                      HERE/'support_mix.py', HERE/'pilot.py')}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-digest', required=True)
    parser.add_argument('--ratio', type=float, choices=(0.15, 0.25), required=True)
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
    record = {'status': 'failed', 'arms': {}, 'held_out': False, 'rank': RANK, 'logit_scale': LOGIT_SCALE,
              'svd_policy': 'explicit live CPU64; bypass when cutoff is shape-nonbinding', 'updates_per_arm': UPDATES,
              'sources': locked, 'source_digest': args.source_digest, 'checkpoint_sha256': probe.CHECKPOINT_SHA,
              'manifest_sha256': MANIFEST_SHA, 'protocol_sha256': PLAN_SHA,
              'auxiliary_scale_policy': 'per_update_primary_parameter_gradient_norm',
              'target_auxiliary_gradient_ratio': args.ratio}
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
