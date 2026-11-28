"""Matched fixed-endpoint continuation of three auxiliary-loss arms."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import resource
import statistics
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_step import HERE, PLAN_SHA, ROOT, V1, binding, foreground_prototypes, load
from support_mix import MANIFEST, MANIFEST_SHA

DEVELOPMENT = {'19', '21', '32', '37'}
UPDATES = 40


def run(record, probe):
    import torch
    from torch.nn import functional as F
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from geometry import spherical_centers
    from objective import nearest_foreground_distance

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    training = load('pilot_pair_training', probe.PAIR / 'training.py')
    plan = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(plan['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(plan['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=False,
                        crr_enabled=False, stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'], strict=True)
    state = training.full_state_sha256(model)
    if (saved['step'], saved['arm'], state) != (1000, 'off', '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'):
        raise ValueError('unexpected checkpoint state')
    model.to('xpu')
    _, opt_recipe = training.make_optimizer(model)
    if opt_recipe['author_parameter_names'] != saved['recipe']['optimizer']['author_parameter_names']:
        raise ValueError('optimizer parameter order differs from saved recipe')
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest['episode_records']
    def patients(row):
        return {row['support_patient'], row['query_patient']}

    if not DEVELOPMENT < set(manifest['split']['train_ids']):
        raise ValueError('development patients must be from old training split')
    update = [row for row in rows if not patients(row) & DEVELOPMENT][:UPDATES]
    dev = [row for cls in (1, 3, 4) for row in [r for r in rows if patients(r) <= DEVELOPMENT and r['class_id'] == cls][:4]]
    dev.sort(key=lambda row: row['index'])
    if len(update) != UPDATES or len(dev) != 12:
        raise ValueError('manifest cannot supply the declared sample')
    record['updates'] = [{k: row[k] for k in ('index', 'sha256', 'class_id', 'support_patient', 'query_patient')} for row in update]
    record['development'] = [{k: row[k] for k in ('index', 'sha256', 'class_id', 'support_patient', 'query_patient')} for row in dev]
    def batch(row):
        return training.load_episode_tensors(dict(row, resolved_path=str(MANIFEST.parent / row['path'])), 'xpu')

    def loss(output, target):
        return training.combined_loss(output['logits'], target, None, arm='off', coefficient=0)['total']

    def evaluate():
        model.eval()
        results = []
        with torch.no_grad():
            for row in dev:
                s, q, m, target = batch(row)
                output = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
                pred = output['logits'].argmax(dim=1)
                target = target.bool()
                tp = int((target & (pred == 1)).sum())
                fn = int((target & (pred == 0)).sum())
                fp = int((~target & (pred == 1)).sum())
                results.append({'episode': row['index'], 'ce_per_class': loss(output, target.long()).item(),
                                'tp': tp, 'fn': fn, 'fp': fp, 'slice_dice': 2 * tp / (2 * tp + fn + fp) if tp + fn + fp else 1.0})
        return results

    params = tuple(p for p in model.parameters() if p.requires_grad)
    classifier = model.few_shot_seg.cls_unit
    torch.xpu.reset_peak_memory_stats()
    record['before'] = evaluate()
    for arm in ('primary', 'alp_distance', 'cluster_distance'):
        model.load_state_dict(saved['model'], strict=True)
        training.rng_restore(saved['rng'])
        model.train()
        optimizer, _ = training.make_optimizer(model)
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
        scheduler, _ = training.make_scheduler(optimizer)
        scheduler.load_state_dict(copy.deepcopy(saved['scheduler']))
        lines = []
        arm_record = {'steps': lines, 'completed': False}
        record['arms'][arm] = arm_record
        coefficient = None
        for row in update:
            obs = {'episode': row['index'], 'optimizer_step': False, 'lr': optimizer.param_groups[0]['lr']}
            lines.append(obs)
            s, q, m, target = batch(row)
            optimizer.zero_grad(set_to_none=True)
            calls = []

            def capture(module, args, kwargs, output):
                calls.append((args, {**kwargs, 'pool': module.avg_pool_op}, output[2].get('raw_local_sims')))

            pre = classifier.register_forward_pre_hook(lambda m, a, k: (a, {**k, 'vis_sim': True}), with_kwargs=True) if arm != 'primary' and coefficient is None else None
            hook = classifier.register_forward_hook(capture, with_kwargs=True) if arm != 'primary' else None
            torch.xpu.synchronize()
            start = perf_counter()
            try:
                out = model(s, q, m, class_id=row['class_id'], isval=False, val_wsize=None)
            finally:
                if pre is not None:
                    pre.remove()
                if hook is not None:
                    hook.remove()
            primary = loss(out, target)
            obs['ce_per_class'] = primary.item()
            total = primary
            if arm != 'primary':
                if len(calls) != 2:
                    raise RuntimeError('expected exactly two ALP classifier calls')
                args, kwargs, sims = calls[-1]
                qf = out['features']['refined_query'][0]
                query_rows = qf.flatten(1).T
                fg = F.interpolate(target[:, None].float(), size=qf.shape[-2:], mode='nearest').flatten().bool()
                obs['query_fg_rows'] = int(fg.sum())
                with torch.no_grad():
                    centers = foreground_prototypes(args, kwargs)
                    obs['centers'] = len(centers)
                    if sims is not None:
                        scores = F.normalize(query_rows, dim=1, eps=1e-4) @ F.normalize(centers, dim=1, eps=1e-4).T
                        torch.testing.assert_close(scores.T.reshape_as(sims) * 20, sims, rtol=1e-4, atol=1e-4)
                    if arm == 'cluster_distance':
                        support_fg = args[2].reshape(-1) > 0.5
                        sf = out['features']['support'][0].flatten(1).T
                        torch.xpu.synchronize()
                        t0 = perf_counter()
                        host = sf[support_fg].cpu().double()
                        t1 = perf_counter()
                        obs['support_fg_rows'] = len(host)
                        centers = spherical_centers(host, len(centers))
                        t2 = perf_counter()
                        occupied = (F.normalize(host, dim=1) @ centers.T).argmax(1)
                        obs['support_occupancy'] = torch.bincount(occupied, minlength=len(centers)).tolist()
                        t3 = perf_counter()
                        centers = centers.to(device='xpu', dtype=sf.dtype)
                        torch.xpu.synchronize()
                        obs['fit_ms'] = 1000 * (t2 - t1)
                        obs['select_and_transfer_ms'] = 1000 * (t1 - t0 + perf_counter() - t3)
                auxiliary = nearest_foreground_distance(query_rows, fg, centers)
                obs['auxiliary'] = auxiliary.item()
                if coefficient is None:
                    def grad_norm(term):
                        gradients = torch.autograd.grad(term, params, allow_unused=True, retain_graph=True)
                        return torch.stack([g.norm().square() for g in gradients if g is not None]).sum().sqrt().item()
                    primary_norm, auxiliary_norm = grad_norm(primary), grad_norm(auxiliary)
                    if not (0 < primary_norm < float('inf') and 0 < auxiliary_norm < float('inf')):
                        raise ValueError('invalid gradient norm for calibration')
                    coefficient = 0.1 * primary_norm / auxiliary_norm
                    arm_record['calibration'] = {'coefficient': coefficient, 'primary_norm': primary_norm,
                                                 'auxiliary_norm': auxiliary_norm, 'episode': row['index']}
                total = primary + coefficient * auxiliary
            if not torch.isfinite(total):
                raise ValueError('nonfinite loss')
            total.backward()
            grads = [p.grad for p in params if p.grad is not None]
            if not grads or not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()):
                raise ValueError('absent or nonfinite gradients')
            optimizer.step()
            obs['optimizer_step'] = True
            if not bool(torch.stack([torch.isfinite(p).all() for p in params]).all()):
                raise ValueError('nonfinite trainable parameters')
            scheduler.step()
            torch.xpu.synchronize()
            obs['step_seconds'] = perf_counter() - start
            del out, primary, total
        arm_record['after'] = evaluate()
        arm_record['mean_slice_dice'] = statistics.mean(row['slice_dice'] for row in arm_record['after'])
        arm_record['completed'] = True
        arm_record['terminal_model_sha256'] = training.full_state_sha256(model)
        del optimizer, scheduler
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def sources(probe):
    paths = (HERE / 'pilot.py', HERE / 'support_mix.py')
    return {**binding(probe), **{str(p.relative_to(ROOT)): probe.sha(p) for p in paths}}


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
    record = {'status': 'failed', 'source_digest': args.source_digest, 'sources': locked, 'arms': {},
              'held_out': False, 'manifest_sha256': MANIFEST_SHA, 'checkpoint_sha256': probe.CHECKPOINT_SHA,
              'protocol_sha256': PLAN_SHA, 'updates_per_arm': UPDATES}
    with args.output.open('x') as file:
        try:
            run(record, probe)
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
