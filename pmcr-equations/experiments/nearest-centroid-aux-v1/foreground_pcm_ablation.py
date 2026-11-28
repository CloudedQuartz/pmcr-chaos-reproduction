"""Longer local foreground-aware PCM ladder, with value-preserving target controls."""

import argparse
import copy
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import DEVELOPMENT
from long_auxiliary_pilot import frozen_plan as auxiliary_plan, UPDATES
from one_step import HERE, PLAN_SHA, ROOT, V1, load
from support_mix import MANIFEST, MANIFEST_SHA

ARMS = ('svd', 'svd_sham', 'within', 'joint_self_only', 'joint', 'product', 'transport', 'transport_sham')


def mode_target(u, query_mask, *, sham):
    import torch
    share = u.detach()[query_mask].square().sum(dim=0)
    target = torch.roll(share, shifts=1) if sham else share
    return target, (share-target).abs().max()


def foreground_pcm_loss(pcm, support, query, support_fg, query_fg, arm, protocol):
    import torch
    from torch.nn.functional import normalize
    from equation_pmcr.pcm import equation_1, equation_2, equation_3_attention, equation_4_attention, equation_5_attention, equation_7
    from equation_pmcr.transport import log_sinkhorn

    sf = support[:,support_fg]
    if not sf.shape[1] or not query_fg.any() or query_fg.all():
        raise ValueError('nonempty support FG and mixed query labels required')
    u, singular, vh = equation_1(query.T @ sf, svd_fn=pcm.svd_fn)
    rank = min(pcm.prototypes, len(singular))
    target, delta = mode_target(u[:,:rank], query_fg, sham=arm.endswith('_sham'))
    pq, ps = equation_2(query, sf, u, vh, rank)
    a_s, a_q = ps, pq
    if arm not in ('svd', 'svd_sham'):
        a_s = equation_3_attention(ps,sf.T,q_proj=pcm.support_q,k_proj=pcm.support_k,v_proj=pcm.support_v)
        a_q = equation_4_attention(pq,query.T,q_proj=pcm.query_q,k_proj=pcm.query_k,v_proj=pcm.query_v)
    if arm == 'joint_self_only':
        # Sigmoid weights are not normalized: separately calling Eq. 5 on
        # each half is exactly zeroing the cross-image blocks before the sum.
        a_s = equation_5_attention(a_s,q_proj=pcm.joint_q,k_proj=pcm.joint_k,v_proj=pcm.joint_v)
        a_q = equation_5_attention(a_q,q_proj=pcm.joint_q,k_proj=pcm.joint_k,v_proj=pcm.joint_v)
    elif arm in ('joint','product','transport','transport_sham'):
        tokens = equation_5_attention(torch.cat((a_s,a_q)),q_proj=pcm.joint_q,k_proj=pcm.joint_k,v_proj=pcm.joint_v)
        a_s, a_q = tokens[:rank],tokens[rank:]
    cosine = normalize(a_s,dim=1,eps=1e-4) @ normalize(a_q,dim=1,eps=1e-4).T
    residual = cosine - target[None,:]
    stats = {'rank':rank,'target_shift_max_abs':float(delta),'mode_foreground_mean':float(target.mean()),
             'target_value_range':float(target.max()-target.min())}
    if arm in ('product','transport','transport_sham'):
        with torch.no_grad():
            row = equation_7(ps.detach().cpu().double(),sf.detach().cpu().double(),pcm.normalizer)
            col = equation_7(pq.detach().cpu().double(),query.detach().cpu().double(),pcm.normalizer)
            plan = row[:,None] * col
            if arm != 'product':
                plan = log_sinkhorn(1-cosine.detach().cpu().double(),row,col,pcm.mu,
                                    max_iter=protocol['ot_iterations'],tol=protocol['ot_tolerance'])
            stats['transport_row_l1'] = float((plan.sum(1)-row).abs().sum())
            stats['transport_col_l1'] = float((plan.sum(0)-col).abs().sum())
        # Unweighted stages are the uniform-plan case, up to the detached
        # global scalar canceled by encoder-gradient norm matching.
        residual = residual * (rank * plan).to(device=cosine.device,dtype=cosine.dtype)
    return residual.square().sum(),stats


def execute(record, probe):
    import torch
    from torch.nn.functional import interpolate
    from equation_pmcr.factory import ExecutionProtocol, build_model


    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    training = load('adaptive_pilot_training', probe.PAIR / 'training.py')
    plan = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(plan['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(plan['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=True,
                        crr_enabled=False, stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    pcm = model.few_shot_seg.encoder.pcm
    model.few_shot_seg.encoder.pcm = None
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'], strict=True)
    if (saved['step'], saved['arm'], training.full_state_sha256(model)) != (
        1000, 'off', '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'
    ):
        raise ValueError('unexpected checkpoint state')
    model.to('xpu')
    pcm.to('xpu').train()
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
    for arm in (record['selected_arm'],):
        model.load_state_dict(saved['model'], strict=True)
        training.rng_restore(saved['rng'])
        model.train()
        optimizer, _ = training.make_optimizer(model)
        optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
        scheduler, _ = training.make_scheduler(optimizer)
        scheduler.load_state_dict(copy.deepcopy(saved['scheduler']))
        head = torch.optim.SGD(pcm.parameters(),lr=optimizer.param_groups[0]['lr'],
                               momentum=optimizer.param_groups[0]['momentum'],weight_decay=optimizer.param_groups[0]['weight_decay'])
        trace = {'steps': [], 'completed': False, 'initial_model_sha256': training.full_state_sha256(model),
                 'initial_head_sha256': training.state_dict_sha256(pcm.state_dict())}
        record['arms'][arm] = trace
        for row in updates:
            entry = {'episode': row['index'], 'optimizer_step': False, 'lr': optimizer.param_groups[0]['lr']}
            trace['steps'].append(entry)
            s, q, m, y = batch(row)
            optimizer.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            torch.xpu.synchronize()
            start = perf_counter()
            out = model(s, q, m, class_id=row['class_id'], isval=False, val_wsize=None)
            seg = primary(out, y)
            entry['ce_per_class'] = seg.item()
            sf, qf = (out['features'][key][0] for key in ('support','refined_query'))
            mask = interpolate(m[:,None].float(), size=sf.shape[-2:], mode='bilinear').flatten() > 0.5
            target = interpolate(y[:,None].float(), size=qf.shape[-2:], mode='nearest').flatten().bool()
            aux, stats = foreground_pcm_loss(pcm,sf.flatten(1),qf.flatten(1),mask,target,arm,protocol)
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
            trainable = (*params,*pcm.parameters())
            finite = [torch.isfinite(p.grad).all() for p in trainable if p.grad is not None]
            if not finite or not bool(torch.stack(finite).all()):
                raise ValueError('absent or nonfinite gradients')
            optimizer.step()
            head.param_groups[0]['lr'] = optimizer.param_groups[0]['lr']
            head.step()
            entry['optimizer_step'] = True
            if not bool(torch.stack([torch.isfinite(p).all() for p in trainable]).all()):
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
    return {**auxiliary_plan(probe)['sources'],str(Path(__file__).resolve().relative_to(ROOT)):probe.sha(Path(__file__))}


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
            'protocol_sha256':PLAN_SHA,'aux_gradient_ratio':0.25,'rank':16,
            'foreground_policy':'raw paired SVD; detached query foreground shares; live cosine; detached CPU64 cosine-cost or matched product plan; original sigmoid attention',
            'sham_policy':'cyclic target shift; report unchanged controls on rank-one or identical targets',
            'seed_policy':'restore checkpoint RNG, optimizer, scheduler for each arm; factory seed 1234',
            'endpoint':'fixed update 400; development-only 2D Dice, CE/C, TP/FN/FP and signed ALP margins on starting ALP error groups',
            'failure_policy':'stop each arm at first failed gate; log partial result, no skipping, repair or retry; other arms independent'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-digest')
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--arm',choices=ARMS)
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
    if args.output is None or args.arm is None or probe.sha(args.plan) != args.plan_digest or json.loads(args.plan.read_text()) != plan:
        raise ValueError('frozen execution plan mismatch')
    record = {'status': 'failed', 'arms': {}, 'selected_arm':args.arm,'held_out':False,'rank':plan['rank'],
              'svd_policy':'explicit live CPU64 bases and detached foreground share', 'updates_per_arm':UPDATES,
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
