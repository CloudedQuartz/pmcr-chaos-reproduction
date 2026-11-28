"""Compare three isolated SGD updates, then measure the original ALP head."""

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V1 = HERE.parent / 'frozen-prototype-probe-v1'
PLAN_SHA = '4ca3606051d5baa5dd2b973c1028c10b17cc42413d9da15afdfeccd768706785'
PAIRS = ((2, 4), (7, 8))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def foreground_prototypes(args, kwargs):
    import torch
    _, support, mask = args[:3]
    support = support.squeeze(0).squeeze(1)
    mask = mask.squeeze(0)
    centers = (support * mask).sum((-1, -2)) / (mask.sum((-1, -2)) + 1e-5)
    if kwargs['mode'] == 'mask':
        return centers.mean(0, keepdim=True)
    if kwargs['mode'] != 'gridconv+' or kwargs['isval']:
        raise ValueError('unexpected training foreground prototype path')
    pool = kwargs['pool']
    locals_ = pool(support).flatten(2).transpose(1, 2).flatten(0, 1)
    keep = pool(mask).flatten() > kwargs['thresh']
    return torch.cat((locals_[keep], centers), dim=0)


def execute(record, probe):
    import torch
    from torch.nn import functional as F
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from geometry import spherical_centers
    from objective import nearest_foreground_distance

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    training = load('one_step_pair_training', probe.PAIR / 'training.py')
    telemetry = json.loads(probe.TELEMETRY.read_text())
    pairs = {row['index']: row for row in telemetry['episodes']}
    plan = telemetry['paired_plan']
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
    torch.xpu.reset_peak_memory_stats()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    classifier = model.few_shot_seg.cls_unit

    def primary(output, target):
        return training.combined_loss(output['logits'], target, None, arm='off', coefficient=0)['total']

    def score(batch, episode):
        model.eval()
        s, q, m, y = batch
        with torch.no_grad():
            output = model(s, q, m, class_id=int(episode['class_id']), isval=True, val_wsize=2)
            prediction = output['logits'].argmax(dim=1)
            return {'ce_per_class': primary(output, y).item(), 'fn': int(((prediction == 0) & (y == 1)).sum()),
                    'fp': int(((prediction == 1) & (y == 0)).sum()), 'fg': int((y == 1).sum())}

    def norm(grads):
        return torch.stack([g.detach().norm().square() for g in grads if g is not None]).sum().sqrt().item()

    for update_index, test_index in PAIRS:
        episode, check = pairs[update_index], pairs[test_index]
        patients = lambda row: {row['support_patient'], row['query_patient']}
        if patients(episode) & patients(check) or episode['class_id'] != check['class_id']:
            raise ValueError('probe must be same class and patient-disjoint from update episode')
        support, query, mask, target = training.load_episode_tensors(episode, 'xpu')
        test = training.load_episode_tensors(check, 'xpu')
        case = {'update_index': update_index, 'probe_index': test_index,
                'update_episode_sha256': episode['sha256'], 'probe_episode_sha256': check['sha256'], 'arms': {}}
        record['cases'].append(case)
        model.load_state_dict(saved['model'], strict=True)
        case['before'] = score(test, check)
        for arm in ('primary', 'alp_distance', 'cluster_distance'):
            model.load_state_dict(saved['model'], strict=True)
            training.rng_restore(saved['rng'])
            optimizer, _ = training.make_optimizer(model)
            optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
            optimizer.zero_grad(set_to_none=True)
            model.train()
            arm_record = {'optimizer_steps': 0, 'lr': optimizer.param_groups[0]['lr']}
            case['arms'][arm] = arm_record
            foreground_calls = []

            def capture(module, args, kwargs, result):
                foreground_calls.append((args, {**kwargs, 'pool': module.avg_pool_op}, result[2]['raw_local_sims']))

            pre = classifier.register_forward_pre_hook(lambda m, a, k: (a, {**k, 'vis_sim': True}), with_kwargs=True) if arm != 'primary' else None
            hook = classifier.register_forward_hook(capture, with_kwargs=True) if arm != 'primary' else None
            torch.xpu.synchronize()
            start = perf_counter()
            try:
                output = model(support, query, mask, class_id=int(episode['class_id']), isval=False, val_wsize=None)
            finally:
                if hook is not None:
                    hook.remove()
                    pre.remove()
            seg = primary(output, target)
            arm_record['primary_before_step'] = seg.item()
            total = seg
            if arm != 'primary':
                if len(foreground_calls) != 2:
                    raise ValueError('unexpected ALP classifier call count')
                args, kwargs, observed = foreground_calls[-1]
                qs = output['features']['refined_query'][0]
                fg = F.interpolate(target[:, None].float(), size=qs.shape[-2:], mode='nearest').flatten().bool()
                with torch.no_grad():
                    centers = foreground_prototypes(args, kwargs)
                    qp = qs.flatten(1).T
                    similarities = F.normalize(qp, dim=1, eps=1e-4) @ F.normalize(centers, dim=1, eps=1e-4).T
                    torch.testing.assert_close(similarities.T.reshape_as(observed) * 20, observed, rtol=1e-4, atol=1e-4)
                    arm_record['prototype_count'] = len(centers)
                    if arm == 'cluster_distance':
                        features = output['features']['support'][0].flatten(1).T
                        support_fg = args[2].reshape(-1) > 0.5
                        torch.xpu.synchronize()
                        transfer_start = perf_counter()
                        host = features[support_fg].cpu().double()
                        transfer_end = perf_counter()
                        arm_record['support_fg_rows'] = len(host)
                        centers = spherical_centers(host, len(centers))
                        fit_end = perf_counter()
                        support_assignments = (F.normalize(host, dim=1) @ centers.T).argmax(1)
                        arm_record['support_fg_assignments'] = torch.bincount(support_assignments, minlength=len(centers)).tolist()
                        transfer_back = perf_counter()
                        centers = centers.to(device='xpu', dtype=features.dtype)
                        torch.xpu.synchronize()
                        arm_record['fit_ms'] = 1000 * (fit_end - transfer_end)
                        arm_record['select_and_transfer_ms'] = 1000 * (transfer_end - transfer_start + perf_counter() - transfer_back)
                    unit_centers = F.normalize(centers, dim=-1)
                    if len(centers) > 1:
                        row, col = torch.triu_indices(len(centers), len(centers), 1, device=centers.device)
                        arm_record['minimum_center_cosine_distance'] = (1 - (unit_centers[row] * unit_centers[col]).sum(-1)).min().item()
                    assignments = (F.normalize(qs.flatten(1).T[fg], dim=-1) @ unit_centers.T).argmax(dim=1)
                    arm_record['query_fg_assignments'] = torch.bincount(assignments.cpu(), minlength=len(centers)).tolist()
                auxiliary = nearest_foreground_distance(qs.flatten(1).T, fg, centers)
                seg_grads = torch.autograd.grad(seg, params, allow_unused=True, retain_graph=True)
                aux_grads = torch.autograd.grad(auxiliary, params, allow_unused=True, retain_graph=True)
                sn, an = norm(seg_grads), norm(aux_grads)
                if not (0 < sn < float('inf') and 0 < an < float('inf')):
                    raise ValueError('zero or nonfinite gradient norm; no calibration fallback')
                dot = torch.stack([(sg * ag).sum().detach() for sg, ag in zip(seg_grads, aux_grads, strict=True)
                                   if sg is not None and ag is not None]).sum().item()
                del seg_grads, aux_grads
                scale = 0.1 * sn / an
                arm_record.update(auxiliary=auxiliary.item(), primary_gradient_norm=sn, auxiliary_gradient_norm=an,
                                  gradient_cosine=dot / (sn * an), coefficient=scale)
                total = seg + scale * auxiliary
            if not torch.isfinite(total):
                raise ValueError('nonfinite combined loss')
            total.backward()
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
                raise ValueError('nonfinite parameter gradient')
            optimizer.step()
            arm_record['optimizer_steps'] = 1
            if any(not bool(torch.isfinite(p).all()) for p in params):
                raise ValueError('nonfinite parameter after update')
            torch.xpu.synchronize()
            arm_record['step_wall_seconds_including_checks'] = perf_counter() - start
            arm_record['after'] = score(test, check)
            del output, seg, total, optimizer
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def binding(probe):
    return {**probe.source_hashes(), **{str(p.relative_to(ROOT)): probe.sha(p) for p in (HERE / 'one_step.py', HERE / 'objective.py')}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-digest', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(V1), str(HERE)]
    probe = load('previous_frozen_probe', V1 / 'probe.py')
    sources = binding(probe)
    if hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest() != args.source_digest:
        raise ValueError('source digest mismatch')
    if probe.sha(probe.TELEMETRY) != PLAN_SHA or probe.sha(probe.CHECKPOINT) != probe.CHECKPOINT_SHA:
        raise ValueError('input hash mismatch')
    record = {'status': 'failed', 'sources': sources, 'source_digest': args.source_digest,
              'checkpoint_sha256': probe.CHECKPOINT_SHA, 'episode_plan_sha256': PLAN_SHA,
              'cases': [], 'held_out': False, 'scope': 'isolated one-step interventions, not continuation'}
    with args.output.open('x') as file:
        try:
            execute(record, probe)
            if binding(probe) != sources or probe.sha(probe.TELEMETRY) != PLAN_SHA or probe.sha(probe.CHECKPOINT) != probe.CHECKPOINT_SHA:
                raise ValueError('source or input changed during experiment')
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
