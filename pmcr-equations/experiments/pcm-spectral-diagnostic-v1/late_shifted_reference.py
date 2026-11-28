"""Only the live shifted-reference arm, after a successful late-start comparison."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import resource
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import INDICES, MANIFEST_SHA, PLAN_SHA, digest, probe
from late_warmup import SHARED, BRANCH, RAMP, MAX_RATIO, inputs, sources as prior_sources

LATE = HERE/'late-warmup-result-v1.json'


def sources():
    return {**prior_sources(), str(Path(__file__).resolve().relative_to(probe.ROOT)): probe.sha(Path(__file__))}


def late_inputs(stream, dev):
    late = json.loads(LATE.read_text())
    if late['status'] != 'completed' or late['sources'] != prior_sources():
        raise ValueError('a completed, source-verified actual reference and primary run is required')
    if (late['shared_additional_updates'],late['branch_updates'],late['ramp_updates'],late['max_aux_gradient_ratio']) != (SHARED,BRANCH,RAMP,MAX_RATIO):
        raise ValueError('late continuation policy mismatch')
    if late['episode_order'] != [row['index'] for row in stream] or late['development'] != [row['index'] for row in dev]:
        raise ValueError('late comparison episodes differ')
    for name, count in (('shared',SHARED),('primary',BRANCH),('pcm',BRANCH)):
        if late['phases'][name]['optimizer_steps'] != count:
            raise ValueError(f'incomplete {name} phase')
        path = LATE.with_name(late[name+'_checkpoint']['name'])
        if probe.sha(path) != late[name+'_checkpoint']['sha256']:
            raise ValueError(f'checkpoint digest mismatch: {name}')
    return late, LATE.with_name(late['shared_checkpoint']['name'])


def shift_reference(torch, reference):
    diagonal = reference.diagonal()
    shifted = torch.diag(torch.roll(diagonal,1)) + reference - torch.diag(diagonal)
    torch.testing.assert_close(shifted.diagonal().detach().sort().values,diagonal.detach().sort().values)
    return shifted, float(((shifted-reference).detach().norm()/reference.detach().norm()).item())


def pcm_loss(torch, pcm, output, mask, protocol):
    from torch.nn.functional import interpolate
    from equation_pmcr.pcm import equation_1, equation_2, equation_3_attention, equation_4_attention, equation_5_attention, equation_7, equation_9
    from equation_pmcr.transport import log_sinkhorn

    feature = output['features']['support'][0]
    s, q = feature.flatten(1), output['features']['query'][0].flatten(1)
    fg = interpolate(mask.reshape(1, 1, *mask.shape[-2:]).float(), size=feature.shape[-2:], mode='nearest').flatten().bool()
    if not fg.any():
        raise ValueError('no support foreground under the fixed nearest mask policy')
    sf = s[:, fg]
    u, singular, vh = equation_1(q.T @ sf, svd_fn=pcm.svd_fn)
    rank = min(pcm.prototypes, len(singular))
    pq, ps = equation_2(q, sf, u, vh, rank)
    a_s = equation_3_attention(ps, sf.T, q_proj=pcm.support_q, k_proj=pcm.support_k, v_proj=pcm.support_v)
    a_q = equation_4_attention(pq, q.T, q_proj=pcm.query_q, k_proj=pcm.query_k, v_proj=pcm.query_v)
    joint = equation_5_attention(torch.cat((a_s, a_q)), q_proj=pcm.joint_q, k_proj=pcm.joint_k, v_proj=pcm.joint_v)
    mb = (joint[:rank] @ joint[rank:].T).cpu().double()
    row = equation_7(ps.cpu().double(), sf.cpu().double(), pcm.normalizer)
    col = equation_7(pq.cpu().double(), q.cpu().double(), pcm.normalizer)
    plan = log_sinkhorn(1 - mb, row, col, pcm.mu, max_iter=protocol['ot_iterations'], tol=protocol['ot_tolerance'])
    reference = (ps @ pq.T).cpu().double()
    shifted, change = shift_reference(torch,reference)
    return equation_9(mb * plan, shifted).to(s.device), change


def execute(record, stream, dev, result, late, anchor):
    import torch
    from equation_pmcr.factory import ExecutionProtocol, build_model

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu with XPU')
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('late_warmup_training', probe.PAIR / 'training.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    paired = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(paired['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(paired['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=True, crr_enabled=False,
                        stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    pcm = model.few_shot_seg.encoder.pcm
    model.few_shot_seg.encoder.pcm = None
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    state = torch.load(anchor,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'], strict=True)
    if training.full_state_sha256(model) != late['shared_checkpoint']['model_sha256']:
        raise ValueError('shared model state mismatch')
    model.to('xpu')
    author = tuple(p for p in model.parameters() if p.requires_grad)
    pcm_seed = {k: v.detach().clone() for k, v in pcm.state_dict().items()}
    torch.xpu.reset_peak_memory_stats()

    def norm(gs):
        return float(torch.stack([g.detach().norm().double().square() for g in gs if g is not None]).sum().sqrt())

    def optimizer_from(state):
        opt, recipe = training.make_optimizer(model)
        if recipe['author_parameter_names'] != saved['recipe']['optimizer']['author_parameter_names']:
            raise ValueError('optimizer parameter order differs from checkpoint')
        opt.load_state_dict(copy.deepcopy(state['optimizer']))
        scheduler, _ = training.make_scheduler(opt)
        scheduler.load_state_dict(copy.deepcopy(state['scheduler']))
        return opt, scheduler

    @torch.no_grad()
    def score():
        model.eval()
        found = []
        for row in dev:
            s, q, mask, y = training.load_episode_tensors(row, 'xpu')
            logits = model(s, q, mask, class_id=row['class_id'], isval=True, val_wsize=2)['logits']
            pred, truth = logits.argmax(1).bool(), y.bool()
            tp, fn, fp = [int(x.sum()) for x in (truth & pred, truth & ~pred, ~truth & pred)]
            found.append({'index': row['index'], 'patient':row['query_patient'], 'class_id':row['class_id'],
                          'tp':tp, 'fn':fn, 'fp':fp, 'dice':2*tp/(2*tp+fn+fp) if tp+fn+fp else 1.0})
        return found

    def save_state(name, opt, scheduler):
        model_state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
        state = {'model':model_state, 'optimizer':opt.state_dict(), 'scheduler':scheduler.state_dict(),
                 'rng':training.rng_snapshot('xpu',require_xpu=True)}
        path = result.with_name(result.stem + '-' + name + '.pt')
        with path.open('xb') as file:
            torch.save(state, file)
        record[name + '_checkpoint'] = {'name': path.name, 'sha256':probe.sha(path), 'model_sha256':training.state_dict_sha256(model_state)}
        return torch.load(path, map_location='cpu', weights_only=True)

    for arm in ('shifted',):
        model.load_state_dict(state['model'], strict=True)
        training.rng_restore(state['rng'])
        opt, scheduler = optimizer_from(state)
        phase = {'initial_state': training.full_state_sha256(model), 'optimizer_steps':0}
        record['phases'][arm] = phase
        pcm.load_state_dict(pcm_seed, strict=True)
        pcm.to('xpu').train()
        head_opt = torch.optim.SGD(pcm.parameters(), lr=opt.param_groups[0]['lr'], momentum=opt.param_groups[0]['momentum'],
                                   weight_decay=opt.param_groups[0]['weight_decay'])
        model.train()
        rows = stream[SHARED:]
        with result.with_name(result.stem + '-' + arm + '.jsonl').open('x') as log:
            for step, row in enumerate(rows):
                phase['current_episode'] = row['index']
                phase['current_step'] = step
                s,q,mask,y = training.load_episode_tensors(row,'xpu')
                opt.zero_grad(set_to_none=True)
                out = model(s,q,mask,class_id=row['class_id'],isval=False,val_wsize=None)
                primary = training.combined_loss(out['logits'], y, None, arm='off', coefficient=0)['total']
                total = primary
                aux_record = {}
                if step > 0:
                    head_opt.zero_grad(set_to_none=True)
                    aux, target_change = pcm_loss(torch,pcm,out,mask,protocol)
                    sn = norm(torch.autograd.grad(primary,author,retain_graph=True,allow_unused=True))
                    an = norm(torch.autograd.grad(aux,author,retain_graph=True,allow_unused=True))
                    if not 0 < sn < float('inf') or not 0 < an < float('inf'):
                        raise ValueError('nonfinite or zero primary/PCM gradient; no fallback')
                    target_ratio = MAX_RATIO * min(step / RAMP, 1)
                    scale = target_ratio * sn / an
                    total = primary + scale * aux
                    aux_record = {'raw_pcm':float(aux.detach()),'coefficient':scale,'gradient_ratio':scale*an/sn,
                                  'target_relative_change':target_change}
                if not bool(total.isfinite()):
                    raise ValueError('nonfinite total loss')
                total.backward()
                params = (*author, *pcm.parameters()) if aux_record else author
                if not all(p.grad is None or bool(p.grad.isfinite().all()) for p in params):
                    raise ValueError('nonfinite gradient')
                lr = opt.param_groups[0]['lr']
                opt.step()
                if aux_record:
                    head_opt.param_groups[0]['lr'] = lr
                    head_opt.step()
                scheduler.step()
                phase['optimizer_steps'] += 1
                log.write(json.dumps({'step':step,'episode':row['index'],'lr':lr,'primary':float(primary.detach()),
                                      **aux_record},allow_nan=False)+'\n')
                if step % 50 == 0:
                    log.flush()
                if (step + 1) % 250 == 0:
                    print(f'{arm}: {step + 1}/{len(rows)} updates', flush=True)
        phase['trace_sha256'] = probe.sha(result.with_name(result.stem + '-' + arm + '.jsonl'))
        phase['after'] = score()
        phase['terminal_state'] = training.full_state_sha256(model)
        save_state(arm,opt,scheduler)
        print(f'{arm}: {phase["optimizer_steps"]} updates complete', flush=True)
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--source-digest')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--late-digest')
    args=parser.parse_args()
    src=sources()
    stream,dev=inputs()
    late,anchor=late_inputs(stream,dev)
    late_digest=probe.sha(LATE)
    if args.preflight:
        print(digest(src),late_digest);return
    if not args.output or args.source_digest!=digest(src) or args.late_digest!=late_digest:
        parser.error('matching source digest and fresh output required')
    binding={row['index']:row['sha256'] for row in (*stream,*dev)}
    order=[row['index'] for row in stream]
    record={'status':'failed','phases':{},'sources':src,'checkpoint_sha256':probe.CHECKPOINT_SHA,'manifest_sha256':MANIFEST_SHA,
            'plan_sha256':PLAN_SHA,'shared_additional_updates':SHARED,'branch_updates':BRANCH,'ramp_updates':RAMP,
            'max_aux_gradient_ratio':MAX_RATIO,'episode_hashes':binding,'episode_order':order,'development':list(INDICES),
            'held_out':False,'late_result_sha256':late_digest,'shared_checkpoint':late['shared_checkpoint'],
            'precision':'XPU encoder/attention; explicit CPU64 SVD, Eq. 7 and standard Sinkhorn',
            'target_policy':'live cyclic shift of diagonal; log per-update relative difference, keep unchanged rank-one/flat targets'}
    with args.output.open('x') as file:
        try:
            execute(record,stream,dev,args.output,late,anchor)
            if sources()!=src or inputs()!=(stream,dev) or probe.sha(LATE)!=late_digest or probe.sha(anchor)!=late['shared_checkpoint']['sha256'] or any(probe.sha(Path(row['resolved_path']))!=row['sha256'] for row in {row['index']:row for row in (*stream,*dev)}.values()):
                raise ValueError('bound source or input changed')
            record['status']='completed'
        except Exception as error:
            record['error']=f'{type(error).__name__}: {error}'
            raise
        finally:
            record['host_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(record,file,indent=2,allow_nan=False)
            file.write('\n')


if __name__=='__main__':
    main()
