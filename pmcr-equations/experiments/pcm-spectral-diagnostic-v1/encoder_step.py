"""One matched encoder-only intervention on live PCM reference pairing."""
import argparse
import importlib.util
import json
from pathlib import Path
import resource
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from refinement import ANCHOR, ANCHOR_SHA, STATE_SHA
from run import PLAN_SHA, digest, probe
from transport_control import sources as transport_sources

PAIRS = ((2, 4), (7, 8))
LR, RATIO = 0.001, 0.25


def sources():
    return {**transport_sources(), str(Path(__file__).resolve().relative_to(probe.ROOT)): probe.sha(Path(__file__))}


def shifted_target(torch, reference):
    diagonal = reference.diagonal()
    if len(diagonal) < 2:
        raise ValueError('pairing control needs at least two modes')
    sham = reference + torch.diag(torch.roll(diagonal, 1) - diagonal)
    torch.testing.assert_close(reference.diagonal().sort().values, sham.diagonal().sort().values)
    contrast = float(((reference - sham).norm() / reference.norm()).detach())
    if contrast <= 0.01:
        raise ValueError('pairing control changes less than 1% of the reference norm')
    return sham, contrast


def execute(record, rows):
    import torch
    from torch.nn.functional import interpolate
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from equation_pmcr.pcm import equation_1, equation_2, equation_3_attention, equation_4_attention, equation_5_attention, equation_7, equation_9
    from equation_pmcr.transport import log_sinkhorn

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('encoder_step_training', probe.PAIR / 'training.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    paired = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    config = dict(paired['training_protocol']['protocol'])
    config.pop('execution_protocol', None)
    model = build_model(paired['choices_on'], ExecutionProtocol(**config), pcm_enabled=True, crr_enabled=False,
                        stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    saved = torch.load(ANCHOR, map_location='cpu', weights_only=True)['model']
    model.load_state_dict(saved, strict=True)
    if training.full_state_sha256(model) != STATE_SHA:
        raise ValueError('wrong restored model state')
    model.to('xpu').eval()
    model.pcm.requires_grad_(False)
    named = [(n, p) for n,p in model.named_parameters() if p.requires_grad]
    params = tuple(p for _,p in named)
    if any(not n.startswith('few_shot_seg.encoder.') or n.startswith(training.PCM_PREFIX) for n,_ in named):
        raise ValueError('unexpected non-encoder parameter would be updated')
    torch.xpu.reset_peak_memory_stats()

    def forward(batch, row):
        s,q,m,_ = batch
        return model(s,q,m,class_id=row['class_id'],isval=True,val_wsize=2)

    @torch.no_grad()
    def score(batch, row, baseline=None):
        logits = forward(batch,row)['logits']
        truth = batch[-1].bool()
        pred = logits.argmax(1).bool()
        signed = (logits[:,1]-logits[:,0]) * (2*truth.float()-1)
        miss, fp = truth & ~pred, ~truth & pred
        groups = {'all': torch.ones_like(truth), 'foreground': truth, 'background': ~truth}
        if baseline is not None:
            groups.update(baseline_fn=baseline[0],baseline_fp=baseline[1])
        return {'fn': int(miss.sum()), 'fp': int(fp.sum()), 'signed_margin': {
            k: float(signed[v].mean()) if v.any() else None for k,v in groups.items()}},(miss,fp)

    def losses(out, mask, case):
        pcm = model.pcm
        s,q = (out['features'][key][0].flatten(1) for key in ('support','query'))
        grid = out['features']['support'].shape[-2:]
        fg=interpolate(mask.reshape(1,1,*mask.shape[-2:]).float(),size=grid,mode='nearest').flatten().bool()
        sf=s[:,fg]
        u,sigma,vh=equation_1(q.T@sf,svd_fn=pcm.svd_fn)
        k=min(pcm.prototypes,len(sigma))
        pq,ps=equation_2(q,sf,u,vh,k)
        a_s=equation_3_attention(ps,sf.T,q_proj=pcm.support_q,k_proj=pcm.support_k,v_proj=pcm.support_v)
        a_q=equation_4_attention(pq,q.T,q_proj=pcm.query_q,k_proj=pcm.query_k,v_proj=pcm.query_v)
        joint=equation_5_attention(torch.cat((a_s,a_q)),q_proj=pcm.joint_q,k_proj=pcm.joint_k,v_proj=pcm.joint_v)
        mb=(joint[:k]@joint[k:].T).cpu().double()
        row=equation_7(ps.cpu().double(),sf.cpu().double(),pcm.normalizer)
        col=equation_7(pq.cpu().double(),q.cpu().double(),pcm.normalizer)
        ref=(ps@pq.T).cpu().double()
        torch.testing.assert_close(ref.detach(),torch.diag(sigma[:k].cpu().double().detach()),rtol=1e-3,atol=2e-3)
        sham,ratio=shifted_target(torch,ref)
        case.update(rank=k,target_relative_change=ratio,row_mass=float(row.detach().sum()),col_mass=float(col.detach().sum()))
        plan=log_sinkhorn(1-mb,row,col,pcm.mu,max_iter=config['ot_iterations'],tol=config['ot_tolerance'])
        case['marginal_l1']=[float((plan.detach().sum(i)-m.detach()).abs().sum()) for i,m in ((1,row),(0,col))]
        matched=mb*plan
        if not all(t.requires_grad for t in (matched,ref,sham,plan)):
            raise ValueError('unexpected detached reference or plan')
        return equation_9(matched,ref),equation_9(matched,sham)

    def norm(gs):
        return float(torch.stack([g.detach().norm().double().square() for g in gs if g is not None]).sum().sqrt())

    for ui,di in PAIRS:
        update, diagnostic = rows[ui],rows[di]
        if update['class_id'] != diagnostic['class_id'] or ({update['support_patient'],update['query_patient']} & {diagnostic['support_patient'],diagnostic['query_patient']}):
            raise ValueError('update/probe must be same class but patient-disjoint')
        case={'update':ui,'probe':di,'arms':{}}
        record['cases'].append(case)
        model.load_state_dict(saved,strict=True)
        batch=training.load_episode_tensors(update,'xpu')
        test=training.load_episode_tensors(diagnostic,'xpu')
        case['before'],baseline=score(test,diagnostic)
        out=forward(batch,update)
        primary=training.combined_loss(out['logits'],batch[-1],None,arm='off',coefficient=0)['total']
        actual,sham=losses(out,batch[2],case)
        case['losses']={k:float(v.detach()) for k,v in zip(('primary','actual','sham'),(primary,actual,sham),strict=True)}
        grads = [torch.autograd.grad(v,params,allow_unused=True,retain_graph=i<2) for i,v in enumerate((primary,actual,sham))]
        norms=list(map(norm,grads))
        case['gradient_norms']=norms if all(x<float('inf') for x in norms) else None
        if not all(0<x<float('inf') for x in norms):
            raise ValueError('degenerate primary or auxiliary gradient; no updates applied')
        for arm,aux,an in zip(('primary','actual','sham'),(None,*grads[1:]),(None,*norms[1:]),strict=True):
            model.load_state_dict(saved,strict=True)
            scale=RATIO*norms[0]/an if an else 0
            with torch.no_grad():
                for j,p in enumerate(params):
                    g=grads[0][j]
                    h=aux[j] if aux is not None else None
                    if g is not None:
                        p.add_(g,alpha=-LR)
                    if h is not None:
                        p.add_(h,alpha=-LR*scale)
            if any(not bool(p.isfinite().all()) for p in params):
                raise ValueError('nonfinite encoder update')
            result,_=score(test,diagnostic,baseline)
            case['arms'][arm]={'optimizer_steps':1,'coefficient':scale,'aux_gradient_ratio':scale*an/norms[0] if an else 0,'after':result}
        del grads,out,primary,actual,sham
    model.load_state_dict(saved,strict=True)
    if training.full_state_sha256(model)!=STATE_SHA:
        raise ValueError('restoration changed checkpoint state')
    record.update(xpu_peak_allocated_bytes=torch.xpu.max_memory_allocated(),xpu_peak_reserved_bytes=torch.xpu.max_memory_reserved())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--source-digest')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    src=sources()
    if probe.sha(ANCHOR)!=ANCHOR_SHA or probe.sha(probe.TELEMETRY)!=PLAN_SHA:
        raise ValueError('checkpoint or selection digest mismatch')
    selected={i for pair in PAIRS for i in pair}
    rows={row['index']:row for row in json.loads(probe.TELEMETRY.read_text())['episodes'] if row['index'] in selected}
    if set(rows)!=selected:
        raise ValueError('missing selected episode')
    if args.preflight:
        print(digest(src)); return
    if not args.output or args.source_digest!=digest(src):
        parser.error('matching source digest and fresh output required')
    record={'status':'failed','cases':[],'sources':src,'checkpoint_sha256':ANCHOR_SHA,'model_sha256':STATE_SHA,
            'plan_sha256':PLAN_SHA,'episodes':{i:{k:r[k] for k in ('sha256','class_id','query_patient','support_patient')} for i,r in rows.items()},
            'pairs':PAIRS,'scope':'eval-mode plain encoder-only SGD, frozen head; live CPU64 Eq.7/OT diagnostic adaptation',
            'lr':LR,'relative_aux_gradient':RATIO,'held_out':False}
    with args.output.open('x') as stream:
        try:
            execute(record,rows)
            if sources()!=src or probe.sha(ANCHOR)!=ANCHOR_SHA or probe.sha(probe.TELEMETRY)!=PLAN_SHA or any(probe.sha(Path(r['resolved_path']))!=r['sha256'] for r in rows.values()):
                raise ValueError('bound source or input changed')
            record['status']='completed'
        except Exception as e:
            record['error']=f'{type(e).__name__}: {e}'
            raise
        finally:
            record['host_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(record,stream,indent=2,allow_nan=False)
            stream.write('\n')


if __name__=='__main__':
    main()
