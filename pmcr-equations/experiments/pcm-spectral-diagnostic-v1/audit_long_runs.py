"""Verify frozen long-run evidence and report only comparable fixed endpoints."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUX = HERE.parent / 'nearest-centroid-aux-v1'
MANIFEST = HERE.parent / 'staged-v1/episodes-gt-v2/manifest.json'
PAIR = HERE.parent / 'paired-gt-v1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(record, plan_key):
    require(not record['held_out'], 'unexpected evaluation scope')
    require(all(sha(ROOT/name) == value for name,value in record['sources'].items()), 'source digests differ')
    require(sha(MANIFEST) == record['manifest_sha256'], 'manifest digest differs')
    require(sha(PAIR/'telemetry-plan-v1.json') == record[plan_key], 'protocol digest differs')
    require(sha(PAIR/'runs/paired-v1/off/checkpoints/step-1000.pt') == record['checkpoint_sha256'], 'checkpoint digest differs')
    return {row['index']:row for row in read(MANIFEST)['episode_records']}


def verify_episodes(rows, expected):
    for index, digest in expected.items():
        row = rows[int(index)]
        require(digest == row['sha256'] == sha(MANIFEST.parent/row['path']), f'episode hash differs: {index}')


def endpoint(rows, dev, *, index_key, dice_key):
    require([row[index_key] for row in rows] == [row['index'] for row in dev], 'wrong evaluation episode order')
    for row in rows:
        n = 2*row['tp']+row['fn']+row['fp']
        require(all(isinstance(row[k],int) and row[k]>=0 for k in ('tp','fn','fp')), 'bad confusion counts')
        require(math.isclose(row[dice_key],2*row['tp']/n if n else 1.0,abs_tol=1e-12), 'Dice inconsistent with counts')
    margin_keys = ('foreground','background','baseline_fn','baseline_fp')
    output = {'slice_dice':mean(row[dice_key] for row in rows),
              **{k:sum(row[k] for row in rows) for k in ('tp','fn','fp')}}
    if 'ce_per_class' in rows[0]:
        output['ce_per_class'] = mean(row['ce_per_class'] for row in rows)
    if 'signed_alp_margin' in rows[0]:
        grouped = {k:[row['signed_alp_margin'][k] for row in rows if row['signed_alp_margin'][k] is not None] for k in margin_keys}
        require(all(math.isfinite(x) for values in grouped.values() for x in values), 'invalid ALP margin')
        output['signed_alp_margin'] = {k:mean(v) if v else None for k,v in grouped.items()}
    return output


def paired(arms, dev, contrasts, dice):
    result = {}
    for a,b in contrasts:
        if a not in arms or b not in arms:
            continue
        rows_a, rows_b = arms[a], arms[b]
        ds = [100*(x[dice]-y[dice]) for x,y in zip(rows_a,rows_b,strict=True)]
        result[f'{a} minus {b}'] = {'slice_dice_points':mean(ds),
            'wins_ties_losses':[sum(d>0 for d in ds),sum(d==0 for d in ds),sum(d<0 for d in ds)],
            'patient_dice_points':{p:mean(d for d,row in zip(ds,dev,strict=True) if row['query_patient']==p)
                                   for p in sorted({row['query_patient'] for row in dev})},
            **{f'delta_{k}':sum(x[k]-y[k] for x,y in zip(rows_a,rows_b,strict=True)) for k in ('fn','fp')}}
    return result


def verify_aux(path, plan_path):
    r, plan = read(path), read(plan_path)
    rows = load_inputs(r,'protocol_sha256')
    require(r['frozen_plan'] == plan and r['frozen_plan_sha256'] == sha(plan_path), 'frozen plan differs')
    require(r['sources'] == plan['sources'], 'record and plan bind different sources')
    require(r['development'] == plan['development'] and r['updates'] == plan['updates'], 'realized inputs differ from plan')
    verify_episodes(rows,{row['index']:row['sha256'] for row in r['updates']+r['development']})
    require(len(r['development'])==12 and len(r['updates'])==400, 'different endpoint or cohort')
    require(not ({row[k] for row in r['updates'] for k in ('query_patient','support_patient')} &
                 {row[k] for row in r['development'] for k in ('query_patient','support_patient')}), 'continuation overlaps development patients')
    wanted = [r['selected_arm']] if 'selected_arm' in r else plan['arms']
    require(list(r['arms']) == wanted[:len(r['arms'])], 'arms out of declared order')
    if r['status']=='completed':
        require(list(r['arms'])==wanted and all(x['completed'] for x in r['arms'].values()), 'completed run missing declared endpoints')
    else:
        require(r['status']=='failed' and r.get('error'), 'non-terminal or unclassified run')
    init = {arm['initial_model_sha256'] for arm in r['arms'].values()}
    require(len(init)<=1, 'arms started from different model states')
    completed, details = {}, {}
    for name,arm in r['arms'].items():
        steps = arm['steps']
        require([s['episode'] for s in steps] == [r['updates'][i]['index'] for i in range(len(steps))], 'different training order')
        n = sum(s['optimizer_step'] for s in steps)
        require(all(s['optimizer_step'] for s in steps[:n]) and n>=len(steps)-1, 'skipped update')
        if name!='primary':
            require(all(math.isclose(s['weighted_gradient_ratio'],plan['aux_gradient_ratio'],abs_tol=1e-12) for s in steps[:n]), 'wrong auxiliary gradient ratio')
        details[name] = {'steps':n}
        if arm['completed']:
            require(n==400, 'completed arm missing updates')
            endpoint(arm['after'],r['development'],index_key='episode',dice_key='slice_dice')
            completed[name] = arm['after']
        if name=='rank16_affinity':
            fractions = [s['retained_energy_fraction'] for s in steps[:n] if s['cutoff_binds_by_shape']]
            details[name].update(binding_updates=len(fractions),median_energy=median(fractions) if fractions else None)
        if name.endswith('_sham'):
            shifts = [s['target_shift_max_abs'] for s in steps[:n]]
            details[name].update(shifted_updates=sum(x>0 for x in shifts),median_shift=median(shifts) if shifts else None)
    return r, completed, details, next(iter(init),None)


def audit_aux(include_foreground):
    r, arms, details, init = verify_aux(AUX/'long-auxiliary-result-v1.json',AUX/'long-auxiliary-plan-v1.json')
    files = {'long-auxiliary':{'status':r['status'],'error':r.get('error'),'arms':details}}
    keys = ('updates','development','checkpoint_sha256','manifest_sha256','protocol_sha256','aux_gradient_ratio','seed_policy','endpoint')
    fg_plan = AUX/'foreground-pcm-plan-v1.json'
    head_hash = None
    if include_foreground:
        for name in read(fg_plan)['arms']:
            path = AUX/f'foreground-pcm-{name}-v1.json'
            fr, valid, detail, start = verify_aux(path,fg_plan)
            require(all(r['frozen_plan'][k]==fr['frozen_plan'][k] for k in keys) and start==init,'foreground protocol differs from the controls')
            require(fr['before']==r['before'],'starting score groups differ')
            arm = fr['arms'].get(name)
            if arm:
                observed = arm['initial_head_sha256']
                require(head_hash is None or observed==head_hash,'foreground heads did not start identically')
                head_hash = observed
            arms.update({f'fg_{key}':value for key,value in valid.items()})
            files[name] = {'status':fr['status'],'error':fr.get('error'),'arms':detail}
    contrasts = [(name,base) for name in arms if name!='primary' for base in ('primary','foreground_ce') if name!=base]
    contrasts += [('rank16_affinity','full_affinity'),('fg_svd','fg_svd_sham'),('fg_within','fg_svd'),
                  ('fg_joint_self_only','fg_within'),('fg_joint','fg_joint_self_only'),('fg_joint','fg_within'),
                  ('fg_product','fg_joint'),('fg_transport','fg_product'),('fg_transport','fg_transport_sham')]
    return {'runs':files,'endpoints':{k:endpoint(v,r['development'],index_key='episode',dice_key='slice_dice') for k,v in arms.items()},
            'paired':paired(arms,r['development'],contrasts,'slice_dice')}


def audit_late():
    import torch

    sys.path.insert(0,str(ROOT))
    spec = importlib.util.spec_from_file_location('audit_late_training',PAIR/'training.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    path = HERE/'late-warmup-result-v1.json'
    r = read(path)
    rows = load_inputs(r,'plan_sha256')
    require(r['status']=='completed' or (r['status']=='failed' and r.get('error')),'late run not terminal')
    verify_episodes(rows,r['episode_hashes'])
    dev = [rows[index] for index in r['development']]
    shared = r['shared_additional_updates']
    total = r['branch_updates']
    require((shared,total,r['ramp_updates'],r['max_aux_gradient_ratio'])==(4000,400,100,0.25),'late protocol differs')
    order = r['episode_order']
    require(len(order)==shared+total,'bad late stream length')
    endpoints, counts, checkpoint_states = {}, {}, {}
    for name,phase in r['phases'].items():
        log_path = path.with_name(f'{path.stem}-{name}.jsonl')
        log = [json.loads(line) for line in log_path.read_text().splitlines()]
        expected = order[:shared] if name=='shared' else order[shared:]
        counts[name] = len(log)
        require(len(log)==phase['optimizer_steps'],'late trace step count differs')
        for i,entry in enumerate(log):
            require(entry['step']==i and entry['episode']==expected[i],'late trace order differs')
            if name=='pcm' and i:
                require(math.isclose(entry['gradient_ratio'],0.25*min(i/100,1),abs_tol=1e-12),'late ramp differs')
            else:
                require('gradient_ratio' not in entry,'unexpected auxiliary before ramp or in control')
        if name!='shared':
            require(phase['initial_state']==r['shared_checkpoint']['model_sha256'],'late arms started from different states')
        if 'trace_sha256' in phase:
            require(sha(log_path)==phase['trace_sha256'],'trace digest differs')
        if 'after' in phase:
            require(len(log)==len(expected),'late endpoint at wrong update')
            ckpt = r[name+'_checkpoint']
            saved_path = path.with_name(ckpt['name'])
            require(sha(saved_path)==ckpt['sha256'] and phase['terminal_state']==ckpt['model_sha256'],'late saved state mismatch')
            payload = torch.load(saved_path,map_location='cpu',weights_only=True)
            require(training.state_dict_sha256(payload['model'])==ckpt['model_sha256'],'late checkpoint tensors differ')
            epoch = 1000+shared+(0 if name=='shared' else total)
            require(payload['scheduler']['last_epoch']==epoch,'late scheduler epoch differs')
            require(payload['optimizer']['state'] and payload['rng']['xpu_available'] and payload['rng']['torch_xpu'],'late optimizer/RNG missing')
            checkpoint_states[name] = {'scheduler_epoch':epoch,'optimizer_state_entries':len(payload['optimizer']['state']),
                                      'rng_streams':sorted(payload['rng'])}
            del payload
            endpoint(phase['after'],dev,index_key='index',dice_key='dice')
            endpoints[name] = phase['after']
    if r['status']=='completed':
        require(set(endpoints)=={'shared','primary','pcm'},'late completion lacks an arm')
    shifted_file = HERE/'late-shifted-result-v1.json'
    shifted = None
    if shifted_file.exists():
        sr = read(shifted_file)
        require(sr['status']=='completed' or (sr['status']=='failed' and sr.get('error')), 'shifted run not terminal')
        load_inputs(sr,'plan_sha256')
        require(r['status']=='completed' and sr['late_result_sha256']==sha(path), 'shifted arm not bound to successful late comparison')
        require(all(sr[k]==r[k] for k in ('episode_order','episode_hashes','development','shared_checkpoint',
                    'branch_updates','ramp_updates','max_aux_gradient_ratio')), 'shifted arm changed the late policy')
        sp = sr['phases']['shifted']
        require(sp['initial_state']==r['shared_checkpoint']['model_sha256'],'shifted encoder started from a different state')
        sl = shifted_file.with_name(f'{shifted_file.stem}-shifted.jsonl')
        trace = [json.loads(row) for row in sl.read_text().splitlines()]
        require(len(trace)==sp['optimizer_steps'] and [row['episode'] for row in trace]==order[shared:shared+len(trace)], 'shifted trace differs')
        require(all(row['step']==i and (i==0 or math.isclose(row['gradient_ratio'],0.25*min(i/100,1),abs_tol=1e-12))
                    for i,row in enumerate(trace)), 'shifted ramp differs')
        shifts = [row['target_relative_change'] for row in trace[1:]]
        shifted = {'status':sr['status'],'error':sr.get('error'),'verified_steps':len(trace),
                   'nonidentity_steps':sum(x>1e-8 for x in shifts),'median_relative_change':median(shifts) if shifts else None}
        if sr['status']=='completed':
            require(len(trace)==total and sha(sl)==sp['trace_sha256'] and shifted['nonidentity_steps']>0,
                    'shifted endpoint missing or control degenerate')
            saved = sr['shifted_checkpoint']
            require(sha(shifted_file.with_name(saved['name']))==saved['sha256'] and sp['terminal_state']==saved['model_sha256'],
                    'shifted terminal checkpoint differs')
            endpoint(sp['after'],dev,index_key='index',dice_key='dice')
            endpoints['shifted'] = sp['after']
    zero_step_ce_delta = None
    if {'primary','pcm'} <= counts.keys():
        primary = [json.loads(x) for x in path.with_name(f'{path.stem}-primary.jsonl').read_text().splitlines()]
        pcm = [json.loads(x) for x in path.with_name(f'{path.stem}-pcm.jsonl').read_text().splitlines()]
        require(all(a['lr']==b['lr'] for a,b in zip(primary,pcm)),'branch learning-rate schedules differ')
        if pcm:
            zero_step_ce_delta = pcm[0]['primary']-primary[0]['primary']
    return {'status':r['status'],'error':r.get('error'),'verified_updates':counts,
            'checkpoint_states':checkpoint_states,'zero_auxiliary_first_step_ce_delta':zero_step_ce_delta,'shifted':shifted,
            'endpoints':{k:endpoint(v,dev,index_key='index',dice_key='dice') for k,v in endpoints.items()},
            'paired':paired(endpoints,dev,[('pcm','primary'),('pcm','shifted'),('shifted','primary')],'dice')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite',choices=('late','auxiliary','foreground'))
    args=parser.parse_args()
    result=audit_late() if args.suite=='late' else audit_aux(args.suite=='foreground')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
