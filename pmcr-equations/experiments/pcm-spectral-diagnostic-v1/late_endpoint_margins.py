"""Read-only signed ALP margins at verified late-run encoder checkpoints."""

import argparse
import json
from pathlib import Path
import resource
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_long_runs import audit_late
from late_warmup import inputs, probe


def main():
    import importlib.util
    import torch
    from equation_pmcr.factory import ExecutionProtocol, build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = audit_late()
    if 'shared' not in checked['endpoints']:
        raise ValueError('no shared checkpoint or baseline error groups to score')
    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('late_margins_training', probe.PAIR/'training.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    _, cohort = inputs()
    plan = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(plan['training_protocol']['protocol'])
    protocol.pop('execution_protocol',None)
    model = build_model(plan['choices_on'],ExecutionProtocol(**protocol),pcm_enabled=False,crr_enabled=False,
                        stage='gt',architecture_only_for_restore=True,initialization_seed=1234).to('xpu').eval()
    actual_path = HERE/'late-warmup-result-v1.json'
    actual = json.loads(actual_path.read_text())
    records = {k:actual for k in checked['endpoints'] if k!='shifted'}
    source = {str(Path(__file__).resolve().relative_to(probe.ROOT)):probe.sha(Path(__file__)),
              str((HERE/'audit_long_runs.py').relative_to(probe.ROOT)):probe.sha(HERE/'audit_long_runs.py')}
    source.update(actual['sources'])
    run_hashes = {actual_path.name:probe.sha(actual_path)}
    if 'shifted' in checked['endpoints']:
        shifted = HERE/'late-shifted-result-v1.json'
        records['shifted'] = json.loads(shifted.read_text())
        source.update(records['shifted']['sources'])
        run_hashes[shifted.name] = probe.sha(shifted)
    summaries, groups, checkpoints = {}, {}, {}
    torch.xpu.reset_peak_memory_stats()
    for arm,record in records.items():
        bound = record[arm+'_checkpoint']
        path = HERE/bound['name']
        if probe.sha(path) != bound['sha256']:
            raise ValueError(f'{arm}: checkpoint changed')
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
        if training.full_state_sha256(model)!=bound['model_sha256']:
            raise ValueError(f'{arm}: checkpoint state changed')
        checkpoints[arm] = bound
        rows = []
        with torch.no_grad():
            for row,expected in zip(cohort,record['phases'][arm]['after'],strict=True):
                s,q,m,y = training.load_episode_tensors(row,'xpu')
                logits = model(s,q,m,class_id=row['class_id'],isval=True,val_wsize=2)['logits']
                pred, truth = logits.argmax(1).bool(),y.bool()
                counts = [int(x.sum()) for x in (pred & truth,~pred & truth,pred & ~truth)]
                if expected['index']!=row['index'] or counts!=[expected[k] for k in ('tp','fn','fp')]:
                    raise ValueError(f'{arm} episode {row["index"]}: logged endpoint did not replay')
                if arm=='shared':
                    groups[row['index']] = {'foreground':truth,'background':~truth,
                                             'baseline_fn':~pred & truth,'baseline_fp':pred & ~truth}
                margin = (logits[:,1]-logits[:,0])*(2*truth.float()-1)
                block = groups[row['index']]
                rows.append({'episode':row['index'],'patient':row['query_patient'],'class_id':row['class_id'],
                             'group_size':{key:int(mask.sum()) for key,mask in block.items()},
                             'signed_alp_margin':{key:float(margin[mask].mean()) if mask.any() else None
                                                  for key,mask in block.items()}})
        if training.full_state_sha256(model)!=bound['model_sha256']:
            raise ValueError('evaluation changed encoder state')
        summaries[arm] = rows
    if any(probe.sha(probe.ROOT/k)!=v for k,v in source.items()) or any(probe.sha(HERE/k)!=v for k,v in run_hashes.items()):
        raise ValueError('run or source changed during readback')
    if any(probe.sha(HERE/v['name'])!=v['sha256'] for v in checkpoints.values()):
        raise ValueError('checkpoint changed during readback')
    if any(probe.sha(Path(row['resolved_path']))!=row['sha256'] for row in cohort):
        raise ValueError('episode changed during readback')
    out = {'status':'completed','optimizer_steps':0,'held_out':False,'sources':source,'parent_results':run_hashes,
           'checkpoints':checkpoints,'baseline_groups':'shared late ALP checkpoint prior to either branch',
           'episode_hashes':{row['index']:row['sha256'] for row in cohort},'margins':summaries,
           'xpu_peak_allocated_bytes':torch.xpu.max_memory_allocated(),'xpu_peak_reserved_bytes':torch.xpu.max_memory_reserved(),
           'host_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    with args.output.open('x') as stream:
        json.dump(out,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    main()
