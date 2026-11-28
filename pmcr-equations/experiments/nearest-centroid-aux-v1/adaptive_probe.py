"""Measure support-only auto-k fitting on the existing training-episode stream."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import DEVELOPMENT, UPDATES, sources as pilot_sources
from one_step import HERE, PLAN_SHA, ROOT, V1, load
from support_mix import MANIFEST, MANIFEST_SHA

RADIUS = 0.1


def run(record, probe):
    import scipy
    import torch
    from torch.nn.functional import interpolate
    from adaptive_centers import adaptive_foreground_centers
    from objective import normalized_rows
    from equation_pmcr.factory import ExecutionProtocol, build_model

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    record.update(torch=torch.__version__, scipy=scipy.__version__)
    training = load('adaptive_probe_training', probe.PAIR / 'training.py')
    config = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(config['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    model = build_model(config['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=False, crr_enabled=False,
                        stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    model.load_state_dict(saved['model'], strict=True)
    state = training.full_state_sha256(model)
    if (saved['arm'], saved['step'], state) != ('off', 1000, '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'):
        raise ValueError('wrong checkpoint state')
    del saved
    model.to('xpu').eval()
    torch.xpu.reset_peak_memory_stats()
    rows = json.loads(MANIFEST.read_text())['episode_records']
    rows = [row for row in rows if not DEVELOPMENT.intersection((row['support_patient'], row['query_patient']))][:UPDATES]
    if len(rows) != UPDATES:
        raise ValueError('unexpected episode count')
    with torch.no_grad():
        for row in rows:
            batch = training.load_episode_tensors(dict(row, resolved_path=str(MANIFEST.parent / row['path'])), 'xpu')
            support, query, mask, target = batch
            start = perf_counter()
            out = model(support, query, mask, class_id=row['class_id'], isval=False, val_wsize=None)
            s, q = (out['features'][k][0] for k in ('support', 'refined_query'))
            fg_mask = interpolate(mask[:, None].float(), size=s.shape[-2:], mode='bilinear').flatten() > 0.5
            torch.xpu.synchronize()
            t0 = perf_counter()
            support_fg = s.flatten(1).T[fg_mask].cpu().double()
            t1 = perf_counter()
            case = {'episode': row['index'], 'episode_sha256': row['sha256'], 'support_fg_rows': len(support_fg),
                    'select_and_host_transfer_ms': 1000 * (t1 - t0)}
            record['cases'].append(case)
            try:
                centers, stats = adaptive_foreground_centers(support_fg, radius=RADIUS)
            except ValueError as error:
                case['fit_failure'] = str(error)
                case['fit_ms'] = 1000 * (perf_counter() - t1)
                continue
            case.update(stats, centers=len(centers), linkage_merges=len(support_fg) - 1,
                        fit_ms=1000 * (perf_counter() - t1))
            t2 = perf_counter()
            centers = centers.to(device='xpu', dtype=s.dtype)
            torch.xpu.synchronize()
            case['return_transfer_ms'] = 1000 * (perf_counter() - t2)
            fg = interpolate(target[:, None].float(), size=q.shape[-2:], mode='nearest').flatten().bool()
            q = normalized_rows(q.flatten(1).T)
            scores = q @ centers.T
            best, assigned = scores.max(dim=1)
            case['query_fg_occupancy'] = torch.bincount(assigned[fg].cpu(), minlength=len(centers)).tolist()
            if len(centers) > 1:
                i, j = torch.triu_indices(len(centers),len(centers),1,device='xpu')
                case['min_center_cosine_distance'] = float((1 - (centers[i] * centers[j]).sum(1)).min())
            case['mean_nearest_distance_fg_bg'] = [float((2 - 2 * best[subset]).mean()) if subset.any() else None for subset in (fg, ~fg)]
            case['elapsed_seconds'] = perf_counter() - start
    if training.full_state_sha256(model) != state:
        raise RuntimeError('frozen model changed')
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def sources(probe):
    files = (HERE / 'adaptive_probe.py', HERE / 'adaptive_centers.py')
    return {**pilot_sources(probe), **{str(p.relative_to(ROOT)): probe.sha(p) for p in files}}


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
    record = {'status': 'failed', 'radius': RADIUS, 'min_members': 2, 'source_digest': args.source_digest,
              'sources': locked, 'held_out': False, 'checkpoint_sha256': probe.CHECKPOINT_SHA,
              'manifest_sha256': MANIFEST_SHA, 'protocol_sha256': PLAN_SHA, 'optimizer_steps': 0, 'cases': []}
    with args.output.open('x') as file:
        try:
            run(record, probe)
            check_inputs()
            if sources(probe) != locked:
                raise RuntimeError('source changed')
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
