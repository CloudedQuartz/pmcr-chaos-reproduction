"""Offline support-composition contrast; no support mixtures enter the ALP head."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

# Isolated Python (-I) does not insert the script directory on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_step import HERE, PLAN_SHA, ROOT, V1, binding, load

MANIFEST = V1.parent / 'staged-v1/episodes-gt-v2/manifest.json'
MANIFEST_SHA = 'cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c'
PAIRS = ((2,317), (18,246), (7,59), (8,405), (1,192), (16,235))


def run(record, probe):
    import torch
    from torch.nn.functional import interpolate
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from geometry import spherical_centers, unit_rows

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    training = load('support_mix_training', probe.PAIR / 'training.py')
    plan = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(plan['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    model = build_model(plan['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=False,
                        crr_enabled=False, stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    model.load_state_dict(saved['model'], strict=True)
    state = training.full_state_sha256(model)
    if (saved['arm'], saved['step'], state) != ('off', 1000, '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'):
        raise ValueError('wrong checkpoint state')
    del saved
    model.to('xpu').eval()
    torch.xpu.reset_peak_memory_stats()
    manifest = json.loads(MANIFEST.read_text())
    train_patients = set(manifest['split']['train_ids'])
    rows = manifest['episode_records']
    for a, b in PAIRS:
        start = perf_counter()
        u, v = rows[a], rows[b]
        def query_identity(row):
            return row['class_id'], row['query_patient'], row['query_z']
        if query_identity(u) != query_identity(v) or len({u['support_patient'], v['support_patient'], u['query_patient']}) != 3:
            raise ValueError('unexpected support/query pairing')
        if any(row[field] not in train_patients for row in (u, v) for field in ('support_patient', 'query_patient')):
            raise ValueError('non-training patient')
        base_a, query, mask_a, target = training.load_episode_tensors(dict(u, resolved_path=str(MANIFEST.parent / u['path'])), 'xpu')
        base_b, _, mask_b, _ = training.load_episode_tensors(dict(v, resolved_path=str(MANIFEST.parent / v['path'])), 'xpu')
        with torch.no_grad():
            out_a = model(base_a, query, mask_a, class_id=int(u['class_id']), isval=True, val_wsize=2)
            out_b = model(base_b, query, mask_b, class_id=int(v['class_id']), isval=True, val_wsize=2)
        q = out_a['features']['refined_query'][0]
        torch.testing.assert_close(q, out_b['features']['refined_query'][0], atol=1e-5, rtol=1e-5)
        size = tuple(q.shape[-2:])
        q = unit_rows(q.flatten(1).T.cpu().double())
        fg = interpolate(target.cpu()[:, None].float(), size=size, mode='nearest').flatten().bool()
        support_rows = []
        for out, mask in ((out_a, mask_a), (out_b, mask_b)):
            fg_support = interpolate(mask.cpu()[:, None].float(), size=size, mode='bilinear').flatten() > 0.5
            support_rows.append(out['features']['support'][0].flatten(1).T.cpu().double()[fg_support])
        n = 2 * (min(map(len, support_rows)) // 2)
        case = {'indices': [a,b], 'episode_sha256': [u['sha256'],v['sha256']], 'query': list(query_identity(u)),
                'support_patients': [u['support_patient'],v['support_patient']], 'available_support_rows': list(map(len, support_rows)),
                'fg_query_rows': int(fg.sum()), 'rows_per_pool': n, 'pools': {}}
        record['cases'].append(case)
        if n < 4:
            case['failure'] = 'fewer than four matched support rows'
            continue
        if not fg.any() or fg.all():
            case['failure'] = 'missing query class on feature grid'
            continue
        # Evenly spaced raster rows, no feature-based or label-score selection.
        def sample(pixels, count):
            idx = ((2 * torch.arange(count) + 1) * len(pixels)) // (2 * count)
            return pixels[idx]
        a_rows, b_rows = support_rows
        pools = {'a_only': sample(a_rows, n), 'b_only': sample(b_rows, n),
                 'mixed': torch.cat((sample(a_rows, n // 2), sample(b_rows, n // 2)))}
        for name, pixels in pools.items():
            pixels = unit_rows(pixels)
            mean_cosine = (pixels.sum(dim=0).square().sum() - n) / (n * (n - 1))
            data = {'support_dispersion': 1 - mean_cosine.item()}
            case['pools'][name] = data
            for k in (1,4):
                try:
                    centers = spherical_centers(pixels, k)
                except (ValueError, RuntimeError) as error:
                    data[str(k)] = {'failure': str(error)}
                    continue
                fit = (q @ centers.T).max(dim=1)
                occupants = (pixels @ centers.T).argmax(1)
                fg_dist = 2 - 2 * fit.values[fg]
                data[str(k)] = {'fg_mean_distance': fg_dist.mean().item(),
                                 'fg_p90_distance': torch.quantile(fg_dist, 0.9).item(),
                                 'bg_mean_distance': (2 - 2 * fit.values[~fg]).mean().item(),
                                 'support_occupancy': torch.bincount(occupants, minlength=k).tolist(),
                                 'query_fg_occupancy': torch.bincount(fit.indices[fg], minlength=k).tolist()}
        case['elapsed_seconds'] = perf_counter() - start
    if training.full_state_sha256(model) != state:
        raise RuntimeError('frozen model state changed')
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def inputs(probe):
    path = Path(__file__).resolve()
    return {**binding(probe), str(path.relative_to(ROOT)): probe.sha(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-digest', required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(V1), str(HERE)]
    probe = load('frozen_probe', V1 / 'probe.py')
    sources = inputs(probe)
    if hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest() != args.source_digest:
        raise ValueError('source digest mismatch')
    if (probe.sha(MANIFEST), probe.sha(probe.CHECKPOINT), probe.sha(probe.TELEMETRY)) != (MANIFEST_SHA, probe.CHECKPOINT_SHA, PLAN_SHA):
        raise ValueError('input digest mismatch')
    record = {'status': 'failed', 'held_out': False, 'optimizer_steps': 0, 'cases': [],
              'source_digest': args.source_digest, 'sources': sources, 'manifest_sha256': MANIFEST_SHA,
              'checkpoint_sha256': probe.CHECKPOINT_SHA, 'episode_plan_sha256': PLAN_SHA}
    with args.output.open('x') as file:
        try:
            run(record, probe)
            if (inputs(probe) != sources or probe.sha(MANIFEST) != MANIFEST_SHA or
                    probe.sha(probe.CHECKPOINT) != probe.CHECKPOINT_SHA or probe.sha(probe.TELEMETRY) != PLAN_SHA):
                raise RuntimeError('source or input changed')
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
