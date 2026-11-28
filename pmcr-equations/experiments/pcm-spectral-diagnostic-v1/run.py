"""Freeze 12 ALP episode error maps, then diagnose foreground PCM affinity on those maps."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENTS = HERE.parent
sys.path[:0] = [str(ROOT), str(EXPERIMENTS / 'frozen-prototype-probe-v1')]
import probe

MANIFEST = EXPERIMENTS / 'staged-v1/episodes-gt-v2/manifest.json'
MANIFEST_SHA = 'cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c'
PLAN_SHA = '4ca3606051d5baa5dd2b973c1028c10b17cc42413d9da15afdfeccd768706785'
MODEL_SHA = '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f'
INDICES = (0, 2, 52, 64, 70, 79, 107, 112, 115, 143, 149, 327)
RANK = 16
GROUPS = ('true_negative', 'false_positive', 'false_negative', 'true_positive')


def sources():
    return {**probe.source_hashes(), str(Path(__file__).resolve().relative_to(ROOT)): probe.sha(Path(__file__))}


def digest(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()


def bindings():
    if any(probe.sha(path) != checksum for path, checksum in ((MANIFEST, MANIFEST_SHA),
            (probe.TELEMETRY, PLAN_SHA), (probe.CHECKPOINT, probe.CHECKPOINT_SHA))):
        raise ValueError('bound input digest mismatch')
    manifest = json.loads(MANIFEST.read_text())
    rows = {row['index']: row for row in manifest['episode_records']}
    result = [dict(rows[index], resolved_path=str(MANIFEST.parent / rows[index]['path'])) for index in INDICES]
    if any({row['query_patient'], row['support_patient']} - set(manifest['split']['train_ids']) for row in result):
        raise ValueError('not a training-split diagnostic')
    return result


def margin_summary(torch, margin, group):
    truth = group >= 2
    _, codes, counts = torch.unique(margin, sorted=True, return_inverse=True, return_counts=True)
    average_rank = counts.cumsum(dim=0) - (counts - 1).double() / 2
    n = int(truth.sum())
    neg = len(truth) - n
    auc = float((average_rank[codes[truth]].sum() - n * (n + 1) / 2) / (n * neg)) if n and neg else None
    return {'auc': auc, 'groups': {
        name: {'pixels': int(selected.sum()), 'wrong_at_zero': int(((margin > 0) != truth)[selected].sum()),
               'mean_signed_margin': float((margin if idx >= 2 else -margin)[selected].mean()) if selected.any() else None}
        for idx, name in enumerate(GROUPS) for selected in (group == idx,)}}


def diagnose(torch, support, query, support_fg, group):
    # Explicit CPU float64 analysis, not a fallback for the XPU model.
    raw = query @ support[support_fg].T
    negative = (query @ support[~support_fg].T).amax(dim=1)
    u, sig, vh = torch.linalg.svd(raw, full_matrices=False)
    numeric_rank = int((sig > sig[0] * max(raw.shape) * torch.finfo(sig.dtype).eps).sum())
    k = min(RANK, numeric_rank)
    if k == 0:
        raise ValueError('no nonzero foreground affinity modes')
    cut_gap = float((sig[k-1] - sig[k]) / sig[0]) if k < len(sig) else None
    leading_gap = float((sig[0] - sig[1]) / sig[0]) if len(sig) > 1 else None
    spec = (u[:, :k] * sig[:k]) @ vh[:k]
    energy = sig[:k].square()
    modes = u[:, :k].square()
    stats = {}
    for idx, name in enumerate(GROUPS):
        selected = group == idx
        fraction = float(selected.double().mean())
        mode_mass = modes[selected].sum(dim=0)
        kept_energy = float((mode_mass * energy).sum())
        raw_energy = float(raw[selected].square().sum())
        stats[name] = {'footprint': fraction, 'mode_mass': mode_mass.tolist(),
                       'leading_mass_over_footprint': float(mode_mass[0]) / fraction if fraction else None,
                       'retained_energy_mass_over_footprint': kept_energy / float(energy.sum()) / fraction if fraction else None,
                       'within_group_energy_retention': kept_energy / raw_energy if raw_energy else None}
    before = raw.amax(dim=1) - negative
    after = spec.amax(dim=1) - negative
    return {'support_foreground_rows': int(support_fg.sum()), 'rank': k, 'numerical_rank': numeric_rank,
            'leading_relative_gap': leading_gap, 'cutoff_relative_gap': cut_gap,
            'retained_energy': float(energy.sum() / sig.square().sum()), 'singular_values': sig[:k].tolist(),
            'groups': stats, 'raw': margin_summary(torch, before, group), 'truncated': margin_summary(torch, after, group)}


def execute(record, rows, group_path):
    import numpy as np
    import torch
    from torch.nn.functional import interpolate
    from equation_pmcr.factory import ExecutionProtocol, build_model

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires torch 2.12.0+xpu and XPU')
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('spectral_paired_training', probe.PAIR / 'training.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    paired = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(paired['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(paired['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=False,
                        crr_enabled=False, stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    saved = torch.load(probe.CHECKPOINT, map_location='cpu', weights_only=True)
    if (saved['step'], saved['arm'], saved['pcm_enabled'], saved['recipe']['crr_enabled']) != (1000, 'off', False, False):
        raise ValueError('unexpected baseline recipe')
    model.load_state_dict(saved['model'], strict=True)
    del saved
    if training.full_state_sha256(model) != MODEL_SHA:
        raise ValueError('restored ALP differs from the pinned state')
    model.to('xpu').eval()
    torch.xpu.reset_peak_memory_stats()
    head = []
    hook = model.few_shot_seg.cls_unit.register_forward_hook(lambda module, args, out: head.append(out[0]))
    feeds, maps = [], {}
    try:
        with torch.no_grad():
            for row in rows:
                s, q, m, y = training.load_episode_tensors(row, 'xpu')
                head.clear()
                out = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
                if len(head) != 2:
                    raise ValueError('expected foreground and background ALP output')
                native = torch.cat(head, dim=1)
                torch.testing.assert_close(interpolate(native, size=y.shape[-2:], mode='bilinear'), out['logits'])
                shape = native.shape[-2:]
                truth = interpolate(y[:, None].float(), size=shape, mode='nearest').reshape(-1).bool()
                group = (2 * truth.to(torch.uint8) + native.argmax(1).reshape(-1)).cpu().to(torch.uint8)
                maps[str(row['index'])] = group.reshape(shape).numpy()
                features = out['features']
                s_map, q_map = features['support'][0], features['query'][0]
                if s_map.shape[-2:] != shape or q_map.shape[-2:] != shape:
                    raise ValueError('feature and ALP native grids must align')
                support_fg = interpolate(m.reshape(1, 1, *m.shape[-2:]).float(), size=shape, mode='nearest').reshape(-1).bool()
                if not support_fg.any() or support_fg.all():
                    raise ValueError('the support must have both classes on the native grid')
                feeds.append((s_map.flatten(1).T.cpu().double(), q_map.flatten(1).T.cpu().double(), support_fg.cpu()))
    finally:
        hook.remove()
    if training.full_state_sha256(model) != MODEL_SHA:
        raise ValueError('frozen ALP state changed')
    with group_path.open('xb') as stream:
        np.savez_compressed(stream, **maps)
    record['frozen_groups'] = {'name': group_path.name, 'sha256': probe.sha(group_path), 'codes': GROUPS}
    with np.load(group_path, allow_pickle=False) as groups:
        for row, feed in zip(rows, feeds, strict=True):
            group = torch.from_numpy(groups[str(row['index'])].reshape(-1))
            record['cases'].append({'index': row['index'], **diagnose(torch, *feed, group)})
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-digest')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    source = sources()
    rows = bindings()
    if args.preflight:
        print(digest(source))
        return
    if args.output is None or args.source_digest != digest(source):
        parser.error('run requires --output and matching --source-digest')
    record = {'status': 'failed', 'sources': source, 'checkpoint_sha256': probe.CHECKPOINT_SHA,
              'manifest_sha256': MANIFEST_SHA, 'plan_sha256': PLAN_SHA, 'model_sha256': MODEL_SHA,
              'held_out': False, 'optimizer_steps': 0, 'model_device': 'xpu', 'analysis': 'explicit cpu64',
              'episodes': [{k: row[k] for k in ('index', 'sha256', 'class_id', 'support_patient', 'query_patient')} for row in rows],
              'cases': []}
    with args.output.open('x') as stream:
        try:
            execute(record, rows, args.output.with_suffix('.npz'))
            if sources() != source or bindings() != rows or any(
                    probe.sha(Path(row['resolved_path'])) != row['sha256'] for row in rows):
                raise ValueError('source or input changed during the diagnostic')
            record['status'] = 'completed'
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            record['host_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(record, stream, allow_nan=False, indent=2)
            stream.write('\n')


if __name__ == '__main__':
    main()
