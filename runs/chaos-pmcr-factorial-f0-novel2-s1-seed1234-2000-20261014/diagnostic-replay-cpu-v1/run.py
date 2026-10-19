"""Read-only saved-checkpoint forensics: no forward, backward or accelerator."""
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from pmcr.reproduction.diagnose_history import _value_digest


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def compare(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        raise ValueError('saved tensor schema differs')
    if not left.is_floating_point():
        return {'exact': torch.equal(left, right), 'passed': torch.equal(left, right)}
    if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
        raise ValueError('nonfinite saved state')
    delta = (left.double()-right.double()).abs()
    norm, error = float(left.double().norm()), float(delta.norm())
    relative = error/norm if norm else None
    violations = int((delta > 1e-7+1e-6*left.double().abs()).sum())
    return {'exact': torch.equal(left, right), 'max_absolute_error': float(delta.max()),
            'reference_norm': norm, 'relative_l2': relative, 'element_violations': violations,
            'passed': violations == 0 and (error == 0 if norm == 0 else relative is not None and relative <= 1e-6)}


def main():
    if {p.name for p in ROOT.iterdir()} != {'run.py'}:
        raise ValueError('CPU checkpoint forensic is single-use')
    torch.set_num_threads(1)
    source = ROOT.parent/'experimental-clip1-pilot-v3'
    paths = {name: source/f'replay-001-{name}'/f'checkpoint-{step:08d}.pt'
             for name, step in (('a', 4), ('b', 2), ('resumed', 4))}
    files = list(paths.values()) + [source/'experimental_report.json']
    files += [source/f'replay-001-{name}'/'metrics.jsonl' for name in paths]
    pins = {str(p): sha(p) for p in files}
    a = torch.load(paths['a'], map_location='cpu', weights_only=False)
    c = torch.load(paths['resumed'], map_location='cpu', weights_only=False)
    if set(a) != set(c):
        raise ValueError('saved payload schemas differ')
    results = {name: compare(tensor, c['model'][name]) for name, tensor in a['model'].items()
               if isinstance(tensor, torch.Tensor)}
    momentum = {str(index): compare(values['momentum_buffer'], c['optimizer']['state'][index]['momentum_buffer'])
                for index, values in a['optimizer']['state'].items() if 'momentum_buffer' in values}
    exact_fields = {name: _value_digest(a[name]) == _value_digest(c[name]) for name in
                    ('rng', 'sampler_rng', 'scheduler', 'episode_hash', 'protocol', 'model_recipe', 'source')}
    logs = {name: [json.loads(line) for line in (source/f'replay-001-{name}'/'metrics.jsonl').read_text().splitlines()]
            for name in paths}
    stream = logs['b'] + logs['resumed']
    metrics = []
    for ref, replay in zip(logs['a'], stream, strict=True):
        metrics.append({'step': ref['step'], 'episode_hash_equal': ref['episode_hash'] == replay['episode_hash'],
                        'reference_total': ref['total'], 'replay_total': replay['total'],
                        'reference_grad_norm': ref['grad_norm'], 'replay_grad_norm': replay['grad_norm'],
                        'reference_applied_norm': ref['optimization']['clipping']['applied_norm'],
                        'replay_applied_norm': replay['optimization']['clipping']['applied_norm'],
                        'before_reload': ref['step'] <= 2})
    report = {'kind': 'CPU-only-saved-replay-forensics', 'optimizer_steps': 0, 'forwards': 0,
              'backwards': 0, 'accelerator_operations': 0, 'prior_file_sha256': pins,
              'exact_fields': exact_fields, 'model_tensor_count': len(results),
              'model_failing_tensors': {name: result for name, result in results.items() if not result['passed']},
              'model_max_relative_l2': max((value['relative_l2'] or 0) for value in results.values() if 'relative_l2' in value),
              'momentum_tensor_count': len(momentum),
              'momentum_failing_count': sum(not value['passed'] for value in momentum.values()),
              'momentum_worst_by_relative_l2': sorted(momentum.items(), key=lambda item: item[1]['relative_l2'] or 0, reverse=True)[:10],
              'metrics': metrics,
              'interpretation': 'Fresh reference/split streams differ before checkpoint reload; this is not evidence of a uniquely serialization-caused divergence. Exact RNG/episode fields do not prove numerical kernel determinism.'}
    report['protected_files_unchanged'] = all(sha(path) == digest for path, digest in pins.items())
    if not report['protected_files_unchanged']:
        raise RuntimeError('protected replay artifacts changed')
    with open(ROOT/'replay_forensic_report.json', 'x') as out:
        json.dump(report, out, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps({key: report[key] for key in ('exact_fields', 'model_failing_tensors', 'momentum_failing_count', 'metrics', 'protected_files_unchanged')}, indent=2))


if __name__ == '__main__':
    main()
