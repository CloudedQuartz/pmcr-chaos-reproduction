"""One-shot, training-slice-only comparison of frozen support prototype geometry."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAIR = HERE.parent / 'paired-gt-v1'
TELEMETRY = PAIR / 'telemetry-plan-v1.json'
CHECKPOINT = PAIR / 'runs/paired-v1/off/checkpoints/step-1000.pt'
CHECKPOINT_SHA = '8adb3157b79e8b46795511af0b1fbf4520c3d16e4510b27da036f416eb456096'
INDICES = [0, 1, 2, 4, 7, 8]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_hashes():
    paths = [*HERE.glob('*.py'), PAIR / 'training.py',
             HERE.parent / 'adapted-pcm-v1/adapted_pcm_loss.py',
             HERE.parent / 'pcm-ambiguity-probes-v1/precision_policy.py',
             *(ROOT / 'equation_pmcr').rglob('*.py'),
             *(ROOT / 'upstream/ssl-alpnet').rglob('*.py')]
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)}


def collect_metrics(torch, scores, target, baseline):
    margin = scores[:, 1] - scores[:, 0]
    pred = margin > 0  # Same tie rule as binary ALP argmax.
    return {
        name: {
            'pixels': int(mask.sum()),
            'errors': int((mask & (pred != target)).sum()),
            'baseline_errors_fixed': int((mask & (baseline != target) & (pred == target)).sum()),
            'new_errors_vs_baseline': int((mask & (baseline == target) & (pred != target)).sum()),
            'mean_correct_class_margin': float((margin[mask] if foreground else -margin[mask]).mean())
            if mask.any() else None,
        }
        for name, foreground, mask in (('fg', True, target), ('bg', False, ~target))
    }


def execute(record):
    sys.path[:0] = [str(ROOT), str(HERE)]
    import torch
    from torch.nn import functional as F
    from equation_pmcr.factory import ExecutionProtocol, build_model
    from geometry import affinity_scores, cosine_scores, spherical_centers

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires torch 2.12.0+xpu and an available XPU')
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('probe_paired_training', PAIR / 'training.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    telemetry = json.loads(TELEMETRY.read_text())
    paired = telemetry['paired_plan']
    protocol = dict(paired['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(paired['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=False,
                        crr_enabled=False, stage='gt', architecture_only_for_restore=True,
                        initialization_seed=1234)
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError('baseline checkpoint hash mismatch')
    payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if (payload['step'], payload['arm'], payload['pcm_enabled'], payload['recipe']['crr_enabled']) != (1000, 'off', False, False):
        raise ValueError('unexpected checkpoint recipe')
    model.load_state_dict(payload['model'], strict=True)
    state = training.full_state_sha256(model)
    if state != '5b1c12f9e750d91eed1d93e6175e1b0d1479f71e1281f67cd507a1ef811a007f':
        raise ValueError('restored model state hash mismatch')
    del payload
    model.to('xpu').eval()
    torch.xpu.reset_peak_memory_stats()

    captures = []

    def enable_sims(module, args, kwargs):
        return args, {**kwargs, 'vis_sim': True}

    def collect(module, args, kwargs, output):
        captures.append((output[0].cpu(), output[2]['raw_local_sims'].cpu(), args[2].cpu()))

    classifier = model.few_shot_seg.cls_unit
    pre = classifier.register_forward_pre_hook(enable_sims, with_kwargs=True)
    post = classifier.register_forward_hook(collect, with_kwargs=True)
    try:
        episodes = telemetry['episodes']
        if [episode['index'] for episode in episodes] != INDICES:
            raise ValueError('episode index list mismatch')
        for episode in episodes:
            captures.clear()
            start = perf_counter()
            support, query, support_mask, target = training.load_episode_tensors(episode, 'xpu')
            with torch.no_grad():
                outputs = model(support, query, support_mask, class_id=int(episode['class_id']), isval=True, val_wsize=2)
            baseline_logits = outputs['logits'].cpu()
            record_case = {'index': episode['index'], 'episode_sha256': episode['sha256'],
                           'query_patient': episode['query_patient'], 'class_id': episode['class_id'],
                           'support_patient': episode['support_patient']}
            record['cases'].append(record_case)
            if len(captures) != 2:
                raise ValueError('expected one background and one foreground classifier call')
            shape = captures[0][0].shape[-2:]
            native_grid = torch.cat([x[0] for x in captures], dim=1)
            torch.testing.assert_close(F.interpolate(native_grid, size=baseline_logits.shape[-2:], mode='bilinear'),
                                       baseline_logits, rtol=1e-5, atol=1e-5)
            target_grid = F.interpolate(target.cpu()[:, None].float(), size=shape, mode='nearest').reshape(-1).bool()
            native_scores = native_grid[0].flatten(1).T
            baseline = native_scores.argmax(dim=1).bool()
            record_case['native_alp'] = collect_metrics(torch, native_scores, target_grid, baseline)
            fg = captures[1][2].reshape(-1) > 0.5
            feature_rows = {key: outputs['features'][key][0].flatten(1).T.cpu().double() for key in ('support', 'refined_query')}
            sp, qp = feature_rows['support'], feature_rows['refined_query']
            counts = [x[1].numel() // target_grid.numel() for x in captures]
            record_case['prototype_counts_bg_fg'] = counts
            alp_max = torch.stack([x[1].reshape(count, -1).max(dim=0).values / 20
                                   for x, count in zip(captures, counts, strict=True)], dim=1)
            record_case['alp_same_scorer'] = collect_metrics(torch, alp_max, target_grid, baseline)
            try:
                scores = cosine_scores(qp, spherical_centers(sp[~fg], counts[0]), spherical_centers(sp[fg], counts[1]))
                record_case['cluster_same_scorer'] = collect_metrics(torch, scores, target_grid, baseline)
            except (ValueError, RuntimeError) as error:
                record_case['cluster_failure'] = str(error)
            try:
                raw = affinity_scores(qp, sp[~fg], sp[fg])
                spectral = affinity_scores(qp, sp[~fg], sp[fg], rank=16)
                record_case['raw_affinity'] = collect_metrics(torch, raw, target_grid, baseline)
                record_case['spectral_affinity'] = collect_metrics(torch, spectral, target_grid, baseline)
            except (ValueError, RuntimeError) as error:
                record_case['affinity_failure'] = str(error)
            if fg.any():
                # Separate from the symmetric classifier diagnostic: this is
                # the raw, foreground-only Eq. 1 affinity on the named mask.
                u, sigma, _ = torch.linalg.svd(qp @ sp[fg].T, full_matrices=False)
                energy = sigma.square()
                valid = int((sigma > torch.finfo(sigma.dtype).eps * max(len(qp), int(fg.sum())) * sigma[0]).sum())
                keep = min(16, valid)
                mass = u[target_grid, :keep].square().sum(dim=0)
                record_case['raw_fg_spectrum'] = {
                    'projected_support_foreground_pixels': int(fg.sum()),
                    'query_foreground_fraction': float(target_grid.double().mean()),
                    'numerical_rank': valid,
                    'leading_singular_values': sigma[:keep].tolist(),
                    'leading_foreground_mass': mass.tolist(),
                    'retained_energy_fraction': float(energy[:keep].sum() / energy.sum()) if keep else None,
                }
            record_case['elapsed_seconds'] = perf_counter() - start
        if training.full_state_sha256(model) != state:
            raise RuntimeError('frozen state changed')
        record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
        record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()
    finally:
        pre.remove()
        post.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-digest', required=True)
    parser.add_argument('--telemetry-digest', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    sources = source_hashes()
    if hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest() != args.source_digest:
        raise ValueError('source digest mismatch')
    if sha(TELEMETRY) != args.telemetry_digest:
        raise ValueError('episode binding digest mismatch')
    record = {'status': 'failed', 'cases': [], 'sources': sources, 'checkpoint_sha256': CHECKPOINT_SHA,
              'telemetry_sha256': args.telemetry_digest, 'held_out': False, 'optimizer_steps': 0}
    with args.output.open('x') as output:
        try:
            execute(record)
            if source_hashes() != sources or sha(TELEMETRY) != args.telemetry_digest or sha(CHECKPOINT) != CHECKPOINT_SHA:
                raise RuntimeError('source or input changed during probe')
            record['status'] = 'completed'
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            record['host_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(record, output, indent=2, allow_nan=False)
            output.write('\n')


if __name__ == '__main__':
    main()
