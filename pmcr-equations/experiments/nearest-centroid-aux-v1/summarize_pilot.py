"""Read-only audit and descriptive paired endpoint summary for the centroid pilot."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


MATCHED_ARMS = ('primary', 'alp_distance', 'cluster_distance')
ADAPTIVE_ARMS = ('primary', 'foreground_ce', 'adaptive_distance')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize_at_endpoint(record, arms):
    expected = [row['index'] for row in record['development']]
    patients = {row['index']: row['query_patient'] for row in record['development']}
    scores = {'before': record['before']}
    for arm in arms:
        scores[arm] = record['arms'][arm]['after']
    output = {}
    for arm, rows in scores.items():
        require([row['episode'] for row in rows] == expected, f'{arm}: mismatched endpoints')
        for row in rows:
            require(all(isinstance(row[k], int) and row[k] >= 0 for k in ('tp', 'fn', 'fp')), 'invalid counts')
            tp, fn, fp = (row[k] for k in ('tp', 'fn', 'fp'))
            denom = 2 * tp + fn + fp
            require(math.isclose(row['slice_dice'], 2 * tp / denom if denom else 1.0), 'invalid Dice')
            require(math.isfinite(row['ce_per_class']), 'nonfinite CE')
        output[arm] = {'mean_slice_dice': statistics.mean(row['slice_dice'] for row in rows),
                       'mean_ce_per_class': statistics.mean(row['ce_per_class'] for row in rows),
                       **{k: sum(row[k] for row in rows) for k in ('tp', 'fn', 'fp')}}
    cluster = arms[-1]
    for name in arms[:-1]:
        paired = [100 * (r['slice_dice'] - base['slice_dice']) for r, base in zip(scores[cluster], scores[name], strict=True)]
        per_patient = defaultdict(list)
        for idx, delta in zip(expected, paired, strict=True):
            per_patient[patients[idx]].append(delta)
        output[f'{cluster}_minus_{name}'] = {
            'mean_slice_delta_points': statistics.mean(paired),
            'wins_ties_losses': [sum(d > 0 for d in paired), sum(d == 0 for d in paired), sum(d < 0 for d in paired)],
            'per_query_patient_mean_slice_delta_points': {p: statistics.mean(v) for p, v in sorted(per_patient.items())},
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('record', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    record = json.loads(args.record.read_text())
    sources = record['sources']
    require(hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest() == record['source_digest'], 'source lock digest mismatch')
    require(all(sha(root / rel) == h for rel, h in sources.items()), 'source bytes changed')
    print(json.dumps({'record_sha256': sha(args.record), 'status': record['status'], 'source_count': len(sources),
                      'error': record.get('error'), 'steps_by_arm': {arm: sum(row['optimizer_step'] for row in run['steps'])
                                                                   for arm, run in record['arms'].items()}}, indent=2))
    if record['status'] != 'completed':
        raise SystemExit(1)
    require(record['held_out'] is False, 'unexpected held-out evaluation')
    update, development = record['updates'], record['development']
    experiments = root / 'experiments'
    pair = experiments / 'paired-gt-v1'
    manifest_path = experiments / 'staged-v1/episodes-gt-v2/manifest.json'
    checkpoint_path = pair / 'runs/paired-v1/off/checkpoints/step-1000.pt'
    require(sha(pair / 'telemetry-plan-v1.json') == record['protocol_sha256'], 'recipe digest mismatch')
    require(sha(checkpoint_path) == record['checkpoint_sha256'], 'checkpoint digest mismatch')
    require(sha(manifest_path) == record['manifest_sha256'], 'manifest digest mismatch')
    manifest = json.loads(manifest_path.read_text())
    for row in update + development:
        source = manifest['episode_records'][row['index']]
        require(all(row[key] == source[key] for key in ('index', 'sha256', 'class_id', 'support_patient', 'query_patient')),
                'episode binding metadata mismatch')
        require(sha(manifest_path.parent / source['path']) == row['sha256'], 'episode archive digest mismatch')
    update_patients = {row[k] for row in update for k in ('support_patient', 'query_patient')}
    dev_patients = {row[k] for row in development for k in ('support_patient', 'query_patient')}
    require(not (update_patients & dev_patients), 'update and endpoint patient overlap')
    require((update_patients | dev_patients) <= set(manifest['split']['train_ids']), 'patient outside training split')
    require({row['class_id'] for row in update + development} <= set(manifest['split']['train_classes']), 'non-training class')
    require(len(update) == record['updates_per_arm'] == 40 and len(development) == 12, 'unexpected counts')
    arms = ADAPTIVE_ARMS if 'radius' in record else MATCHED_ARMS
    require(set(record['arms']) == set(arms), 'unexpected arms')
    for arm in arms:
        run = record['arms'][arm]
        require(run['completed'] and [row['episode'] for row in run['steps']] == [row['index'] for row in update], 'unexpected update stream')
        require(all(row['optimizer_step'] and math.isfinite(row['ce_per_class']) for row in run['steps']), 'invalid update')
        if record.get('crr_enabled'):
            require(all(row.get('bank_update') is True for row in run['steps']), 'missing CRR bank update')
    if 'warmup_passes' in record:
        warmup = record['warmup']
        expected_warmup = [row['index'] for row in update] * record['warmup_passes']
        require(warmup['completed'] and [row['episode'] for row in warmup['steps']] == expected_warmup,
                'unexpected shared warmup stream')
        require(all(row['optimizer_step'] and row['bank_update'] and math.isfinite(row['ce_per_class'])
                    for row in warmup['steps']), 'invalid shared warmup step')
        require(warmup['after'] == record['before'], 'mismatched shared checkpoint score')
        require(all(record['arms'][arm]['initial_model_sha256'] == warmup['terminal_model_sha256'] for arm in arms),
                'arm does not start from shared trained CRR state')
        for key in ('shared_checkpoint', 'prediction_archive'):
            artifact = record[key]
            require(sha(args.record.with_name(artifact['name'])) == artifact['sha256'], f'{key} digest mismatch')
    cluster = record['arms'][arms[-1]]['steps']
    if arms == MATCHED_ARMS:
        alp = record['arms']['alp_distance']['steps']
        require(all(a['centers'] == c['centers'] for a, c in zip(alp, cluster, strict=True)), 'center-count mismatch')
        for row in cluster:
            require(len(row['support_occupancy']) == row['centers'] and sum(row['support_occupancy']) == row['support_fg_rows'], 'invalid occupancy')
        attribution = {}
    else:
        for row in cluster:
            require(len(row['members']) == len(row['query_fg_occupancy']) == row['centers'], 'invalid center counts')
            require(sum(row['members']) + row['unsupported_rows'] == row['support_fg_rows'], 'invalid support occupancy')
            require(sum(row['query_fg_occupancy']) == row['query_fg_rows'], 'invalid query occupancy')
            require(row['linkage_merges'] == row['support_fg_rows'] - 1, 'invalid linkage tree size')
        attribution = {}
        target_ratio = record.get('target_auxiliary_gradient_ratio', 0.1)
        require(target_ratio in (0.1, 0.15, 0.25), 'invalid declared gradient ratio')
        for arm in arms[1:]:
            ratio = [row['weighted_gradient_ratio'] for row in record['arms'][arm]['steps']]
            require(math.isclose(ratio[0], target_ratio) and all(math.isfinite(v) and v >= 0 for v in ratio), 'invalid gradient calibration')
            if record.get('auxiliary_scale_policy') in ('per_update_10pct_primary_parameter_gradient_norm',
                                                        'per_update_primary_parameter_gradient_norm'):
                require(all(math.isclose(v, target_ratio) for v in ratio), 'per-update gradient ratio mismatch')
                for row in record['arms'][arm]['steps']:
                    require(row['primary_gradient_norm'] > 0 and row['auxiliary_gradient_norm'] > 0 and
                            math.isclose(row['coefficient'] * row['auxiliary_gradient_norm'] / row['primary_gradient_norm'], target_ratio),
                            'invalid coefficient for matched gradient norms')
            attribution[arm] = {'first': ratio[0], 'min': min(ratio), 'median': statistics.median(ratio), 'max': max(ratio)}
    print(json.dumps({'endpoint': summarize_at_endpoint(record, arms),
                      'auxiliary_to_primary_gradient_ratio': attribution,
                      'cluster_center_count_histogram': {k: sum(row['centers'] == k for row in cluster) for k in sorted({row['centers'] for row in cluster})},
                      'single_center_steps': sum(row['centers'] == 1 for row in cluster),
                      'mean_fit_ms': statistics.mean(row['fit_ms'] for row in cluster),
                      'mean_select_and_transfer_ms': statistics.mean(row['select_and_transfer_ms'] for row in cluster),
                      'mean_step_seconds_by_arm': {arm: statistics.mean(row['step_seconds'] for row in record['arms'][arm]['steps']) for arm in arms},
                      **{k: record[k] for k in ('xpu_peak_allocated_bytes', 'xpu_peak_reserved_bytes', 'host_peak_rss_kib')}}, indent=2))


if __name__ == '__main__':
    main()
