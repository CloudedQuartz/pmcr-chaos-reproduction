"""Build the immutable, exclusive aggregate ledger from preserved native evidence."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIOR = [
    'experimental-clip1-pilot-v1', 'experimental-clip1-pilot-v2', 'experimental-clip1-pilot-v3',
    'diagnostic-deterministic-replay-xpu-v1', 'diagnostic-deterministic-replay-xpu-v2',
    'diagnostic-bilinear-determinism-xpu-v1', 'diagnostic-composite-ce-v1',
    'diagnostic-reporting-fix-v2', 'diagnostic-failed-case-cpu-forensic-v2',
    'diagnostic-replay-cpu-v1', 'diagnostic-reference-boundary-cpu-v1',
    'diagnostic-failed-case-cpu-parity-v1', 'diagnostic-equation-contract-v1',
    'continuation-proposal-v1', 'deterministic-execution-proposal-v1',
]
NATIVE = [(name, 'experimental_report.json') for name in PRIOR[:3]] + [
    (name, 'deterministic_replay_report.json') for name in PRIOR[3:5]
] + [(PRIOR[5], 'operator_report.json'), (PRIOR[6], 'composite_ce_report.json')]
EXTRA = ['diagnostic-ssl-composite-ce-v1', 'experimental-clip1-pilot-v4-strict',
         'ssl-strict-execution-followup.md', 'continuation-contract-v4.json',
         'prepare_resource_ledger_v4.py', 'resource-ledger-v4.json',
         'full-coverage-contract-draft.md']


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def main():
    contract_path = ROOT/'continuation-contract-v4.json'
    contract = json.loads(contract_path.read_text())
    reports = []
    for folder, filename in NATIVE:
        path = ROOT/folder/filename
        report = json.loads(path.read_text())
        budget = report.get('budget', {})
        attempted = budget.get('attempted_optimizer_calls', 0)
        completed = budget.get('completed_optimizer_calls', 0)
        if not budget and report['optimizer_steps'] != 0:
            raise ValueError('operator-only proof unexpectedly updated parameters')
        elapsed = budget.get('elapsed_seconds', report.get('elapsed_seconds'))
        if elapsed is None or elapsed < 0:
            raise ValueError(f'unknown recorded runtime: {path}')
        reports.append({'path': str(path.relative_to(ROOT)), 'sha256': sha(path),
                        'attempted_optimizer_calls': attempted, 'completed_optimizer_calls': completed,
                        'elapsed_seconds': elapsed, 'status': report['status']})
    attempted = sum(item['attempted_optimizer_calls'] for item in reports)
    completed = sum(item['completed_optimizer_calls'] for item in reports)
    seconds = sum(item['elapsed_seconds'] for item in reports)
    if attempted != completed or attempted != 16:
        raise ValueError(f'unexpected physical update ledger: {attempted}/{completed}')
    if abs(seconds-contract['prior_recorded_accelerator_seconds_including_v1']) > 1e-9:
        raise ValueError('contract runtime arithmetic differs from original reports')
    if attempted+contract['new_maximum_optimizer_calls'] != contract['aggregate_maximum_optimizer_calls']:
        raise ValueError('contract aggregate update arithmetic differs')
    paths = PRIOR+EXTRA
    roots = {name: size(ROOT/name) for name in PRIOR}
    current = sum(size(ROOT/name) for name in paths)
    future = (contract['new_checkpoint_count']*contract['checkpoint_reservation_bytes']
              +contract['report_reservation_bytes']+contract['control_and_log_reservation_bytes'])
    if current+future >= contract['aggregate_maximum_artifact_bytes']:
        raise ValueError('conservative exact-byte five-checkpoint forecast cannot fit the aggregate cap')
    for name in PRIOR:
        if not (ROOT/name).is_dir():
            raise ValueError(f'chargeable preserved artifact directory missing: {name}')
    checks = [p for name in PRIOR for p in (ROOT/name).rglob('*.pt')]
    baseline_path = ROOT/'diagnostic-deterministic-replay-xpu-v2/deterministic_replay_report.json'
    baseline = json.loads(baseline_path.read_text())
    if baseline['status'] != 'passed_tested_deterministic_baseline_replay':
        raise ValueError('baseline certificate is not passed')
    if not all(baseline['checks'].values()) or not all(baseline['integrity_checks'].values()):
        raise ValueError('baseline certificate has a failed check')
    result = {'kind': 'conservative-all-prior-experimental-artifact-ledger-v4',
              'artifact_paths': paths, 'prior_artifact_paths': PRIOR,
              'prior_attempted_optimizer_calls': attempted, 'prior_completed_optimizer_calls': completed,
              'prior_elapsed_seconds': seconds, 'prior_reports': reports,
              'prior_artifact_bytes_at_preparation': sum(roots.values()), 'prior_directory_bytes': roots,
              'current_aggregate_bytes_at_preparation': current,
              'future_reservation_bytes': future,
              'forecast_remaining_bytes_before_ledger_publication': contract['aggregate_maximum_artifact_bytes']-current-future,
              'contract_path': contract_path.name, 'contract_sha256': sha(contract_path),
              'baseline_certificate_path': str(baseline_path.relative_to(ROOT)), 'baseline_certificate_sha256': sha(baseline_path),
              'existing_checkpoint_bytes': {str(p.relative_to(ROOT)): p.stat().st_size for p in sorted(checks)},
              'existing_checkpoint_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(checks)},
              'excluded': ['pre-budget cell-* factorial checkpoints/evaluations', 'immutable dataset/COCO/SSL inputs'],
              'counting': 'Apparent bytes of every existing file including caches and temporary files; current aggregate is recomputed at every runtime boundary. CPU-only work is not charged as accelerator time. No files are removed.'}
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False).encode()
    if current+future+len(payload) >= contract['aggregate_maximum_artifact_bytes']:
        raise ValueError('ledger publication would exhaust reserved headroom')
    with open(ROOT/'resource-ledger-v4.json', 'xb') as stream:
        stream.write(payload)
    print(json.dumps({'prior_attempted': attempted, 'prior_completed': completed, 'prior_seconds': seconds,
                      'prior_bytes': sum(roots.values()), 'all_current_bytes': current,
                      'forecast_remaining_after_ledger_bytes': contract['aggregate_maximum_artifact_bytes']-current-future-len(payload),
                      'ledger_sha256': sha(ROOT/'resource-ledger-v4.json')}, indent=2))


if __name__ == '__main__':
    main()
