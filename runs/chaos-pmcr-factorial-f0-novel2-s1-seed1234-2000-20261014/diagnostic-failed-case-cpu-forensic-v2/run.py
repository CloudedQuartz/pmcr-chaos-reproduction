"""Fresh reporting-only CPU forensics; the prior CPU and XPU failures stay closed.

Reuses the original explicit CPU probe and unchanged forward/gradient checks.
Only provenance selection (the declared reporting-v2 source set) and exception
observation differ. No training, normalization, threshold, or gate is changed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from pmcr.reproduction import diagnose_be as be, diagnose_history as history

V2 = PARENT / 'diagnostic-reporting-fix-v2'
V2_SHA = '34f47112c4401d3cdc0434073f434494e8888bce9e6e1206def3b85742675aea'
CPU1 = PARENT / 'diagnostic-failed-case-cpu-parity-v1'
ARCHIVE = PARENT / 'experimental-clip1-pilot-v1'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    if {p.name for p in ROOT.iterdir()} != {'run.py'}:
        raise ValueError('forensic-v2 is single-use and refuses existing output')
    start = time.monotonic()
    if sha(V2/'source-after-v2.json') != V2_SHA:
        raise ValueError('reviewed diagnostic-v2 source manifest differs')
    version = json.loads((V2/'source-after-v2.json').read_text())
    before = json.loads((V2/'source-before.json').read_text())
    if version['changed_original_paths'] != ['pmcr/reproduction/diagnose_be.py']:
        raise ValueError('reporting-only change boundary differs')
    if set(version['files']) != set(before['files']) | {'tests/test_pmcr_be_reporting_v2.py'}:
        raise ValueError('reporting-v2 source inventory differs')
    protected = {str(REPO/name): value for name, value in version['files'].items()}
    protected.update(before['protected_artifacts'])
    protected[str(CPU1/'run.py')] = '73762d0f514a82ad02b3ce8df2a311e42747087a27640d78144105a5a12dc7bb'
    protected[str(V2/'source-after-v2.json')] = V2_SHA
    protected[str(Path(__file__).resolve())] = sha(Path(__file__).resolve())
    if any(sha(path) != value for path, value in protected.items()):
        raise ValueError('source or preserved-failure pin mismatch')
    captured = {'kind': 'failed-case-cpu-forensic-v2', 'device': 'cpu',
                'scope': 'same CPU case and model math; observe report before existing rejection',
                'diagnostic_version': 2, 'real_optimizer_calls': 0,
                'prior_failures_retained': True, 'gates_or_tolerances_changed': False,
                'probe_source_sha256': protected[str(Path(__file__).resolve())]}
    original_run_path = runpy.run_path
    original_summary = be.decomposition_summary
    error = None

    def validate_reporting_sources(original_manifest):
        if original_manifest['files'] != before['files']:
            raise ValueError('the original source inventory is not the archived baseline')
        if any(sha(REPO/name) != value for name, value in version['files'].items()):
            raise ValueError('reporting-v2 source hash mismatch')
        result = dict(version['files'])
        result[(V2/'source-after-v2.json').relative_to(REPO).as_posix()] = V2_SHA
        return result

    def import_original_driver(path, *args, **kwargs):
        result = original_run_path(path, *args, **kwargs)
        if Path(path).resolve() == (ARCHIVE/'run.py').resolve():
            result['validate_source_manifest'] = validate_reporting_sources
        return result

    def observe_summary(*args, **kwargs):
        try:
            result = original_summary(*args, **kwargs)
            captured['decomposition_status'] = 'passed'
            captured['decomposition_report'] = result
            return result
        except be.DecompositionAdditivityError as failure:
            captured['decomposition_status'] = 'rejected_unchanged_additivity_check'
            captured['decomposition_report'] = failure.report
            captured['failed_checks'] = list(failure.failures)
            raise

    base = original_run_path(str(CPU1/'run.py'), run_name='import_original_cpu_probe')
    function = base['main']
    function.__globals__['ROOT'] = ROOT
    try:
        with patch.object(runpy, 'run_path', side_effect=import_original_driver), \
                patch.object(be, 'decomposition_summary', side_effect=observe_summary):
            function()
    except BaseException as failure:
        error = failure
        captured['underlying_probe_error'] = f'{type(failure).__name__}: {failure}'
    finally:
        captured['elapsed_seconds'] = time.monotonic() - start
        try:
            captured['protected_sources_and_prior_failures_unchanged'] = all(
                sha(path) == value for path, value in protected.items())
            if not captured['protected_sources_and_prior_failures_unchanged']:
                raise RuntimeError('forensic protected-artifact invariant failed')
            scan = history._scan_report(captured)
            if scan['tensors'] or scan['non_finite']:
                raise RuntimeError(f'invalid tensor/nonfinite forensic payload: {scan}')
            if (ROOT/'cpu_parity_report.json').exists():
                probe_report = json.loads((ROOT/'cpu_parity_report.json').read_text())
                captured['probe_summary'] = {key: probe_report.get(key) for key in (
                    'status', 'error', 'real_forward_calls', 'real_optimizer_calls',
                    'exact_initial_state_matched', 'episode_fingerprint',
                    'cpu_global_rng_restored', 'cleanup_errors')}
            captured['status'] = (
                'captured_rejected_decomposition' if captured.get('decomposition_status') ==
                'rejected_unchanged_additivity_check' and error is not None
                else 'completed_forensics' if error is None
                else 'aborted_after_passing_decomposition' if captured.get('decomposition_status') == 'passed'
                else 'aborted_without_decomposition')
        except BaseException as final_error:
            captured['finalization_error'] = f'{type(final_error).__name__}: {final_error}'
            captured['status'] = 'aborted_forensics'
            if error is None:
                error = final_error
        try:
            with open(ROOT/'forensic_report.json', 'x', encoding='utf-8') as stream:
                json.dump(captured, stream, indent=2, sort_keys=True, allow_nan=False)
            print(json.dumps({key: captured.get(key) for key in (
                'status', 'decomposition_status', 'failed_checks', 'elapsed_seconds',
                'protected_sources_and_prior_failures_unchanged', 'probe_summary')}, indent=2), flush=True)
        except BaseException as publication_error:
            if error is None:
                error = publication_error
    if error is not None:
        raise error


if __name__ == '__main__':
    main()
