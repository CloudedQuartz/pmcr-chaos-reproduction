"""Derive a fresh logging-only correction; preserve the closed v4 failure."""
import copy
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parent
OLD = R/'experimental-clip1-pilot-v4-strict'
NEW = R/'experimental-clip1-pilot-v5-strict'
OLD_RUN_SHA = 'ccd16fd58e3eac4ca4ca394f564d1c9ebf4e55f32262a477d275ed4c2832bef0'
OLD_TEST_SHA = '84deaf3e3b931ce7e3447610902c66c032c64c1c0742fd16615295fc853e713b'

METRICS = '''def strict_diagnostic_metrics(logits, target):
    """Execute the original metric expressions, replacing only their CE kernel."""
    prior = D["diag"].foreground_metrics
    namespace = dict(prior.__globals__)
    functional = types.SimpleNamespace(**vars(namespace["F"]))
    functional.cross_entropy = lambda values, labels: _categorical_cross_entropy(
        values, labels, COMPOSITE_CE)
    namespace["F"] = functional
    clone = types.FunctionType(prior.__code__, namespace, prior.__name__,
                               prior.__defaults__, prior.__closure__)
    return clone(logits, target)


def strict_readonly(controller, spec, budget, *, decomposition=False, gradients=True):
    prior = _load_v3()["readonly_episode"]
    clone = clone_with_ablation(prior, controller, prior.__globals__["ablation_loss"])
    diagnostic = types.SimpleNamespace(**vars(prior.__globals__["diag"]))
    diagnostic.foreground_metrics = strict_diagnostic_metrics
    clone.__globals__["diag"] = diagnostic
    return clone(controller, spec, budget, decomposition=decomposition, gradients=gradients)
'''


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def size(path):
    return path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def exclusive(path, data):
    with open(path, 'x') as stream:
        stream.write(data)


def main():
    if sha(OLD/'run.py') != OLD_RUN_SHA or sha(OLD/'test_driver.py') != OLD_TEST_SHA:
        raise ValueError('closed v4 source changed')
    failure = json.loads((OLD/'experimental_report.json').read_text())
    if failure['status'] != 'aborted' or not all(failure['checks'].values()):
        raise ValueError('closed v4 failure identity/integrity differs')
    if failure['budget']['attempted_optimizer_calls'] != 0 or failure['budget']['completed_optimizer_calls'] != 0:
        raise ValueError('v4 unexpectedly consumed optimizer calls')
    old_ledger = json.loads((R/'resource-ledger-v4.json').read_text())
    prior_seconds = old_ledger['prior_elapsed_seconds']+failure['budget']['elapsed_seconds']
    headroom = 1800-1400-prior_seconds
    source = (OLD/'run.py').read_text()
    old = '''def strict_readonly(controller, spec, budget, *, decomposition=False, gradients=True):
    prior = _load_v3()["readonly_episode"]
    clone = clone_with_ablation(prior, controller, prior.__globals__["ablation_loss"])
    return clone(controller, spec, budget, decomposition=decomposition, gradients=gradients)
'''
    if source.count(old) != 1:
        raise ValueError('readonly adapter boundary is not unique')
    source = source.replace(old, METRICS, 1)
    marker = 'from pmcr.reproduction.execution import COMPOSITE_CE, STRICT_EXECUTION_POLICY, execution_policy_metadata\n'
    if source.count(marker) != 1:
        raise ValueError('canonical CE import boundary is not unique')
    source = source.replace(marker, marker+'from pmcr.reproduction.losses import _categorical_cross_entropy\n', 1)
    marker = '    except BaseException as error:\n        sync()\n        if isinstance(error, tuple(_GATE_FAILURES)):'
    replacement = ('    except BaseException as error:\n        sync()\n'
                   '        diagnostic = getattr(error, "readonly_report", None)\n'
                   '        if diagnostic is not None:\n            report["failed_episode"] = diagnostic\n'
                   '        if isinstance(error, tuple(_GATE_FAILURES)):')
    if source.count(marker) != 1:
        raise ValueError('abort report boundary is not unique')
    source = source.replace(marker, replacement, 1)
    source = source.replace('v4', 'v5').replace('251.02638911399663', repr(prior_seconds)).replace('148.97361088600337', repr(headroom))
    NEW.mkdir(exist_ok=False)
    exclusive(NEW/'run.py', source)
    exclusive(NEW/'test_driver.py', (OLD/'test_driver.py').read_text().replace('v4', 'v5'))
    contract = json.loads((R/'continuation-contract-v4.json').read_text())
    contract['kind'] = contract['kind'].replace('v4', 'v5')
    contract['prior_recorded_accelerator_seconds_including_v1'] = prior_seconds
    contract['unallocated_setup_finalization_seconds'] = headroom
    contract['closed_parent_workflow'] = {'path': str(OLD.relative_to(R)), 'report_sha256': sha(OLD/'experimental_report.json')}
    contract['logging_only_correction'] = 'Original foreground_metrics cloned with canonical unweighted CE; outer /C and all non-CE expressions unchanged; no flag relaxation or production change'
    exclusive(R/'continuation-contract-v5.json', json.dumps(contract, indent=2, sort_keys=True))
    ledger = copy.deepcopy(old_ledger)
    ledger['kind'] = 'conservative-all-prior-experimental-artifact-ledger-v5'
    immutable = ['experimental-clip1-pilot-v4-strict', 'continuation-contract-v4.json',
                 'resource-ledger-v4.json', 'prepare_resource_ledger_v4.py']
    ledger['prior_artifact_paths'] = list(dict.fromkeys(old_ledger['prior_artifact_paths']+immutable))
    additions = ['experimental-clip1-pilot-v5-strict', 'continuation-contract-v5.json',
                 'resource-ledger-v5.json', 'prepare_continuation_v5.py']
    ledger['artifact_paths'] = list(dict.fromkeys(old_ledger['artifact_paths']+additions))
    ledger['prior_elapsed_seconds'] = prior_seconds
    ledger['prior_reports'].append({'path': str((OLD/'experimental_report.json').relative_to(R)),
        'sha256': sha(OLD/'experimental_report.json'), 'attempted_optimizer_calls': 0,
        'completed_optimizer_calls': 0, 'elapsed_seconds': failure['budget']['elapsed_seconds'], 'status': failure['status']})
    ledger['prior_directory_bytes'] = {name: size(R/name) for name in ledger['prior_artifact_paths']}
    ledger['prior_artifact_bytes_at_preparation'] = sum(ledger['prior_directory_bytes'].values())
    current = sum(size(R/name) for name in ledger['artifact_paths'])
    future = ledger['future_reservation_bytes']
    if current+future >= 4*1024**3:
        raise ValueError('v5 conservative forecast does not fit the unchanged aggregate cap')
    ledger['current_aggregate_bytes_at_preparation'] = current
    ledger['forecast_remaining_bytes_before_ledger_publication'] = 4*1024**3-current-future
    ledger['contract_path'] = 'continuation-contract-v5.json'
    ledger['contract_sha256'] = sha(R/'continuation-contract-v5.json')
    exclusive(R/'resource-ledger-v5.json', json.dumps(ledger, indent=2, sort_keys=True))
    derivation = {'closed_v4_source_sha256': OLD_RUN_SHA, 'closed_v4_report_sha256': sha(OLD/'experimental_report.json'),
        'new_source_sha256': sha(NEW/'run.py'), 'prior_seconds': prior_seconds,
        'prior_optimizer_calls': 16, 'new_phase_optimizer_calls': 200,
        'objective_architecture_optimizer_tolerances_and_flags_changed': False,
        'logging_ce_kernel_and_abort_reporting_only': True,
        'forecast_remaining_bytes': 4*1024**3-sum(size(R/name) for name in ledger['artifact_paths'])-future}
    print(json.dumps(derivation, indent=2))


if __name__ == '__main__':
    main()
