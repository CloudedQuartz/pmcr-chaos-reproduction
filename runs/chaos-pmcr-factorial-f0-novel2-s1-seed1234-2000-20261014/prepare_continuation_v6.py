"""Fresh snapshot-cleanup correction with cumulative, never-reset resource counters."""
import copy
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parent
OLD = R/'experimental-clip1-pilot-v5-strict'
NEW = R/'experimental-clip1-pilot-v6-strict'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def size(path):
    return path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def create(path, value):
    with open(path, 'x') as stream:
        stream.write(value)


def main():
    frozen = json.loads((OLD/'contract.json').read_text())
    for name, expected in frozen['sources'].items():
        if sha(OLD/name) != expected:
            raise ValueError(f'closed v5 source changed: {name}')
    failed = json.loads((OLD/'experimental_report.json').read_text())
    if failed['status'] != 'stopped-failed-gate' or failed['error'] != 'checkpoint save has pending gradients':
        raise ValueError('closed v5 failure identity differs')
    if not all(failed['checks'].values()) or len(failed['gates']['001']) != 6 or len(failed['gates']['111']) != 6:
        raise ValueError('closed v5 integrity/gate evidence differs')
    budget = failed['budget']
    if (budget['attempted_optimizer_calls'], budget['completed_optimizer_calls']) != (4, 4):
        raise ValueError('v5 physical optimizer ledger differs')
    old_ledger = json.loads((R/'resource-ledger-v5.json').read_text())
    prior_seconds = old_ledger['prior_elapsed_seconds']+budget['elapsed_seconds']
    prior_calls = old_ledger['prior_attempted_optimizer_calls']+4
    new_seconds, new_calls, endpoint = 1250, 196, 94
    headroom = 1800-new_seconds-prior_seconds
    if prior_calls != 20 or prior_calls+8+2*endpoint != 216 or headroom <= 100:
        raise ValueError('revised fixed resource arithmetic differs')
    source = (OLD/'run.py').read_text()
    before = '''def snapshot_checked(controller, directory, budget, *, expected_step, phase, schema):
    path = directory / f"checkpoint-{expected_step:08d}.pt"
'''
    after = '''def snapshot_checked(controller, directory, budget, *, expected_step, phase, schema):
    # train_step commits SGD/memory/scheduler but intentionally retains gradients.
    # Gradients are transient, never part of the checkpoint or next-step state.
    controller._require_execution()
    controller.optimizer.zero_grad(set_to_none=True)
    path = directory / f"checkpoint-{expected_step:08d}.pt"
'''
    if source.count(before) != 1:
        raise ValueError('snapshot cleanup insertion boundary differs')
    source = source.replace(before, after, 1)
    changes = {'PILOT_STEPS = 96': 'PILOT_STEPS = 94', 'PRIOR_UPDATES = 16': 'PRIOR_UPDATES = 20',
        'MAX_UPDATES = 200': 'MAX_UPDATES = 196', 'PHASE_SECONDS = 1400': 'PHASE_SECONDS = 1250',
        '(8, 96, 96, MAX_UPDATES, 216)': '(8, 94, 94, MAX_UPDATES, 216)',
        '262.83894662399507': repr(prior_seconds), '137.16105337600493': repr(headroom)}
    for before, after in changes.items():
        if source.count(before) != 1:
            raise ValueError(f'nonunique resource/version boundary: {before}')
        source = source.replace(before, after, 1)
    source = source.replace('v5', 'v6').replace('matched 96-update', 'matched 94-update')
    NEW.mkdir(exist_ok=False)
    create(NEW/'run.py', source)
    tests = (OLD/'test_driver.py').read_text().replace('v5', 'v6')
    tests = tests.replace('"prior_updates": 16', '"prior_updates": V4["PRIOR_UPDATES"]')
    tests = tests.replace('"prior_attempted_optimizer_calls": 16', '"prior_attempted_optimizer_calls": V4["PRIOR_UPDATES"]')
    tests = tests.replace('"prior_completed_optimizer_calls": 16', '"prior_completed_optimizer_calls": V4["PRIOR_UPDATES"]')
    tests = tests.replace('16 // 6', 'V4["PRIOR_UPDATES"] // 6').replace('16 % 6', 'V4["PRIOR_UPDATES"] % 6')
    create(NEW/'test_driver.py', tests)
    create(NEW/'test_logging.py', (OLD/'test_logging.py').read_text().replace('v5', 'v6'))
    contract = json.loads((R/'continuation-contract-v5.json').read_text())
    contract.update(kind='preregistered-budget-preserving-strict-matched-pilot-v6',
        prior_attempted_optimizer_calls=prior_calls, prior_completed_optimizer_calls=prior_calls,
        new_fresh_baseline_pilot_optimizer_calls=endpoint, new_fresh_full_model_pilot_optimizer_calls=endpoint,
        new_maximum_optimizer_calls=new_calls, new_maximum_cooperative_seconds=new_seconds,
        prior_recorded_accelerator_seconds_including_v1=prior_seconds,
        unallocated_setup_finalization_seconds=headroom,
        new_checkpoint_roles=['full-replay-a4','full-replay-b2','full-replay-resumed4','fresh-baseline94','fresh-full94'],
        closed_parent_workflow={'path': str(OLD.relative_to(R)), 'report_sha256': sha(OLD/'experimental_report.json')},
        original_96_step_pilot='not run; v5 stopped after four replay calls, before serialization or pilots',
        snapshot_only_correction='Clear transient gradients after committed steps before serialization; checkpointed values, optimizer state, RNG and next-step math unchanged')
    create(R/'continuation-contract-v6.json', json.dumps(contract, indent=2, sort_keys=True))
    ledger = copy.deepcopy(old_ledger)
    ledger.update(kind='conservative-all-prior-experimental-artifact-ledger-v6',
        prior_attempted_optimizer_calls=prior_calls, prior_completed_optimizer_calls=prior_calls,
        prior_elapsed_seconds=prior_seconds, contract_path='continuation-contract-v6.json',
        contract_sha256=sha(R/'continuation-contract-v6.json'))
    ledger['prior_artifact_paths'] = list(dict.fromkeys(old_ledger['prior_artifact_paths']+[
        'experimental-clip1-pilot-v5-strict','continuation-contract-v5.json','resource-ledger-v5.json','prepare_continuation_v5.py']))
    ledger['artifact_paths'] = list(dict.fromkeys(old_ledger['artifact_paths']+[
        'experimental-clip1-pilot-v6-strict','continuation-contract-v6.json','resource-ledger-v6.json','prepare_continuation_v6.py']))
    ledger['prior_reports'].append({'path': str((OLD/'experimental_report.json').relative_to(R)),
        'sha256': sha(OLD/'experimental_report.json'), 'attempted_optimizer_calls': 4,
        'completed_optimizer_calls': 4, 'elapsed_seconds': budget['elapsed_seconds'], 'status': failed['status']})
    ledger['prior_directory_bytes'] = {name: size(R/name) for name in ledger['prior_artifact_paths']}
    ledger['prior_artifact_bytes_at_preparation'] = sum(ledger['prior_directory_bytes'].values())
    current = sum(size(R/name) for name in ledger['artifact_paths'])
    if current+ledger['future_reservation_bytes'] >= 4*1024**3:
        raise ValueError('unchanged aggregate storage cap cannot accommodate v6')
    ledger['current_aggregate_bytes_at_preparation'] = current
    ledger['forecast_remaining_bytes_before_ledger_publication'] = 4*1024**3-current-ledger['future_reservation_bytes']
    create(R/'resource-ledger-v6.json', json.dumps(ledger, indent=2, sort_keys=True))
    print(json.dumps({'prior_calls':prior_calls,'new_calls':new_calls,'endpoint':endpoint,
                      'prior_seconds':prior_seconds,'new_seconds':new_seconds,'headroom_seconds':headroom},indent=2))


if __name__ == '__main__':
    main()
