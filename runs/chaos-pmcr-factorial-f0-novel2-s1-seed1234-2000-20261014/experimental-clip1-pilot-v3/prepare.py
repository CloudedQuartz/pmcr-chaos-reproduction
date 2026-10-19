"""One-time, exclusive derivation of a device-alias harness correction.

No source in v2 is changed. The model/diagnostic arithmetic is copied verbatim;
only concrete-device comparison and remaining aggregate resource enforcement
are changed. Every source replacement must match exactly once.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent/'experimental-clip1-pilot-v2'
EXPECTED = 'e1dd0d0205313176b000ad29f52d5ccd7bb98418c150d771ee4a1438f2e05a0d'


def main():
    raw = (V2/'run.py').read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError('frozen v2 driver differs')
    source = raw.decode()
    prior = json.loads((V2/'experimental_report.json').read_text())
    if prior['budget']['attempted_optimizer_calls'] != 0 or prior['budget']['elapsed_seconds'] >= 30:
        raise ValueError('remaining aggregate budget assumption differs')
    if prior['failed_episode']['transport']['device'] != 'xpu:0':
        raise ValueError('device-alias failure evidence differs')
    replacements = [
        ('transport.device != device', 'transport.device != next(model.parameters()).device'),
        ('class Budget(V1[\'Budget\']):\n    def check_storage(self, reserve=0):',
         "PRIOR_ROOT = PARENT/'experimental-clip1-pilot-v2'\n\n\ndef prior_bytes():\n    return sum(p.stat().st_size for p in PRIOR_ROOT.rglob('*') if p.is_file())\n\n\nclass Budget(V1['Budget']):\n    def __init__(self, root, **kwargs):\n        # 15.22s used; 1700s leaves >84s for native setup/finalization.\n        kwargs.setdefault('seconds', 1700)\n        super().__init__(root, **kwargs)\n\n    def check_storage(self, reserve=0):"),
        ('return super().check_storage(reserve + REPORT_RESERVE)',
         'return super().check_storage(reserve + REPORT_RESERVE + prior_bytes())'),
        ('if len(data) > REPORT_RESERVE or size+len(data) > 4*1024**3:',
         'if len(data) > REPORT_RESERVE or size+len(data)+prior_bytes() > 4*1024**3:'),
        ("'source-after.json', 'run.py', 'diagnostics.py', 'test_diagnostics.py', 'test_driver.py', '__pycache__'}",
         "'source-after.json', 'run.py', 'diagnostics.py', 'test_diagnostics.py', 'test_driver.py', 'prepare.py', 'derivation.json', 'test_device_alias.py', '__pycache__'}"),
        ("metadata_pins = {str(path.resolve()): _sha256_file(path) for path in protected_paths}",
         "protected_paths += [root/'prepare.py', root/'derivation.json']\n    protected_paths += [p for p in PRIOR_ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts]\n    metadata_pins = {str(path.resolve()): _sha256_file(path) for path in protected_paths}"),
        ("'kind': 'separate-clip1-matched-pilot-v2'", "'kind': 'separate-clip1-matched-pilot-v3-device-alias-fix'"),
        ("'prior_failed_workflow_remains_closed': True,", "'prior_failed_workflow_remains_closed': True,\n              'aggregate_prior_seconds': 15.212665511000523, 'current_runtime_limit_seconds': 1700,\n              'aggregate_prior_optimizer_calls': 0, 'aggregate_artifacts': 'v2 plus v3 including reports/archive/temp files',"),
        ("sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) < 4*1024**3}",
         "sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + prior_bytes() < 4*1024**3}"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f'nonunique derivation replacement: {old!r}')
        source = source.replace(old, new, 1)
    outputs = {'run.py': source.encode()}
    for name in ('diagnostics.py', 'test_diagnostics.py', 'test_driver.py', 'approval.json', 'experiment_spec.json'):
        outputs[name] = (V2/name).read_bytes()
    for name, data in outputs.items():
        with open(ROOT/name, 'xb') as stream:
            stream.write(data)
    derivation = {'kind': 'device-alias-only-harness-correction-plus-aggregate-resource-accounting',
                  'v2_driver_sha256': EXPECTED,
                  'model_and_diagnostic_math_changed': False,
                  'replacements': [{'old': old, 'new': new} for old, new in replacements],
                  'remaining_native_seconds': 1700,
                  'prior_native_seconds': prior['budget']['elapsed_seconds'],
                  'prior_physical_updates': 0,
                  'aggregate_optimizer_limit': 216,
                  'aggregate_artifact_limit': 4294967296,
                  'file_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in outputs.items()}}
    with open(ROOT/'derivation.json', 'x') as stream:
        json.dump(derivation, stream, indent=2, sort_keys=True)
    print(json.dumps({'derived_new_files': sorted(outputs), 'no_existing_file_changed': True}, indent=2))


if __name__ == '__main__':
    main()
