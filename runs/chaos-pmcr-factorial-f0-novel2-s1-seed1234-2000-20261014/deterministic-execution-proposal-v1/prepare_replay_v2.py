"""Exclusive derivation of the same eight-update replay with versioned policy."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
OLD = PARENT/'diagnostic-deterministic-replay-xpu-v1'
NEW = PARENT/'diagnostic-deterministic-replay-xpu-v2'

FRESH = '''def strict_fresh_controller(common, volumes, directory, arm, *, resume=None):
    if directory.exists():
        raise ValueError(f'stage directory is not fresh: {directory}')
    directory.mkdir()
    config = fit.PMCRConfig(processed=common['processed'], run_dir=str(directory),
        ssl_init=common['ssl_init'], fold=0, novel_class=2, setting=1, steps=100,
        seed=1234, device='xpu', arm=arm, dice_enabled=True, shots=1,
        recipe=fit.EXPERIMENTAL_RECIPE, execution_policy=STRICT_EXECUTION_POLICY,
        snapshot_every=0, log_every=1, resume=None if resume is None else str(resume))
    D['augment'].reseed(config.seed)
    device = fit.resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('native XPU required; no fallback')
    sampler = fit._build_sampler(config, volumes)
    model = fit._default_model_factory(config, device)
    controller = fit.PMCRController(config, model, volumes, sampler=sampler)
    if resume is None:
        controller._initialize_source()
        label = '001' if arm == 'baseline' else '111'
        legacy = fit.read_checkpoint(PARENT/f'cell-{label}'/'checkpoint-00000000.pt')
        changed = {'pcm.v_support.weight', 'pcm.v_query.weight', 'pcm.v_joint.weight'}
        D['compare_state']({n: v for n, v in legacy['model'].items() if n not in changed},
                           {n: v for n, v in model.state_dict().items() if n not in changed},
                           label='unchanged initial source weights')
        del legacy
    else:
        controller._restore(resume)
    expected = {'baseline': (False, False), 'both': (True, True)}[arm]
    if (model.pcm_enabled, model.crr_enabled) != expected:
        raise D['GateFailure']('incorrect model arm')
    if model.pcm.channels != 256 or model.pcm.prototypes != 16:
        raise D['GateFailure']('reduced architecture is prohibited')
    for name, parameter in model.named_parameters():
        active = not ((name.startswith('pcm.') and not expected[0])
                      or (name.startswith('crr.') and not expected[1]))
        if parameter.requires_grad != active:
            raise D['GateFailure'](f'incorrect trainability: {name}')
    return controller


def strict_replay_fields(left, right, *, continuation=False):
    D['compare_state'](left['execution_policy'], right['execution_policy'], label='execution policy')
    D['replay_fields'](left, right, continuation=continuation)


'''


def main():
    report = json.loads((OLD/'deterministic_replay_report.json').read_text())
    source_path = OLD/'run.py'
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if digest != report['source_sha256'][str(source_path.resolve())]:
        raise ValueError('preserved first deterministic replay source changed')
    if report['budget']['attempted_optimizer_calls'] != 0:
        raise ValueError('prior deterministic attempt unexpectedly updated parameters')
    source = source_path.read_text()
    original_source = source
    old = "from pmcr.reproduction.data import ChaosVolumes\n"
    new = old + "from pmcr.reproduction.execution import STRICT_EXECUTION_POLICY, execution_policy_metadata\n"
    if source.count(old) != 1:
        raise ValueError('nonunique policy import insertion')
    source = source.replace(old, new, 1)
    old = "POLICY = {'deterministic_algorithms': True, 'warn_only': False,\n          'model_recipe_changed': False, 'cross_mode_bitwise_forward_identity_claimed': False}"
    new = "POLICY = {**execution_policy_metadata(STRICT_EXECUTION_POLICY),\n          'objective_changed': False, 'cross_mode_bitwise_forward_identity_claimed': False}"
    if source.count(old) != 1:
        raise ValueError('nonunique execution metadata replacement')
    source = source.replace(old, new, 1)
    if source.count("D['fresh_controller'](") != 3 or source.count("D['replay_fields'](") != 4:
        raise ValueError('unexpected replay orchestration call inventory')
    source = source.replace("D['fresh_controller'](", 'strict_fresh_controller(')
    source = source.replace("D['replay_fields'](", 'strict_replay_fields(')
    if source.count('def main():') != 1:
        raise ValueError('nonunique strict factory insertion')
    source = source.replace('def main():', FRESH+'def main():', 1)
    old = "'kind': 'fresh-strict-deterministic-baseline-replay-diagnostic'"
    if source.count(old) != 1:
        raise ValueError('nonunique version label')
    source = source.replace(old, "'kind': 'fresh-versioned-strict-composite-ce-baseline-replay-v2'", 1)
    old = "prior_paths = [PARENT/'experimental-clip1-pilot-v3'/'experimental_report.json',"
    new = "prior_paths = [PARENT/'diagnostic-deterministic-replay-xpu-v1'/'deterministic_replay_report.json',\n                   PARENT/'diagnostic-composite-ce-v1'/'composite_ce_report.json',\n                   PARENT/'experimental-clip1-pilot-v3'/'experimental_report.json',"
    if source.count(old) != 1:
        raise ValueError('nonunique prior proof pin insertion')
    source = source.replace(old, new, 1)
    NEW.mkdir(exist_ok=False)
    with open(NEW/'run.py', 'x') as out:
        out.write(source)
    # Keep the single-use execution directory source-only until actual launch.
    derivation = {'kind': 'same-eight-update-replay-with-explicit-verified-CE-execution-policy',
                  'old_driver_sha256': digest,
                  'new_driver_sha256': hashlib.sha256(source.encode()).hexdigest(),
                  'old_source_bytes': len(original_source.encode()),
                  'model_objective_architecture_optimizer_and_tolerances_changed': False,
                  'floating_point_execution_changed': True,
                  'limits': {'physical_updates': 8, 'cooperative_seconds': 120, 'artifact_bytes': 1288490188}}
    with open(HERE/'replay-v2-derivation.json', 'x') as out:
        json.dump(derivation, out, indent=2, sort_keys=True)
    print(json.dumps(derivation, indent=2))


if __name__ == '__main__':
    main()
