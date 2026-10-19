"""Separate authorized matched pilot; same recipe, FG conflict logged only.

Historical v1 remains failed. Exact forward nodes enable numerical adjudication
without changing a model gradient, loss, tolerance, initialization or optimizer.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
from contextlib import ExitStack

import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))
from diagnostics import capture_exact_be_nodes, residual_vjp_adjudication
from pmcr.reproduction import diagnose as diag, diagnose_be as be, diagnose_history as history, fit
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.optimization import ProposedStepError, clip_global_gradients, guard_sgd_step
from pmcr.reproduction.train import capture_rng_state, restore_rng_state, _sha256_file

V1_PATH = PARENT/'experimental-clip1-pilot-v1'/'run.py'
# The reused controller/replay/budget routines are pinned by this experiment's
# source inventory before any model is created, and never patched on disk.
V1 = runpy.run_path(str(V1_PATH), run_name='reused_v1_routines')
BudgetStop, GateFailure = (V1[name] for name in ('BudgetStop', 'GateFailure'))
SSL_SHA, MANIFEST_SHA = V1['SSL_SHA'], V1['MANIFEST_SHA']
compare_state = V1['compare_state']
REPORT_RESERVE = 16*1024**2


PRIOR_ROOT = PARENT/'experimental-clip1-pilot-v2'


def prior_bytes():
    return sum(p.stat().st_size for p in PRIOR_ROOT.rglob('*') if p.is_file())


class Budget(V1['Budget']):
    def __init__(self, root, **kwargs):
        # 15.22s used; 1700s leaves >84s for native setup/finalization.
        kwargs.setdefault('seconds', 1700)
        super().__init__(root, **kwargs)

    def check_storage(self, reserve=0):
        # Preserve space for bounded failure/final reports, even at a stop.
        return super().check_storage(reserve + REPORT_RESERVE + prior_bytes())


def write_json(path, payload):
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode('utf-8')
    size = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if len(data) > REPORT_RESERVE or size+len(data)+prior_bytes() > 4*1024**3:
        raise BudgetStop('report publication would exceed the artifact cap')
    with open(path, 'xb') as stream:
        stream.write(data)


def readonly_episode(controller, spec, budget, *, decomposition=False, gradients=True):
    """Original v1 safeguards, with explicit FG logging and exact-node evidence."""
    model, device = controller.model, controller.device
    saved = diag.snapshot_state(model)
    before = history._value_digest(model.state_dict())
    versions = {n: int(p._version) for n, p in model.named_parameters()}
    rng = capture_rng_state()
    rng_sha = history._value_digest(rng)
    assigned = False
    result = {'fingerprint': spec['fingerprint'], 'class_id': spec['class_id']}
    gate_error = primary = None
    nodes = None
    try:
        budget.check()
        if any(p.grad is not None for p in model.parameters()):
            raise GateFailure('readonly probe requires empty gradients')
        model.train()
        with ExitStack() as stack:
            basis = live = None
            if model.pcm_enabled:
                basis = stack.enter_context(diag._method_capture(model.pcm))
                live = stack.enter_context(be.capture_live_sinkhorn(model.pcm))
                if decomposition:
                    nodes = stack.enter_context(capture_exact_be_nodes(model.pcm))
            outputs = model(spec['support_images'].to(device), spec['support_masks'].to(device),
                            spec['query_image'].to(device), bank_class_id=spec['class_id']-1,
                            compute_auxiliary=True)
        target = spec['query_mask'].to(device)
        losses = ablation_loss(outputs, target, pcm_enabled=model.pcm_enabled, dice_enabled=True)
        if any(not bool(torch.isfinite(v)) for v in losses.values()):
            raise GateFailure('nonfinite readonly loss')
        loss_summary: dict[str, float | None] = {name: float(value.detach()) for name, value in losses.items()}
        if not model.pcm_enabled:
            loss_summary['pcm'] = None
        result['losses'] = loss_summary
        result['metrics'] = diag.foreground_metrics(outputs['logits'].detach(), target)
        result['features'] = {name: {'mean_l2': float(outputs[name].detach().norm(dim=1).mean()),
                                   'rms': float(outputs[name].detach().square().mean().sqrt())}
                              for name in ('support_features', 'query_features')}
        if model.pcm_enabled:
            if basis is None or live is None or basis['bases_calls'] != 1 or live['calls'] != 1:
                raise GateFailure('unexpected PCM capture count')
            transport = live['transport']
            result['pcm_diagnostics'] = outputs['pcm_diagnostics']
            result['transport'] = {'minimum': float(transport.detach().min()),
                                   'maximum': float(transport.detach().max()),
                                   'requires_grad': transport.requires_grad, 'device': str(transport.device)}
            if gradients and (transport.device != next(model.parameters()).device or not transport.requires_grad
                              or not bool((transport > 0).all()) or float(transport.detach().max()) >= .5):
                raise GateFailure('fixed preflight transport collapsed or lost native graph')
            if outputs['pcm_diagnostics']['residual'][0] > .001:
                raise GateFailure('transport residual exceeds frozen tolerance')
        if gradients:
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            params = [p for _, p in named]
            margins = history._margin_losses(outputs['logits'], target)
            raw = torch.autograd.grad(losses['total'], params, retain_graph=True, allow_unused=True)
            if any(g is not None and not bool(torch.isfinite(g).all()) for g in raw):
                raise GateFailure('nonfinite raw readonly gradient')
            if decomposition and model.pcm_enabled:
                if nodes is None or nodes['calls'] != 1 or not nodes['profiler_restored']:
                    raise GateFailure('exact shot graph nodes were not captured/restored')
                if not nodes['return_loss_identity_verified']:
                    raise GateFailure('captured loss is not actual returned loss')
                a, r = nodes['weighted'], nodes['reference']
                components = {'reference': .5*r.square().sum(), 'coupled': .5*a.square().sum(),
                              'cross': -(a*r).sum()}
                groups = {'encoder': [n for n, _ in named if n.startswith('encoder.')],
                          'pcm_heads': [n for n, _ in named if n.startswith('pcm.')]}
                result['exact_node_capture'] = {'calls': nodes['calls'], 'source': nodes['source'],
                                               'profiler_restored': nodes['profiler_restored'],
                                               'returned_shot_loss_identity': True,
                                               'one_shot_loss_be_equal': bool(torch.equal(
                                                   nodes['loss'].detach(), outputs['loss_be'].detach()))}
                if not result['exact_node_capture']['one_shot_loss_be_equal']:
                    raise GateFailure('shot aggregation differs from pinned one-shot contract')
                try:
                    expanded = be.decomposition_summary(components, .5*outputs['loss_be'], margins, named, groups)
                    result['expanded_decomposition_status'] = 'passed'
                except be.DecompositionAdditivityError as error:
                    expanded = error.report
                    result['expanded_decomposition_status'] = 'rejected_unchanged_additivity_check'
                    result['expanded_failed_checks'] = list(error.failures)
                result['be_decomposition'] = expanded
                adjudication = residual_vjp_adjudication(a, r, .5*outputs['loss_be'], named, expanded, groups)
                result['residual_vjp_adjudication'] = adjudication
                if adjudication['status'] == 'not_adjudicated':
                    raise GateFailure('exact-node residual VJP did not adjudicate numerical rejection')
            else:
                result['be_decomposition'] = None
            seg = torch.autograd.grad(losses['segmentation']+losses['dice'], params,
                                      retain_graph=True, allow_unused=True)
            foreground = margins['foreground']
            if foreground is None:
                raise GateFailure('positive preflight episode lacks foreground')
            margin = torch.autograd.grad(foreground, params, allow_unused=True)
            indices = list(range(len(params)))
            seg_direction, total_direction = -history._dot(margin, seg, indices), -history._dot(margin, raw, indices)
            result['foreground_direction'] = {'segmentation': seg_direction, 'total': total_direction,
                                              'reversal': seg_direction > 0 and total_direction < 0,
                                              'policy': 'record only; separately authorized v2 experiment'}
            heads = [(n, g) for (n, _), g in zip(named, raw) if n.startswith(('pcm.', 'crr.'))]
            if any(g is None or not bool(torch.isfinite(g).all()) or not bool(g.any()) for _, g in heads):
                raise GateFailure('an active head lacks a finite nonzero gradient')
            assigned = True
            V1['install_probe_gradients'](params, raw)
            result['clipping'] = clip_global_gradients(model.parameters(), max_norm=1.0)
            result['proposed_sgd'] = guard_sgd_step(controller.optimizer, model.named_parameters(), max_relative_update=.1)
        else:
            result['foreground_direction'] = None
    except (GateFailure, ProposedStepError) as error:
        gate_error = error
        result['failed_gate'] = str(error)
        if isinstance(error, ProposedStepError):
            result['failed_step_guard'] = error.report
    except BaseException as error:
        primary = error
        result['unexpected_error'] = f'{type(error).__name__}: {error}'
    finally:
        cleanup_errors = []
        rng_unchanged = False

        def cleanup_failed(label, error):
            nonlocal primary
            message = f'{label}: {type(error).__name__}: {error}'
            cleanup_errors.append(message)
            if primary is None:
                primary = gate_error if gate_error is not None else error
            primary.add_note(message)

        if assigned:
            try:
                controller.optimizer.zero_grad(set_to_none=True)
            except BaseException as error:
                cleanup_failed('optimizer gradient cleanup', error)
                try:
                    # Best-effort cleanup is not permission to keep running.
                    for parameter in model.parameters():
                        parameter.grad = None
                except BaseException as fallback_error:
                    cleanup_failed('direct gradient cleanup', fallback_error)
        try:
            rng_unchanged = history._value_digest(capture_rng_state()) == rng_sha
        except BaseException as error:
            cleanup_failed('pre-restoration RNG audit', error)
        try:
            diag.restore_state(model, saved)
        except BaseException as error:
            cleanup_failed('model state restoration', error)
        try:
            restore_rng_state(rng)
        except BaseException as error:
            cleanup_failed('global RNG restoration', error)
        if nodes is not None:
            nodes.clear()
        result['cleanup_errors'] = cleanup_errors
    try:
        checks = {'model_state_unchanged': history._value_digest(model.state_dict()) == before,
                  'parameter_versions_unchanged': versions == {n: int(p._version) for n, p in model.named_parameters()},
                  'no_grad_accumulation': all(p.grad is None for p in model.parameters()),
                  'modes_restored': saved['training'] == {n: m.training for n, m in model.named_modules()},
                  'rng_unchanged_and_restored': rng_unchanged and history._value_digest(capture_rng_state()) == rng_sha}
        result['checks'] = checks
        if not all(checks.values()):
            raise RuntimeError(f'readonly invariant failure: {checks}')
        scan = history._scan_report(result)
        if scan['tensors'] or scan['non_finite']:
            raise RuntimeError(f'invalid readonly report: {scan}')
    except BaseException as audit_error:
        if primary is None:
            primary = audit_error
        else:
            primary.add_note(f'post-restoration audit: {type(audit_error).__name__}: {audit_error}')
    if primary is not None:
        setattr(primary, 'readonly_report', result)
        raise primary
    if gate_error is not None:
        raise GateFailure(str(gate_error), result) from gate_error
    budget.check()
    return result


# Reuse exact reviewed controller, replay, checkpoint, update and pilot logic.
# Rebind only its readonly probe to the explicitly specified v2 policy.
SHARED = V1['pilot'].__globals__
SHARED['readonly_episode'] = readonly_episode
SHARED['write_json'] = write_json
fresh_controller, replay_preflight, pilot = (V1[name] for name in ('fresh_controller', 'replay_preflight', 'pilot'))


def source_inventory():
    paths = {p.relative_to(REPO).as_posix() for folder in ('pmcr', 'tests')
             for p in (REPO/folder).rglob('*.py') if '__pycache__' not in p.parts}
    paths.update(p.relative_to(REPO).as_posix() for p in ROOT.glob('*.py'))
    paths.update(('README.md', V1_PATH.relative_to(REPO).as_posix()))
    return paths


def validate_sources(manifest):
    files = manifest.get('files')
    if not isinstance(files, dict) or set(files) != source_inventory():
        raise ValueError('v2 requires exact implementation source inventory')
    for name, sha in files.items():
        path = REPO/name
        if Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink():
            raise ValueError(f'noncanonical source path: {name}')
        if _sha256_file(path) != sha:
            raise ValueError(f'v2 source changed: {name}')
    return files


def run_experiment(root=ROOT):
    root = Path(root)
    allowed = {'approval.json', 'experiment_spec.json', 'source-before.json', 'source-before.tar.gz',
               'source-after.json', 'run.py', 'diagnostics.py', 'test_diagnostics.py', 'test_driver.py', 'prepare.py', 'derivation.json', 'test_device_alias.py', '__pycache__'}
    if not {p.name for p in root.iterdir()} <= allowed:
        raise ValueError('v2 experiment root is not fresh; no automatic resume')
    approval = json.loads((root/'approval.json').read_text())
    spec = json.loads((root/'experiment_spec.json').read_text())
    caps = approval['scope']
    if (caps['maximum_physical_optimizer_updates'], caps['maximum_accelerator_seconds'],
        caps['maximum_new_artifact_bytes']) != (216, 1800, 4*1024**3):
        raise ValueError('authorized limits differ')
    if spec['recipe'] != fit.EXPERIMENTAL_RECIPE or spec['limits'] != {
            'physical_optimizer_updates': 216, 'xpu_wall_seconds': 1800, 'new_artifact_bytes': 4*1024**3}:
        raise ValueError('v2 method/limits differ')
    if shutil.disk_usage(root).free < 70*1024**3:
        raise ValueError('requires 70 GiB initial free space')
    source_files = validate_sources(json.loads((root/'source-after.json').read_text()))
    before = json.loads((root/'source-before.json').read_text())
    if _sha256_file(root/'source-before.tar.gz') != before['archive_sha256']:
        raise ValueError('prelaunch source archive differs')
    protected_paths = [root/name for name in ('approval.json', 'experiment_spec.json', 'source-before.json',
                                              'source-before.tar.gz', 'source-after.json')]
    protected_paths += [PARENT/'experiment_spec.json',
                        PARENT/'experimental-clip1-pilot-v1'/'experimental_report.json',
                        PARENT/'experimental-clip1-pilot-v1'/'source-after.json',
                        PARENT/'diagnostic-failed-case-cpu-forensic-v2'/'forensic_report.json',
                        PARENT/'diagnostic-reference-boundary-cpu-v1'/'reference_boundary_report.json']
    protected_paths += [root/'prepare.py', root/'derivation.json']
    protected_paths += [p for p in PRIOR_ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    metadata_pins = {str(path.resolve()): _sha256_file(path) for path in protected_paths}
    common = dict(history._validate_experiment_spec(json.loads((PARENT/'experiment_spec.json').read_text())))
    for name in ('processed', 'ssl_init'):
        path = Path(common[name])
        common[name] = str((REPO/path if not path.is_absolute() else path).resolve())
    if _sha256_file(common['ssl_init']) != SSL_SHA or _sha256_file(Path(common['processed'])/'manifest.json') != MANIFEST_SHA:
        raise ValueError('initial SSL or dataset pin differs')
    manifest = json.loads((Path(common['processed'])/'manifest.json').read_text())
    split = fit.patient_split(manifest['patient_ids'], 0)
    data_pins = V1['training_source_hashes'](common['processed'], split['train_ids'])
    device = fit.resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('XPU required; no fallback')
    reference_path = PARENT/'diagnostic-history-gradients-20261015-attempt1'/'pmcr_diagnose_history.json'
    if _sha256_file(reference_path) != history.HISTORY_REFERENCE_SHA:
        raise ValueError('fixed diagnostic reference changed')
    reference = json.loads(reference_path.read_text())
    volumes = diag._VolumeGuard(ChaosVolumes(common['processed']), diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,))
    _, episodes = diag.build_diagnostic_episodes(volumes, fold=0, novel_class=2, setting=1, seed=1234)
    specs = diag.freeze_episodes(episodes)
    input_sha = diag.sampler_tensors_hash(specs)
    if len(specs) != 6 or input_sha != reference['sampler']['tensors_sha256']:
        raise ValueError('six frozen training inputs differ')
    if specs[1]['fingerprint'] != spec['common']['failed_case_fingerprint']:
        raise ValueError('failed-case identity differs')
    budget = Budget(root)
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: setattr(budget, 'interrupted', True))
    report = {'kind': 'separate-clip1-matched-pilot-v3-device-alias-fix', 'gates': {}, 'replay': {}, 'pilots': {},
              'foreground_conflict_policy': 'log only; user-authorized v2',
              'recipe_unchanged': fit.EXPERIMENTAL_RECIPE, 'prior_failed_workflow_remains_closed': True,
              'aggregate_prior_seconds': 15.212665511000523, 'current_runtime_limit_seconds': 1700,
              'aggregate_prior_optimizer_calls': 0, 'aggregate_artifacts': 'v2 plus v3 including reports/archive/temp files',
              'source_sha256': source_files, 'training_file_sha256': data_pins, 'metadata_sha256': metadata_pins,
              'data_integrity_scope': 'training-only NPZ bytes before/after; historical manifest lacks payload checksums',
              'held_query_access': False, 'pid': os.getpid()}
    failure = None
    print(json.dumps({'pid': os.getpid(), 'device': str(device), 'caps': budget.summary()}), flush=True)
    try:
        # The actual failed class is checked FIRST, before any optimizer step.
        # All six full-arm gates then use exact-node decomposition/adjudication.
        for arm, label in (('both', '111'), ('baseline', '001')):
            budget.phase = f'zero-update-gates-{label}'
            controller = fresh_controller(common, volumes, root/f'gates-{label}', arm)
            report['gates'][label] = records = []
            order = (1, 0, 2, 3, 4, 5) if arm == 'both' else range(6)
            for index in order:
                print(json.dumps({'phase': budget.phase, 'episode': index}), flush=True)
                record = readonly_episode(controller, specs[index], budget, decomposition=arm == 'both')
                records.append(record)
                write_json(root/f'gates-{label}'/f'episode-{index}.json', record)
            del controller
            gc.collect()
            torch.xpu.empty_cache()
        for arm, label in (('baseline', '001'), ('both', '111')):
            report['replay'][label] = replay_preflight(common, volumes, root, arm, budget)
        for arm, label in (('baseline', '001'), ('both', '111')):
            report['pilots'][label] = pilot(common, volumes, specs, root, arm, budget)
        if report['pilots']['001']['episode_hash'] != report['pilots']['111']['episode_hash']:
            raise GateFailure('matched pilot episode streams differ')
        if budget.completed != 216 or budget.attempted != 216:
            raise GateFailure('unexpected physical optimizer-call count')
        budget.check()
        report['status'] = 'completed-fixed-pilot'
    except (GateFailure, ProposedStepError) as error:
        report.update(status='stopped_failed_gate', error=str(error))
        if isinstance(error, GateFailure):
            failed = getattr(error, 'readonly_report', error.report)
            if failed is not None:
                report['failed_episode'] = failed
        if isinstance(error, ProposedStepError):
            report['failed_step_guard'] = error.report
    except BudgetStop as error:
        report.update(status='stopped_budget_or_interrupt', error=str(error))
    except BaseException as error:
        report.update(status='aborted', error_type=type(error).__name__, error=str(error))
        if hasattr(error, 'readonly_report'):
            report['failed_episode'] = getattr(error, 'readonly_report')
        failure = error
    finally:
        try:
            signal.signal(signal.SIGINT, old_handler)
        except BaseException as error:
            report['signal_restore_error'] = f'{type(error).__name__}: {error}'
            if failure is None:
                failure = error
                report['status'] = 'aborted-finalization'
        def final_checks():
            return {'implementation_source_unchanged': all(_sha256_file(REPO/p) == sha for p, sha in source_files.items()),
                    'approval_metadata_and_prior_failures_unchanged': all(_sha256_file(p) == sha for p, sha in metadata_pins.items()),
                    'training_volume_bytes_unchanged': all(_sha256_file(p) == sha for p, sha in data_pins.items()),
                    'initial_ssl_unchanged': _sha256_file(common['ssl_init']) == SSL_SHA,
                    'dataset_manifest_unchanged': _sha256_file(Path(common['processed'])/'manifest.json') == MANIFEST_SHA,
                    'episode_tensors_unchanged': diag.sampler_tensors_hash(specs) == input_sha,
                    'no_held_reads': not volumes.held_get_calls,
                    'within_optimizer_cap': budget.attempted <= 216,
                    'within_artifact_cap': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + prior_bytes() < 4*1024**3}
        failure = V1['finalize_report'](root, report, budget, final_checks, failure)
    if failure is not None:
        raise failure
    return report


if __name__ == '__main__':
    run_experiment()
