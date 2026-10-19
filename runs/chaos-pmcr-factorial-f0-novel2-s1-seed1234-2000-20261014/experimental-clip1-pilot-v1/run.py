"""Approved, bounded experimental stabilization. No held-query evaluation.

Production math is versioned separately; this single-use driver owns budget,
zero-update gates, full-controller replay, and fixed matched pilot endpoints.
"""
from __future__ import annotations

import copy
import functools
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

from pmcr.reproduction import augment, diagnose as diag, diagnose_be as be
from pmcr.reproduction import diagnose_history as history, fit
from pmcr.reproduction.data import ChaosVolumes
from pmcr.reproduction.losses import ablation_loss
from pmcr.reproduction.optimization import ProposedStepError, clip_global_gradients, guard_sgd_step
from pmcr.reproduction.train import capture_rng_state, restore_rng_state, _sha256_file

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REPO = ROOT.parents[2]
PROPOSAL_SHA = 'dd151c0d300190aab026645679a39d8862fb4b518fb766b3f070f16b4862eb45'
SSL_SHA = '77d2612913ae4d2bfcba6b5dbe379d0c35b471feea8265e57b210f5765d0e779'
MANIFEST_SHA = '1ba8ce9560ed8fa23fea3658ce7a62835f7b7b0cce3b2805199bca413d9071d4'


class GateFailure(RuntimeError):
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


class BudgetStop(RuntimeError):
    pass


def write_json(path, payload):
    with open(path, 'x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)


class Budget:
    def __init__(self, root, *, max_updates=216, seconds=1800, max_bytes=4*1024**3,
                 clock=time.monotonic):
        self.root = Path(root)
        self.max_updates, self.seconds, self.max_bytes = max_updates, seconds, max_bytes
        self.clock, self.start = clock, clock()
        self.attempted = self.completed = 0
        self.interrupted = False
        self.phase = 'initialization'

    def check(self, reserve=0):
        if self.interrupted:
            raise BudgetStop('SIGINT: stop without automatic resume or advancement')
        if self.clock()-self.start >= self.seconds:
            raise BudgetStop('accelerator wall-time allowance exhausted')
        self.check_storage(reserve)

    def check_storage(self, reserve=0):
        size = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        if size+reserve > self.max_bytes:
            raise BudgetStop('new artifact storage allowance exhausted')
        if shutil.disk_usage(self.root).free < 10*1024**3:
            raise BudgetStop('free disk below 10 GiB safety floor')

    def attach(self, controller):
        original = controller.optimizer.step

        @functools.wraps(original)
        def counted(*args, **kwargs):
            self.check()
            if self.attempted >= self.max_updates:
                raise BudgetStop('physical optimizer-call allowance exhausted')
            self.attempted += 1  # conservative reservation, even if SGD raises
            result = original(*args, **kwargs)
            self.completed += 1
            return result

        controller.optimizer.step = counted

    def summary(self):
        return {'phase': self.phase, 'attempted_optimizer_calls': self.attempted,
                'completed_optimizer_calls': self.completed,
                'elapsed_seconds': self.clock()-self.start,
                'maximum_optimizer_calls': self.max_updates,
                'maximum_seconds': self.seconds, 'maximum_artifact_bytes': self.max_bytes,
                'deadline_enforcement': 'cooperative operation-boundary checks; no in-flight kernel preemption'}


def validate_source_manifest(manifest, repo=REPO, driver=Path(__file__).resolve()):
    repo, driver = Path(repo).resolve(), Path(driver).resolve()
    expected = {p.relative_to(repo).as_posix() for folder in ('pmcr', 'tests')
                for p in (repo/folder).rglob('*.py') if '__pycache__' not in p.parts}
    expected.update(('README.md', driver.relative_to(repo).as_posix()))
    files = manifest.get('files')
    if not isinstance(files, dict) or not files or set(files) != expected:
        raise ValueError('implementation manifest lacks the exact required source inventory')
    for name, sha in files.items():
        relative = Path(name)
        path = repo/relative
        if relative.is_absolute() or '..' in relative.parts or path.is_symlink():
            raise ValueError(f'noncanonical source path: {name}')
        path.resolve().relative_to(repo)
        if not isinstance(sha, str) or len(sha) != 64 or _sha256_file(path) != sha:
            raise ValueError(f'implementation source pin mismatch: {name}')
    return dict(files)


def training_source_hashes(processed, train_ids):
    processed = Path(processed).resolve()
    wanted = set(train_ids)
    if wanted & set(diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,)):
        raise ValueError('held-out patients cannot enter training byte verification')
    manifest = json.loads((processed/'manifest.json').read_text())
    subjects = {str(record['patient_id']): record for record in manifest['subjects']}
    if not wanted or not wanted <= set(subjects):
        raise ValueError('training source inventory differs')
    files = {}
    for patient in sorted(wanted):
        for field in ('npz', 'pseudo_npz'):
            path = processed/subjects[patient][field]
            if path.is_symlink():
                raise ValueError('training source symlinks are unsupported')
            path.resolve().relative_to(processed)
            files[str(path.resolve())] = _sha256_file(path)
    return files


def finalize_report(root, report, budget, checks_function, primary=None):
    """Best-effort reporting never replaces the original unexpected exception."""
    errors = []
    try:
        report['budget'] = budget.summary()
    except BaseException as error:
        errors.append(f'budget finalization: {type(error).__name__}: {error}')
        if primary is None:
            primary = error
            report['status'] = 'aborted-finalization'
    try:
        checks = checks_function()
        report['checks'] = checks
        if not all(checks.values()):
            error = RuntimeError(f'experiment invariant failure: {checks}')
            errors.append(str(error))
            if primary is None:
                primary = error
                report['status'] = 'aborted-invariant'
    except BaseException as error:
        errors.append(f'integrity finalization: {type(error).__name__}: {error}')
        if primary is None:
            primary = error
            report['status'] = 'aborted-finalization'
    report['finalization_errors'] = errors
    try:
        write_json(Path(root)/'experimental_report.json', report)
    except BaseException as error:
        errors.append(f'report publication: {type(error).__name__}: {error}')
        if primary is None:
            primary = error
            report['status'] = 'aborted-report-publication'
    try:
        print(json.dumps({'status': report['status'], 'checks': report.get('checks'),
                          'budget': report.get('budget'), 'finalization_errors': errors}, indent=2), flush=True)
    except BaseException as error:
        if primary is None:
            primary = error
    return primary


def install_probe_gradients(parameters, gradients):
    for parameter, gradient in zip(parameters, gradients):
        parameter.grad = None if gradient is None else gradient.detach().clone()


def compare_state(reference, replay, *, numerical=False, label='state'):
    """Exact serialization; strict preregistered float tolerance for continuation."""
    if isinstance(reference, torch.Tensor):
        if not isinstance(replay, torch.Tensor) or reference.dtype != replay.dtype or reference.shape != replay.shape:
            raise GateFailure(f'{label}: tensor schema differs')
        left, right = reference.detach().cpu(), replay.detach().cpu()
        if not numerical or not left.is_floating_point():
            if not torch.equal(left, right):
                raise GateFailure(f'{label}: exact tensor mismatch')
        else:
            if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
                raise GateFailure(f'{label}: nonfinite continuation state')
            try:
                torch.testing.assert_close(right, left, rtol=1e-6, atol=1e-7)
            except AssertionError as error:
                raise GateFailure(f'{label}: continuation tolerance mismatch') from error
            # State comparison is CPU checkpoint metadata, not model/OT fallback.
            denominator = float(left.double().norm())
            error = float((right.double()-left.double()).norm())
            if (denominator == 0 and error != 0) or (denominator > 0 and error/denominator > 1e-6):
                raise GateFailure(f'{label}: relative L2 continuation mismatch')
    elif isinstance(reference, dict):
        if not isinstance(replay, dict) or set(reference) != set(replay):
            raise GateFailure(f'{label}: mapping schema differs')
        for key in reference:
            compare_state(reference[key], replay[key], numerical=numerical, label=f'{label}.{key}')
    elif isinstance(reference, (list, tuple)):
        if type(reference) is not type(replay) or len(reference) != len(replay):
            raise GateFailure(f'{label}: sequence schema differs')
        for index, value in enumerate(reference):
            compare_state(value, replay[index], numerical=numerical, label=f'{label}[{index}]')
    elif reference != replay:
        raise GateFailure(f'{label}: scalar mismatch')


def replay_fields(left, right, *, continuation=False):
    fields = ('model', 'optimizer', 'scheduler', 'scheduler_last_epoch', 'scheduler_recipe', 'gradient_convention',
              'rng', 'sampler_rng', 'episode_hash', 'protocol', 'model_recipe', 'pcm_numerics',
              'source', 'source_sha256', 'dataset_manifest_sha256', 'global_step')
    for name in fields:
        compare_state(left[name], right[name], numerical=continuation and name in ('model', 'optimizer'), label=name)


def fresh_controller(common, volumes, directory, arm, *, resume=None):
    if directory.exists():
        raise ValueError(f'stage directory is not fresh: {directory}')
    directory.mkdir()
    config = fit.PMCRConfig(processed=common['processed'], run_dir=str(directory),
        ssl_init=common['ssl_init'], fold=0, novel_class=2, setting=1, steps=100,
        seed=1234, device='xpu', arm=arm, dice_enabled=True, shots=1,
        recipe=fit.EXPERIMENTAL_RECIPE, snapshot_every=0, log_every=1,
        resume=None if resume is None else str(resume))
    augment.reseed(config.seed)
    device = fit.resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('XPU is required; no fallback')
    sampler = fit._build_sampler(config, volumes)
    model = fit._default_model_factory(config, device)
    controller = fit.PMCRController(config, model, volumes, sampler=sampler)
    if resume is None:
        controller._initialize_source()
        legacy_cell = '001' if arm == 'baseline' else '111'
        legacy = fit.read_checkpoint(PARENT/f'cell-{legacy_cell}'/'checkpoint-00000000.pt')
        changed = {'pcm.v_support.weight', 'pcm.v_query.weight', 'pcm.v_joint.weight'}
        # No inference changes are hidden in the new auxiliary N/init policy:
        # shared encoder/classifier, CRR and six Q/K weights match old step zero.
        compare_state({n: v for n, v in legacy['model'].items() if n not in changed},
                      {n: v for n, v in model.state_dict().items() if n not in changed},
                      label='unchanged initial model state')
        del legacy
    else:
        controller._restore(resume)
    expected = {'baseline': (False, False), 'both': (True, True)}[arm]
    if (model.pcm_enabled, model.crr_enabled) != expected:
        raise GateFailure('incorrect model arm')
    if model.pcm.channels != 256 or model.pcm.prototypes != 16:
        raise GateFailure('reduced PCM architecture is prohibited')
    for name, parameter in model.named_parameters():
        active = not ((name.startswith('pcm.') and not expected[0])
                      or (name.startswith('crr.') and not expected[1]))
        if parameter.requires_grad != active:
            raise GateFailure(f'incorrect trainability: {name}')
    return controller


def snapshot(controller, directory, budget):
    path = directory/f'checkpoint-{controller.step:08d}.pt'
    if path.exists():
        raise ValueError(f'checkpoint target already exists: {path}')
    budget.check(reserve=400*1024**2)
    return controller._snapshot(directory)


def readonly_episode(controller, spec, budget, *, decomposition=False, gradients=True):
    model, device = controller.model, controller.device
    saved = diag.snapshot_state(model)
    before = history._value_digest(model.state_dict())
    versions = {n: int(p._version) for n, p in model.named_parameters()}
    rng = capture_rng_state()
    rng_sha = history._value_digest(rng)
    assigned = False
    result: dict[str, Any] = {'fingerprint': spec['fingerprint'], 'class_id': spec['class_id']}
    gate_error = None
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
            assert basis is not None and live is not None
            result['pcm_diagnostics'] = outputs['pcm_diagnostics']
            if basis['bases_calls'] != 1 or live['calls'] != 1:
                raise GateFailure('unexpected PCM call count')
            transport = live['transport']
            result['transport'] = {'minimum': float(transport.detach().min()),
                                   'maximum': float(transport.detach().max()),
                                   'requires_grad': transport.requires_grad,
                                   'device': str(transport.device)}
            if gradients and (not bool((transport > 0).all()) or float(transport.max().detach()) >= .5):
                raise GateFailure('fixed preflight transport collapsed')
            if outputs['pcm_diagnostics']['residual'][0] > .001:
                raise GateFailure('transport residual exceeds frozen tolerance')
        if gradients:
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            params = [p for _, p in named]
            margins = history._margin_losses(outputs['logits'], target)
            raw = torch.autograd.grad(losses['total'], params, retain_graph=True, allow_unused=True)
            if decomposition and model.pcm_enabled:
                assert basis is not None and live is not None
                support, query = outputs['support_features'], outputs['query_features']
                channels, height, width = support.shape[1:]
                selected = model.pcm._foreground_mask(spec['support_masks'][0].to(device), (height, width))
                fs, fq = support[0].reshape(channels, -1)[:, selected], query[0].reshape(channels, -1)
                effective, _ = model.pcm._effective_rank(basis['s'], (fq.shape[1], fs.shape[1]), fs.shape[1], fq.shape[1])
                reference = (basis['vh'][:effective]@fs.T)@(basis['u'][:, :effective].T@fq.T).T
                weighted = (1-live['cost'])*live['transport']
                components = {'reference': .5*reference.square().sum(),
                              'coupled': .5*weighted.square().sum(),
                              'cross': -(weighted*reference).sum()}
                result['be_decomposition'] = be.decomposition_summary(
                    components, .5*outputs['loss_be'], margins, named,
                    groups={'encoder': [n for n, _ in named if n.startswith('encoder.')],
                            'pcm_heads': [n for n, _ in named if n.startswith('pcm.')]})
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
            result['foreground_direction'] = {'segmentation': seg_direction, 'total': total_direction}
            if seg_direction > 0 and total_direction < 0:
                raise GateFailure('total loss reverses positive segmentation foreground direction')
            heads = [(n, g) for (n, _), g in zip(named, raw) if n.startswith(('pcm.', 'crr.'))]
            if any(g is None or not bool(torch.isfinite(g).all()) or not bool(g.any()) for _, g in heads):
                raise GateFailure('an active head lacks a finite nonzero gradient')
            assigned = True  # cleanup also covers an OOM halfway through cloning
            install_probe_gradients(params, raw)
            result['clipping'] = clip_global_gradients(model.parameters(), max_norm=1.0)
            result['proposed_sgd'] = guard_sgd_step(controller.optimizer, model.named_parameters(), max_relative_update=.1)
        else:
            result['foreground_direction'] = None
    except (GateFailure, ProposedStepError) as error:
        gate_error = error
        result['failed_gate'] = str(error)
        if isinstance(error, ProposedStepError):
            result['failed_step_guard'] = error.report
    finally:
        if assigned:
            controller.optimizer.zero_grad(set_to_none=True)
        try:
            rng_unchanged = history._value_digest(capture_rng_state()) == rng_sha
            diag.restore_state(model, saved)
        finally:
            restore_rng_state(rng)
    checks = {'model_state_unchanged': history._value_digest(model.state_dict()) == before,
              'parameter_versions_unchanged': versions == {n: int(p._version) for n, p in model.named_parameters()},
              'no_grad_accumulation': all(p.grad is None for p in model.parameters()),
              'modes_restored': saved['training'] == {n: m.training for n, m in model.named_modules()},
              'rng_unchanged_and_restored': rng_unchanged and history._value_digest(capture_rng_state()) == rng_sha}
    if not all(checks.values()):
        raise RuntimeError(f'readonly invariant failure: {checks}')
    scan = history._scan_report(result)
    if scan['tensors'] or scan['non_finite']:
        raise RuntimeError(f'invalid readonly report: {scan}')
    result['checks'] = checks
    if gate_error is not None:
        raise GateFailure(str(gate_error), result) from gate_error
    budget.check()  # include final/long probes and late SIGINT, not just entry
    return result


def next_episode_identity(controller):
    rng = capture_rng_state()
    sampler = copy.deepcopy(controller.sampler.rng.get_state())
    try:
        return fit._episode_fingerprint(controller.sampler.sample())
    finally:
        controller.sampler.rng.set_state(sampler)
        restore_rng_state(rng)


def updates(controller, count, directory, budget):
    budget.attach(controller)
    for _ in range(count):
        budget.check()
        record = controller.train_step()
        with open(directory/'metrics.jsonl', 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False)+'\n')
        if budget.interrupted or budget.clock()-budget.start >= budget.seconds:
            # The full controller step committed successfully. Save it before
            # stopping; never save a partially completed/failed train_step.
            path = directory/f'checkpoint-{controller.step:08d}.pt'
            if not path.exists():
                budget.check_storage(reserve=400*1024**2)
                controller._snapshot(directory)
            budget.check()


def replay_preflight(common, volumes, root, arm, budget):
    label = '001' if arm == 'baseline' else '111'
    a_dir, b_dir, c_dir = (root/f'replay-{label}-{part}' for part in ('a', 'b', 'resumed'))
    budget.phase = f'replay-{label}-uninterrupted'
    a = fresh_controller(common, volumes, a_dir, arm)
    initial = copy.deepcopy(a._checkpoint_payload()['model'])
    updates(a, 4, a_dir, budget)
    if not any(bool(value['momentum_buffer'].any()) for value in a.optimizer.state.values() if 'momentum_buffer' in value):
        raise GateFailure('replay did not exercise nonzero SGD momentum')
    if arm == 'both':
        if not all(bool(a.model.crr.valid[i].any()) for i in (0, 2, 3)) or bool(a.model.crr.valid[1].any()):
            raise GateFailure('replay semantic-bank coverage failed')
        if history._value_digest(initial['crr._extra_state']) == history._value_digest(a.model.state_dict()['crr._extra_state']):
            raise GateFailure('replay did not exercise private CRR RNG')
    a_path = snapshot(a, a_dir, budget)
    a_next = next_episode_identity(a)
    del a, initial
    gc.collect()
    torch.xpu.empty_cache()
    budget.phase = f'replay-{label}-split'
    b = fresh_controller(common, volumes, b_dir, arm)
    updates(b, 2, b_dir, budget)
    mid_path = snapshot(b, b_dir, budget)
    mid = fit.read_checkpoint(mid_path)
    del b
    gc.collect()
    torch.xpu.empty_cache()
    c = fresh_controller(common, volumes, c_dir, arm, resume=mid_path)
    replay_fields(mid, c._checkpoint_payload())
    updates(c, 2, c_dir, budget)
    c_path = snapshot(c, c_dir, budget)
    c_next = next_episode_identity(c)
    del c, mid
    gc.collect()
    torch.xpu.empty_cache()
    replay_fields(fit.read_checkpoint(a_path), fit.read_checkpoint(c_path), continuation=True)
    if a_next != c_next:
        raise GateFailure('resumed next-episode identity differs')
    return {'uninterrupted': str(a_path), 'midpoint': str(mid_path), 'resumed': str(c_path),
            'next_episode_identity': a_next, 'physical_updates': 8, 'passed': True}


def pilot(common, volumes, specs, root, arm, budget):
    label = '001' if arm == 'baseline' else '111'
    directory = root/f'pilot-{label}'
    budget.phase = f'pilot-{label}'
    controller = fresh_controller(common, volumes, directory, arm)
    initial = snapshot(controller, directory, budget)
    before = [readonly_episode(controller, spec, budget, gradients=False) for spec in specs]
    updates(controller, 100, directory, budget)
    controller.optimizer.zero_grad(set_to_none=True)
    final = snapshot(controller, directory, budget)
    after = [readonly_episode(controller, spec, budget, gradients=False) for spec in specs]
    result = {'initial': str(initial), 'final': str(final), 'step': controller.step,
              'episode_hash': controller.episode_hash,
              'sampler_rng_sha256': fit._sampler_rng_sha256(controller.sampler.rng),
              'step0': before, 'step100': after}
    del controller
    gc.collect()
    torch.xpu.empty_cache()
    return result


def run_experiment(root=ROOT):
    root = Path(root)
    allowed = {'approval.json', 'source-before.json', 'source-before.tar.gz', 'run.py', 'source-after.json'}
    if not {p.name for p in root.iterdir()}.issubset(allowed):
        raise ValueError('experiment root is not fresh; no automatic resume')
    approval = json.loads((root/'approval.json').read_text())
    if approval['proposal_sha256'] != PROPOSAL_SHA or _sha256_file(PARENT/'continuation-proposal-v1'/'proposal.md') != PROPOSAL_SHA:
        raise ValueError('approved proposal pin mismatch')
    caps = approval['scope']
    if (caps['maximum_physical_optimizer_updates'], caps['maximum_accelerator_seconds'], caps['maximum_new_artifact_bytes']) != (216, 1800, 4*1024**3):
        raise ValueError('approved budget changed')
    if shutil.disk_usage(root).free < 70*1024**3:
        raise ValueError('requires 70 GiB initial free space')
    source_after = json.loads((root/'source-after.json').read_text())
    source_files = validate_source_manifest(source_after)
    metadata_paths = [root/'approval.json', root/'source-after.json', root/'source-before.json',
                      root/'source-before.tar.gz', PARENT/'continuation-proposal-v1'/'proposal.md',
                      PARENT/'experiment_spec.json']
    metadata_pins = {str(path.resolve()): _sha256_file(path) for path in metadata_paths}
    before = json.loads((root/'source-before.json').read_text())
    if _sha256_file(root/'source-before.tar.gz') != before['archive_sha256']:
        raise ValueError('pre-implementation source archive differs')
    experiment = json.loads((PARENT/'experiment_spec.json').read_text())
    common = dict(history._validate_experiment_spec(experiment))
    for name in ('processed', 'ssl_init'):
        path = Path(common[name])
        common[name] = str((REPO/path if not path.is_absolute() else path).resolve())
    if _sha256_file(common['ssl_init']) != SSL_SHA or _sha256_file(Path(common['processed'])/'manifest.json') != MANIFEST_SHA:
        raise ValueError('initial SSL or dataset pin mismatch')
    manifest = json.loads((Path(common['processed'])/'manifest.json').read_text())
    split = fit.patient_split(manifest['patient_ids'], 0)
    data_pins = training_source_hashes(common['processed'], split['train_ids'])
    device = fit.resolve_device('xpu')
    if device.type != 'xpu':
        raise RuntimeError('XPU required; no fallback')
    reference_path = PARENT/'diagnostic-history-gradients-20261015-attempt1'/'pmcr_diagnose_history.json'
    if _sha256_file(reference_path) != history.HISTORY_REFERENCE_SHA:
        raise ValueError('fixed diagnostic episode reference changed')
    reference = json.loads(reference_path.read_text())
    volumes = diag._VolumeGuard(ChaosVolumes(common['processed']), diag.HELD_QUERY_IDS+(diag.HELD_SUPPORT_ID,))
    _, episode_source = diag.build_diagnostic_episodes(volumes, fold=0, novel_class=2, setting=1, seed=1234)
    specs = diag.freeze_episodes(episode_source)
    input_sha = diag.sampler_tensors_hash(specs)
    if len(specs) != 6 or input_sha != reference['sampler']['tensors_sha256']:
        raise ValueError('six fixed training episodes differ')
    budget = Budget(root)
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: setattr(budget, 'interrupted', True))
    report = {'kind': 'experimental-clipping-only-matched-pilot', 'gates': {}, 'replay': {}, 'pilots': {},
              'source_sha256': source_files, 'proposal_sha256': PROPOSAL_SHA,
              'training_file_sha256': data_pins,
              'data_integrity_scope': 'training-only NPZ bytes observed before/after; historical manifest has no payload checksums',
              'held_query_access': False, 'pid': os.getpid()}
    failure = None
    print(json.dumps({'pid': os.getpid(), 'device': str(device), 'caps': budget.summary()}), flush=True)
    try:
        for arm, label in (('baseline', '001'), ('both', '111')):
            budget.phase = f'zero-update-gates-{label}'
            controller = fresh_controller(common, volumes, root/f'gates-{label}', arm)
            records = []
            report['gates'][label] = records
            for index, spec in enumerate(specs):
                record = readonly_episode(controller, spec, budget, decomposition=arm == 'both' and index == 0)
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
        if isinstance(error, GateFailure) and error.report is not None:
            report['failed_episode'] = error.report
        if isinstance(error, ProposedStepError):
            report['failed_step_guard'] = error.report
    except BudgetStop as error:
        report.update(status='stopped_budget_or_interrupt', error=str(error))
    except BaseException as error:
        report.update(status='aborted', error_type=type(error).__name__, error=str(error))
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
                    'approval_and_metadata_unchanged': all(_sha256_file(p) == sha for p, sha in metadata_pins.items()),
                    'training_volume_bytes_unchanged': all(_sha256_file(p) == sha for p, sha in data_pins.items()),
                    'initial_ssl_unchanged': _sha256_file(common['ssl_init']) == SSL_SHA,
                    'dataset_manifest_unchanged': _sha256_file(Path(common['processed'])/'manifest.json') == MANIFEST_SHA,
                    'episode_tensors_unchanged': diag.sampler_tensors_hash(specs) == input_sha,
                    'no_held_reads': not volumes.held_get_calls,
                    'within_optimizer_cap': budget.attempted <= 216,
                    'within_artifact_cap': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) < 4*1024**3}
        failure = finalize_report(root, report, budget, final_checks, failure)
    if failure is not None:
        raise failure
    return report


if __name__ == '__main__':
    run_experiment()
