"""Plan-only CLI by default. No Torch, model, weights or data imports on plan paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .registry import (
    UPSTREAM_COMMIT,
    interpretation_id,
    interpretation_matrix,
    registry_document,
    validate_choices,
)

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "ssl-alpnet"


def audit_upstream() -> dict:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(UPSTREAM), *args], text=True).strip()
    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=all")
    if head != UPSTREAM_COMMIT or status:
        raise RuntimeError("Upstream must be the pinned, clean author checkout; do not modify it.")
    files = ["LICENSE", "models/grid_proto_fewshot.py", "models/alpmodule.py", "models/backbone/torchvision_backbones.py", "training.py", "validation.py", "config_ssl_upload.py"]
    return {"commit": head, "clean": True, "files_sha256": {p: hashlib.sha256((UPSTREAM / p).read_bytes()).hexdigest() for p in files}}


def local_source_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted([ROOT / 'run.py', *(ROOT / 'equation_pmcr').glob('*.py')])}


def _publish(payload: dict, out: str | None):
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if out:
        path = Path(out)
        # Parent creation is explicit in the caller; never overwrite evidence.
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("registry", help="List fixed equations, candidate helpers and unresolved scope")
    commands.add_parser("audit-upstream", help="Check pinned revision, clean tree and source hashes")
    matrix = commands.add_parser("matrix", help="Enumerate the registered Cartesian product; no execution")
    matrix.add_argument("--out", help="Exclusive JSON output path; parent must exist")
    plan = commands.add_parser("plan", help="Validate an explicit interpretation; no weights/data/model loading")
    plan.add_argument("--choices", required=True, help="JSON file containing exactly the registered choice axes")
    plan.add_argument("--out", help="Exclusive plan JSON path")
    train = commands.add_parser("train", help="Plan a manifest-bound run; --execute is required for any model/data access")
    train.add_argument('--choices', required=True)
    train.add_argument('--protocol', required=True)
    train.add_argument('--episodes', required=True, help='Explicit training episode-manifest JSON; no built-in held-out sampler')
    train.add_argument('--out', required=True)
    train.add_argument('--stage', required=True, choices=('gt', 'ssl'))
    for factor in ('pcm', 'crr', 'dice'):
        train.add_argument('--' + factor, required=True, choices=('on', 'off'))
    train.add_argument('--steps', required=True, type=int)
    train.add_argument('--seed', required=True, type=int)
    train.add_argument('--momentum', required=True, type=float)
    train.add_argument('--weight-decay', required=True, type=float)
    train.add_argument('--max-seconds', required=True, type=float)
    train.add_argument('--device', choices=('xpu',), default='xpu')
    train.add_argument('--coco-weights')
    train.add_argument('--coco-sha256')
    train.add_argument('--teacher')
    train.add_argument('--teacher-sha256')
    train.add_argument('--teacher-state-key', help='Explicit payload key, e.g. upstream_model; omit only for a bare author state dict')
    train.add_argument('--authorization', help='Immutable batch-authorization JSON; required for execution')
    train.add_argument('--execute', action='store_true')
    evaluate = commands.add_parser('evaluate', help='Plan a checkpoint-bound frozen evaluation; explicit --execute required')
    evaluate.add_argument('--run', required=True)
    evaluate.add_argument('--checkpoint-sha256', required=True)
    evaluate.add_argument('--episodes', required=True)
    evaluate.add_argument('--seed', required=True, type=int, help='Frozen evaluation RNG seed for stochastic centroid helpers')
    evaluate.add_argument('--out', required=True, help='Exclusive evaluation JSON, never overwritten')
    evaluate.add_argument('--execute', action='store_true')
    verify = commands.add_parser('verify', help='Run CPU tests and preserve source-bound verification evidence')
    verify.add_argument('--out', required=True, help='Exclusive JSON evidence output; parent must exist')
    commands.add_parser("test", help="Run CPU tensor and upstream compatibility tests; no clinical data")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "registry"):
        _publish(registry_document(), None)
    elif args.command == "audit-upstream":
        _publish(audit_upstream(), None)
    elif args.command == "matrix":
        spec = registry_document()
        _publish({"registry": spec, "configurations": list(interpretation_matrix())}, args.out)
    elif args.command == "plan":
        choices = validate_choices(json.loads(Path(args.choices).read_text()))
        capabilities = []
        if choices["transport"] == "printed-positive":
            capabilities.append("Global literal solver available only for 2x2 or square exactly uniform marginals; arbitrary nonuniform S16 is unsupported.")
            if choices["transport_gradient"] == "unrolled":
                capabilities.append("UNSUPPORTED: printed global vertex/assignment solvers do not implement the declared unrolled-gradient contract.")
        _publish({"schema": "pmcr-equation-plan-v1", "interpretation_id": interpretation_id(choices), "choices": choices, "fixed_equations": registry_document()["fixed_equations"], "execution": "none", "capabilities": capabilities, "upstream": audit_upstream(), "coverage": "unexecuted; no score or failure is inferred"}, args.out)
    elif args.command == 'train':
        import math
        from dataclasses import asdict

        from .protocol import ExecutionProtocol, validate_class_split
        choices = validate_choices(json.loads(Path(args.choices).read_text()))
        protocol = ExecutionProtocol(**json.loads(Path(args.protocol).read_text()))
        if args.steps < 1 or args.seed < 0 or not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
            raise ValueError('Require steps>=1, seed>=0 and a positive finite wall budget')
        if any(not math.isfinite(v) or v < 0 for v in (args.momentum, args.weight_decay)):
            raise ValueError('Momentum and weight decay must be finite and nonnegative')
        flags = {k: getattr(args, k) == 'on' for k in ('pcm', 'crr', 'dice')}
        if args.stage == 'ssl' and (any(flags.values()) or choices['lifecycle'] != 'ssl-to-gt'):
            raise ValueError('Original SSL stage requires ssl-to-gt and PCM/CRR/Dice all off')
        if Path(args.out).exists() or Path(args.out).is_symlink():
            raise FileExistsError('Refusing to reuse the execution output directory')
        blockers = []
        if flags['pcm'] and choices['transport'] == 'printed-positive':
            blockers.append('General nonuniform S16 printed-objective training is unsupported; exact small/uniform oracles are available separately.')
        manifest = json.loads(Path(args.episodes).read_text())
        if manifest.get('stage') != args.stage:
            raise ValueError('Episode-manifest stage differs from requested stage')
        class_roles = validate_class_split(manifest.get('split'), protocol.num_organs)
        if manifest.get('num_organs', protocol.num_organs) != protocol.num_organs:
            raise ValueError('Manifest organ count differs from protocol')
        authorization = None
        authorization_record = None
        if args.authorization is not None:
            authorization_path = Path(args.authorization)
            authorization = json.loads(authorization_path.read_text())
            if args.stage == 'gt' and args.steps > authorization['maximum_gt_optimizer_updates_per_arm']:
                raise ValueError('Requested GT steps exceed the authorized per-arm cap')
            authorization_record = {'path': str(authorization_path.resolve()),
                                    'sha256': hashlib.sha256(authorization_path.read_bytes()).hexdigest(),
                                    'wall_deadline_utc': authorization['wall_deadline_utc'],
                                    'maximum_gt_optimizer_updates_per_arm': authorization['maximum_gt_optimizer_updates_per_arm']}
        report = {'schema': 'pmcr-equation-execution-plan-v1', 'choices': choices,
                  'interpretation_id': interpretation_id(choices), 'protocol': asdict(protocol),
                  'stage': args.stage, 'factors': flags, 'steps': args.steps, 'seed': args.seed,
                  'momentum': args.momentum, 'weight_decay': args.weight_decay,
                  'max_seconds': args.max_seconds, 'device': args.device, 'upstream': audit_upstream(),
                  'episode_manifest_sha256': hashlib.sha256(Path(args.episodes).read_bytes()).hexdigest(),
                  'output': str(Path(args.out).resolve()), 'blockers': blockers,
                  'authorization': authorization_record,
                  'execution': 'requested' if args.execute else 'none',
                  'data_contract': 'predeclared episode manifests; sampler/augmentation parity is not implied',
                  'local_sources': local_source_hashes(),
                  'coco_initialization': {'path': args.coco_weights, 'sha256': args.coco_sha256},
                  'teacher': {'path': args.teacher, 'sha256': args.teacher_sha256, 'state_key': args.teacher_state_key},
                  'split': manifest['split'], 'class_roles': class_roles,
                  'class_holdout_scope': 'GT organ IDs enforced; SSL image-exclusion/sampling parity needs a separately verified data preparation protocol'}
        identity = {k: report[k] for k in ('choices', 'protocol', 'stage', 'factors', 'steps', 'seed', 'momentum', 'weight_decay', 'episode_manifest_sha256', 'local_sources', 'coco_initialization', 'teacher', 'max_seconds', 'authorization')}
        report['configuration_id'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if not args.execute:
            _publish(report, None)
            return 0
        if blockers:
            raise NotImplementedError('; '.join(blockers))
        if args.coco_weights is None or args.coco_sha256 is None:
            raise ValueError('Execution requires an explicit local COCO checkpoint and SHA-256; never downloads')
        if authorization is None:
            raise ValueError('Execution requires the explicit authorized batch budget')
        import torch

        from .factory import build_model, make_loss
        from .runner import train_episode_stream
        from .safety import ExecutionGuard
        if not torch.xpu.is_available():
            raise RuntimeError('XPU explicitly required; no CPU fallback')
        from datetime import datetime, timedelta, timezone

        batch_deadline = datetime.fromisoformat(authorization['wall_deadline_utc'])
        deadline = min(batch_deadline, datetime.now(timezone.utc) + timedelta(seconds=args.max_seconds))
        torch.xpu.reset_peak_memory_stats()
        guard = ExecutionGuard(deadline)
        report['execution_guard'] = {'deadline_utc': deadline.isoformat(), 'max_bytes': guard.max_bytes,
                                     'alarm': 'best-effort SIGALRM plus before/after-update checks'}
        try:
            guard('before_model', 0)
            with guard.deadline_alarm():
                torch.manual_seed(args.seed)
                model = build_model(choices, protocol, pcm_enabled=flags['pcm'], crr_enabled=flags['crr'],
                                    stage=args.stage, coco_weights=args.coco_weights, coco_sha256=args.coco_sha256,
                                    teacher=args.teacher, teacher_sha256=args.teacher_sha256,
                                    teacher_state_key=args.teacher_state_key, initialization_seed=args.seed).to('xpu')
                guard('after_model', 0)
                report['model_recipe'] = model.equation_recipe
                report['baseline_compatibility'] = getattr(model.few_shot_seg, 'upstream_manifest', None)
                report['equation_bridge'] = model.compatibility
                report['torch_version'] = torch.__version__
                result = train_episode_stream(model, make_loss(stage=args.stage, pcm_enabled=flags['pcm'], dice_enabled=flags['dice']),
                                              args.episodes, args.out, steps=args.steps, device='xpu', seed=args.seed,
                                              momentum=args.momentum, weight_decay=args.weight_decay,
                                              max_seconds=args.max_seconds, record_choices=report, execution_guard=guard)
        finally:
            safety_path = Path(args.out) / 'execution-safety.json' if Path(args.out).is_dir() else Path(str(args.out) + '.guard.json')
            _publish({'metrics': guard.last_metrics, 'checks': guard.checks,
                      'last_stage': guard.last_stage, 'last_step': guard.last_step,
                      'deadline_utc': deadline.isoformat(), 'max_bytes': guard.max_bytes}, str(safety_path))
        integrity = {'local_sources_unchanged': report['local_sources'] == local_source_hashes(),
                     'upstream_unchanged': report['upstream'] == audit_upstream()}
        _publish(integrity, str(Path(args.out) / 'source-integrity.json'))
        if not all(integrity.values()):
            raise RuntimeError('Source changed during execution; preserve this run but do not count it as verified evidence')
        _publish(result, None)
    elif args.command == 'evaluate':
        if args.seed < 0:
            raise ValueError('Evaluation seed must be nonnegative')
        run = Path(args.run)
        recipe = json.loads((run / 'recipe.json').read_text())
        recorded = recipe['choices']
        choices = validate_choices(recorded['choices'])
        eval_manifest = json.loads(Path(args.episodes).read_text())
        if eval_manifest.get('split') != recorded['split']:
            raise ValueError('Evaluation patient/class split differs from the frozen training declaration')
        if Path(args.out).exists() or Path(args.out).is_symlink():
            raise FileExistsError('Refusing to overwrite an evaluation artifact')
        plan = {'schema': 'pmcr-equation-evaluation-plan-v1', 'run': str(run.resolve()),
                'checkpoint_sha256': args.checkpoint_sha256, 'episodes': args.episodes,
                'output': args.out, 'execution': 'requested' if args.execute else 'none',
                'choices': choices, 'evaluation_seed': args.seed, 'upstream': audit_upstream()}
        if not args.execute:
            _publish(plan, None)
            return 0
        checkpoint = run / 'checkpoint.pt'
        if recorded.get('local_sources') != local_source_hashes():
            raise ValueError('Local implementation differs from the training source manifest; use its frozen source, not silent reconstruction')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != args.checkpoint_sha256:
            raise ValueError('Checkpoint SHA-256 mismatch')
        import torch

        from .factory import build_model
        from .protocol import ExecutionProtocol
        from .runner import evaluate_episodes
        if not torch.xpu.is_available():
            raise RuntimeError('XPU explicitly required; no CPU fallback')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if payload['choices'] != recorded or payload['manifest_sha256'] != recipe['manifest_sha256']:
            raise ValueError('Checkpoint/recipe interpretation or training-manifest mismatch')
        flags = recorded['factors']
        model = build_model(choices, ExecutionProtocol(**recorded['protocol']),
                            pcm_enabled=flags['pcm'], crr_enabled=flags['crr'],
                            stage=recorded['stage'], architecture_only_for_restore=True)
        model.load_state_dict(payload['model'], strict=True)
        model.to('xpu')
        torch.manual_seed(args.seed)
        result = evaluate_episodes(model, args.episodes, device='xpu', checkpoint=str(checkpoint),
                                   checkpoint_metadata={'sha256': args.checkpoint_sha256, 'interpretation_id': interpretation_id(choices)},
                                   model_kwargs={'isval': True, 'val_wsize': recorded['protocol']['validation_window']})
        result['evaluation_seed'] = args.seed
        _publish(result, args.out)
    elif args.command == 'verify':
        import os
        import re
        from importlib.metadata import version
        if Path(args.out).exists() or Path(args.out).is_symlink():
            raise FileExistsError('Refusing to overwrite verification evidence')
        before = local_source_hashes()
        test_before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT / 'tests').glob('*.py'))}
        upstream_before = audit_upstream()
        environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        completed = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'), '-v'],
                                   cwd=ROOT, env=environment, text=True, capture_output=True)
        match = re.search(r'Ran (\d+) tests? in ', completed.stderr)
        after = local_source_hashes()
        test_after = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((ROOT / 'tests').glob('*.py'))}
        upstream_after = audit_upstream()
        report = {'schema': 'pmcr-clean-build-verification-v1', 'returncode': completed.returncode,
                  'tests_run': None if match is None else int(match.group(1)),
                  'status': 'passed' if completed.returncode == 0 and before == after and test_before == test_after and upstream_before == upstream_after else 'failed',
                  'source_hashes_before': before, 'source_hashes_after': after,
                  'test_hashes_before': test_before, 'test_hashes_after': test_after,
                  'upstream': upstream_after, 'stdout': completed.stdout, 'stderr': completed.stderr,
                  'python': sys.version, 'python_executable': sys.executable,
                  'packages': {name: version(name) for name in ('torch', 'torchvision', 'numpy', 'scipy', 'opencv-python-headless', 'SimpleITK', 'scikit-image', 'nibabel')},
                  'scope': 'CPU synthetic tensors, fake episode archives, and actual author ResNet101 forward with random test initialization. No clinical training, held-out scoring, pretrained-weight download or XPU forward.'}
        _publish(report, args.out)
        print(f"{report['status']}: {report['tests_run']} tests; evidence {args.out}")
        return 0 if report['status'] == 'passed' else 1
    elif args.command == "test":
        return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
