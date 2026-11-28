# paired-gt-v1: one matched PCM-off / PCM-on GT pair

Status: **plan-only experiment definition, not executed.** This directory is a
fresh, isolated experiment. It does not import or reuse the continuation-v1
driver (whose PCM gate is intentionally disabled), and it does not call the
probe's `probe_episode` function (which restores BN state, checks gradients and
frees the graph). The training loop keeps one live model/optimizer/scheduler/RNG
state for the whole arm.

The question is a single exploratory matched pair testing the temporal
hypothesis. It is not a paper reproduction, a hyperparameter search, a
held-out evaluation, or evidence of performance.

## Fixed objective

Both arms use:

- the frozen COCO-initialized author SSL-ALPNet construction followed by the
  completed SSL teacher at
  `experiments/continuation-v1/ssl-teacher/checkpoint.pt`
  (SHA-256 `27a2e6c5b00d70828ebca6cc026c2dcb298e2b2943fc4d78dca4de815bd96b28`,
  state key `upstream_model`);
- COCO weights
  `/home/ayanp/courseWork/project-1/base/data/weights/deeplabv3_resnet101_coco-586e9e4e.pth`
  (SHA-256 `586e9e4e203fcbf17e1ad45533d8d33ab133fc762bf03101c5dd743995c08c0d`);
- the frozen GT manifest
  `experiments/staged-v1/episodes-gt-v2/manifest.json`
  (raw SHA-256 `cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c`,
  canonical JSON SHA-256
  `6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09`);
- the first 1000 recorded manifest episodes in declared order, with each
  archive hash bound explicitly through `manifest.episode_records` (the
  `episodes` list contains only strings);
- no additional augmentation, batch size 1, seed 1234;
- SGD `lr=0.001`, `momentum=0.9`, `weight_decay=0.0005`;
- `StepLR(step_size=1000, gamma=0.95)`;
- exactly 1000 optimizer updates maximum, including any screens. There is no
  extra 20-update screen and no automatic retry, resume or restart;
- CRR off and Dice off in both arms.

`off` is PCM disabled and uses only segmentation Eq.15 `CE/C`.
`on` is PCM enabled with the frozen chosen candidate:

```
normalizer          squared-score-energy
head init           torch-default
SVD                 native, live gradient (protocol SVD backend cpu64)
transport           standard cost-minus-entropy Sinkhorn (not printed positive entropy)
transport gradient  unrolled
precision           probe PrecisionPolicy (tolerance 1e-3, max_iter 10000)
loss                adapted L1-normalized operands, not raw Eq.9
```

The on objective is exactly:

```
total = segmentation_CE_over_C + 0.05711696582864091 * adapted_loss
```

`0.05711696582864091` is a direct multiplier, not a replacement for Eq.9 and not
`0.5`. The coefficient is `0.1 * median_e(seg_norm / adapted_norm)` over the six
completed training-only probe records for candidate
`7b0eeef1f465a74b045f038a1ae9ad81cb642980e5c2bffc58ea7ab9ff5fa658`:

| sequence | episode | segmentation norm | adapted norm |
|---:|---:|---:|---:|
| 391 | 0 | 1.3924111392668412 | 1.8420362113958404 |
| 392 | 1 | 0.6690074293957196 | 5.618626633502524 |
| 393 | 2 | 1.4023571442548386 | 1.0638823550364995 |
| 394 | 4 | 1.7381974475838635 | 1.133180489928032 |
| 395 | 7 | 0.7435244739983357 | 3.216031718607736 |
| 396 | 8 | 0.7222866215805944 | 1.8691235401629558 |

The median ratio is `0.5711696582864091`; the source file is
`experiments/pcm-ambiguity-probes-v1/comparison-run-v1/probes.jsonl`
(SHA-256 `d4858268b50de1d58ae641db9a47ebb8138da59b04e4a9884bb3eace04150b7f`).
Planning rejects a changed file, missing rows, non-finite/non-positive values,
duplicate rows, changed episode hashes, wrong choices, or a different formula.
This is a conservative typical-ratio heuristic; it is not `aggregate_over_six`,
not a calibrated optimum, and not selected on held-out data.

The existing PCM wrapper always computes raw Eq.9. A raw overflow is a
fail-closed **wrapper limitation**, recorded distinctly as
`raw_eq9_wrapper_limit`; it is not evidence that the adapted objective failed.
No epsilon, clamping, skipping, fallback or repair is applied.

## Plan-only command

The plan path imports no Torch, NumPy, model, or episode arrays:

```bash
PY=/home/ayanp/courseWork/project-1/base/.venv-xpu212/bin/python
ROOT=/home/ayanp/courseWork/project-1/pmcr-equations
"$PY" "$ROOT/experiments/paired-gt-v1/run.py"
```

Planning reads file bytes only: source files, the teacher checkpoint, COCO
weights, the probe JSONL, the manifest JSON, and the 1000 episode archive bytes.
It does not call `torch.load`, `np.load`, a model factory, an optimizer, or XPU.
The teacher/COCO/probe/archive hashes are checked against the frozen values.
The per-episode record mapping is digested into
`manifest.archive_hashes_sha256`; execution rebuilds that mapping and compares it
to the frozen plan before using any archive.

Create a durable frozen plan (exclusive output):

```bash
"$PY" "$ROOT/experiments/paired-gt-v1/run.py" plan \
  --out "$ROOT/experiments/paired-gt-v1/frozen-plan.json"
"$PY" "$ROOT/experiments/paired-gt-v1/run.py" verify \
  --plan "$ROOT/experiments/paired-gt-v1/frozen-plan.json"
```

Planning hashes all 1000 episode archives by default. `--skip-archive-hash` is a
diagnostic-only planning option; an execution plan should not use it.

The checked-in `frozen-plan.json` is historical. Source hashes are bound into a
plan, so after any source change create a new frozen plan at a new path and use
that path for verification/execution; do not overwrite the historical file.

## Execution CLI

Every real execution requires `--execute`, an existing frozen plan, the frozen
raw and canonical manifest hashes, seed 1234, and an explicit timezone-aware
deadline. The deadline is supplied at launch because this new experiment has no
pre-existing authorization artifact of its own. There is no default deadline
and no CPU fallback.

Separate zero-update preflight for real training episode 54:

```bash
"$PY" "$ROOT/experiments/paired-gt-v1/run.py" preflight \
  --plan "$ROOT/experiments/paired-gt-v1/frozen-plan.json" \
  --out "$ROOT/experiments/paired-gt-v1/runs/preflight" \
  --manifest-sha256 cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c \
  --manifest-canonical-sha256 6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09 \
  --seed 1234 --deadline-utc 2027-01-01T00:00:00+00:00 --execute
```

One arm in one separate foreground process:

```bash
"$PY" "$ROOT/experiments/paired-gt-v1/run.py" arm \
  --arm off \
  --plan "$ROOT/experiments/paired-gt-v1/frozen-plan.json" \
  --out "$ROOT/experiments/paired-gt-v1/runs/off" \
  --manifest-sha256 cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c \
  --manifest-canonical-sha256 6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09 \
  --seed 1234 --steps 1000 \
  --deadline-utc 2027-01-01T00:00:00+00:00 --execute
```

Use `--arm on` for the PCM arm. The parent command runs the preflight, then the
off and on children sequentially, each exactly once:

```bash
"$PY" "$ROOT/experiments/paired-gt-v1/run.py" all \
  --plan "$ROOT/experiments/paired-gt-v1/frozen-plan.json" \
  --out "$ROOT/experiments/paired-gt-v1/runs/paired" \
  --manifest-sha256 cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c \
  --manifest-canonical-sha256 6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09 \
  --seed 1234 --steps 1000 \
  --deadline-utc 2027-01-01T00:00:00+00:00 --execute
```

Without `--execute`, `preflight`, `arm` and `all` print their execution plan and
perform no Torch/model/data execution.

## Preflight contract

The preflight uses the same source-bound teacher, COCO construction, exact chosen
on candidate, adapted loss and PrecisionPolicy. It loads real training episode
54, reads the expected latent-foreground and rank values from the verified
frozen plan and rejects a mismatch, performs a full forward and separate
`torch.autograd.grad` checks of adapted-loss connectivity to both the shared
encoder and the PCM head, then gradients the adapted total. Connectivity is
proved by non-`None` gradient entries, not by nonzero magnitude or operand mass:
a rank-1 or exactly-zero normalized adapted loss may still have positive
absolute operand masses, and its gradients may legitimately be exactly zero.
The recorded total gradient norm covers all trainable parameters and is not
directly the encoder-only calibration norm. The preflight snapshots every model
parameter and buffer as a detached CPU clone with its original dtype instead of
cloning the full state on XPU. Restoration uses `load_state_dict(strict=True)`
to copy those CPU snapshots back to the model's original devices, then rechecks
state hashes, per-module training flags, Python/NumPy/Torch CPU/XPU RNG, and any
pre-existing parameter `.grad` values. The CPU snapshot avoids adding a second
full XPU state copy to the allocator peak. However, the preflight retains the
forward graph across the adapted-loss connectivity gradient and then performs a
second autograd call for the total (dual autograd), so its XPU peak may exceed a
real training step; no memory equivalence with real training is claimed.

It creates no optimizer and records zero optimizer and bank updates
structurally from the absence of an optimizer/update call, not from
mutation-counter telemetry. A fatal failure is recorded in
`failure.json`/`preflight.json`; no repair, clamp, retry or retry episode is
attempted. The preflight consumes zero training updates.

The record includes the original episode support-mask positive-pixel count as
observed metadata; it is not bound in the frozen plan and is not a pass/fail
expectation. The PCM `support_foreground_pixels` diagnostic is recorded as
projected/latent support foreground, i.e. the support pixels selected by the
projected latent mask, not the raw support-mask count. For the frozen preflight
episode, a source-side inspection independently observed 37 positive original
support-mask pixels; the preflight records its own observed count rather than
turning 37 into an unbound expectation. A mismatch against the frozen-plan
expected latent-foreground or rank is classified `plan_expectation`, not a
generic `implementation` failure, and no retry is performed.

All prevalidation checks are completed before the preflight creates its output
directory: deadline validation, plan verification, manifest/seed/safety binding,
XPU requirement, archive verification, and the existing-output-path rejection.
A prevalidation error therefore creates no output directory. A durable fatal
failure record is claimed only after the preflight has created its own output
directory. `failure.json` and `preflight.json` are written there as the available
durable failure records; the auxiliary `execution-safety.json` write is best
effort, and its failure never replaces or hides the original preflight error.

An invalid or already expired deadline is also rejected before the exclusive
output directory is created.

The real preflight applies the verified plan's
`initialization.probe_author_state_sha256` and
`initialization.probe_pcm_head_sha256` binding on CPU before any XPU transfer or
forward. A mismatch is a fail-closed provenance error whose message carries the
observed and expected hashes; the existing teacher-state equality check is also
retained. On success the preflight records the expected probe hashes and the
observed author/PCM-head hashes in `initial_state`.

Failure evidence includes `PrecisionPolicy.last_metrics()` when available, plus
`code`/`marginal` for `PrecisionPolicyInputError`, serialized strictly to JSON.
Classification uses those metrics while preserving the distinct OOM/resource,
OS, guard, transport and implementation categories; bound latent/rank
mismatches use `plan_expectation`; no retry is performed.

The standalone `preflight` command validates the deadline before creating its
output and rechecks it at execution boundaries, but it does not install its own
SIGALRM. Under `all`, the parent additionally applies a best-effort per-child
timeout derived from the same deadline. Neither mechanism can guarantee instant
interruption of a long-running native kernel, and a killed child may not persist
its own failure record.

## Trajectory checkpoints

Each arm writes exclusive `checkpoints/step-0000.pt` through
`checkpoints/step-1000.pt` at steps `0, 20, 50, 100, 200, 400, 700, 1000`, with
sidecar JSON containing the file SHA-256 and state hashes. Every checkpoint
contains:

- full `model` state, exported author `upstream_model`, and separate
  `pcm_model` (None for off);
- optimizer and `StepLR` scheduler state;
- Python, NumPy, Torch CPU and, on XPU, Torch XPU RNG state;
- seed, step, next episode index/path/hash, recipe and source/protocol/manifest/
  teacher/COCO hashes;
- state verification hashes and the checked-in readback flag on the sidecar;
- `resume_supported: false`, `evaluation_started: false`.

The format supports offline re-use without mutating a running trainer: load the
PCM-off `upstream_model` into the author and separately initialize the static PCM
head with the frozen `SHA256(seed:role)` construction, or load the full learned
on `model`/`pcm_model`. The offline six-fixed-episode telemetry is separate work
and is not started by this experiment.

## Failure and integrity behavior

- A 4 GiB `max_memory_allocated` and `max_memory_reserved` guard is checked
  throughout each process. Missing allocator statistics fail closed. This is a
  per-process peak check, not a hard shared-device cap.
- Non-finite loss/gradient/parameter, typed transport contract/cast-back/plan
  errors, expected input/domain rejections, guard errors, provenance errors and
  OS/resource errors are classified distinctly from implementation failures.
  Counts are exact and a failed run is `partial` when it completed fewer than
  the requested updates.
- Failure artifacts (`failure.json`, `failed-state.pt`, child logs) are retained.
  Preflight `failure.json`/`preflight.json` are durable before the best-effort
  auxiliary `execution-safety.json`; an auxiliary write error does not replace
  the original failure. There is no retry, resume, automatic restart, fallback
  numerical path, global clamping, epsilon, skip, or silent repair.
- Source hashes, manifest raw/canonical hashes, archive hashes, teacher hash and
  teacher-state equivalence are checked before and during execution. A source or
  input change fails closed.
- The parent compares the off/on episode order digest, optimizer, scheduler,
  initial author state, teacher state, source/protocol hashes, preflight PCM head
  identity and checkpoint trajectory. Mismatch is a failure, not a score.
- No held-out inference, evaluation manifest, scoring, or automatic evaluation
  is present. `all` stops after the first failed child; later children are not
  attempted.

## Tests

The focused CPU tests use tiny synthetic models and archives only:

```bash
PYTHONPATH="$ROOT" "$PY" "$ROOT/tests/test_paired_gt_v1.py" -v
```

They cover calibration/provenance rejection, the direct coefficient (not 0.5),
episode record/order/archive-hash binding, held-out path rejection,
optimizer/scheduler parameters, preflight state/BN/RNG/gradient restoration and
restoration failure, deadline rejection before output allocation, early episode
identity recording, structural zero-update recording, adapted-loss connectivity
including an exactly-zero live graph, typed transport/domain vs implementation
classification, plan-bound expected counts, exclusive and complete checkpoint
payloads, non-finite/guard failure records, no-restart behavior, parent
comparison, source-freeze rejection, plan-only import without Torch, and no
zero-episode false success.

The preflight integration tests add synthetic CPU coverage for probe-hash
recording and mismatch fail-stop, precision-policy failure evidence and strict
JSON, and deadline/parent-timeout behavior.

`tests/test_paired_gt_preflight_review2.py` adds focused CPU coverage for the
detached CPU state snapshot (dtype preservation and no aliasing), restoration of
state/flags/RNG/gradients without `training.clone_state`, the observed
support-mask count and projected/latent PCM labels, `plan_expectation`
classification, the retained-graph/dual-autograd memory note, zero adapted loss
with positive absolute masses, and preservation of the original failure when
the auxiliary safety write fails.

## Limits

- One exploratory matched pair cannot establish general performance or the
  paper's reported result.
- The adapted L1-normalized objective changes Eq.9; it is not a paper reading.
- PCM forward is deterministic for these frozen choices, and both arms use the
  same seed and order. This is not a claim of independent stochastic dropout or
  verified bitwise XPU determinism; RNG state is recorded, not assumed.
- The teacher checkpoint and episodes are historical, training-only artifacts;
  their provenance is bound here but this is not a new untouched cohort.
- No clinical execution, XPU allocation, weight loading or held-out scoring was
  performed while building this directory.
