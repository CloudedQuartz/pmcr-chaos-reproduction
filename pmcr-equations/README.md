# PMCR equations on the original SSL-ALPNet baseline

A new, independent workspace. The previous `../base` implementation is **not imported**.
The author source is in `upstream/ssl-alpnet`, pinned to commit
`a3029d82768678982a57b3b09158f3ce3ded6b51`, from
https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation
(MIT; retain its `LICENSE`). The checkout remains unchanged. Local additions have
separate provenance and are not represented as author code.

## Scope and honesty

The reference is https://arxiv.org/html/2406.05054v1. Equations define the method;
unspecified operations are named function arguments, not silent repairs. A finite
registry declares candidate interpretations and enumerates combinations. An
unexecuted, unsupported or undecided configuration is **not a failed reading**.
No claim of exhaustive coverage of every reasonable interpretation is made.

Eq.6 is internally inconsistent with standard Sinkhorn: it minimizes cost **plus**
positive entropy. We separate that printed objective from the conventional
cost-minus-entropy Sinkhorn track. A global printed-objective oracle covers 2x2
marginals and square exactly uniform marginals (assignment, since vertex entropy
is constant). General nonuniform 16x16 concave minimization is **not** replaced by
an LP, a stationary point, or a corrected-sign solve. Unsupported cases fail
explicitly. This limitation cannot count as evidence that a reading is broken.

## Environment

The initial build reused the existing environment without installing packages.
For the subsequently authorized staged experiments, the user approved installing
only `opencv-python-headless==5.0.0.93` into that environment to reuse the author's
augmentation. No dependency upgrades or global changes were made; the record is
`experiments/staged-v1/dependency-change.json`. The environment can be used:

```bash
/home/ayanp/courseWork/project-1/base/.venv-xpu212/bin/python /home/ayanp/courseWork/project-1/pmcr-equations/run.py
```

No arguments prints the registry; it does not import Torch, load a model, read
images, access weights, or select a device. Existing upstream training scripts
retain their historical dependency requirements and are not automatically run.
The clean compatibility adapter is distinct from those legacy entry points.

```bash
# Check the unmodified author checkout and record source hashes.
/home/ayanp/courseWork/project-1/base/.venv-xpu212/bin/python /home/ayanp/courseWork/project-1/pmcr-equations/run.py audit-upstream
# Enumerate the finite interpretation set without running it.
/home/ayanp/courseWork/project-1/base/.venv-xpu212/bin/python /home/ayanp/courseWork/project-1/pmcr-equations/run.py matrix
# Run the independent CPU equation/compatibility tests.
/home/ayanp/courseWork/project-1/base/.venv-xpu212/bin/python /home/ayanp/courseWork/project-1/pmcr-equations/run.py test
```

## What is fixed

- Raw dot-product affinity and paired SVD projections (Eqs.1–2).
- Independent bias-free Q/K/V projections, sigmoid attention and the printed
  `sqrt(d)` divisor; no context-length divisor (Eqs.3–5).
- Unit transport mass, mu=0.1, and explicit solver interpretation (Eqs.6–7).
- Hadamard matched matrix and raw squared-Frobenius **sum** (Eqs.8–9).
- Foreground centroid updates, relation reasoning and kernel modulation
  (Eqs.10–14), with the procedure for the stated uniform masked seeds and the
  unreported softmax/kernel choices exposed. Memory has the stated five slots
  per class; its sampling/replacement rule is a declared protocol choice.
- Eq.15 is categorical spatial-mean CE **divided by C**. Binary CE/2 is not an
  invented scaling. Dice is Eq.16's all-class global soft loss, enabled only in
  DCL cells. Full GT loss is CE/C + 0.5 L_BE + 1.0 L_Dice (Eq.17).
- SSL is a training protocol, not a fourth term in Eq.17. The upstream SSL stage
  uses weighted query CE plus its original alignment branch. SSL, CRR, PCM and
  DCL are separate factors in the paper's ablations.

## What is not silently decided

The normalizer N, head initialization, paired SVD signs, differentiation of the
solved plan, CRR attention axis/initialization, memory policy, stage lifecycle,
training length, fold construction and test-time finetuning are not all uniquely
specified by the paper. The registry is a starting hypothesis set, not a
retroactive claim that the authors used one of its entries. Not every unresolved
protocol is implemented by this first registry.

Cosine replacement of M_b, operand normalization, mean reduction of Eq.9, altered
lambda or plain CE in place of CE/C are **adaptations**, not silent alternatives
to explicit equations. No existing score is transferred to this workspace.

## Layout and entry points

- `upstream/ssl-alpnet/`: unchanged author checkout and MIT license.
- `equation_pmcr/pcm.py`, `transport.py`, `crr.py`, `losses.py`: independent equations.
- `upstream.py`: exact-count/hash-guarded compatibility loader. It removes an unused
  matplotlib import, replaces an unnecessary CUDA-only allocation with an input-device
  allocation, and routes the old torchvision constructor through a no-download builder.
  These are compiled local adaptations; author files on disk remain unchanged.
- `model.py`: composes the actual author encoder/classifier/alignment with the equations.
- `registry.py`, `protocol.py`, `factory.py`: declared choices, binding and initialization.
- `runner.py`, `cli.py`: frozen episode-stream training, checkpoint-bound evaluation,
  and plan-only defaults. They never import the previous implementation.
- `tests/`: independent algebra, gradient, compatibility, role/provenance and integration tests.
- `examples/`: explicit interpretation/protocol and **schema-only** episode metadata.

A baseline execution plan (does not read images, load weights, or create the run):

```bash
PY=/home/ayanp/courseWork/project-1/base/.venv-xpu212/bin/python
ROOT=/home/ayanp/courseWork/project-1/pmcr-equations
"$PY" "$ROOT/run.py" train \
  --choices "$ROOT/examples/standard-sinkhorn.json" \
  --protocol "$ROOT/examples/protocol.json" \
  --episodes "$ROOT/examples/gt-manifest.example.json" \
  --out "$ROOT/runs/baseline-example" --stage gt \
  --pcm off --crr off --dice off --steps 1 --seed 1234 \
  --momentum .9 --weight-decay .0005 --max-seconds 300
```

The example episode archive intentionally does not exist. Actual execution requires
an independently frozen episode manifest, explicit local COCO weights plus SHA-256,
`--authorization` pointing to the frozen batch budget, and `--execute`.
XPU is required by the execution CLI; it never silently moves the
whole model to CPU. Explicit CPU64 SVD/transport work arrays are separately recorded.
The native option delegates to PyTorch; operation-level backend fallback is not
ruled out and must not be misreported as native-XPU execution.
The data manifest must preserve the chosen upstream sampling/augmentation protocol;
this workspace does not claim that prepacked episodes automatically match it.

For upstream SSL use `--stage ssl`, lifecycle `ssl-to-gt`, and PCM/CRR/Dice all off.
A clean SSL checkpoint exports `upstream_model`; a GT stage loads it strictly using
an explicit teacher path/hash and `--teacher-state-key upstream_model`. Joint SSL+PMCR
is not silently substituted for this declared two-stage interpretation.

`evaluate` requires a run directory, checkpoint hash, evaluation manifest, exclusive
output JSON, and a frozen seed. Without `--execute` it only produces a plan. Its
checkpoint must match the saved recipe and local implementation hashes. Actual
restoration builds the graph without downloading weights, then strictly loads the
entire bound checkpoint before scoring. It uses the author's validation pooling
mode, not the training pooling window.

## Episode contract

Training archives are `.npz` with `allow_pickle=False`: `support` and `query` have
shape `[1,3,H,W]`, `mask` is binary `[1,H,W]`, and `target` contains binary episode
class indices `[1,H,W]` (SSL may use its explicit ignore label). Metadata declares
`support_patient`, `query_patient`, and semantic `class_id`. GT episodes must use
training patients, a training organ class, and distinct support/query patients.
SSL pseudo-class zero never enters CRR memory.

Evaluation archives contain three candidate support slices `[3,3,H,W]` and masks
`[3,H,W]`, one query and binary target, plus `query_patient`, `support_patient`,
`class_id`, `query_slice` and **`query_part` in 0..2**. Exactly one corresponding
support is selected, not all three forwarded together. Semantic label images must
be explicitly converted to binary episode targets before packing; the evaluator
never guesses label encoding from which organs happen to appear in a slice.
Query/support patient roles and GT train/novel class roles must remain disjoint.

The library runner also supports tiny CPU fixture models for tests. That is not a
smaller encoder option for clinical experiments. No test score is an accuracy result.

## Completion and verification

The build passed **91 CPU tests**, full-package Pyright (zero errors/warnings),
and focused Ruff checks. Durable test logs, environment details and matching
before/after source hashes are in `verification-v1.json`. See `VERIFICATION.md`
for coverage/limits and `EQUATIONS.md` for the equation-to-function map.

Synthetic CPU optimizer steps test the workflow; **no clinical training or held-out
scoring** was performed. The 49,152 registered combinations are not completed
trials and do not justify claiming that all reasonable readings fail.
