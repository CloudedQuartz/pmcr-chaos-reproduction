# Verified build and limits

## Recorded result

`verification-v1.json` records **91 CPU tests passed**, complete unittest output,
Python/package versions, pinned upstream audit, and matching before/after hashes
for every implementation and test module. The recorded run took 4.539 seconds;
this is test duration, not a training benchmark.

The full `equation_pmcr/` package also passed Pyright with **0 errors, 0 warnings**
using the actual Torch-capable Python interpreter. The focused Ruff check passed
`I,SIM105` with `equation_pmcr` explicitly identified as first-party.

Environment: Python 3.12.3, Torch 2.12.0+xpu, torchvision 0.27.0+xpu,
NumPy 2.5.2, SciPy 1.18.1. All neural tests here executed on **CPU**.

## What was actually checked

- The author checkout is clean at `a3029d82768678982a57b3b09158f3ce3ded6b51`.
  The loader's source hashes and count-guarded compatibility transforms are tested.
- A real author ResNet101/ALP baseline processes synthetic 256×256 input,
  produces 256×32×32 features and two-class logits, with downloads forbidden.
  This uses random **test initialization**, not a pretrained COCO checkpoint.
- Independent PCM/transport/CRR/loss algebra and gradient tests cover raw Eq.9,
  CE/C, global Dice, sigmoid-sum attention, non-square production-channel shapes,
  Eq.11 stable weighted means, both entropy-sign tracks and solver capability gates.
- A synthetic workflow runs the actual author's SSL alignment branch, saves a safe
  canonical teacher, strictly loads its exact tensors into GT, performs a GT step,
  and checks frozen partition-matched volume evaluation. It uses a tiny fixture
  encoder, not a clinical-model option.
- Evaluator counts agree with independently decoded model predictions. Perfect
  synthetic segmentation is **not** assumed. Separate tests check unequal-patient
  macro versus pooled Dice, every query partition's one-shot binding, and no state
  mutation.
- Runner tests check bank gating/accounting, patient and semantic class holdout,
  binary targets, explicit episode repetition, file-mutation detection, exclusive
  outputs and checkpoint safety. Saved recipe/checkpoint nesting is checked.
- Plan-only subprocess tests verify no Torch, image or weight loading and no run
  directory creation. Old implementation imports/paths are prohibited by a test.

Read-only review identified recipe nesting and P=3 coverage as unchecked risks.
Inspection and the passing workflow close those specific gaps: the CLI report is
nested under `recipe['choices']`, and each query z slice uses one declared part,
not three predictions for the same slice. The direct generic runner defaults to
four organs; the clinical CLI additionally binds the protocol's declared count.

## Not established

No clinical training, held-out scoring, XPU forward or real pretrained-weight
loading occurred in this verification. Full upstream data preprocessing,
augmentation/sampling parity and SSL image-exclusion policy remain to be verified
for an actual CHAOS protocol. No accuracy or paper-parity result is claimed.

The registry has **15 axes and 49,152 combinations**, not 49,152 completed trials.
General nonuniform 16×16 printed-positive-entropy optimization is unsupported;
unsupported cases are not failures. Named completions do not exhaust every
conceivable reasonable reading. See `EQUATIONS.md` for the precise boundaries.

## Repeat safely

Use the documented interpreter and a **fresh** evidence filename:

```bash
/home/ayanp/courseWork/project-1/base/.venv-xpu212/bin/python \
  /home/ayanp/courseWork/project-1/pmcr-equations/run.py verify \
  --out /home/ayanp/courseWork/project-1/pmcr-equations/verification-v2.json
```

The command refuses to overwrite evidence. Do not delete prior reports to rerun.
