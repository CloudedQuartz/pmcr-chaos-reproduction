# PMCR reproduction workspace

Two distinct implementations of *Prototype Correlation Matching and Class-Relation
Reasoning for Few-Shot Medical Image Segmentation* (IEEE TMI 2024):

- **`pmcr.reproduction`**: real CHAOS T2SPIR data, COCO-pretrained ResNet101, ALP
  self-supervised training, and patient-disjoint volume evaluation on Intel XPU.
  Includes the full independent PCM/CRR reconstruction and supervised/resumable
  stage; the bounded full-size XPU gradient/checkpoint/resume gate has passed.
- **`pmcr`**: the preserved, approximate CPU prototype described below.

**Neither currently reproduces the paper's published PMCR scores.**

## Current minimal paper-constrained path

`pmcr/minimal_repro.py` is the isolated, readable supervised-stage entrypoint on
existing CHAOS data. It reuses a validated SSL teacher and the full encoder,
classifier and CRR; `pmcr/reproduction/paper_pcm.py` supplies the printed raw-dot
PCM operations. Historical trainers and evidence remain separate.

**Status: not a successful training reproduction.** One real XPU update completed,
but its raw `L_be` was `7.1847e10` and the next forward failed after the update
inflated encoder parameter norm from `60.13` to `9.162e9`. Independent matrix
recomputation matches Eq. 9 to `2.65e-8` relative error; no missing divisor was
found. Log-domain marginals and invariant per-row OT cost centering fix arithmetic
without changing the selected mathematical problem. They do not repair learning.

The paper leaves the Eq. 7 normalizer unspecified and prints an entropy sign
inconsistent with its Sinkhorn procedure. Those choices are mandatory arguments,
not hidden author settings. Q/K/V initialization is a named function (default:
untouched PyTorch initialization). `--transport-gradient` explicitly records
unrolled or fixed-plan gradients; its default preserves prior computation.
Other inherited CRR conventions are documented, not claimed author-identical.
The SSL-initializer → GT sequence is inferred: PMCR does not specify that schedule,
and reference [18] uses SSL-only training. PMCR's testing “finetune” wording does
not specify optimizer updates; support-conditioned forward refinement is present,
but gradient-based testing updates are not implemented. See the current
[fidelity record](docs/pcm-fidelity-check-v1.md) and the preserved
`runs/pmcr-minimal-smoke-1step-xpu-v4/` and
`runs/pmcr-minimal-v4-exact-matrix-audit.json` artifacts.

Inspect the recipe without loading a model or accessing hardware:

```bash
.venv-xpu212/bin/python -m pmcr.minimal_repro \
  --marginal softmax_dot_mean --transport-convention standard_convex \
  --sinkhorn-iterations 100 --sinkhorn-tolerance 1e-3 \
  --ssl-init runs/chaos-alp-f0-g0-10k-20261003-main-recovery/checkpoint-00010000.pt \
  --ssl-step 10000 \
  --ssl-sha256 77d2612913ae4d2bfcba6b5dbe379d0c35b471feea8265e57b210f5765d0e779
```

This example records one interpretation, not recovered author choices. Execution
additionally requires `--execute`, explicit `--steps`, and a fresh `--out`; current
instability is not grounds to silently normalize features, rescale Eq. 9, or tune
its printed coefficient.

## Historical full-coverage reconstruction (stopped, incomplete)

`pmcr/simple_repro.py` is the readable entrypoint using the audited full-size
historical PCM, CRR, and adaptive prototype classifier. `pmcr/chaos_benchmark.py`
plans 5 folds × 4 novel organs × 2 settings, each with a matched Dice-on baseline
(no PCM/CRR) and full model. It uses 25 **fresh** 1000-step SSL teachers (Setting 1
shared within a fold; Setting 2 specific to fold/novel organ), then 1000 GT updates
per arm: **105000 optimizer calls**. The user selected this uniform reduced budget
to retain all configurations under the 48-hour cap. Architecture is not reduced.

```bash
# Plan only: no model/checkpoint loading, hardware query, or output creation.
.venv-xpu212/bin/python -m pmcr.chaos_benchmark \
  --weights data/weights/deeplabv3_resnet101_coco-586e9e4e.pth \
  --out runs/chaos-all40-paired-budget-v1
```

`--execute` starts sequential XPU training in a fresh directory. Stages run
fold-major: a fold's five teachers, then that fold's eight paired cells, so a fold is
usable without waiting for all 25 teachers. The driver has 48-hour/64-GiB cooperative
caps, counts attempted/completed SGD calls, checks semantic stage completion, and
stops on the first failure or interrupt. It never retries automatically; an explicit
`--resume-existing` revalidates the stored plan, scientific source hashes, input
hashes and every reused artifact, then continues only the unfinished stages. Teachers
snapshot every 500 steps so an interrupted stage resumes from its last checkpoint; a
teacher killed before any snapshot is preserved untouched and restarted in an
`-attempt2` directory. GT stages are never resumed: they finish the current iteration
and save an explicitly non-resumable model-only partial. Endpoints are fixed;
evaluation uses P=3 corresponding ROI support chunks and a frozen semantic bank, not
unspecified test-time fine-tuning. The time cap may prevent full completion.

**Local recipe changes:** coefficient λ_BE=0.05, historical RMS/cosine conventions,
Dice-on comparator, and independently augmented views of the sole eligible
training image in exactly f2/novel1/S2 and f4/novel1/S2 (spleen). Default sampling
still requires distinct training patients; exclusions and held separation remain.
These are disclosed reconstruction choices, not recovered author settings.

The fresh 2000-update single-fold coefficient confirmation used the existing
10000-step teacher and six fixed **training-only** probes: λ=0 reached **90.57%**
Dice versus **89.81%** for λ=0.05. Both arms retained PCM/CRR; λ=0 is therefore
**not** the no-PCM/no-CRR coverage baseline. This does not demonstrate a benefit
from the prototype term or establish held-out performance. The current-source
strict SSL replay separately passed all 19 integrity checks with 8 XPU updates;
that is state-replay evidence, not convergence or fidelity evidence.

## Real-data ALP baseline

The recipe follows the ALP reference repository listed below, pinned to commit
`a3029d82768678982a57b3b09158f3ce3ded6b51`. Downloaded artifacts are local only:
CHAOS is licensed **CC BY-NC-SA 4.0** (non-commercial).

- Data: 20 patients, 623 native paired DICOM/PNG slices, 717 processed slices.
  Clip the top 0.5% of intensities, resample to `(1.25, 1.25, 7.70)` mm, center
  crop/pad to 256², and z-score each whole volume at runtime. Felzenszwalb
  pseudo-objects are generated separately from processed raw intensities.
- Deliberate preprocessing departures: preserve verified native DICOM/PNG geometry
  instead of copying historical converter flips; renumber surviving pseudo-objects
  contiguously without changing their regions. Provenance and geometry checks are
  recorded in `data/chaos/processed/manifest.json`.
- Each fold excludes four query patients and one support patient from training.
  Group 0 evaluates kidneys; group 1 evaluates liver/spleen. Setting 2 excludes
  held-out-organ slices only from SSL training, never from query evaluation.
- Sampling departure: draw valid non-empty training slices and present pseudo-object
  IDs uniformly, with replacement, rather than reproducing the reference's shuffled
  loader, sparse-ID draws, and recursive empty-mask retries. Region partitions are
  preserved, but the episode stream is not source-identical.
- Augmentation uses SciPy rather than OpenCV: forward affine geometry follows the
  pinned source, but cubic interpolation kernels differ. This is not byte-level
  augmentation parity.
- Objective: weighted CE `[0.05, 1.0]` plus prediction-based alignment CE, **no Dice
  loss**. Reference full schedule: 100100 steps, SGD lr 0.001, momentum 0.9,
  weight decay 0.0005, lr multiplier 0.95 every 1000 steps.
- Historical evaluation: all three sampled support slices are pooled for each
  query slice, with a contiguous organ-positive query ROI and TP/FP/FN accumulated
  over each volume before Dice. It did **not** select the corresponding support
  partition. Historical scores remain preserved, but are not paper one-shot P=3
  results and must not be compared directly with the corrected protocol.

Use the verified **`.venv-xpu212`**, with Torch `2.12.0+xpu`, TorchVision
`0.27.0+xpu`, and oneAPI `2025.3.2`. [`requirements-xpu.txt`](requirements-xpu.txt)
was generated from this Linux/WSL environment; install the XPU Torch/TorchVision
builds from the official PyTorch XPU index before installing the remaining pins.
The newer `.venv-xpu` environment is preserved but is not the selected runtime.
Explicit XPU requests fail if unavailable; there is no silent CPU fallback.

```bash
.venv-xpu212/bin/python -m unittest discover -s tests -v
.venv-xpu212/bin/python -m pmcr.reproduction --help

# Fresh run directory; a short diagnostic, not full baseline training.
.venv-xpu212/bin/python -m pmcr.reproduction benchmark \
  --processed data/chaos/processed \
  --weights data/weights/deeplabv3_resnet101_coco-586e9e4e.pth \
  --run-dir runs/chaos-alp-f0-g0-pilot --steps 100 \
  --fold 0 --group 0 --setting 1 --device xpu

.venv-xpu212/bin/python -m pmcr.reproduction evaluate \
  --processed data/chaos/processed \
  --checkpoint runs/chaos-alp-f0-g0-pilot/checkpoint-00000100.pt \
  --output-dir runs/chaos-alp-f0-g0-pilot-eval --device xpu
```

Run directories/checkpoints and evaluation outputs refuse overwrites. `train --resume`
restores weights, optimizer, scheduler position, and sampler/global RNG states;
`--steps` specifies the total stopping step, not additional steps. A short pilot does
not establish learning improvement or published-score parity. Full training and
controlled real-data PMCR ablations remain separate milestones.

### Measured pilot (fold 0, group 0, Setting 1)

- 100 real-data XPU steps: **88.32 s**, **1.132 steps/s**; checkpoints at
  25/50/75/100. All 10 logged losses are finite. Different episodes prevent
  interpreting the training-loss samples as a matched validation curve.
- Held-out ROI volume Dice at step 100: right kidney **26.81%**, left kidney
  **28.81%**, mean **27.81%** over patients 1/2/3/5 (support patient 8).
  Segmentation is poor, with many false positives; this is a pipeline pilot,
  not a trained baseline or a reproduction of published scores.
- Actual XPU resume 100→105 succeeded in a separate directory, preserving the
  pilot artifacts. The 5-step resume measured **1.23 GiB peak allocated** by
  PyTorch; this excludes allocations outside its allocator.
- The continuation was interrupted after step 950 was logged, with step 750
  safely checkpointed. Recovery in a fresh directory completed step 1000.
  Its same-protocol held-out Dice is right kidney **44.88%**, left kidney
  **69.38%**, mean **57.13%**: **+29.32 percentage points** versus step 100.
  This remains a short, single-fold diagnostic, not the published benchmark.
- Local pilot artifacts: `runs/chaos-alp-f0-g0-pilot-20261002{,-eval,-resume}/`.
  Step-1000 results: `runs/chaos-alp-f0-g0-1000-20261003-recovery-eval/`.
  Resumed benchmark reports currently divide the cumulative step by local elapsed
  time, overcounting throughput; recovery performed 250 new steps in 181.29 s
  (approximately 1.38 steps/s), not the reported 5.52 steps/s.
  A 100100-step single-run extrapolation from the original pilot is roughly
  **24.6 hours**; sustained
  throughput and thermal conditions may differ. The full schedule was started
  and deliberately paused at **step 7906**, with a complete checkpoint saved.
  Same-protocol held-out Dice at that checkpoint: right kidney **84.89%**,
  left kidney **84.85%**, mean **84.87%**. This is **+27.74 percentage points**
  versus step 1000, still only one fold and two organs—not the full benchmark.
  Results: `runs/chaos-alp-f0-g0-full-20261003-main-eval-step7906/`.
- The user-selected **10000-step diagnostic completed** after checkpoint recovery.
  Right kidney **86.41%**, left kidney **85.07%**, mean **85.74%**—a further
  **+0.87 percentage points** versus step 7906 under the same evaluation protocol.
  Results: `runs/chaos-alp-f0-g0-10k-20261003-main-recovery-eval-step10000/`.
  Training stopped at 10000; the reference 100100-step schedule is not complete.
  These repeatedly inspected test-fold snapshots are diagnostics, not a validated
  early-stopping rule or a basis for reporting the best test checkpoint.

## Full independent PMCR

The target is the complete ResNet101 + PCM + CRR method, not a reduced network;
only the number of training steps, folds or experiments may be reduced. The local
PDF is arXiv v1. The published record is IEEE TMI 43(11), 4041–4054 (2024),
[DOI 10.1109/TMI.2024.3412420](https://doi.org/10.1109/TMI.2024.3412420).
No author implementation was verified by the bounded source search.

Source-certain components now available:

- `leave_one_organ_classes`: one held-out organ and three base organs.
- `SupervisedEpisodes(..., novel_class=...)`: labelled base-class episodes from
  distinct training patients; semantic bank IDs remain organ ID minus one.
- `evaluate_fold(..., novel_class=..., semantic_classes=True)`: the middle support
  slice of each P=3 ROI chunk segments only its corresponding query chunk.
  Results identify `partition-matched-one-shot` and use separate novel-organ filenames.
- `full_pmcr_loss`: the full Eq. 17 objective, CE/2 + 0.5 L_be + global soft Dice;
  neither auxiliary term is silently disabled. Legacy SSL losses are unchanged.

Implemented modules: `pmcr/reproduction/pcm.py`, `crr.py`, `ablation_model.py`,
`fit.py`, `episodes.py`, and `losses.py`. The production model retains the trainable
COCO ResNet101, 256 feature channels, S=16 PCM with nine dense projections, and a
semantic CRR bank with five slots per organ. K-shot support is available in the
model/sampler; the primary volume evaluator is partition-matched **one-shot**.

This is an **independent reconstruction, not author-identical code**. The paper
omits axes/dimensions/initialization details and prints an entropy sign inconsistent
with convex Sinkhorn. The original raw update-size warning used an approximate
probe with stored BN, uniform marginals and detached CPU transport, not native
training math. Counting latent foreground pixels also produced zero clusters for
three organs. The following conventions describe the **historical reconstruction
recipe, not a validated repair**; see the current diagnostic gate below:

- PCM: RMS-to-sqrt(C) representations, unit-cosine affinities/reference/enhanced
  prototypes, numerical-rank filtering and canonicalized detached **explicit CPU**
  SVD bases with live feature projections. Sigmoid attention remains a **sum**,
  never divided by context count. Marginals are pixel-mean cosine plus softmax;
  convex log-Sinkhorn uses epsilon 0.1, 100 iterations, and strict 1e-3 residual.
- CRR: centroid count uses original mask area / 80, minimum one, maximum ten,
  capped by latent foreground count; deterministic spatial seeding followed by
  five feature-only clustering iterations. Fixed spatial query projection produces
  16 nodes; graph dimension is 256. Raw affinities feed a node-axis message
  softmax (there is no edge softmax); kernel softmax is over spatial positions. Both kernel branches derive from the
  refined bag. Full learned 256-by-256 3-by-3 base kernel is Dirac-initialized, with
  identity channel transformation and small kernel-gate projections. No extra
  query residual, compensating gain, encoder freeze, or smaller architecture.
- Memory: stable organ ID minus one, all valid other-class slots read during
  forward; explicit current-class update after a successful optimizer step.
  Evaluation cannot update the bank. Its private generator is checkpointed.
- Supervised stage: three base organs, fresh SGD (0.001 / 0.9 / 5e-4) and StepLR
  (1000 / 0.95), full CE/2 + 0.5 summed-Frobenius PCM + global Dice by default.
  Shared SSL weights are copied from a read-only artifact, not a frozen encoder;
  SSL optimizer/RNG are not imported. Resume restores the full GT-stage state.

`fit` and `evaluate-pmcr` expose the new stage separately from the preserved SSL
commands. Checkpoint/evaluation metadata records the reconstruction recipe and
semantic protocol; existing artifacts are never overwritten. Setting 2 SSL
pretraining must explicitly use the same `--novel-class` (legacy group-only
Setting 2 checkpoints are rejected as full-method initialization).

An opt-in numerical execution profile is available through
`fit --recipe experimental-raw-cos-marginal-fanin-clip1-v1 --execution-policy
strict-deterministic-composite-ce-v1`. It scopes strict deterministic algorithms
(`warn_only=False`) and computes the same unweighted categorical CE using
log-softmax/target selection, retaining the outer `/2` and all other loss terms.
This avoids XPU's unsupported deterministic NLL kernel; it is a disclosed
floating-point execution change, not recovered author code. Legacy defaults are
unchanged. Strict checkpoint/config/recipe metadata must agree before restoration;
`evaluate-pmcr` uses the recorded execution context. Direct strict controllers or
evaluation loaders require the matching context. The CE operator has passed CPU
and native-XPU checks; end-to-end strict replay is **not yet certified**. This
profile does not apply to the separate weighted/alignment-CE SSL stage.

Historical preflight verification: **272 tests passed**, fresh Pyright reported zero errors/warnings,
then five full-size XPU steps (three plus checkpoint/resume to five) passed all
17 participating head-gradient checks. Encoder/support/query gradients were
finite and nonzero; no graph/kernel gate saturation or update-size flags occurred.
Maximum combined Sinkhorn marginal L1 residual was 4.47e-7 (limit 1e-3).
All three base-organ bank rows became valid; the novel-organ row stayed empty,
and the source SSL checkpoint hash remained unchanged. Evidence:
`runs/chaos-pmcr-f0-novel2-preflight-20261014-final/gate_report.json`.

This bounded preflight established numerical and state properties, **not semantic
fidelity, useful convergence or published-score parity**. The subsequently completed
factorial exposed severe PCM-linked regression; its results and repair gate follow.

The approved experiment is a **PCM × CRR × Dice-loss eight-cell factorial**,
2,000 supervised steps per cell, fold 0 / novel organ 2 / Setting 1 / seed 1234.
Its fixed specification is
`runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/experiment_spec.json`.
Cell IDs order the toggles as PCM, CRR, Dice loss. Cell `001` is the initial
**Dice-on controlled baseline**; comparison with `111` isolates PCM+CRR together
with Dice held fixed. It is reused as one of eight cells, not an extra ninth run.
Cell `000` matches the paper Table V baseline's component configuration, while
all cells retain the disclosed independent initialization/training conventions.

Dice **evaluation** remains enabled for every cell; only the Dice **training
loss** is toggled. Table V's 85.47% is the PCM+CRR **without DCL** ablation;
the full model with DCL reports 87.37% for Abdominal-MRI Setting 1. These paper
averages are not directly comparable to a reduced-budget, single-fold result.
Use fixed-final-step, partition-matched one-shot P=3 volume evaluation throughout.
GPU jobs are sequential and main-session-owned; an interrupted/incomplete cell
must stop the queue without automatic resume or advancement.

### Completed factorial and current diagnostic gate

All eight fixed-final-step cells completed. Query Dice was **86.996% for `001`**
versus **8.723% for `111`** (−78.273 percentage points); PCM-only `101` achieved
41.307% and CRR-only `011` achieved 87.117%. These are failed-recipe, reduced-budget,
single-fold results—not paper-wide reproduction scores or checkpoint-selection criteria.

Frozen base-training-only audits found that cosine enhanced similarities times
unit-mass transport impose `‖A‖₁ ≤ 1`, while the initial reference had L1 norm 12–20.
Reference energy dominated the implemented BE gradient. The cosine convention is
therefore not treated as a harmless numerical adaptation.

A native raw probe also exposed `log(softmax)` underflow in backward. Raw-only
arithmetic now retains live `log_softmax` marginals and removes a common cost gauge
inside Sinkhorn, without changing the raw objective. The raw-fix regression report
passed 364 CPU tests and fresh Pyright. The same native episode then had finite
gradients but predicted fresh-SGD updates about **2.6e11 times parameter norms**.
It stopped without updates. Cached-feature/nine-head attribution identified direct
coupled-energy amplification, not transport backpropagation, as the dominant path.
These cached-coordinate gradients are not new encoder-parameter measurements.

One predeclared zero-update counterfactual changed only marginal normalization
and initial value-matrix scales. It restored positive, non-collapsed transport,
but predicted updates were still **489× encoder norms** and **9,530× query-value
weights**, versus the frozen 0.1× limit. It stopped after the first episode;
the conditional foreground-direction test was not run. No viable candidate was
established, and no follow-on candidate or clipping experiment was launched.
An earlier pre-forward harness assertion was corrected in a separate preserved
attempt: disabled CRR parameters are intentionally frozen in this PCM-only control.

**Further PMCR training is blocked** pending a validated, disclosed numerical
recipe and real full-model checkpoint/momentum/BN/bank/private-global-sampler-RNG
replay gate. No new production initializer, normalization or clipping policy has
been adopted. The raw reference is not certified safe to train. Completed diagnostic
reports passed their state/source/input checks; no optimizer, bank or checkpoint
updates occurred.
The paper leaves marginal normalization, projection initialization and SSL staging
underspecified; bounded searches still found no verified author implementation.
The requested unsent author query and separately labeled experimental design are in
`continuation-proposal-v1/proposal.md` under the artifact root below. That proposal
is not implementation or training authorization.

Artifacts under `runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/`:
`factorial_summary.json`, `diagnostic-be-decomposition-20261015-attempt1/pmcr_diagnose_be.json`,
`diagnostic-native-raw-logstable-attempt1/pmcr_diagnose_native_raw.json`,
`diagnostic-native-raw-scale-attribution-attempt1/pmcr_diagnose_raw_scale.json`, and
`diagnostic-raw-conditioning-candidate1-harnessfix1/pmcr_conditioning_candidate.json`.

## Preserved CPU prototype

The following sections describe the independent, tiny-model CPU prototype, not the
real-data ALP pipeline above.

## Provenance

- Paper (authoritative): <https://arxiv.org/abs/2406.05054>
- Local copy: [docs PDF](docs/Prototype%20Correlation%20Matching%20and%20Class-Relation%20Reasoning%20for%20Few-Shot%20Medical%20Image%20Segmentation%20IEEE%20TMI%202024%20%281%29.pdf)
- ALP algorithm reference:
  <https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/tree/master/models>
- A **bounded search** did not find an official repository for PMCR. This describes that
  search only — it is not a claim that no official repository exists anywhere.
- This prototype is independent work, not affiliated with or endorsed by the paper's authors.

## Architecture

- Shared **encoder → PCM**: a parallel branch trained with a PCM auxiliary loss.
- Shared **encoder → CRR → ALP**: class-relation reasoning feeding the ALP classifier.
- Default encoder: **tiny OS-8 GroupNorm encoder, unpretrained**. An injectable encoder
  contract allows swapping in other encoders. **No ResNet COCO/SSL pretrained weights are
  shipped.**

## Documented implementation choices

Deviations from the paper are deliberate and recorded here:

- **Sinkhorn**: corrected standard entropy objective — the paper prints `+H`, which conflicts
  with the standard convex objective `+Σ T log T`. Log iterations = 100. Cosine feature
  affinities.
- **PCM**: pixel cosine affinities; projection of raw features onto **detached SVD bases**,
  followed by normalization of projected and refined prototypes. Numerical-rank filtering
  and sign canonicalization stabilize the basis choice but do not resolve degenerate
  subspace ambiguity. The loss is **summed squared Frobenius** error against pre-attention
  prototype similarities. The chosen marginal estimator is pixel-mean + softmax.
  Attention weights remain sigmoid, but all three attended-value sums are divided by
  their context-token counts. This numerical deviation prevents pixel-count-dependent
  joint-attention saturation observed at 256×256. Refined prototypes can still become
  nearly collinear, giving weak attention-parameter gradients; nonzero gradients do not
  establish useful learning or benchmark accuracy.
- **CRR**:
  - Fixed-capacity node slots with validity masking; **at-least-1 cluster repair**;
    deterministic spatial seeds.
  - Cluster representatives: **soft feature centroids over raw features, 5 iterations** —
    a simplification; **no real spatial SLIC** claim.
  - Query weights: **content-dependent conv + spatial softmax** substitute (the paper uses a
    fixed spatial `Wq`).
  - Graph softmax over the **node axis**; kernel softmax jointly over **output × input
    channels** at each kernel position (chosen variant). Single-channel-axis normalization
    would cancel one branch; joint normalization preserves both. No compensating gain is used.
  - Memory updates use explicit randomness **outside `forward`**; evaluation is read-only.
    Current-class memory is excluded. With the default `num_classes=1`, there is no other-class
    memory to use; configure multiple mapped classes to exercise this mechanism.
- **ALP**: thresholds — confidence `0.95`, scale `20`, train grid `8`, eval window `2`;
  **foreground and background global fallbacks**; repair step.
- **Losses**: cross-entropy `/2` (the paper prints `/C`) + multiclass Dice + `0.5 × PCM`.
- **Ablations**: `baseline` / `pcm` / `crr` / `both`, with Dice held fixed.
  **No self-supervised (SSL) pretraining claim.**

## Data

Supply preprocessed NPZ episodes with these fields (`allow_pickle=False`):

| Field | Shape | Values |
|---|---|---|
| `support_images` | `[N,K,3,H,W]` | Finite images representable in float32 |
| `support_masks` | `[N,K,H,W]` | Binary; each shot has foreground and background |
| `query_images` | `[N,3,H,W]` | Finite images representable in float32 |
| `query_masks` | `[N,H,W]` | Binary |
| `class_ids` | `[N]` | Integral indices in `[0, num_classes)` |

`N,K >= 1`, `H,W >= 8`. Keep the class-index mapping consistent between training and
validation; the archive stores indices, not class names. Normalization, volume-to-slice
conversion, splits, and patient-disjoint episode sampling are the caller's responsibility.
The loader does not infer medical intensity normalization or benchmark protocols.
This prototype loader expects user-supplied episode NPZ files. Downloaded CHAOS volumes
are handled by the separate `pmcr.reproduction` pipeline above.

## Dependencies and verification

- Dependencies are declared in [`pyproject.toml`](pyproject.toml): `torch>=2.2`,
  `numpy>=1.26`, Python `>=3.12`.
- A project-local **`.venv`** was created with approval and CPU-only PyTorch and NumPy were
  installed there. No other project's environment was modified. From the repository root:

  ```bash
  .venv-xpu212/bin/python -m unittest discover -s tests -v
  .venv/bin/python -m pmcr --help
  .venv/bin/python -m pmcr demo --steps 3 --ablation both
  ```

  To create the same kind of environment on a fresh checkout (requires `uv` and downloads):

  ```bash
  uv venv --python python3 .venv
  uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2' 'numpy>=1.26'
  ```

  The prototype dependency bounds are not an exact environment lock. The full test suite
  also needs the reproduction dependencies and is run in `.venv-xpu212`. Pyright in
  `pyproject.toml` now selects that environment; the original CPU `.venv` is preserved.

- Select `--ablation baseline`, `pcm`, `crr`, or `both` for demo/training. PCM is an auxiliary
  training branch and is skipped during evaluation. The tests cover all four configurations,
  transport marginals and gradients, degenerate inputs, memory isolation, and checkpoint
  train/evaluate round trips using synthetic episodes.

- Example real-data workflow, replacing `TRAIN.npz` and `VALIDATION.npz` with your own
  preprocessed episode archives and setting the correct number of mapped classes:

  ```bash
  .venv/bin/python -m pmcr train --episodes TRAIN.npz --output model.pt --steps 1000 --num-classes 4
  .venv/bin/python -m pmcr evaluate --episodes VALIDATION.npz --checkpoint model.pt
  ```

  Training uses SGD, learning rate `0.001`, momentum `0.9`, weight decay `5e-4`, and a
  `0.95` learning-rate multiplier every 1,000 steps. Momentum and weight decay are chosen
  baseline settings, not recovered PMCR hyperparameters. Existing output checkpoints are
  never overwritten. Evaluation reports mean per-episode hard foreground Dice, not the
  paper's volume/fold-level metric. Checkpoints include configuration and class memory;
  loading uses `weights_only=True`. There is no resume-training interface.

## Limitations

- **Implementation vs benchmark**: this prototype exercises the documented design choices
  with a tiny unpretrained encoder on CPU; reproducing (or claiming) the paper's reported
  scores is out of scope.
- The prototype does not implement dataset preprocessing or paper fold definitions;
  those are provided separately by the real-data ALP baseline above.

## Replaying the local 20-step energy-N run

`--marginal energy_n` (with exact `log_energy_n`), `--head-init metric-preserving`
and `--normalize-operands` select the configuration of the local run recorded in
`runs/pmcr-scale-invariant-train20-v2/`: 20/20 training steps, no evaluation. It is
an explicitly labelled Eq. 9 scale-invariant experiment, not the raw paper
objective and not a Dice or paper-reproduction result. Defaults remain raw and
torch-initialized.

Plan only (no hardware, checkpoint or volume access):

```bash
.venv-xpu212/bin/python -m pmcr.minimal_repro \
  --marginal energy_n --transport-convention standard_convex \
  --head-init metric-preserving --normalize-operands \
  --sinkhorn-iterations 1000 --sinkhorn-tolerance 1e-3 \
  --ssl-init runs/chaos-alp-f0-g0-10k-20261003-main-recovery/checkpoint-00010000.pt \
  --ssl-step 10000 \
  --ssl-sha256 77d2612913ae4d2bfcba6b5dbe379d0c35b471feea8265e57b210f5765d0e779
```

Add `--execute --steps 20 --out NEW_DIR` to train into a fresh directory.

Optional numerical execution controls (not a strict replay of that run):
`--transport-backend cpu64 --adaptive-sinkhorn --sinkhorn-check-interval 25`.
Only the small transport solve moves to CPU float64, through live differentiable
copies; the encoder, attention, CRR and loss remain on the requested accelerator.
With adaptive stopping, `--sinkhorn-iterations` is a maximum, not a fixed count.
The unchanged mass/log-mass gates stop the solve, and an exhausted budget still
raises; the returned coupling is also checked after casting back. Defaults remain
native arithmetic and fixed iterations. No automatic training retry or resume is
introduced. These controls do not change the separately labelled Eq. 9 departure.

`--svd-backend cpu64` separately selects live CPU float64 SVD, returning the same
number of leading vectors to the original device/dtype. It adds no rank filter,
epsilon, singular-value rescaling, sign canonicalization or detached bases.
This option addresses the measured float32 backward failure from repeated unused
tail singular values; it is not a guarantee against every degenerate spectrum.
Native CPU64 paired signs can differ from float32, so this is an explicit local
numerical convention, not strict replay or a recovered author implementation.
The default remains `--svd-backend native`.

`--epsilon-scaling` additionally enables **numerical homotopy**, requiring
`--adaptive-sinkhorn` and an unclamped log-marginal mode. Intermediate temperatures
only warm the live duals; the returned plan must reach exactly the original
`mu=0.1` and pass the unchanged gates. The iteration budget is global across all
stages. Marginals, features, loss and final regularization are not rescaled.
This is not fixed-trajectory or strict plan replay: one captured case differed by
0.00472 in plan L1 despite both solvers meeting the same 0.001 marginal gate.
It is default-off, and exhaustion still raises rather than returning a warm plan.

`--column-preconditioner` is a further **experimental, default-off** numerical
completion requiring CPU64 transport, epsilon scaling, adaptive stopping,
25-round checks, and no log floor. After a stage's first failed check it permits one live semi-dual column
correction. The same global budget includes the row check, 52 bisections, one
Newton update, and ordinary Sinkhorn rounds. The original valid bracket and
coordinate-residual check guard Newton; no clipping, cost/marginal rescaling,
detached duals, or relaxed final mass/log/cast gates are introduced. Finite plans
and gradients need not replay the unpreconditioned path. Passing captured CPU
cases does **not** establish full-run stability, accuracy, or paper parity.
