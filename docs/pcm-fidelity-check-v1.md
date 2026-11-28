# PCM loss fidelity check (Eqs. 1-9)

Status: source-grounded reading of IEEE TMI 2024, DOI 10.1109/TMI.2024.3412420
(`docs/Prototype Correlation Matching ... (1).pdf`), Section III-B, pages 4-5,
compared against `pmcr/reproduction/pcm.py`. Squared Frobenius in Eq. 9 confirmed
from the rendered page (superscript 2 after the `‖·‖_F`).

## Current fidelity contract

The objective is a minimal reproduction on the existing CHAOS T2SPIR data, not
an implementation selected for numerical convenience or improved Dice. Minimal
code must retain the full specified model. Historical source and run artifacts
remain evidence, not defaults to transplant without checking.

- Page 9 explicitly fixes `S=16`, `H=1`, and `D_u=D_l=d=256`. Earlier claims that
  the paper leaves the prototype and head counts unspecified were incorrect.
- Eqs. 3–5 use sigmoid attention. Replacing it with softmax, adding residuals, or
  dividing the attention output by token count is not stated in those equations.
- Eqs. 8–9 print matrix products, not cosine similarities or RMS normalization.
  The selectable cosine/RMS paths are reconstruction departures.
- Eq. 7 explicitly requires unit-sum marginals. Its function `N` is unspecified;
  L1, softmax, and pixel reduction choices are local completions, not literal
  requirements. Mass `S` is a departure, not a paper-faithful correction.
- Eq. 6 prints cost plus positive Shannon entropy, a concave minimization
  objective. The paper also prescribes Sinkhorn. Standard convex entropic OT
  changes that entropy sign; the legacy positive-cost kernel does not minimize
  the printed objective either. Neither is to be labelled a literal solver.
- Eq. 9 is a squared Frobenius **sum**. Operand normalization, loss averaging,
  and gradient-calibrated lambda are experiments, not reproduction fixes.
- With the same retained SVD bases in Eqs. 1–2, the raw reference is the retained
  singular-value diagonal: `W^r = Vh @ affinity.T @ U = Sigma`. Dense random
  reference examples do not establish the real objective's collapsed optimum.
- Prior `paper_pcm_dynamics` runs detached encoder features before PCM and did
  not update CRR memory. They measure the old harness, not PCM's end-to-end effect
  on segmentation. The corrected harness reconnects gradients and updates memory;
  its CPU tests do not establish real-data learning or paper parity.

Unknown implementation details must be named and reported. Training may test a
specified interpretation; its outcome cannot retroactively justify changing the
paper's equations. Gradient-based test-time fine-tuning remains unimplemented;
frozen-model evaluation must not be described as optimizer-based adaptation.
The paper does not fully specify whether its testing “finetune” phrase requires
optimizer updates or describes the support-conditioned kernel refinement.

## Training and testing lifecycle limits

PMCR p.3 defines GT base episodes and p.9 optimizes Eq.17 for the whole network.
Its SSL description says only that it combines [18] with the model: no staging,
checkpoint, head-transfer policy or stage-specific objective is given. Our
validated ALP SSL encoder → fresh PCM/CRR → GT training schedule is therefore an
**inferred integration**, not a recovered paper protocol.

Reference [18], [Ouyang et al., ECCV 2020](https://arxiv.org/abs/2007.09886v2),
uses superpixel SSL **instead of** annotated base training. It explicitly states
that no fine-tuning after SSL or at testing is required. Its pinned released
recipe uses 100100 steps; our reused 10000-step initializer is a reduced budget,
not the released endpoint. “ALPNet-init” is not defined by PMCR's prose and cannot
settle the integration schedule. Semantic CRR memory under SSL is also unreported;
per-image pseudo-IDs must not be silently treated as anatomical class identities.

The single testing “finetune” phrase on PMCR p.7 specifies no optimizer, loss,
steps or parameter set. Eq.14 support-conditioned kernel refinement is implemented;
whether additional gradient updates are intended remains unresolved. Neither an
invented testing optimizer nor a claim that frozen evaluation verifies that
unspecified policy is warranted.

## Real-data execution check

`runs/pmcr-minimal-smoke-1step-xpu-v4` completed one supervised update on the
existing CHAOS data and validated 10k-step SSL initializer. The explicit local
choices were `softmax_dot_mean` for `N` and standard-convex entropic OT. Printed
raw similarities, unit mass, `mu=0.1`, the squared Frobenius sum and `lambda=0.5`
were retained. This is an integration check, not evidence of learning or complete
paper fidelity. Stage-1 training was reused; test-time adaptation was not run.

The same selected softmax is evaluated in log space to prevent float32 probability
underflow. The kernel subtracts a per-row cost constant: with fixed row marginals,
this changes the OT objective by a constant and leaves its transport solution
unchanged. It does **not** shift the original similarities used in Eqs. 8–9.
There is no kernel floor on this path. The convergence gate remains absolute
marginal-mass L1 (`1e-3`); unweighted log-marginal error is diagnostic only, not a
second test using that same dimensionally different threshold.

The recorded `L_be` was `71846854656`, while `CE/2` was `0.0131883` and Dice loss
was `0.0187405`. These are loss values, not gradient ratios.

The exact pre-update matrix audit
(`runs/pmcr-minimal-v4-exact-matrix-audit.json`) reproduced the GPU loss exactly.
An independent CPU64 evaluation of the captured matrices gave:

| Eq. 9 component | Value |
|---|---:|
| `sum(Wstar**2)` | 71,843,563,132.68 |
| `sum(Wr**2)` | 3,289,616.86 |
| `2*sum(Wstar*Wr)` | -4.10 |
| resulting squared Frobenius sum | 71,846,852,753.65 |

Its relative difference from the float32 GPU loss is `2.65e-8`. Each of the three
manual H=1 attention calculations matched its implemented output exactly. Encoder
feature RMS was about `0.22`; support/query attention outputs had RMS `4.01` and
`38.27`, and joint attention RMS was `33.86`. The corresponding sigmoid weight
row sums were approximately `32`, `511`, and `14.3`. Raw `Mb` was approximately
`285,505`; the largest `Wstar` entry was `267,987.5`. These explain the large
squared term without an extra divisor or multiplication in Eq. 9.

This is **not healthy training**. CPU checkpoint analysis found encoder parameter
L2 norm `60.13 -> 9.162e9` after the single update. A forward-only check of that
checkpoint on the next original training episode failed: input feature RMS was
`1.78e17`/`2.71e17`, followed by a non-finite log marginal. No second optimizer
update or held-out evaluation was performed. Evidence is in
`runs/pmcr-minimal-v4-first-update-weight-audit.json` and
`runs/pmcr-minimal-v4-postupdate-forward-audit.json`.

The [pinned SSL-ALPNet encoder](https://raw.githubusercontent.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/a3029d82768678982a57b3b09158f3ce3ded6b51/models/backbone/torchvision_backbones.py)
also uses a bias-free `2048 -> 256` projection without a subsequent normalization
or activation in its default forward. Its classifier's cosine normalization does
not justify inserting normalization into PCM. Q/K/V initialization remains a
local PyTorch default, not a value specified by the PMCR paper. No loss rescaling,
coefficient calibration or normalization is justified by these results.

## Explicit-function initialization probe

`PaperPCMConfig` now exposes named head-initialization and solved-plan gradient
functions. The defaults preserve constructor weights, RNG state and the recorded
pre-edit forward values exactly. Fixed-plan gradients detach only `T` at Eq.8,
not `Mb`. Nine independent dense parameter storages are enforced.

`runs/pmcr-init-functions-probe-v1.json` records one training episode, one XPU
forward and **zero optimizer or memory updates**. The explicitly non-author
initializer divided only the three new VALUE matrices by 16, leaving encoder,
Q/K and RNG unchanged. It retained raw equations, unit mass and `lambda=0.5`.

| Measured quantity | Value |
|---|---:|
| raw `L_be` | 3,294,975.25 |
| `sum(Wr**2)` | 3,289,616.75 |
| projection parameter norm | 8.94046 |
| projection gradient norm, `0.5*sum(Wr**2)` | 21,465,132.64 |
| projection total-gradient norm, unrolled T | 21,476,892.90 |
| projection total-gradient norm, fixed T | 21,473,479.85 |
| predicted first update / parameter norm, unrolled T | 2,402.21 |
| predicted first update / parameter norm, fixed T | 2,401.83 |

These are gradient measurements and predicted first SGD deltas, not an executed
update or proof that every initializer fails. This candidate suppresses the
previous enormous enhancement term but exposes the large reference-side
projection gradient; holding `T` fixed does not remove it. No training or held-out
selection follows from this probe. It used the original matched SABS training
episode and completed within 14 seconds and 1.14 GB allocated XPU memory.

## Reference-gradient oracle on the exact failing episode

The WBV Euler check alone did not verify encoder/SVD gradients. The subsequent
`runs/pmcr-reference-gradient-oracle-v1.json` check used the original unchanged
initializer and exact same training episode, one XPU forward and zero updates.
For `A=Fq.T@Fs` and `E=0.5*sum(Wr**2)`, the independent CPU64 oracle used
`dE/dA=U_s@diag(sigma_s)@Vh_s`, followed by the corresponding feature derivatives
and an ordinary encoder feature VJP that bypasses SVD backward.

Relative L2 differences from native gradients were `4.30e-7` for the encoder
projection, `5.97e-7` for support features and `5.50e-7` for query features. The
reference energy agreed to `5.52e-7`; the retained/discarded singular-value gap
was `0.887`. Thus the measured `2.1465e7` projection reference-gradient norm is
not explained by numerical SVD-backward amplification at this point. This does
not certify other episodes or the entire optimization trajectory. The check
completed in 9.7 seconds with 1.13 GB peak allocated XPU memory.

## COCO-only cold-start and normalization-mode checks

`runs/pmcr-coco-coldstart-probe-v1.json` used SHA-verified COCO initialization,
not an SSL teacher: one encoder forward, two PCM initialization profiles, zero
updates. On the same training episode, query/support feature RMS was
`0.1517`/`0.1561`. Default heads gave raw `L_be=4.0828e13`; VALUE weights divided
by 16 gave `238895.61`, with reference norm squared `238392.95`. Predicted
projection update / parameter norm was `4.54e11` and `348.37`, respectively.
Neither point justifies a training launch. The large-gradient problem is not
isolated to the inferred SSL→GT transition. This is not a reproduced paper
ablation row: its Table V baseline removes multiple components together.

**Artifact-label erratum:** this diagnostic's `half_loss_be_term` fields contain
unweighted `L_be`, despite their name. The weighted Eq.17 contribution is half
that number; total-gradient measurements used `full_pmcr_loss()['total']` and
are unaffected. The original report is preserved unchanged.

A separate check of the pinned reference's `training.py` confirmed `model.train()`
(line 50), `SGD(model.parameters(), ...)` (line 99) and no BN freezing before the
optimizer step (lines 142–143). Thus inserting frozen BatchNorm statistics is
not a recovered reference fix. No BN-policy change was made.

## Energy-marginal and identity-initialization completion

`runs/pmcr-identity-energy-completion-v1.json` tested the explicitly unreported
completion `N(P)_i=||P_i||_2 / sum_j||P_j||_2`, using the printed raw products,
and nine independent trainable projection matrices initialized to `I/sqrt(C)`.
The encoder remained unchanged. Six CPU checks verified the normalizer's values,
gradients, sign/scale properties and initializer contract before one XPU
forward/backward with zero optimizer updates. The p.5 “normalization” sentence
refers to `N` enforcing unit-sum marginals; it supplies neither an `N` formula nor
an encoder-side feature normalization. That passage says “After several Sinkhorn
iterations” without giving a count.

Raw `L_be` was `1,899,732.875`, with predicted projection update / parameter norm
`1045.11`. Actual transport diagonal mass `0.26648` was close to independent
marginals' `0.26400`, although the marginals allow up to `0.63272`. After removing
row/column-additive components **for diagnosis only**, `Mb` interaction standard
deviation was `0.0004646` against `mu=0.1`. This point supplies little
prototype-specific transport contrast; it does not justify training.

The artifact's “printed Eqs. unchanged” wording means relative to the already
selected standard-convex interpretation. The printed concave Eq.6/Sinkhorn
contradiction remains unresolved; this is not a literal solver for that objective.

Eq.1 also leaves SVD orientation unspecified: `(U D) Sigma (D Vh)` is the same
factorization for any diagonal sign matrix `D`. The raw reference energy and
row-energy marginals are invariant, but sigmoid attention is generally not odd:
`A(-p)=sum(values)-A(p)`. Thus valid basis-sign choices can affect downstream
matching. The default remains native PyTorch orientation, not a recovered
author convention; any canonical-sign measurement must be labeled separately.

The subsequent metric-preserving pixel-Q/K probe
(`runs/pmcr-metric-sign-probe-v1.json`) stopped before backward: its 100-iteration
transport had marginal L1 error `0.08801`, above `0.001`. CPU replay of the exact
captured inputs reproduced that error. At 1000 iterations, float32 mass L1 was
`0.0002147` and stable log-L1 `-8.446`, both passing the unchanged gates; further
iterations plateaued below tolerance. This supports a budget-only continuation,
not a feature/loss rescale or a claim that the head initialization trains.
The CPU report's inconsistent global exact-zero flags are addressed separately
in `runs/pmcr-metric-sign-probe-v1-ot-convergence-label-erratum.json`; its numerical
trajectories and original evidence remain unchanged.

### Completed metric/sign comparison

`runs/pmcr-metric-sign-probe-v2.json` completed the same comparison with the
reviewed 1000-iteration budget: one encoder forward, two PCM forwards, four
backwards, **zero optimizer/CRR-memory updates and held-out reads**. Runtime was
26.77 seconds, with 1.35 GB peak allocated XPU memory. The disclosed implicit
CPU SVD fallback occurred; gradients remained connected.

| SVD convention | Transport gradient | Raw `L_be` | Predicted first projection update / parameter norm |
|---|---|---:|---:|
| Native | Unrolled | 2,117,019.5 | 1492.10 |
| Native | Fixed plan | 2,117,019.5 | 1711.89 |
| Paired max-entry-positive signs | Unrolled | 1,037,517.375 | 1035.49 |
| Paired max-entry-positive signs | Fixed plan | 1,037,517.375 | 1122.27 |

Both transports passed the unchanged marginal checks (mass L1 approximately
`0.000213` / `0.0000843`). All trainable parameters had finite, connected
gradients. Log-marginal differences were exactly zero and reference energy was
identical between conventions. Double-centered cost contrast increased, and
transport diagonal mass rose to `0.380` / `0.375` versus independent `0.264`.
Thus sign and Q/K initialization affect matching, but neither tested convention
controls the first gradient at the prescribed optimizer settings. Lower loss is
not sufficient evidence of trainability.

These are gradient-based predictions, not executed SGD updates or measured
post-update failures. They do not rule out every unreported initializer. No
20-step training run is justified by these points. The user subsequently
reaffirmed authorization to test a fresh projection; that does not make the
transfer choice a recovered author protocol.

### Fresh standard projection

`runs/pmcr-fresh-projection-probe-v1.json` reset only the 2048→256 projection using
standard bias-free Conv2d initialization and a dedicated CPU generator (seed
1234). Hashes verified that every other state entry remained unchanged before
forward. The projection stayed dense and trainable, with unchanged dimensions;
no forward feature-normalization or loss-rescaling operator was introduced.
Twelve CPU checks passed before the 34.14-second, zero-update XPU measurement.

| Convention | Raw `L_be` | Projection update ratio, unrolled | Projection update ratio, fixed plan |
| --- | ---: | ---: | ---: |
| Native SVD | 269,531.906 | 315.01 | 373.98 |
| Paired signs | 158,606.922 | 207.15 | 228.30 |

Both transports converged. Some value-head update ratios still exceeded 4500.
All four points failed the predeclared engineering screen (update/parameter norm
at most one for measured tensors/groups), so no SGD step followed. Fresh standard
projection initialization reduces, but does not resolve, the observed scale
problem. This is not evidence against every possible unreported initialization.

### Initialization-conditioning measurement

`runs/pmcr-projection-balance-probe-v1.json` measured, without applying a gain,
the fresh projection gradients of segmentation (`CE/2 + Dice`) and the internal
Eq.9 reference component `0.5*||Wr||²`. Their norms were `1.180996` and
`5,764,924.675`, respectively. One encoder forward, one SVD and two targeted
autograd queries took 11.26 seconds; no optimizer, memory or held-out updates
occurred. Four CPU checks covered the gain rule, invalid inputs, quartic
reference-gradient scaling and the already-halved CE loss ABI.

The predeclared rule proposes the **single** initializer gain
`alpha=(||g_seg||/||g_ref||)^(1/4)=0.021274713451390932`, relative to the fresh
standard Conv2d weights, not the Q/K gains. This is an explicitly inferred
initial feature-unit choice, not a paper-recovered constant. It does not change
the raw forward equations or loss weights. The reference gradient is exactly
cubic under projection scaling, but CRR/attention make the complete objective
nonhomogeneous; actual full-objective verification is therefore required.
No update-size gate, held-out score or author result enters the gain rule.

The single gain passed the initial full-objective screen (`0.379` projection
update ratio), and an actual SGD step matched that prediction. It did **not**
stabilize the dynamics. `runs/pmcr-conditioned-next-gradient-v1.json` compares the
identical next training episode before and after that complete step:

| Quantity | Before | After |
| --- | ---: | ---: |
| `CE/2` | 0.017958 | 0.131657 |
| Dice loss | 0.022413 | 0.188080 |
| Raw `L_be` | 0.030061 | 236.303 |
| Query feature RMS | 0.0033295 | 0.0214659 |

These losses all worsened; the result is not an across-episode comparison.
The projected second update exceeds the parameter norm by at least about
`51.34` even allowing maximum cancellation from the actual momentum history
(`runs/pmcr-conditioned-next-gradient-v1-momentum-bound.json`). No second SGD
step, 20-step promotion, or gain retuning followed. The first step's original
journal-only failure is preserved separately; its corrected file-backed adapter
changes no numerical training operations. This falsifies the proposed single
initializer as a training-stability fix, not every possible initialization.

### Separate opt-in improvement branch

The previously authorized `normalize_operands=True` experiment is **not** a
paper-faithful Eq.9 reproduction. It divides each operand by its live absolute
L1 mass before the squared Frobenius sum; a zero mass fails explicitly. It leaves
literal defaults and all negative raw-path evidence intact. Common operand
scale cancels, although changing encoder scale can still change attention and
transport, so full-network scale invariance is not claimed.

The first controlled improvement check restores the original validated SSL
encoder (no fresh projection or gain), retaining the raw V2 native/unrolled
control's episode, metric heads, energy marginals, transport and optimizer.
Only the explicitly labeled Eq.9 loss changes. No held-out score selects it.

`runs/pmcr-scale-invariant-step1-v1.json` completed one actual SGD/bank update
and a next-episode backward on a discarded copy. Initial `CE/2` and Dice loss
matched the raw control exactly; normalized `L_be` was `0.2476644`. The first
projection update ratio was `0.00009277`; the predicted next ratio, using the
actual first optimizer momentum buffer, was `0.00014335`. Every measured tensor
and group passed the unchanged engineering screen. This supports a bounded
20-step stability check of the **modified** loss, not an accuracy or
paper-reproduction claim. No held-out images were read.

The bounded run subsequently completed 20 optimizer/bank updates in
`runs/pmcr-scale-invariant-train20-v2`, with no held-out reads. This established
short-run execution only. The permanent driver exposes the initialization and
normalization choices explicitly; its native defaults remain unchanged.

The preregistered 1000-step extension has not yet completed. Its native fixed
1000-iteration transport run stopped before update 62. Exact 16×16 replay showed
both float32 and float64 fail at 1000 iterations and pass at 2000, identifying an
iteration-budget failure, not solely a precision limit. An explicit live CPU64
transport option with convergence-based stopping passed the same captured problem
at 1275 iterations without weakening the 0.001 mass gate. Native fixed-loop plans,
gradients, initialization and RNG matched the archived implementation in the
recorded CPU checks (`runs/pmcr-transport-execution-verification-v1.json`).

The fresh converged-transport run completed 100 updates, then stopped before
update 101 for a non-finite encoder gradient; forward losses and transport were
finite. The diagnostic snapshot and logs remain in
`runs/pmcr-scale-invariant-f0-n2-s1-1000-v2`. No held-out evaluation occurred.
The zero-update replay (`runs/pmcr-step101-gradient-probe-v3.json`) reproduced
finite CE/Dice gradients and finite transport/basis cotangents, but the float32
SVD affinity gradient was entirely non-finite. Its unused singular-value tail
contained 11 exact adjacent repetitions; the leading 16 and boundary were
separated. Applying the actual captured basis cotangents to a float64 SVD of the
same matrix gave a finite gradient (L2 0.00184459), with paired-sign basis
alignment error 5.39e-6. This localizes this episode's failure to float32 SVD
backward; it does not justify rank filtering, epsilon, clipping or detachment.
No 1000-step stability or accuracy claim is established by these partial runs.

The separate zero-update CPU64-SVD control
(`runs/pmcr-step101-cpu64-svd-probe-v4.json`) changes only the SVD arithmetic,
retains all 16 vectors and live casts, and passes the full-total gradient check
across 330 trainable parameters. CE/2 and Dice match the native replay exactly;
PCM changes from 0.0797486 to 0.0795672, so strict numerical replay is not claimed.
It performs one forward, three component backwards and one total backward,
plus two isolated CPU SVD VJPs; optimizer, bank and held-out counts remain zero.
The new `cpu64_svd` callable is opt-in; `gpu_svd` remains the unchanged default.
Native CPU64 paired signs can differ from float32 and are explicitly recorded,
not canonicalized or asserted to be the authors' convention. Exact degeneracy
can still fail; finite-gradient and convergence guards are not weakened.

The next fresh run passed 103 updates, then stopped before update 104 because
flat CPU64 Sinkhorn exhausted 10000 updates (L1 0.004421). Its saved 16×16 case
is not an SVD failure. CPU numerical homotopy reached the same target `mu=0.1`
and unchanged 0.001 gate in 1875 updates, versus 14375 for a longer flat solve
(`runs/pmcr-step104-ot-continuation-diagnostic-v1.json`). On the previous step-62
case the counts were 1350 versus 1275. Plan L1 differences were 0.000230 and
0.004720 respectively, so neither fixed-trajectory nor strict plan equivalence
is claimed. All captured-case cotangent probes were finite. A balanced float64
logit/log-softmax toy at a stricter test-only tolerance of 1e-10 matched native
fixed-1000 plans/gradients within 1.12e-11; no captured marginal was renormalized.

For the implemented log scalings, `logT=-C/mu+alpha+beta`; physical dual potentials
are `f=mu*alpha`, `g=mu*beta`. Preserving them when changing temperature requires
multiplying **log** `alpha,beta` by `mu_old/mu_new`, not changing input marginal
logs. This matches the exponent `(f+g-C)/mu` in the
[POT stabilized solver](https://raw.githubusercontent.com/PythonOT/POT/master/ot/bregman/_sinkhorn.py).
Warm plans are never supplied to the loss: only the exact final temperature may
return. The continuation is an explicit, default-off numerical completion, not
an author-recovered schedule, added entropy floor, or changed final loss.

The fresh homotopy run v4 completed **708 updates**, then stopped before update
709, without held-out evaluation. It spent all 10000 permitted updates at warm
temperatures, stopping at stage 16/23 (`scale=124.332`, effective `mu=12.4332`,
L1 0.003170). The original target-scale start was approximately 4.074e6, not
124.332. A CPU replay reproduced the stop; a flat same-cap solve also failed
(L1 0.1887). All 708 logged episode provenances matched the fixed CE-only baseline.
Evidence: `runs/pmcr-v4-ot-failure-diagnostic-v1.json` and its publication note.

A reviewed **CPU-only** alternative spent exactly 25 updates per warm stage,
then the remaining 9450 at the original final `mu=0.1`. It still failed with
L1 0.00318496. Thus warm-stage over-solving is not a sufficient explanation or
repair; that policy is not integrated. The older step-62/104 cases passed, but
its toy VJP comparison remains unverified because the harness reused a freed
log-softmax graph. The negative step-709 result is independent of that harness
error (`runs/pmcr-bounded-warmup-diagnostic-v1.json`).

On the failed matrix, `2*abs(u[0]-v[0])=0.00318516972635`, closely matching the
plateau. This supports a nearly disconnected-block mass-transfer bottleneck,
not exact infeasibility from kernel underflow. The captured total marginal gap
is about 2.12e-7, below the unchanged 0.001 tolerance but precluding exact joint
feasibility. A stronger read-only mathematical review approved one CPU-only
semi-dual column-balancing initialization diagnostic. It changes relative dual
potentials, not cost, marginals, final objective or gates. No new initializer,
training restart, or held-score-driven choice has been adopted.

The standalone live column initialization solved step709 in 78 updates but
failed the older step104 case; it was not promoted alone. A composition with
homotopy then exposed an overly restrictive scalar guard on the physical 3×3
toy: its Newton candidate missed the final floating bisection interval by
1.66e-17 while remaining inside the original valid bracket, with scalar mass
error about 5.6e-17 against the unchanged 1.67e-11 coordinate limit. Regular
review approved initial-valid-bracket containment plus the unchanged coordinate
check; the final interval remains diagnostic. No clipping or delta-update change.

That guard-only CPU version passed both physical marginal-logit gradient oracles
(maximum cost/u-logit/v-logit difference below 2.2e-10 against converged native
float64) and all saved cases: step62 1628 units / L1 9.487e-4; step104 799 /
8.762e-5; step709 1655 / 7.935e-6. All three input VJPs and returned-float32 gates
passed (`runs/pmcr-homotopy-column-diagnostic-v2.json`). Units conservatively
include row checks, scalar-root updates and ordinary rounds, not equal work per
unit. This supports a default-off numerical integration, **not** 1000-step
stability or paper parity. Production/prototype plan-gradient-count parity,
flag-off exactness and a zero-update full-model replay must precede training.

Those checks passed in the permanent opt-in port: 130 focused CPU tests and five
active LSP paths were clean, and episode709's real replay had all330 gradients
present/finite with parameters/CRR/checkpoint unchanged (0 optimizer/bank/held
updates). Nevertheless, the fresh V5 run completed only373 updates, then stopped
before374 at final `mu=0.1`, L1 0.00114564 > 0.001. It was not evaluated.
All373 episode provenances matched the fixed baseline.

The exact CPU production replay reproduced the stop. Its true work was9676
ordinary rounds +318 scalar-root updates +6 row checks =10000. The original
diagnostic summary mistakenly counted success-root fields as zero; its raw
production counters and a separate accounting erratum preserve the correction.
A final-stage scalar root did run and satisfied its selected column, but total
row-normalized column error stayed near0.001152. This motivates, but does not
validate, a CPU-only residual-sign block-dual line-search test: the full16×16
plan and all original marginals remain unchanged. No block policy, further GPU
restart, increased cap, relaxed final gate, or held-score-driven choice is adopted.

## Remaining method fidelity

A read-only comparison of `pmcr/reproduction/crr.py` with pp. 5–9 confirmed the
printed Eq. 10–11 distance/weighted-mean updates, five clustering iterations,
raw Eq. 12 graph affinities, Eq. 13 residual gating, and Eq. 14 channel/spatial
kernel construction. It found no extra edge softmax, RMS/L2 normalization or query
residual. Softmax axes, kernel initialization and fixed-capacity padding remain
local choices, not author-verified facts.

Important unresolved CRR conventions already documented in that module include:

- Centroid count uses original mask area, minimum one, maximum ten and a cap at
  available latent foreground sites. The paper's formal latent `N_i` and its
  implementation wording do not resolve that choice; literal latent `64/80`
  would request zero centroids on the captured episode.
- Spatial seed selection uses deterministic farthest-point initialization;
  the paper describes uniform initialization inspired by MaskSLIC.
- The query bag has 16 nodes; the paper specifies PCM `S=16`, not query-bag `N_q`.
- Memory fill/update order, padding and inference sampling need declared policies.

The canonical novel-class evaluator selects the paper's contiguous-ROI P=3,
partition-matched one-shot mode. Patient separation and 3D foreground Dice follow
the described protocol, but exact patient fold construction is inherited locally.
Gradient-based support fine-tuning is absent; whether it is required by the
paper's testing wording is unresolved, not a confirmed missing optimizer loop.

A bounded primary-source search found no linked PMCR author code or supplement;
IEEE's asset tabs were inaccessible (HTTP 403), so this is not proof none exists.
The cited SSL-ALPNet source resolves the baseline feature head, not PMCR's missing
normalizer, entropy convention or attention initialization. The current raw setup
is therefore an explicit, unstable interpretation—not a verified training
reproduction. More compute cannot identify those missing author choices by itself.

The historical interpretation below is retained for traceability. Its causal
claims, quoted loss ranges, peaked-marginal argument, and proposed repairs are
**superseded**, not current conclusions.

## What the paper specifies

| Eq. | Content |
|---|---|
| 1 | `W_i = U Σ_s V` - truncated SVD of the support/query pixel affinity |
| 2 | `F^bq = U^T F^q`, `F^bs_i = V F^s_i` - initialized prototypes, `S × Dl` |
| 3-4 | per-side multi-head attention over `F^bs`, `F^bq` with softmax-free sigmoid |
| 5 | joint attention over the concatenated `2S` prototypes -> `F̃s_b`, `F̃q_b` |
| 6 | `min_T Tr(T^T (1 - Mb)) + µ φ(T)`, `φ(T) = -Σ T_ij log T_ij`, `µ = 0.1` |
| 7 | `T ∈ {T : T1 = u, T^T1 = v}`, `u = N(F^bs_i F^s_i) ∈ R^S`, `v = N(F^bq F^q) ∈ R^S`, `Σu = Σv = 1` |
| 8 | `W*_i = Mb ⊙ T*` with `Mb = F̃s_b (F̃q_b)^T` |
| 9 | `L_be = Σ_i ‖W*_i - W^r_i‖_F^2`, `W^r_i = F^bs_i (F^bq)^T` |

## Historical reconstruction audit (`pcm.py`; superseded interpretation)

Structurally faithful: SVD init (1-2), nine dense single-head Q/K/V projections
(3-5), Sinkhorn with cost `1 - Mb` and unit-mass marginals (6-7),
`weighted = mb * transport` (8), and `(weighted - reference).pow(2).sum()` - a
squared, unnormalized sum, matching (9).

Deviations that matter, in descending order of consequence:

1. **`N` (the normalization in Eq. 7) is unspecified in the paper.** It must turn
   an `S × S` or `S × N` similarity into a probability vector of length `S`.
   This reconstruction uses `softmax(mean_over_pixels(cos)), dim=0`
   (`pcm.py:352-366`). The paper only requires `Σu = 1, Σv = 1`. A uniform
   marginal (`u = v = 1/S`) and a peaked one are both legal readings, and they
   change `L_be` by more than two orders of magnitude, because a peaked marginal
   gives a near-permutation `T*` (so `W* ≈ Mb`) while `u = 1/S` gives
   `W* ≈ Mb/S` (so the residual is dominated by the mass mismatch and `L_be`
   is structurally large). Measured on random features of the real shape
   (`S=16, C=256, 32×32`): `L_be = 13.68`, per-entry RMS residual `0.231`,
   `Mb ∈ [0.875, 0.970]`.
2. **Cosine/RMS normalization** of `Mb`, `W^r` and the marginals in the default
   `rms_cosine` mode (`pcm.py:396-415`). The paper's Eq. 8-9 use raw similarities.
   This was introduced to keep features in range; it is a disclosed departure and
   it changes the scale of `L_be` directly.
3. **`S` and the effective rank** are local choices: `S = 16` with a rank
   threshold that can yield `effective_s < S`. The paper says "the largest `S`
   singular values" without stating `S`.
4. **Sinkhorn iteration count and tolerance** are unspecified; this
   reconstruction uses 100 iterations and a `1e-3` L1 convergence check.
5. **The `raw` and `raw_cosine_marginals` numerics fail Sinkhorn convergence** on
   some inputs (`RuntimeError: Sinkhorn failed to converge` on random features),
   so only `rms_cosine` is viable end-to-end today. That is a robustness limit of
   this reconstruction, not a property of the paper.

## Consequence

`L_be` is a squared, unnormalized sum over `S² = 256` entries of a quantity whose
scale is set by an unspecified normalization. A `λ1` value borrowed from the
paper therefore does not transplant: with this reconstruction's marginal choice
`L_be ≈ 0.35-0.42` against `CE/2 ≈ 0.018-0.021`, so the paper's `λ1 = 0.5` makes
the auxiliary term ~20x the supervised term and the model optimizes a
task-irrelevant self-consistency objective. That is exactly the collapse observed
in the factorial (`100/101/110/111` -> 0.3635/0.4131/0.4439/0.0872 versus
0.88 for the no-PCM arms) and in the 94-step sweep (`λ=0.5` -> 42.97 % versus
74.58 % at `λ=0`).

Two different, non-equivalent repairs are possible, and they must not be
conflated:

- **Reproduction repair**: guess `N` differently (uniform marginals, or
  prototype-prototype self-similarity) until `L_be` lands at the paper's implied
  scale. Unfalsifiable without the authors' code - the paper does not pin `N`.
- **Scale repair**: keep the implemented `N` and set `λ1` by matching the intended
  *relative* contribution of `L_be` to the supervised objective, i.e. calibrate
  `λ1` so that `‖∂(λ1 L_be)/∂θ‖ / ‖∂CE/∂θ‖ = 0.5`, the paper's stated intent,
  measured on training batches only. This is disclosed as a local
  parameterization change, not as the authors' setting.

This note supports the second path; it does not establish the first.

## Not verified here

- That the authors' `N` is any particular function.
- That any choice of `N` reproduces their reported +8.5 Dice.
- That `λ1 = 0.5` is optimal for their loss; the paper says "empirically".

## Fidelity checkpoint (2026-10-22)

Primary-source recheck of the same local PDF, pp. 6-8 (Sec. III-B/III-E), plus
resolved code lines. No training, tests or GPU work was run for this checkpoint.

- **Final-query classification (p.7).** Eq. 15 applies the adaptive local
  prototype pooling classifier of [18] to the *final* query feature `F̃q`, i.e.
  the feature CRR already produced; the paper defines no separate decoder
  stage. The audited CRR/conv path feeds that feature straight to the ALP
  classifier, and no decoder defect was found in it. This is a structural
  match, not a numeric author-code match.
- **Eq. 14 (p.6) matches the implementation.** The paper prints
  `Ak ∈ R^{Du×Dl×n1×n2}`, `M1k ∈ R^{Du×n1×n2}`, `M2k ∈ R^{Dl×n1×n2}`,
  `(Ak)_{a,b,c,d} = δ((M1k)_{a,c,d} + (M2k)_{b,c,d})` with `δ` softmax, and
  `Q̃k = Ak ⊙ Qk`. `crr.py:24-37` documents the same decomposition, and
  `crr.py:299-304` builds exactly `M1[:,None,:] + M2[None,:,:]` then
  `softmax(dim=-1)` over the `k²` spatial axis, applied before `F.conv2d`
  (`crr.py:362`). Dimensions and multiplicative modulation match. **Unreported
  in the paper:** which axis softmax normalizes (spatial-only is local), and the
  kernel initialization (`Q_base` is a full learned `[C,C,k,k]` weight with
  PyTorch default init).
- **3D evaluation protocol (pp. 7-8).** The paper states `P = 3` explicitly,
  divides each ROI into `P` equal-spaced chunks, uses the middle slice of each
  support chunk as reference for every query slice in that chunk, restacks the
  2D predictions back into 3D volumes, and scores Dice on those volumes. This
  supports volume-level ROI Dice, **not** a mean of per-slice Dice. Support and
  query scans "are collected from different patients", matching the enforced
  patient-disjoint split.
- **Remaining local assumptions.** The exact ROI boundary, the treatment of
  absent organs, and the concrete fold assignment are not fixed by the paper;
  those remain declared local choices, while patient disjointness matches.
- **Completed V6 measurement (adapted, not paper parity).**
  `runs/pmcr-scale-invariant-f0-n2-s1-1000-v6/evaluation/eval_fold0_novel2.json`
  reports ROI-volume Dice `0.8062451143424958`; the matched CE-only baseline
  (`runs/pmcr-matched-baseline-f0-n2-s1-1000-v1/evaluation/eval_fold0_novel2.json`)
  reports `0.8600002181236385`, a delta of `-5.375510378114267` pp. Both are the
  same one-cell `f0/n2/S1` seed with 1000 matched updates and 42 unchanged
  sources. V6 changes Eq. 9 by live-L1 operand normalization, so this is an
  improvement experiment, **not** a faithful reproduction, and the lower value
  is not evidence that the paper's method fails. `λ1 = 0.005` was already tried
  once; the user reports it was better but still poor, and no verified number
  exists and it was not repeated.
- **Coverage limits.** Fig. 2's visual attention axis was not checked and no
  exhaustive author-artifact verification was done. Literal raw-path stability,
  the unspecified `N`, head initialization, and SSL lifecycle/budget coverage
  remain open. No fix is proposed for them here.
