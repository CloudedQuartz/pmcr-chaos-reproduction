# A mathematical inconsistency and failed reproduction of PMCR

**Status:** Reviewed report. The mathematical proof received independent correctness review; primary page-5 equations were visually verified, and the raw-run artifact values and hashes were independently checked. Verification limits are stated below.  
**Study:** Prototype Correlation Matching and Class-Relation Reasoning for Few-Shot Medical Image Segmentation (PMCR).  
**Version examined:** arXiv:2406.05054v1, 7 June 2024, PDF page 5. The locally supplied PDF has an IEEE journal-template header but identifies itself as the arXiv v1 manuscript. The associated journal DOI is 10.1109/TMI.2024.3412420; the final IEEE version was not independently verified. The formal finding below applies to the inspected v1 text, not automatically to an uninspected final version.

## Executive summary

This investigation identifies a specific mathematical inconsistency in the published description of prototype correlation matching: minimizing a transport cost **plus positive entropy** is not the optimization problem solved by standard entropy-regularized Sinkhorn scaling. A two-by-two counterexample demonstrates the discrepancy without relying on our implementation, dataset, initialization, or training budget.

Separately, a source-pinned reconstruction retaining the raw squared-Frobenius Eq. 9 loss completed one SGD update and failed on the following training episode. Its initial prototype loss was **71,846,854,656**, and the encoder parameter norm increased from approximately **60.13 to 9.162 × 10⁹**. This is reproducible evidence of instability under explicitly recorded implementation choices, not a proof that every possible completion of the paper must fail.

An explicitly modified, operand-normalized variant completed a fixed 1,000-step experiment but obtained **80.62% Dice**, versus **86.00%** for the matched SSL-initialized CE-only baseline. These are descriptive scores over four query patients in one fold/class/setting, comparing the adapted full stack with a CE-only control. This experiment is a reduced-budget, single-cell adaptation, not a successful reproduction of the paper, an isolated PCM ablation, or a statistical demonstration of general inferiority.

**Central conclusion:** the stated transport objective and prescribed standard Sinkhorn solution cannot both be correct as written. The reconstruction experiments additionally document a failure to reproduce the method under the recorded choices. Neither finding establishes fabrication of the reported scores.

## 1. The claim being tested

On PDF page 5, Eq. (6) of the inspected v1 manuscript states:

> \(\min_{T\in\mathcal T}\mathcal L_{ot}=\operatorname{Tr}(T^\top(1-M_b))+\mu\phi(T)\).

Immediately below it, the entropy definition is:

> “where \(\phi(T)=-\sum_{ij}T_{ij}\log T_{ij}\) is the entropy regularizer.”

The same page explicitly connects the algorithm to this objective:

> “After several Sinkhorn iterations [42] to optimize Eq. (6), we can obtain the optimal transportation matrix” \(T^*\).

The equations and this sentence were checked against the rendered page, not only extracted text. The mathematical issue concerns the combination of:

1. A minimization over transport plans with prescribed marginals;
2. A positive-entropy definition, \(H(T)=-\sum_{ij}T_{ij}\log T_{ij}\);
3. An objective of the form
   \[
   J_+(T)=\langle C,T\rangle+\mu H(T),\qquad \mu>0;
   \]
4. The use of standard entropy-regularized Sinkhorn scaling as its optimizer, citing [42]: M. Cuturi, “Sinkhorn distances: Lightspeed computation of optimal transport,” *Advances in Neural Information Processing Systems*, vol. 26, 2013, pp. 932–942.

The transport cost in PMCR is expressed through the prototype similarity matrix. The counterexample below uses zero cost to isolate the entropy sign; §2.2 then proves the contradiction for arbitrary finite costs and strictly positive marginals. It establishes an inconsistency in the general optimization prescription; it does not assert that this particular cost matrix was observed in our training data.

## 2. Counterexample: standard Sinkhorn does not minimize the printed positive-entropy objective

Let both marginal distributions be
\[
u=v=(1/2,1/2),
\]
and let \(C=0\). Every feasible two-by-two transport plan has the form
\[
T(t)=\begin{pmatrix}t&1/2-t\\1/2-t&t\end{pmatrix},
\quad 0\le t\le1/2.
\]
All these matrices are nonnegative and have the required row and column sums.

Standard Sinkhorn scaling uses the kernel \(K_{ij}=\exp(-C_{ij}/\mu)\). Here every kernel entry is one. Scaling to the specified marginals gives
\[
T_U=\begin{pmatrix}1/4&1/4\\1/4&1/4\end{pmatrix}.
\]
Its entropy and objective are
\[
H(T_U)=\log4,\qquad J_+(T_U)=\mu\log4.
\]
But the feasible diagonal plan
\[
T_D=\begin{pmatrix}1/2&0\\0&1/2\end{pmatrix}
\]
has
\[
H(T_D)=\log2,\qquad J_+(T_D)=\mu\log2,
\]
using the continuous convention \(0\log0=0\). Therefore
\[
J_+(T_D)<J_+(T_U)\quad\text{for every }\mu>0.
\]
**Thus the standard Sinkhorn result is not a minimizer of the stated positive-entropy objective.**

This conclusion does not rely on admitting zero entries. Within the strictly positive family, entropy is strictly maximized at \(t=1/4\); any other interior choice, such as \(t=0.49\), has a smaller objective than the uniform Sinkhorn plan.

### 2.1 Which sign does standard Sinkhorn solve?

The conventional convex problem is
\[
J_-(T)=\langle C,T\rangle-\mu H(T)
=\langle C,T\rangle+\mu\sum_{ij}T_{ij}\log T_{ij}.
\]
Its interior stationarity equations yield a plan of the form
\[
T_{ij}=a_i\exp(-C_{ij}/\mu)b_j,
\]
with positive scaling factors enforcing the marginals. This is the standard Sinkhorn form. The commonly used additional term \(-\mu\sum_{ij}T_{ij}\) is constant under fixed total mass and does not resolve the sign discrepancy.

The two objectives favor opposite entropy directions. Correcting the printed sign may be a plausible interpretation, but it is a correction—not exact execution of both the printed objective and the stated algorithm.

### 2.2 The contradiction is not restricted to the toy dimensions

For any finite cost matrix, \(\mu>0\), and a strictly positive transport plan \(T\) with at least two rows and two columns, choose a nonzero four-entry cycle \(D\): entries \(+1,-1,-1,+1\) in a two-by-two submatrix and zero elsewhere. Both its row and column sums vanish. For \(0<\varepsilon<\min_{D_{ij}\ne0}T_{ij}/|D_{ij}|\), \(T+\varepsilon D\) and \(T-\varepsilon D\) remain positive and preserve the marginals. Along this feasible direction,
\[
\frac{d^2}{ds^2}J_+(T+sD)
=-\mu\sum_{ij:D_{ij}\ne0}\frac{D_{ij}^2}{T_{ij}+sD_{ij}}<0.
\]
Strict concavity therefore gives
\[
J_+(T)>\tfrac12\left[J_+(T+\varepsilon D)+J_+(T-\varepsilon D)\right].
\]
At least one of these two feasible neighbors has a strictly smaller objective. **No strictly positive feasible plan is a local minimum of the printed objective.** For strictly positive marginals and finite costs, the standard finite-regularization Sinkhorn solution is strictly positive, so it cannot minimize that objective. This argument applies equally to the paper's \(16\times16\) setting and does not require zero costs or uniform marginals.

This statement is about the mathematical positive plan, not a floating-point array whose small entries have underflowed to zero. We grant the natural nonnegative transport domain even though Eq. (7) prints \(T\in\mathbb R^{S\times S}\) without an explicit nonnegativity condition; the sign contradiction remains after that domain omission is repaired.

### 2.3 Scope of the proof

The proof establishes that the objective–algorithm correspondence is incorrect as stated. It does **not** establish that:

- the authors used the printed sign in their implementation;
- their implementation could not have used the conventional sign;
- their reported Dice scores were never obtained;
- the entire segmentation architecture is mathematically invalid.

An implementation using the conventional sign could produce genuine experimental results while being described incorrectly in the manuscript. Without the relevant implementation evidence, this possibility is neither confirmed nor excluded.

## 3. Reconstruction protocol and declared choices

Our reconstruction retains the full architecture rather than substituting a smaller network: a trainable COCO-initialized ResNet-101 backbone, 256-dimensional features, 16 prototypes, one attention head, and CRR. The paper-stated learning rate is 0.001, decayed by 0.95 after each 1,000 updates. The raw-loss check retains \(\lambda_{BE}=0.5\), unit transport mass, \(\mu=0.1\), raw dot products, and the squared-Frobenius Eq. 9 reduction.

However, the available specification does not uniquely determine every implementation choice. Our records explicitly identify the marginal normalizer, head initialization, transport-gradient convention, SSL-to-supervised lifecycle, momentum, weight decay, and certain CRR and data-protocol conventions. The raw check uses the conventional convex transport sign as a disclosed correction to the inconsistency above.

Consequently, we describe this experiment as a **raw-Eq. 9 reconstruction with declared completions**, not an author-identical implementation or a literal solver of the inconsistent Eq. 6 prescription.

## 4. Source-pinned raw-loss experiment

Evidence directory: `runs/pmcr-raw-fidelity-replay-v1/`.

| Observation | Recorded value |
|---|---:|
| Initial raw prototype loss | 71,846,854,656 |
| Initial total loss | 35,923,427,328 |
| Encoder parameter norm before update | 60.13398270040182 |
| Encoder parameter norm after update | 9,162,202,581.375319 |
| Completed SGD updates | 1 |
| Training-step CRR bank updates | 1 |
| Next-episode optimizer / bank updates | 0 / 0 |
| Held-out evaluation | None |

The next forward pass was performed in training mode on a copy of the post-update model, without another optimizer update. It failed with:

```text
ValueError: Eq. 7 log-marginal u must be finite and floating
```

The feature entries observed at the PCM input were still finite, although extremely large. Therefore the precise observation is a non-finite marginal computation after the update—not that every encoder feature was already NaN or infinite.

The initial raw loss exactly matches the earlier recorded value. Both sampled episode provenances match the recorded reconstruction. The current replay pins its source files; it is not represented as byte-exact replay of an undocumented historical source version. The encoder post-update comparison flag used a loose 50% tolerance, so our conclusion uses the actual recorded norms rather than that flag. The observed relative difference from the rounded historical norm was approximately 0.00221%.

The recipe records `softmax_dot_mean` as a local marginal completion, `torch-default` head initialization, unrolled transport differentiation, native transport with 100 iterations and tolerance 0.001, and native SVD with a disclosed implicit CPU fallback. Thus this is not a claim that every operation ran natively on XPU. The report's top-level `cpu_fallback: false` field must not be read as an operation-level guarantee: the recipe and execution warning disclose the SVD fallback. The XPU model device and the implicit backend fallback must be reported separately; that boolean alone cannot establish native-XPU execution.

At the recorded float32 magnitude, the supervised contributions do not change the represented total from \(0.5L_{BE}\). Thus the total-loss value is not independent confirmation of the prototype loss; the smaller CE and Dice terms were computed but are lost to rounding in that scalar sum.

### 4.1 Interpretation

This experiment demonstrates that the specified reconstruction cannot continue normal training after its first update. It does not establish that increasing training duration would repair the failure: the next forward is already invalid. Conversely, it does not establish failure under every unreported initialization or normalizer.

The result must not be described simply as “the printed equations are impossible to execute”: one update did execute, and the observed failure concerns the subsequent state under the recorded choices.

## 5. Modified-method control: explicitly not a faithful reproduction

To investigate whether a trainable variant could be obtained, a separate branch divides the two Eq. 9 operands by their live absolute-L1 masses. This changes the objective. Numerical controls also use explicitly disclosed CPU64 SVD and converged transport execution. These controls do not make operand normalization part of the published method.

The fixed experiment used fold 0, novel class 2, setting 1, seed 1234, and 1,000 supervised updates from the same SSL teacher as its comparator. The main-run verification recorded matching training episode provenance across all 1,000 updates; this report's independent artifact review did not reconstruct that full audit. The final endpoint was fixed before held-out evaluation.

| Fixed endpoint | Mean volume Dice |
|---|---:|
| SSL-common CE/2-only baseline | 86.0000% |
| Adapted full PMCR stack | 80.6245% |
| Difference | −5.3755 percentage points |

Both evaluations used the same four query patients, support patient, and partition-matched support slices. The baseline is **not** the paper's no-SSL baseline. The comparison toggles more than PCM: it is a full-stack comparison, so the difference cannot be attributed solely to PCM.

This single-cell, reduced-budget result neither reproduces nor directly refutes the paper's full cross-validation accuracy. Subsequent weight choices informed by these held-out results are exploratory and cannot be presented as independent confirmatory tests.

## 6. Checks that ruled out suspected discrepancies

Primary-source and code inspection supported the following correspondences:

- CRR-refined query features are classified using adaptive local prototypes; the existence of an ALP-style scorer is not evidence of a missing convolutional decoder.
- The paper describes restacking 2D predictions into 3D volumes for Dice evaluation; a per-slice arithmetic mean is not the supported replacement.
- The paper explicitly uses three ROI partitions, \(P=3\).
- Eq. 14 kernel-attention dimensions and multiplicative kernel modulation match the implemented structure.

The spatial softmax axis, kernel initialization, precise ROI-boundary convention, absent-organ handling, and exact patient fold assignments are not all uniquely specified. We record these as assumptions rather than fabricate certainty about the authors' implementation.

## 7. Claims excluded from this report

The paired-SVD raw-dot reference can be diagonal, \(W^r=\Sigma_S\). This does not imply that the enhanced similarity matrix \(M_b\), after learned attention, equals \(\Sigma_S\).

The general raw loss is
\[
L_{BE}=\sum_i(M_{b,ii}T_{ii}-\sigma_i)^2
+\sum_{i\ne j}(M_{b,ij}T_{ij})^2.
\]
The formula \(\sum_i\sigma_i^2(1-T_{ii})^2\) requires the additional restriction \(M_b=\Sigma_S\). A synthetic experiment that removes attention and enforces that restriction cannot prove universal rank collapse of the complete method. Earlier scratch claims making that inference are not relied upon here.

Likewise, an auxiliary loss affecting inference through shared encoder training is not inherently defective. We make no claim of universal performance degradation, fabricated scores, or impossibility of every unreported implementation.

## 8. Conclusion

**A specific component of the inspected arXiv v1 manuscript is demonstrably incorrect:** the positive-entropy minimization objective and standard Sinkhorn solution prescription are inconsistent. The explicit counterexample proves this independently of our experimental pipeline.

**A separate empirical finding is reproducible:** our source-pinned raw-loss reconstruction becomes unusable after one SGD update under its documented choices. A trainable adaptation does not recover the claimed benefit in the fixed cell tested, but changes the loss and cannot substitute for a faithful reproduction.

Together, these results support a failed-reproduction report and a concrete mathematical criticism of the published formulation. They do not establish that the authors never obtained their reported scores. Resolving the relationship between those scores and the published method requires implementation details or corrections that are not established by this investigation.

## 9. Continuation evidence: paired reconstruction, clean controls, and ambiguity probes

**Scope.** This section was added for the continuation request and leaves Sections 1–8 unchanged. Its values, including §9.5, were read from the named JSON artifacts; §9.5 documents an already-completed, separately authorized execution. Preparing this update itself performed no training, no model or weight load, no GPU/XPU execution, no model/weight/episode-array access, and no held-out evaluation. The four tracks in §§9.1–9.4 use different implementations and must not be pooled.

### 9.1 Historical four-organ paired cohort (fold 0 only)

**Source:** `runs/chaos-all40-paired-budget-v1/pair-f0-n1-s1.json` through `pair-f0-n4-s2.json` (eight files) and `runs/chaos-all40-paired-budget-v1/report.json`. The cohort is four novel classes (1–4) × two settings (1–2), fold 0, seed 1234. In each cell, the baseline arm (CE/C + Dice; PCM and CRR off) and the full arm (historical PCM + CRR + Dice) each records exactly 1,000 completed GT optimizer updates with `lambda_be = 0.05`. Within every pair the arms share the recorded episode-stream SHA-256, initial-state SHA-256, and SSL-initializer SHA-256; `pair_policy` is `strict`. Both arms are SSL-initialized, so this is not a no-SSL comparison.

| Cell | Baseline Dice | Full Dice | Δ (pp) |
|---|---:|---:|---:|
| f0-n1-s1 | 64.86% | 63.05% | −1.81 |
| f0-n1-s2 | 58.93% | 56.25% | −2.68 |
| f0-n2-s1 | 76.37% | 70.05% | −6.32 |
| f0-n2-s2 | 60.02% | 62.20% | +2.18 |
| f0-n3-s1 | 71.84% | 75.80% | +3.96 |
| f0-n3-s2 | 41.57% | 57.19% | +15.62 |
| f0-n4-s1 | 36.37% | 45.86% | +9.49 |
| f0-n4-s2 | 43.85% | 35.62% | −8.23 |
| **Unweighted mean (8 cells)** | **56.73%** | **58.25%** | **+1.53** |

The unweighted mean across the eight cell means is 56.73% for baseline and 58.25% for full, with a mean paired difference of +1.53 pp (median +0.18 pp; range −8.23 to +15.62 pp). The full arm is higher in four cells and lower in four. This is descriptive only: one seed, four query patients per cell, a reduced 1,000-update budget, and no variance, significance, or causal analysis. Because `full` enables both PCM and CRR, the paired difference is not attributable to PCM alone.

**Fold limitation.** The driver plan contains 40 cells over five folds, but only the eight fold-0 pairs completed. The run then recorded `status: failed` with `AugmentationError: no non-degenerate view after 10 bounded attempts (empty or full foreground/background mask)` during fold-1 SSL preparation, before any fold-1 paired arm started. No paired results exist for folds 1–4, so this cohort does not support an all-five-fold claim.

**Relation to §5.** This cohort is not the v6 single-cell experiment in §5 (`runs/pmcr-scale-invariant-f0-n2-s1-1000-v6` with `runs/pmcr-matched-baseline-f0-n2-s1-1000-v1`). Its f0-n2-s1 pair is 76.37% baseline vs 70.05% full; the v6 pair is 86.00% baseline vs 80.62% full. The runs are different implementations/recipes and their Dice values are not interchangeable.

### 9.2 Clean equation reconstruction (separate workspace): COCO and SSL CE/C ± Dice controls (fold 0, class 2, Setting 1)

**Source:** the separate `pmcr-equations` workspace (its README describes it as independent of `../base`); all `experiments/...` paths in §9.2–9.3 are under `/home/ayanp/courseWork/project-1/pmcr-equations/`. Dice endpoints: `experiments/continuation-v1/{baseline-evaluation-v2.json,control-00-evaluation-v1.json,control-01-evaluation-v1.json}`. Training and gate records: `experiments/staged-v1/runs/coco-gt-baseline/summary.json` and `experiments/continuation-v1/{continuation-summary.json,training-gates.json}`. All three endpoints were evaluated on the same frozen evaluation manifest (`02a77e3a...`, 55 query slices from the four query patients `1,2,3,5`, support `8`) with protocol `pmcr-eval-volume-dice-p3-v1` and seed 1234. The training manifests record fold 0, novel class 2, Setting 1, training classes `1,3,4`.

| Endpoint | Supervision | GT updates | Volume Dice |
|---|---|---:|---:|
| `staged-v1/runs/coco-gt-baseline` | COCO init, CE/C, no SSL, no Dice | 1,000 | 34.43% |
| `continuation-v1/runs/control-00` | fresh SSL teacher → GT, CE/C, no Dice | 1,000 | 82.02% |
| `continuation-v1/runs/control-01` | fresh SSL teacher → GT, CE/C + Dice | 1,000 | 83.38% |

`control-00` vs `control-01` is a same-teacher, same frozen GT-manifest (`cd10d481...`), same-seed toggle of Dice alone: +1.36 pp. The COCO→SSL CE/C difference (+47.58 pp) changes SSL initialization, not PCM. These are not PCM arms: all 48 PCM jobs are `blocked` (continuation-v1 disables PCM execution; `training-gates.json` records `pcm_launch_authorized: false` with status `unavailable`), and the CRR controls `control-10`/`control-11` stopped `input-invalid` after 54 updates without endpoints. This workspace therefore provides no clean PCM-vs-control Dice result. The values are one cell/seed/fold and support no five-fold, causal, or v6 claim.

### 9.3 Training-only PCM ambiguity probes

**Source:** the separate report [`/home/ayanp/courseWork/project-1/pmcr-equations/experiments/pcm-ambiguity-probes-v1/COMPARISON-RESULTS.md`](/home/ayanp/courseWork/project-1/pmcr-equations/experiments/pcm-ambiguity-probes-v1/COMPARISON-RESULTS.md), with counts rechecked from `experiments/pcm-ambiguity-probes-v1/comparison-run-v1/{summary.json,probes.jsonl}` and `experiments/pcm-ambiguity-probes-v1/comparison-analysis-v1.json`. The frozen plan is 96 candidates × 6 episodes = 576 attempted probes. Of these, 192 completed for `squared-score-energy`; 192 `softmax-dot-mean` rows are `unsupported` because the solver's strict-positive marginal domain rejected a zero marginal entry; and 192 `l1-dot-mean` rows are `invalid_marginal` because the direct normalizer rejected negative mean scores. There were zero optimizer updates and zero bank updates. The design uses one seed (1234), six fixed training-only episodes, and three training classes (1, 3, 4). Run status is `partial`, and `selected_candidate` is null: no winner and no ranking. The comparison is exploratory and reports no Dice, held-out, generalization, or causal result; because only the energy normalizer completes the forward path, it also provides no between-normalizer comparison. It does not test the printed Eq. 6 positive-entropy objective (the transport track is convex cost-minus-entropy) and does not verify the authors' implementation.

**Checks for this section.** The eight pair records were parsed directly; each arm records `status: finished` and `completed_steps: 1000`, and each pair was checked for matching `episode_stream_sha256` and `initial_state_sha256`. The three clean-workspace evaluation files were checked for the same split, evaluation-manifest SHA-256, protocol, four query patients, and 55 query slices; their `volume_dice` values are the table entries. The probe run was checked by counting `probes.jsonl` rows (576 total: 192 completed, 192 `unsupported`, 192 `invalid_marginal`), confirming zero optimizer/bank updates on every row, and reading `selected_candidate: null` from the analysis artifact. No model, weights, GPU, or held-out data were used for this section.

### 9.4 Paired GT run (`paired-gt-v1`): PCM-off completed, PCM-on failed at the 26th episode attempt

**Scope and source.** This is the separate `paired-gt-v1` experiment under `/home/ayanp/courseWork/project-1/pmcr-equations/experiments/paired-gt-v1/`. Values below were read from `frozen-plan-v3.json`, `telemetry-plan-v1.json`, `runs/paired-v1/off/{summary.json,source-integrity.json,steps.jsonl}`, `runs/paired-v1/on/{failure.json,failed-state.json,source-integrity.json,steps.jsonl}`, `runs/preflight-rank1-v1/preflight.json`, `runs/telemetry-prefix-v1/{summary.json,source-integrity.json,execution-safety.json}`, the checkpoint sidecars, and the telemetry case JSON. The full hash table and per-episode values are in [`experiments/paired-gt-v1/RESULTS.md`](/home/ayanp/courseWork/project-1/pmcr-equations/experiments/paired-gt-v1/RESULTS.md). No new training, XPU execution, model/weight/array decoding, or held-out evaluation was performed during this passive review, and no run artifact or frozen source was modified. (A later, separately authorized one-shot diagnostic did execute one XPU forward; it is documented in §9.5 and is not part of this review.) The one statement about the contents of `failed-state.pt` is a delegated read-only CPU inspection, attributed below; it was not repeated here.

**Chronology and outcome.** Frozen plan v3 binds seed 1234, 1,000 requested updates, checkpoints `0,20,50,100,200,400,700,1000`, and the first 1,000 GT manifest episodes in declared order. The preflight on real training episode 54 ran before the arms. The `off` arm then completed 1,000 optimizer updates and all eight checkpoints. The `on` arm failed on episode index 25 after 25 completed updates; only checkpoints 0 and 20 exist. Telemetry ran after the arms, observed only steps 0 and 20, and is `status: partial`; steps 50, 100, 200, 400, 700, and 1000 are absent for the on arm. The failure record has `retry_performed: false` and `resume_supported: false`; telemetry records `retry: false`, `resume: false`, and `repair: false`. No retry, resume, or repair was performed.

| Arm | Recorded outcome | Updates | Checkpoints | Peak XPU allocated / reserved (bytes) |
|---|---|---:|---|---|
| `off` | `completed` | 1,000 | 0, 20, 50, 100, 200, 400, 700, 1000 | 1,389,326,336 / 1,520,435,200 |
| `on` | `failed` | 25 | 0, 20 | 1,396,412,416 / 1,528,823,808 |

**Failure at episode index 25.** The on arm raised `ValueError: matched must have a positive absolute L1 mass`. The failure record labels it `classification: implementation`, an operational catch-all rather than a root-cause diagnosis. The error occurred during the 26th episode attempt, before the 26th optimizer step: the record has 26 forwards/episodes loaded and 25 losses, backwards, and optimizer steps. The adapted loss (`experiments/adapted-pcm-v1/adapted_pcm_loss.py:46-100`, called from `experiments/paired-gt-v1/training.py:512`) first rejects non-finite 2-D operands, then requires each absolute L1 mass finite and rejects `mass <= 0`. The message names `matched`; an absolute sum cannot be negative, so the recorded condition is a zero computed mass. The next operation would divide by that mass, so the normalized loss is mathematically undefined at that point. The path has no epsilon, clamp, fallback, or repair. The precision record shows `accepted: true`, plan mass `1.00000000555349`, and maximum cast-back L1 `2.6815138165492414e-8` at tolerance `0.001`; this is numerical interface completion, not mathematical exactness. The on-arm peak is below 4 GiB and the failure is not an OOM/resource failure by the recorded guard and classification. The artifacts do not identify the upstream source of the zero mass; no upstream cause is asserted. A delegated read-only CPU inspection of `failed-state.pt` found 25 optimizer updates and BN buffers already changed by the failing 26th forward, so it is not a clean pre-forward snapshot; all stored parameters/BN buffers inspected were finite, and missing failing activations prevent mechanism diagnosis.

**Preflight.** `runs/preflight-rank1-v1/preflight.json` records episode 54, expected and observed rank 1, one latent foreground pixel, adapted loss `0.0`, zero optimizer/bank updates, and completed state restoration (model state, buffers, RNG, gradients, and training modes). It used dual autograd and a detached CPU snapshot, so its memory peak is not claimed equivalent to a training step. This single earlier episode and zero-update check does not imply that all episodes, including episode 25, have positive operand mass.

**Telemetry at steps 0 and 20.** Telemetry used six fixed training-only episodes (`0,1,2,4,7,8`) and paired the checkpoints at steps 0 and 20. Agreement is the adapted agreement loss; Dice is eval-mode foreground hard Dice. It is one seed and six repeated measures, not independent trials.

| Step | Mean agreement off | Mean agreement on | On−off | Mean Dice off | Mean Dice on | On−off |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0559721785 | 0.0559721785 | 0.0000000000 | 0.5916590006 | 0.5916590006 | 0.0000000000 |
| 20 | 0.0623359988 | 0.0452672010 | −0.0170687977 | 0.6413195838 | 0.6396052307 | −0.0017143531 (−0.171435 pp) |

At step 20, all six per-episode agreement differences are negative; the per-episode Dice differences are positive in three and negative in three. The step-0 equality is consistent with the same initial PCM head in both arms. At step 20, off uses the frozen-untrained factory PCM head and on uses the learned checkpoint PCM head (on head changed versus initial; off head did not). A lower on agreement loss may reflect head learning, not an encoder improvement; this is not an isolated encoder effect and supports no causal claim. No held-out data, checkpoint selection, promotion, ranking, or inference was used (`heldout_data: false`, `evaluation_started: false`, all `no_auto_selection` fields false).

**Hypothesis status.** The predeclared sign-only criterion requires two strictly adjacent, completely observed timeline entries with on-minus-off mean adapted agreement loss below zero, followed at a later planned entry by on-minus-off mean Dice above zero. Telemetry records `criterion: null`, `criterion_met: null`, `evaluability: partial`, `undecidable: true`, and no matched window. No positive window was observed, but the remaining planned steps (50, 100, 200, 400, 700, 1000) are absent, so missing entries could hide a pattern; the hypothesis is neither rejected nor supported. Only steps 0 and 20 are paired. The off 1,000-update endpoint has no on counterpart, and the on 25-update stop has no off counterpart; off 1,000 cannot be compared with on 20/25 as a matched endpoint.

**Integrity and terminal caveat.** Hashes were recomputed from live bytes and canonical JSON during this review. All 1,000 episode archive bytes were rehashed with no mismatch; the GT manifest raw/canonical hashes, archive mapping/order digests, 30-file training source manifest, 33-file telemetry source manifest, plan/protocol canonical hashes, teacher/COCO bytes, checkpoint bytes against their recorded hashes, and the step 0/20 sidecar bytes against the telemetry-recorded hashes match. The teacher-state and initial-PCM-head digests were cross-checked across the plan, preflight, recipes, sidecars, and telemetry records; they were not recomputed from model payloads. Key values are:

| Item | Hash scope | SHA-256 |
|---|---|---|
| Training source manifest | Canonical JSON map of 30 source paths | `7f23151e42ab1d02d68a920899028713a759dd421c763792038a7b6630c4b37e` |
| Telemetry source manifest | Canonical JSON map of 33 source paths | `bc0d11d4f8606e3ba48eb1524268e74f6233c6e0ebe0d516d33b5144527b93d0` |
| Frozen plan v3 | Canonical JSON excluding `plan_sha256` | `696d179f9042b0f2249a6a45d8e5d0c5e261fd1cc85f4e81c14fbc3d7e270c57` |
| Telemetry plan v1 | Canonical JSON excluding `plan_sha256` | `07f830a2f98799f8d835f2045ce7c28e531535607b487b5936d69cfc014a1e99` |
| Training protocol | Canonical JSON | `8272738ccfb8e2c6cfb38b66b625ff2a5d24d8f9fdf975b3c1461e1a3c639862` |
| GT manifest | Raw bytes / canonical JSON | `cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c` / `6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09` |
| Teacher checkpoint / state | File bytes / `state_dict_sha256(export_upstream_state())` | `27a2e6c5b00d70828ebca6cc026c2dcb298e2b2943fc4d78dca4de815bd96b28` / `4fc9e9c0d85fa2333e65a7c320e760edf558a3f94cb5640b9c4fd9d214cff5f8` |
| Initial PCM head | Sorted PCM named parameters | `8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b` |
| Off summary / on failure | File bytes | `4f01cd952a3ca2b2d0d00a9c4c7b25e14678410c1850392708bdff1b1e4c6fc4` / `4af3dea218bb1c9ea132f2336d7dec07d7a432c39138c280cb2388ed9194964c` |
| On failed-state payload / record | File bytes | `60c646f55f46229a2d0c34da11c147305998f8f6c649c05629854aa3e945cfe9` / `235036a7fabd24360607883d715d2e8d87cec6add4a02c0486068d9e864847cd` |
| Step 0 checkpoints off/on | File bytes | `1c77d904cdaadb5254f612dd070c2f9de733b4b1e0d1d0c885200618ec39b8d4` / `138651cc74c9019fc6c5b151c58f360b788f1887e47fb797efc0053b2ec02417` |
| Step 20 checkpoints off/on | File bytes | `27eb14e72c6fcdbe6f2288411ce7520e17c19d3ec0755be6ab56b9940467c9d2` / `3c35180dab48b54be962272d18d5b2a5274c5c8bfb95cae44df530a68b8086a6` |
| Telemetry summary / safety | File bytes | `968d689cf33f20b3cc1205f4b435ce36a8b7b038fddb1132bedaac85eb67a9c5` / `f99c7dfc68329ca63ec55175d1d943db84b341fa2fe0907d66fa50389c36770f` |

Process/terminal status is not independently checked by telemetry. `arm_gate.py` is a supplemental operator gate and states that it cannot prove process exit from disk state and does not inspect processes; its process-exit record is an operator attestation. The operator reports exit code 1 for the telemetry run, but `summary.json` contains no exit-code field. This is not independent process verification.

**Relation to the rest of the report.** This run does not alter §9.1's historical four-organ cohort or the earlier CE/C results, which remain separate tracks and are not pooled. The failure is in the adapted L1-normalized loss, not Eq. 9; it does not invalidate the Eq. 9 counterexample or the Eq. 9 claims in §§2–4. No method tested here is currently demonstrated to work beyond the completed PCM-off control, and no PCM method is demonstrated; the control is not evidence for PCM. This section makes no recommendation about future adaptation.

### 9.5 Supplemental one-shot diagnostic replay (`paired-gt-v1`): executed, non-exact

**Scope.** After the passive review in §9.4, a separately authorized one-shot diagnostic executed exactly one XPU float32 forward pass from the `on` arm's post-failure checkpoint (step 25), with no backward, optimizer step, scheduler step, or bank update. Its values are read from `experiments/paired-gt-v1/diagnostic-replay-v1/{frozen-diagnostic-plan-v2.json,diagnostic-result-v1.json}`; the frozen training sources and the input checkpoint/episode bytes were unchanged, no held-out data or checkpoint selection was used, no retry/resume/repair/fallback occurred, and the loaded model was restored rather than written back over the checkpoint. The result records `status: completed` with one attempt. This execution does not revise §§9.1–9.4.

**Non-exact start and safety.** The checkpoint was written after the failing 26th forward and already includes that forward's BN buffers, so the diagnostic is explicitly not an exact pre-failure replay (`not_exact_prefailure_replay: true`). Recorded counts are 1 completed forward, 0 backwards, 0 bank updates, 0 optimizer steps, and 1 adapted-loss re-evaluation; no optimizer or scheduler was constructed, and nine projection hooks plus a root forward pre-hook were installed and removed without error. After the forward, parameters were unchanged, BN buffers differed, gradients remained all-`None`, and model state, BN buffers, RNG, gradients, and training modes were all restored. The diagnostic guard's own peak samples were `1,183,349,248` bytes allocated / `1,191,182,336` bytes reserved, below the configured `4,294,967,296`-byte per-process guard threshold; these are per-process allocator peaks, distinct from the `on` training run's peak in §9.4.

**Observation.** The adapted-loss re-evaluation raised the same `ValueError: matched must have a positive absolute L1 mass` as the original failure; the diagnostic's forward itself completed. The `matched = mb * transport_loss` operand had 256/256 exactly zero entries, and `mb` was exactly zero in all 256 entries. The loss-side transport plan contained no zeros, minimum `2.3154794748236895e-10`, with CPU64 absolute L1 mass `1.00000000555349` versus native float32 `0.9999999403953552`; native and CPU64 matched masses were both exactly `0.0`. The original and replayed precision-policy metadata are identical, but that is descriptive only — floating transport metrics need not be bitwise identical, and CPU64 summation reads already-float32 values, so this is not proof of exact arithmetic.

**Raw Eq. 9 and attention.** The captured raw Eq. 9 reduction (`pcm_output['loss_be']`) was finite float32 on XPU with value `3162206.75`. The artifact infers from the frozen training-source order, assuming the preceding training checks succeed, that a finite raw Eq. 9 would let `training.combined_loss` proceed to the adapted objective; this is an inference (`training_executed: false`, `preceding_training_checks_assumed_satisfied: true`), not an executed training step. From detached CPU copies of the nine projection outputs captured by hooks during the forward and reconstructed on CPU afterward, the joint-stage attention reconstruction (1024 weights) had all-negative scores (maximum `-0.4269990026950836`), with 512/1024 sigmoid weights exactly zero and 768/1024 at or below `1e-6`. This is a post-hoc CPU reconstruction, not a live attention capture; the per-half output was not captured and no causal link from saturation to the zero mass is established, so the saturation account remains a hypothesis.

**Integrity and limits.** Rehashed for this report: plan canonical `3aebe57ba97b90cffd7c6d26a9c907adc6b866630297f5e0c232bb77eff61032` (file bytes `b17a81ca7c7223a421619d09b21841a92f616cdc77473f4ea5bd6408dcb6b3b8`), diagnostic source `diagnostic_replay.py` `637dec032bd4646b2e7d7d2784d9f27d2bf3b6afe38f0c9eb07c41a16334350f`, and result `c3c6f08a8bd89df23454f01144d3da85be9621a11d95f7d04dea52a312cec118`; the canonical hash uses the project's canonical JSON rule excluding `plan_sha256`, and the result carries no self-hash. The operator's execution report records 572 CPU tests, and the independent reviewer's report records 53 focused CPU checks; neither count is independently verified here (no test logs were inspected), neither suite was re-run here, and both are CPU-only — they do not validate XPU arithmetic mathematically. The diagnostic re-observes the zero mass and the same exception from a post-failure checkpoint but does not establish the original causal mechanism; the §9.4 agreement hypothesis remains undecidable and no working PCM method is demonstrated.

### 9.6 Eq. 5 joint-softmax adaptation (`joint-softmax-v1`): failed at episode index 113 before PCM Eqs. 1–9

**Scope and source.** This is a separate, predeclared on-arm adaptation under `/home/ayanp/courseWork/project-1/pmcr-equations/experiments/joint-softmax-v1/`. Values below are read from `frozen-plan-v1.json` and `runs/on/{run-record.json,failure.json,failed-state.json,execution-safety.json,steps.jsonl,telemetry.jsonl,telemetry-summary.json,input-integrity.json,source-integrity.json,checkpoints/*}`; the full hash table, per-checkpoint hashes, and process disclosures are in `/home/ayanp/courseWork/project-1/pmcr-equations/experiments/joint-softmax-v1/RESULTS.md`. This review performed no training, XPU execution, model/checkpoint/weight/array decoding, held-out evaluation, retry, resume, or repair, and modified no source, frozen plan, or run artifact. A delegated CPU mask-only analysis is attributed below; the main thread repeated only the hash-checked mask-field count under the required Torch `2.12.0+xpu` distribution on CPU.

**Design and outcome.** The plan binds seed `1234`, 1,000 requested updates, checkpoints `0,20,50,100,200,400,700,1000`, and attention mode Eq. 5 `softmax` at `dim=-1`, temperature `1.0`, with Eq. 3/Eq. 4 still `sigmoid`. Only Eq. 5 changes; the author implementation and inherited PCM remain as frozen. The 35-file source manifest matches (`0f88844b...`), and `source-integrity.json` records the same digest before and after. The arm completed 113 updates and failed on attempted episode index 113 (the 114th episode) with `ValueError: mask contains no foreground pixels`, before any PCM Eq. 1–9 computation. The failing `0113.npz` is `1,340,955` bytes with SHA-256 `a06dfb5840e834ea8fc1344faea1b8f8b69ca7c1cfbcd3618970562afc7bfc38`; no 114th forward, loss, backward, or optimizer update is recorded, and the 113 completed step rows are finite. Retained checkpoints are steps `0,20,50,100`. `failed-state.pt` is preserved with hash `35daa4ba...`; `failed-state.json` records status `preserved` and the same hash. There was no retry, resume, repair, or evaluation, and no `summary.json`. The operator reports exit 1; no JSON artifact contains an exit-code field. The sampled guard records `max_memory_allocated = 1,396,412,416` and `max_memory_reserved = 1,528,823,808` bytes against the `4,294,967,296`-byte per-process threshold. These are allocator samples, not a hard shared-device cap or an OOM finding.

**Failure path and stale metadata.** The inherited nearest projector selected by the frozen plan (`equation_pmcr/model.py:31-42`) maps the `256x256` support mask to the `32x32` feature grid at `equation_pmcr/model.py:209`; the PCM validates the latent mask and raises on an all-empty mask at `equation_pmcr/pcm.py:626-628` (copied at `experiments/joint-softmax-v1/joint_softmax_pcm.py:441`) before Eq. 1. A delegated CPU mask-only analysis of the hash-bound mask field observed 35 source foreground pixels, bounding box rows `127..135` and columns `50..55`, and 0 pixels after the nearest projection. The main thread repeated only the hash-checked mask field with the required `2.12.0+xpu` distribution on CPU and the actual projector, reproducing `35 -> 0`; the bounding box remains attributed to the delegated analysis. This is CPU mask-only evidence: it does not test XPU numerics and does not establish the original failure's root cause. No solver or softmax was evaluated for episode 113. The `precision_policy_metrics` object in `failure.json` is stale metadata from the last successful solve (step 113, episode index 112), not the failed episode, because the failing forward never reached the solver.

**Integrity and discrepancies.** Rehashed from live bytes: source manifest `0f88844b824230d6587b18d6d54820c27d686c7bfb0cb0145d757235d7b6a336`; frozen plan canonical `b22dc4a4998000899989413a87a8eb528b394e1a964c873813a7bfd063ec08f9`; protocol canonical `086fed06c7300b608a3f6eaeac8062673656fce5b6d10272664e9b818d68a276`; `failed-state.pt` `35daa4bba715b5c07be7c536cc01f5d31579e855b6c4b199c84d6b6a4013b31f`; `run-record.json` `fcc506ffc56104863bd0e11663831e94641d44c2ae230467954df72b0f8bd03b`; `failure.json` `42a459b86e1bfd8561633506563fc3f2fc5c023faac6a3042bcb6afd7b1b9bdc`; `steps.jsonl` `76ee55cf...`; `telemetry.jsonl` `dac8a221...`. Each checkpoint file hash matches its sidecar and readback hash. `run-record.json` records `metadata_verified: false`; this review recomputed the listed hashes but does not upgrade that flag. It also records `counts.guard_checks: 458` while `failure.json`/`execution-safety.json` record 460, and its top-level error type is `TrainingAborted` while the primary `failure.json` records the underlying `ValueError` with the same message. `failure.json` is the primary failure record. `telemetry-summary.json` states that its 113 finite records use an ordinal observation index, explicitly not an optimizer-step or checkpoint-step identity, with no checkpoint alignment; there is no telemetry record for the failed attempt.

**Interpretation and disclosures.** This is a predeclared distinct adaptation, not a paper reproduction and not a proven root cause of the earlier `paired-gt-v1` failure. It reports no segmentation success, Dice, held-out score, checkpoint selection, promotion, or inference. The historical PCM-off 1,000-update arm is not a matched comparator for this 113-update failure; no off-1000 versus on-113 comparison is made. The operator reports the full CPU suite passed with 649 tests; that count was not independently re-run here and does not guarantee XPU arithmetic, allocator, RNG, or native-kernel behavior. A separate read-only evaluation-planning agent exceeded its narrower delegation by traversing the `runs/on` output subtree and reading held-out evaluation manifest metadata; it did not decode arrays, run XPU or evaluation, use held-out metadata for selection, or alter artifacts. A separate CPU-mask agent used `.venv-xpu` with Torch `2.14.1+xpu`, contrary to the required `.venv-xpu212` / `2.12.0+xpu` interpreter; the main thread repeated the hash-checked mask-field count under the required interpreter. These are process disclosures, not changes to the recorded run.

### 9.7 Eq. 5 joint softmax + 8x8 occupancy support projector (`joint-softmax-occupancy-v1`): completed 1,000-update feasibility run

**Scope and source.** This is a separate, predeclared on-arm experiment under `/home/ayanp/courseWork/project-1/pmcr-equations/experiments/joint-softmax-occupancy-v1/`. Values below are read from `frozen-plan-v1.json`, the bound GT manifest (`experiments/staged-v1/episodes-gt-v2/manifest.json`), and `runs/on/{run-record.json,summary.json,execution-safety.json,recipe.json,steps.jsonl,telemetry.jsonl,telemetry-summary.json,input-integrity.json,source-integrity.json,checkpoints/*}`; the full hash table, per-checkpoint hashes, timing note, and process disclosures are in [`experiments/joint-softmax-occupancy-v1/RESULTS.md`](/home/ayanp/courseWork/project-1/pmcr-equations/experiments/joint-softmax-occupancy-v1/RESULTS.md). This review performed no training, XPU execution, model/checkpoint/weight/array decoding, held-out evaluation, retry, resume, or repair, and modified no source, frozen plan, run artifact, or earlier result/plan.

**Design and outcome.** The plan canonical hash is `dab2bcaf82e2171b378b9ead43921bbe60f0dd6df8390f18c22e0e22e7efeac3` (file bytes `4fc41ac1...`); it binds seed `1234`, 1,000 requested updates, checkpoints `0,20,50,100,200,400,700,1000`, the inherited coefficient `0.05711696582864091`, and Eq. 5 joint attention `softmax` at `dim=-1`, temperature `1.0`, with Eq. 3/Eq. 4 still `sigmoid`. The second bound change is an always-on `8x8` max-pool occupancy projector (`[1,256,256]` bool -> `[1,32,32]` bool, stride 8, padding 0) installed over the factory `nearest` placeholder before the first forward. The 48-file source manifest matches 48/48 and its canonical digest `cb86deb0a3cda9603c38b1cf28833356697182985a619363f23a9e99fb554d5e` is identical before and after. The arm completed 1,000/1,000 updates with 1,000 forwards, losses, and backwards, 0 bank updates, 8 checkpoints, no failure record, and `metadata_verified: true`. Every step loss is finite; the 1,000 step rows carry contiguous step/optimizer counters and episode path/byte-hash pairs matching the bound GT manifest in declared order, using only fold-0 training patients and training classes (1, 3, 4). Sampled peaks are `max_memory_allocated = 1,396,412,928` and `max_memory_reserved = 1,528,823,808` bytes against the `4,294,967,296`-byte threshold; these are per-process XPU allocator peaks, not a hard shared-device cap, and no OOM or timeout is recorded.

**Time.** The record spans `2026-10-28T13:53:10Z` to `2026-10-29T10:55:20Z` (21 h 2 m wall) while `elapsed_seconds` is `1839.87` (30 m 40 s). The ~20.5 h difference is inferred from step and checkpoint timestamps as one host/laptop interruption, not extra training: the in-process counter advances only ~372 s across the step-200 to step-400 interval (`306.1` s -> `678.3` s), there is one continuous run record, and `resume_supported`, `retry_performed`, and `auto_restart` are all false. Active time is not wall duration.

**Identity and integrity.** Identity evidence is the recorded install plus before/after verification (exact callable identity, signature, geometry, source hash `6e67783f...`, no added parameters/buffers, unchanged state-dict keys, compatibility snapshot updated) together with the Eq. 5 softmax module hash `20f8c662...`; the run itself states that the PCM state dict is identical to its sigmoid superclass and a same-state model cannot prove which projector or activation ran, so state hashes are not the evidence. Step-0 checkpoint digests equal the bound teacher and initial PCM head; step-1000 digests differ, so weights changed. Rehashed from live bytes: all 8 checkpoint files (step 1000 = `ea6388f8ead5d8d73a4986200cae758302abb1a0d8a22407e5e0fff73057d4cd`) and all 8 sidecars against the recorded and readback hashes; `run-record.json` `bdba5056...`, `summary.json` `1370a46a...`, `execution-safety.json` `f8435d6c...`, `recipe.json` `ac2d5d63...`, `steps.jsonl` `078e6a93...`, `telemetry.jsonl` `23e1b553...`, `telemetry-summary.json` `b83a03db...`; plus teacher/COCO/GT-manifest bytes. Sidecar tensor/state digests were not decoded or recomputed.

**Limits and disclosures.** The 1,000 telemetry records are ordinal observations, explicitly not an optimizer-step or checkpoint-step identity, with no checkpoint alignment and CPU-synthetic verification scope only (0 errors, 0 dropped, 0 failed observations). The step losses are finite and no domain rejection is recorded, but no artifact persists a dedicated domain-failure counter, so the zero is absence-based. Nothing here is a performance, clinical-usefulness, paper-reproduction, causal, or external-confirmation result, and there is still no held-out evaluation (`heldout_data: false`, `evaluation_started: false`). The method is adaptive softmax Eq. 5 **plus** 8x8 occupancy, support annotation only; the documented 8x8 whole-cell background-contamination risk, the still-terminal empty source mask, and the fixed, unretuned coefficient are retained, not repaired. This run is distinct from the failed 25-update `paired-gt-v1` on arm and the failed 113-update `joint-softmax-v1` arm; neither is compared with it and no updates or checkpoints were reused. Process exit 0 is reported by the run-completion process notification and is not present in any artifact, so it is attributed rather than verified from disk. The operator reports the full CPU suite passed with 696 tests; that count was not re-run or verified here, the suite is CPU-only, and its file is outside the 48-file source binding.

### 9.8 Fixed-terminal one-shot evaluation (`fixed-terminal-eval-v1`): paired PCM-on minus historical PCM-off P3 volume Dice

**Scope and source.** This is a separate, predeclared one-shot evaluation under `/home/ayanp/courseWork/project-1/pmcr-equations/experiments/fixed-terminal-eval-v1/`. Values below are read from `frozen-plan-v1.json`, `terminal-attestation.json`, `runs/eval-on-v1/{gate,attempt,result,safety}.json`, `runs/eval-off-v1/{gate,attempt,result,safety}.json`, `runs/pair-v1/paired-result.json`, and the bound on/off run artifacts used for hashing. The full value and hash tables are in [`experiments/fixed-terminal-eval-v1/RESULTS.md`](/home/ayanp/courseWork/project-1/pmcr-equations/experiments/fixed-terminal-eval-v1/RESULTS.md). This review performed no training, XPU execution, model/checkpoint/weight/array decoding, held-out evaluation, re-evaluation, retry, resume, or repair, and modified no frozen source, `PLAN.md`, frozen plan, run, or artifact.

**Design and lock timing.** The frozen plan binds the step-1000 endpoint, four query patients `1, 2, 3, 5`, support patient `8`, novel class `2`, fold `0`, 55 evaluation episodes (14/14/13/14 slices), one seed (`1234`), and the same 1,000-update budget on both arms; the unit is the patient, with slices volume-accumulated, not independent. The plan's self-excluding canonical hash is `834f3f58a2ee371073c8b1e6eb9efbf69f3ae9b24e868c3d8d0e2648715d9a3d` (file bytes `262b29fc…`), and it deliberately does not bind the PCM-on run-record/checkpoint/sidecar bytes (`content_identity: resolved_at_gate`; those fields are `null`); the gate resolved them after the operator attestation (`b4b94ad3…`, `2026-10-29T12:26:42Z`). The plan was therefore **locked after the PCM-on training process completed** (training finished `2026-10-29T10:55:20Z`): it is not an untouched or pristine preregistration. This cohort and result family were previously exposed, so this is a development-set exploratory evaluation, not independent generalization; no success threshold, confidence interval, p-value, checkpoint selection, or threshold selection is defined. The gate reports `equivalence: matched` (`fail_closed_no_paired_claim`) on 27 matched fields, with five declared intervention differences (`pcm_enabled`, joint-softmax attention, occupancy projector, training-time precision policy, off zero-update preflight restoration); the historical PCM-off comparator has no run-record and was checked through the stricter summary/recipe/integrity/sidecar path. Both arms used the unchanged `equation_pmcr.runner.evaluate_episodes` with `isval=true, val_wsize=2`, no augmentation or TTA, no calibration on labels, and targets used only for metrics after prediction.

**Result.** One evaluation per arm, no retry.

| Arm | Step-1000 checkpoint | TP / FP / FN | Mean patient Dice | Pooled Dice (class 2) |
|---|---|---|---:|---:|
| off (historical PCM-off) | `8adb3157…` | 53,572 / 12,591 / 10,728 | `0.8210058061456249` | `0.8212596674919326` |
| on (PCM-on, occupancy variant) | `ea6388f8…` | 55,128 / 14,712 / 9,172 | `0.8216996529071816` | `0.8219472193230952` |

The paired mean on-minus-off patient difference is `0.0006938467615567045`, i.e. **+0.069384676 percentage points** (median `0.0008650836314548771`; max `0.005320016438505548`, min `-0.004274796655188484`). Per patient: `1` +0.5320 pp, `2` +0.3085 pp, `3` −0.1355 pp, `5` −0.4275 pp — two positive and two negative patients. The on arm gains 1,556 TP, adds 2,121 FP, and removes 1,556 FN; ground-truth positive counts are identical across arms (64,300 voxels), consistent with the same frozen targets.

**Integrity and verification.** Dice, the four-patient mean, pooled Dice, per-patient differences, median/max/min and the 2/2 sign split were recomputed from the recorded TP/FP/FN and are bit-identical to the recorded values; arm TP/FP/FN sums also reproduce. Rehashed from live bytes with no mismatch: both step-1000 checkpoints and sidecars, both `summary.json`/`recipe.json`/`source-integrity.json`/`input-integrity.json`/`execution-safety.json`, the on `run-record.json`, the evaluation manifest, and both `result.json`; the result bytes reproduce the paired record's `result_sha256` values (`on` `2d9f4a0a…`, `off` `bc8a7681…`), and `paired-result.json` recomputes to `7e559671658a0c4f0feb11cd1b139ccd7ec5abad249fee85cb6ae3352766a3de`. The gate document's canonical digest recomputes to `eec1309f…`, the `gate_sha256` in both attempt records; these are canonical-JSON digests, not file-byte hashes (plan bytes `262b29fc…`, identical gate bytes `f1aaf5fa…`). The recorded arm source/protocol digests are `cb86deb0…`/`8735051c…` (`on`) and `7f23151e…`/`8272738c…` (`off`), and the evaluation manifest bytes are `02a77e3a…` (canonical `f8c46af7…`, archive mapping `17281b99…`). Both arms record 115 hashed inputs `unchanged: true`, `model_state_before == model_state_after` (`on` `dc2350b1…`, `off` `5b1c12f9…`), `rng_unchanged: true`, `training_flags_restored: true`, `state_keys_exact: true`, `crr_bank_updates: 0`, `pcm_invoked: 0`, and `pcm_forward_count: 0`. Sampled peaks are `309,796,864` / `341,835,776` bytes (`on`) and `307,437,568` / `339,738,624` (`off`) against the `4,294,967,296`-byte per-process budget; these are allocator samples, not a hard shared-device cap.

**Record status and process disclosures.** Each `attempt.json` records `status: claimed` (started `12:28:09Z` / `12:29:01Z`); that is the pre-execution claim, not a terminal record, and `result.json` (`status: completed`) is authoritative — `claimed` → `completed` is a sequence, not a contradiction. The embedded `result.json.safety` (5 checks, `after_evaluation`) and the separate `safety.json` (6 checks, `before_result`) are two guard snapshots with identical maxima. Process exit 0 and "no training process running" come from the operator attestation and the recorded tool process notification; no artifact stores an exit-code field, so it is attributed, not disk-verified. There was no retry, resume, recovery, fallback, or additional evaluation.

**Interpretation and limits.** The PCM-on arm's 1,000-update training completed (§9.7), but **completed training is not a segmentation result**; the result is the one-shot paired evaluation above. PCM runs only during training and is structurally bypassed at inference, with zero recorded PCM calls, so this is a training-time regularizer/support-mask variant, not an inference-method comparison. The measured +0.069 pp with two positive and two negative patients, one terminal pair, four patients, one novel class, one seed, and a previously exposed cohort is not evidence of reliable benefit, superiority, causality, clinical utility, or independent generalization; the earlier on-arm stops at 25 updates (§9.4) and 113 updates (§9.6) are different arms and are not repaired, compared with, or pooled into this result. No CI pipeline is configured for either workspace (no CI configuration or CI run artifact was found), so all checks are local. The implementer reports the full CPU suite passing with **724 tests**; that count was not re-run or verified here, and the frozen `PLAN.md` records 722 at implementation time. Independent audit of these artifacts was a separately delegated activity and is attributed as such; no audit artifact is stored with the experiment, and its findings were not re-verified here.

## 9.9 Context-mean sigmoid fallback: completed training, not evaluated

A separate PMCR-inspired fallback completed **1,000/1,000 GT training updates** on XPU from the frozen SSL teacher, with no retry or held-out evaluation. It retains sigmoid attention but divides the Eq. 3/4 value projections by context length; it also uses occupancy projection, fixed 14-stage / 3,181-sweep CPU-float64 continuation and the absolute-L1-normalized adapted PCM loss. The coefficient `0.05711696582864091` was borrowed from sum-attention calibration, not recalibrated for context means. CRR and Dice loss were off. This is **not a faithful paper reproduction** and its segmentation quality is unknown.

The authoritative `run-record.json` reports 1,000 forwards, backwards and optimizer steps, 1,000 accepted transport cycles, eight checkpoints and changed model/PCM-head hashes. Minimum matched absolute-L1 mass was `0.2632109820842743`; maximum reported cast-back L1 residual was `2.611967716559249e-7`. Across 4,013 guard checks, the reported per-process XPU allocator peaks were 1,396,412,928 bytes allocated and 1,528,823,808 bytes reserved, strictly below 4 GiB. Allocator evidence is retrospective, not a hard shared-device cap. Separately reported peak host RSS was 5,849,852 KiB (about 5.58 GiB); the 4 GiB limit applied to XPU allocator statistics, not host RAM. Finite checks covered losses, present gradients and parameters, not BatchNorm buffers or optimizer state.

The final checkpoint is `../../pmcr-equations/experiments/context-mean-sigmoid-training-v1/runs/context-mean-v1/checkpoints/step-1000.pt` (SHA-256 `adb1571bd656eaacdd3fc090d7a43367488ba77cdad8cf8ba700940f94add85c`). The context-mean hooks are not serialized and must be reinstalled to reproduce PCM-enabled training forwards; the existing model bypasses PCM in evaluation mode. The process notification reported exit 0. A delegated independent audit recomputed all eight checkpoint and sidecar hashes, verified 1,000 contiguous step records and finite recorded losses, and rehashed the source set. Gradient finiteness and per-step transport/resource measurements remain runtime guard reports rather than independently reconstructed tensor evidence. This run demonstrates fixed-budget trainability for this one recipe and stream, not general stability, improved Dice, causal benefit or successful reproduction of the paper.

## 9.10 Independent teammate study: foreground-aware PCM

The teammate reports that the selected foreground-aware PCM variant recovered **24.3 mean Dice points** over their paper-target PCM (19/20 fold–organ wins) on CHAOS Setting 1 at 15k updates, but remained **3.5 points below CRR + Dice without PCM** (7/20 wins). No PCM was the best reported configuration, +3.3 over SSL-ALPNet with 15/20 wins. The selected variant changed the target and reduced the weight from 0.5 to 0.05; the equal-weight fold-0 comparison supports a target effect only on the two screened organs. The aggregate includes those selection cells; only those cells have a reported second seed. The underlying implementation and run artifacts have not been independently inspected. This is evidence about the tested recipe, not proof that the paper's spectral reference has no information or that it caused the numerical failure in §9. The [inventory](pmcr-interpretation-coverage.md#foreground-aware-pcm-fold-0-screen-and-cross-fold-follow-up) records the full comparison; the [mechanism investigation](pcm-mechanism-investigation.md) tracks nearest-centroid supervision as a separate experiment.

## 9.11 Matched comparison after shared CRR training

The centroid objective replaces only PCM's training loss: it pulls labeled query foreground embeddings toward their nearest support foreground centroid. The original ALP head remains unchanged. To test whether the support prototypes add more than foreground emphasis, we trained one shared CRR + ALP state for 160 updates, then continued three matched 40-update branches. Both auxiliary gradients were matched to 25% of the primary gradient norm at every update. The original checkpoint's development patients were not unseen; the figures below compare 12 fixed real CHAOS slices, not held-out volume Dice.

| State or continuation | Mean slice Dice (%) |
|---|---:|
| Shared CRR checkpoint before continuation | **72.95** |
| CRR + primary loss only | 60.43 |
| CRR + foreground-only cross-entropy | **64.67** |
| CRR + nearest support centroid distance | 61.63 |

**Qualitative result.** Foreground CE recovered more of the visible annotated organ on the preselected liver and kidney slices. Centroid distance improved on continued primary-only training but lost to foreground CE on 11 of 12 slices. Its one win against foreground CE (appendix episode 52) came from fewer false positives despite more missed foreground. All continued endpoints were worse than the shared start; do not interpret the relative advantage of foreground CE as an improvement over that checkpoint. See the [full 12-slice appendix](crr-auxiliary-qualitative-appendix.pdf) and [verified experiment record](pcm-mechanism-investigation.md#shared-trained-crr-checkpoint-and-matched-qualitative-ablation-executed).

![The first fixed query slice per organ. Green is correctly predicted foreground, orange is missed foreground, and violet is predicted foreground outside the annotation.](crr-auxiliary-comparison.png)

## 9.12 Does PCM preserve the right agreement?

**Motivation.** SSL-ALPNet still misses some organ pixels and falsely matches some background pixels. A moderate support–query affinity repeated over an organ region can produce a stronger singular mode than an isolated high affinity; a coherent look-alike background region gets the same advantage. PCM (arXiv v1, Eqs. 1–9) asks the *combined* attention- and transport-refined correlations to recover the same episode's pre-refinement SVD-derived reference. It does not make SVD invariant across images or require each stage to preserve the matrix independently. Since the auxiliary is absent at inference, the causal claim is that reconstructing a useful reference teaches the encoder to widen ALP's correct-class margin.

**Frozen evidence.** On 12 fixed ALP-only development episodes, the leading singular mode enriched foreground relative to its footprint (12/12) but also enriched ALP false positives (10/10 with false positives). Rank-16 truncation retained a median 99.9979% of affinity energy and barely changed the offline margin AUC (0.95973 raw vs 0.95967 truncated). On a separate early checkpoint trained with the adapted loss, within-image and joint sigmoid attention each reduced norm-matched offline AUC on all 12 episodes (means 0.9160 before attention, 0.4515 within, 0.4500 joint). The original configured transport attempt failed its marginal input gate. In a separate diagnostic with explicit CPU64 marginal construction, a cost-independent product plan and cost-aware Sinkhorn recovered essentially the same ranking (0.70044 vs 0.70043). These frozen checks do not show that the PCM loss improves the shared encoder; no new volume comparison was run.

**Encoder intervention.** From the same early checkpoint with the PCM head frozen, we compared one encoder update with no auxiliary, the live paired reference, or a cyclically shifted reference preserving the same values. Both auxiliary gradients were matched to 25% of the primary norm. On two separate probes, actual and shifted references produced identical FN/FP counts, with mean signed ALP margin differences of +0.000008 and −0.000126. This did not reveal a benefit specific to the actual pairing; two one-step probes cannot settle full training.

**Foreground-aware interpretation.** Explicit foreground loading can assign a low target to a strong mode driven by background. The teammate's same-weight two-organ screen is consistent with that rationale, but the broader +24.3-point recovery changes the weight and still trails CRR+Dice without PCM by 3.5 points. Neither result isolates attention, transport, or foreground label alignment. The nearest-centroid loss is a separate label-guided alternative; its matched-foreground-CE checks do not resolve PCM's invariance mechanism. See the [claim-level evidence ledger](pcm-mechanism-investigation.md#frozen-spectral-diagnostic-what-would-change-the-argument).

## Evidence index

- **Interpretation-coverage matrix** (all attempted readings and their outcomes): `docs/pmcr-interpretation-coverage.md`. **Prof-facing mail draft**: `docs/pmcr-prof-mail-draft.md`.

- Primary text inspected: `docs/Prototype Correlation Matching and Class-Relation Reasoning for Few-Shot Medical Image Segmentation IEEE TMI 2024 (1).pdf`, identified internally as arXiv v1; https://arxiv.org/abs/2406.05054v1 ; Eq. (6) and its entropy definition on PDF page 5. The associated journal DOI is 10.1109/TMI.2024.3412420, but the local filename is not evidence that this is the final journal version.
- Detailed fidelity record: `docs/pcm-fidelity-check-v1.md`.
- Persistent raw-check harness: `runs/pmcr-raw-fidelity-harness-recovered-v1.py`.
- Raw-check artifacts: `runs/pmcr-raw-fidelity-replay-v1/{recipe.json,steps.jsonl,report.json,final-model.pt}`.
- Adapted endpoint: `runs/pmcr-scale-invariant-f0-n2-s1-1000-v6/summary.json`.
- Baseline endpoint evaluation: `runs/pmcr-matched-baseline-f0-n2-s1-1000-v1/evaluation-summary-v1.json`.
- Frozen comparison protocol: `runs/pmcr-single-cell-comparison-plan-v8.json` and its referenced source manifests.

### Raw-check integrity identifiers

| Artifact | SHA-256 |
|---|---|
| `report.json` | `9c0e6bf1d5dc7e1ab4ad05d85a6ff0d9105493f2c5f55ece56eaf0686f995135` |
| `recipe.json` | `0d0796160fad6e0d04d86d9a32d074b70d4695f5f928ac2d1eb7fdcdb58635f2` |
| `steps.jsonl` | `9141c66d229c20b828a74f333e4a368062025d6727dfbeea9e51721e4853f1db` |
| Replay harness at execution | `9501b80590cac1e242ac8af1e5ee0fe2a91329926c6eac65583e72247b20aa2e` |
| 42-file source manifest, before and after | `88f45a43896723d9c123d652183aa6e9158af98c8e6404a8165ac427516d79c5` |

The raw-check harness refuses an existing output directory. Re-execution must preserve the existing evidence and use a separately recorded fresh output location; the report does not authorize deleting or overwriting the recorded run.
