# PMCR paper companion and experiment inventory

**Read alongside:** *Prototype Correlation Matching and Class-Relation Reasoning for Few-Shot Medical Image Segmentation*, [arXiv:2406.05054v1](https://arxiv.org/abs/2406.05054v1). Page and equation numbers below refer to that manuscript. The final journal text was not checked.

**Bottom line.** The teammate's 15,000-update studies did not reproduce the reported PCM gains. The foreground-aware redesign looked better on two screened organs and recovered much of the loss against paper-target PCM across five folds, but still trailed CRR + Dice without PCM by 3.5 mean Dice points. These are attributed results for the tested CHAOS protocol, not a refutation of the published method.

## Reading the paper: from an episode to a prediction

Start with §III-A and Fig. 2 (pp. 3–4). An episode contains labeled **support** slices and a **query** slice to segment. The backbone encodes both; the support mask tells the model what the foreground is. The query label provides supervision during training and is held out from prediction at test time. Keep three different uses of “prototype” separate:

- **PCM prototypes:** paired SVD directions projected back to feature space; used by the prototype enhancement loss.
- **CRR descriptors:** support superpixel centroids, cached class centroids, and projected query descriptors; graph reasoning over these adjusts a convolution applied to the query.
- **Segmentation prototypes:** the adaptive local prototypes in §III-D, used by the similarity classifier to predict a mask. They are not the SVD prototypes in Eq. 2.

| Paper location | Follow the computation | What to check while reading |
|---|---|---|
| §III-B, Eqs. 1–2 (p. 4) | Compute the dot-product affinity between all query feature positions and masked support positions. Retain the leading $S$ singular triplets; project each image's features with its paired singular vectors. | Which axes are pixel positions, and which are channels? How is the support mask projected to the feature grid? The affinity and its SVD depend on both images. |
| Eqs. 3–5 (pp. 4–5) | Refine support and query prototypes separately using their pixel features, then concatenate the two prototype sets for joint attention. Split the result back into support and query. | The equations use **sigmoid**, scaled dot products, and sums over values, not softmax or context means. Context size changes the potential scale of the sum. Two sign-equivalent SVDs need not produce the same attention output. |
| Eqs. 6–7 (p. 5) | Use the refined cross-prototype dot products $M_b$ to form the cost $C=1-M_b$. Constrain transport by support/query marginal vectors derived from the **pre-attention** prototypes. | The manuscript leaves the normalization $\mathcal N$ unspecified. It prints cost plus entropy, whereas standard Sinkhorn solves cost minus entropy. The paper says “several” iterations; the 10,000-iteration budget in our audit was ours. |
| Eqs. 8–9 (p. 5) | Reweight refined prototype similarities elementwise, $W^*=M_b\odot T^*$. Compare them to the **pre-attention** reference $W_r$ with a sum of squared Frobenius distances over support images. | Keep the refined and pre-attention tensors distinct. $T^*$ is the coupling; $W^*$ is not. The PDF prints a raw squared sum, not an operand-normalized loss. |
| §III-C, Eqs. 10–11 (pp. 5–6) | Compute foreground pixel–centroid weights as exponentiated negative squared feature distances, then update each centroid by a weighted mean. The paper describes this as SLIC-style clustering. | The proposed centroid count is based on foreground area, with a maximum. What should happen when a small foreground yields no centroids? The corresponding local CRR controls stopped on this case (E05/E06). |
| Eqs. 12–13 (p. 6) | Combine the support bag (with cached descriptors for missing classes) and query descriptors. Form a learned affinity graph, then gate the bag with a graph-based residual update. | The manuscript uses five stored centroids per class. Class labels, bank updates, and behavior before the bank has examples matter to a reproduction. |
| Eq. 14 (p. 6) | Form kernel attention from additive output-channel and input-channel terms. Multiply the original kernel elementwise by that attention and use it to refine the query features. | The softmax axis matters: with one channel axis only, the other term is a constant offset and cancels. Joint normalization keeps both terms. The paper discusses novel-class adaptation with labeled support, not access to query labels at prediction. |
| §III-D, Eqs. 15–17 (p. 7) | Classify query pixels by similarity to adaptive local prototypes. Train with segmentation CE, PCM enhancement, and Dice losses, weighted as $L_{se}+0.5L_{be}+L_{dc}$. | Eq. 15 divides the CE sum by pixel count **and** class count. Eq. 16 pools across pixels and classes; with categorical probabilities and one-hot labels it reduces to $1-\operatorname{mean}(p_{gt})$, distinct from foreground-only Dice. Evaluation uses 3D mask Dice. |

### A worked pass through PCM

With a $32\times32$ feature map there are 1,024 query positions. If the support mask selects 64 positions, the affinity is $1024\times64$. Keeping 16 triplets gives $U_S$ of shape $1024\times16$ and $V_S$ of shape $64\times16$. Projecting the 256-channel features produces two $16\times256$ prototype matrices. The support and query attention logits have shapes $16\times64$ and $16\times1024$, respectively, and the concatenated joint attention has shape $32\times32$. After splitting, $M_b$, $T^*$, $W^*$, and $W_r$ are all $16\times16$. With one head, $d=256$ and the attention score divisor is 16. These are illustrative shapes, not a particular run's recorded tensor sizes.

For one prototype, Eq. 3 or 4 computes $\sum_p \sigma(s_p)v_p$. If every logit is near zero, the weights are near $1/2$, so the result is approximately half the **sum** of values; their weights do not sum to one. The context-mean adaptation divides by the number of context positions; it does not divide by the sum of sigmoid weights. The Eq. 5 softmax adaptation is a different change. In our synthetic saturation probe the query weights rounded to zero, making the matched branch zero; that is an observed regime, not an identity of the equations.

**Why Eq. 6 conflicts with standard Sinkhorn.** For constant cost and uniform marginals on $S$ entries, Sinkhorn produces the uniform $S\times S$ plan, with entropy $\log(S^2)$. A feasible diagonal plan with entries $1/S$ has entropy $\log S$ and the same cost, so its printed objective is smaller for $S>1$ and positive entropy weight. This is an equation–solver conflict in arXiv v1; the conventional sign was an explicit choice in follow-on runs.

**Why the Eq. 9 reference is diagonal.** Write the affinity as $A=X_q^\top X_s=U\Sigma V^\top$, with feature columns as pixels and the support already masked. For the paired retained vectors, Eq. 2 gives $\widehat F_q=U_S^\top X_q^\top$ and $\widehat F_s=V_S^\top X_s^\top$. Thus Eq. 9's reference satisfies

$$W_r=\widehat F_s\widehat F_q^\top=V_S^\top A^\top U_S=\Sigma_S.$$

Its diagonal values are image-dependent singular values, while its off-diagonal targets are always zero. This identity is about the reference, not the refined $M_b$. A falling logged PCM loss shows the model's auxiliary loss got smaller; it does not tell us whether the segmentation predictions improved or whether PCM's gradient became negligible. With learned features the reference itself can move. The matched training curves below show whether the auxiliary loss helped segmentation.

### Read Fig. 2 and the losses together

Fig. 2 routes the transport-weighted match to the auxiliary loss, whereas §III-D describes segmentation from the CRR-refined query and ALPNet's support-derived class prototypes. That makes PCM an influence on the learned representation, not a replacement for the decoder's scoring rule in this reading. The local equation implementation also gates PCM off in evaluation mode (`equation_pmcr/model.py`). The manuscript mentions fine-tuning with labeled novel-class support but does not give enough detail to recover a test-time update schedule. It also does not say clearly whether to backpropagate through Sinkhorn or the SVD; treating them as differentiable or detached changes what Eq. 9 can update.

Eq. 15's class divisor changes training gradients relative to ordinary per-pixel CE. For Eq. 16, each normalized probability vector and one-hot target sum to one. Both denominators therefore equal the pixel count, and the numerator contains twice the sum of the probabilities assigned to correct classes. This explains the reduction to $1-\operatorname{mean}(p_{gt})$ without equating its gradient to CE or confusing it with the reported 3D overlap metric.

**Check the evaluation before comparing numbers (§IV-A–B, pp. 7–9).** The paper uses 1-way, 1-shot, a ResNet-101 backbone and 2D slices. It partitions the support and query volume ROIs into three chunks, pairs each query chunk with the corresponding middle support slice, then reassembles 3D predictions for Dice. Setting 1 retains training images and treats novel-class pixels as background; Setting 2 excludes training images containing novel classes. Reported implementation settings include $S=16$, one attention head, transport $\mu=0.1$, and SGD with learning rate 0.001 decayed by 0.95 every 1,000 iterations. Table II gives abdominal MRI scores; Tables V–VI give ablations. Table IV **does** report a separate Prostate-MRI benchmark. The teammate's preliminary prostate run is not a verified protocol match to Table IV.

### What the paper claims its components add

Tables V and VI show the following abdominal MRI ablations. These are the paper's numbers, not ours. DCL means the Dice-loss term.

| Reported model (MRI) | Setting 1 Dice | Setting 2 Dice |
|---|---:|---:|
| Baseline | 38.62 | 35.17 |
| Baseline + SSL | 78.84 | 73.02 |
| Baseline + SSL + CRR | 83.35 | 76.64 |
| Above + PCM, no DCL | 85.47 | 78.31 |
| Baseline + SSL + CRR + DCL, no PCM | 84.63 | 79.11 |
| Full PMCR | 87.37 | 81.53 |

So the like-for-like PCM contrast **without DCL** is +2.12 and +1.67 points in the paper; **with DCL** it is +2.74 and +2.42. Do not attribute the entire Table II gain over SSL-ALPNet to PCM. The team's fold-0 matched PCM ablation below isolates the same kind of intervention but under our own recorded recipe and budget. The manuscript describes the optimizer schedule but does not give a total update count in §IV-B. The team's 15k comparison and a proposed 100k extension are project budgets, not figures to cite from that section.

## How the experiments are counted

**Count from the local artifacts:** 2 authored codebases (`base/` and `pmcr-equations/`), with 3 implementation paths (the original CPU prototype, the `base` CHAOS implementation, and the separate equation-by-equation implementation). The upstream SSL-ALPNet checkout and backup bundle are excluded. The tables inventory **16 grouped entries in `base` and 12 in `pmcr-equations` (28 total)**. These are experiment families, including controls and short attempts, not 28 independent PMCR implementations. The 12 equation-workspace entries represent 13 recorded training executions because the SSL teacher was attempted twice. The 18 experiment directories are not a method count. Teammate results and zero-update diagnostics are reported separately.

## Executed recipes and attempts: `base/`

Dice scores are on a 0–100 scale; differences are in points. Results are historical, predominantly fold 0, and protocols differ by row. Evidence paths in this table are relative to `base/`.

| ID | What we tried | Recorded outcome | Evidence |
|---|---|---|---|
| B01 | SSL-ALP reference baseline, pooled-support historical protocol | Dice 27.81 at 100 updates; 57.13 at 1k; 80.69 / 83.10 / 81.05 / 84.87 at 5k / 6k / 7k / 7,906; 85.74 at 10k. Checkpoints and recovery segments of one recipe. | `README.md`; `runs/chaos-alp-f0-g0-*` |
| B02 | Fold-1 SSL sampler fallback, bounded attempts | Two runs finished 100 and 80 updates; no Dice. | `runs/diagnostic-sampler-fallback-f1-n2-s2-{100,80-logged}-20261020/manifest.json` |
| B03 | Historical paired CE/C+Dice vs PCM+CRR+Dice, PCM weight 0.05 | Eight of 40 planned pairs completed at 1k updates per arm: mean Dice 56.73 → 58.25, full arm higher in 4/8, paired deltas −8.23 to +15.62. Fold-1 SSL stopped on an augmentation error. Individual scores below. | `runs/chaos-all40-paired-budget-v1/report.json` |
| B04 | PCM × CRR × Dice-loss factorial, 2k per cell | Eight Dice scores by flags PCM/CRR/Dice: `000` 88.03, `001` 87.00, `010` 88.18, `011` 87.12, `100` 36.35, `101` 41.31, `110` 44.39, `111` 8.72. Mean factorial PCM effect −54.89 points. | `runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/factorial_summary.json` |
| B05 | Matched SSL-initialized CE/C control, PCM/CRR/Dice off | 1k updates, Dice 86.00. | `runs/pmcr-matched-baseline-f0-n2-s1-1000-v1/summary.json` |
| B06 | Normalized Eq. 9, energy marginals, metric initialization; six numerical recipes | v1–v5 stopped at 61, 100, 103, 708 and 373 updates (transport budget, non-finite gradient, flat CPU64 Sinkhorn, homotopy budget, final residual). v6 completed 1k: Dice 80.62 (80.78 at 500), versus 86.00 for B05; this changes more than PCM. | `runs/pmcr-scale-invariant-f0-n2-s1-1000-v{1..6}/`; `docs/pcm-fidelity-check-v1.md` |
| B07 | Short normalized-operand/log-energy marginal run | 20/20 updates; initial PCM loss 0.2476644; no Dice. | `runs/pmcr-scale-invariant-train20-v2/summary.json` |
| B08 | PCM coefficient sweep and longer confirmation | On six fixed **training** episodes, at 94 updates: 74.58 / 75.51 / 75.99 / 42.97 Dice for weights 0 / 0.005 / 0.05 / 0.5. At 2k: 90.57 vs 89.81 for 0 vs 0.05. | `runs/pmcr-lambda-sweep-f0-novel2-s1-seed1234-94-20261019/report.json`; `runs/pmcr-lambda-confirm-f0-novel2-s1-seed1234-2000-20261019/report.json` |
| B09 | PCM dynamics with transport mass 1 | Three 300-update arms; final CE/C 0.014158 / 0.014028 / 0.014131; near-constant matching (`Mb` std ~7e−8). No held-out Dice. | `runs/pcm-dynamics-f0-novel2-s1-v1/summary.json` |
| B10 | PCM dynamics with transport mass matched to 16 prototypes | Three 300-update arms; final CE/C 0.0036051 / 0.0036093 / 0.0036059; `Mb` std 0.201 / 1.6e−7 / 0. No held-out Dice. | `runs/pcm-dynamics-massmatch-v2/summary.json` |
| B11 | RMS/cosine loss-scale experiment, zero-weight control | 2k updates; final total loss 0.05084, unweighted PCM 6.2009. Fixed/calibrated arms had no recorded run. | `runs/pcm-scale-f0-novel2-s1-v1/arm-zero.json` |
| B12 | Flip vs SABS augmentation, CRR on, zero PCM loss weight | Dice at 0/250/500/1k: flip 86.61/69.78/61.72/54.06; SABS 86.61/85.55/86.96, no 1k result. | `runs/simple-gt-augment-audit-v2/` |
| B13 | Raw/cosine-marginal fan-in and clipping pilot | Two 94-update arms: probe Dice 73.97 → 81.22 for control, 73.96 → 70.20 for full; not held-out. Earlier pilots stopped on execution gates. | `runs/chaos-pmcr-factorial-f0-novel2-s1-seed1234-2000-20261014/experimental-clip1-pilot-v6-strict/experimental_report.json` |
| B14 | Raw squared Eq. 9, sigmoid, $\lambda=0.5$, LR=0.001, conventional entropy sign | PCM loss 71,846,854,656; encoder norm 60.13 → $9.16\times10^9$ after one update; next episode failed on non-finite Eq. 7 log-marginal. Raw run and pinned replay grouped here. | `runs/pmcr-minimal-smoke-1step-xpu-v4/steps.jsonl`; `runs/pmcr-raw-fidelity-replay-v1/report.json` |
| B15 | Early raw-loss/softmax-marginal attempts | Zero updates in both: non-positive marginal in v2, Sinkhorn missed residual tolerance in v3. | `runs/pmcr-minimal-smoke-1step-xpu-{v2,v3}/steps.jsonl` |
| B16 | One-update conditioning/gain probes | Single gain 0.0212747. In the conditioned probe, next-episode CE/C 0.017958 → 0.131657 and PCM 0.030061 → 236.303; predicted next update ratio at least 51.34. No second update. | `runs/pmcr-conditioned-step1-probe-v2.json`; `docs/pcm-fidelity-check-v1.md` |

**B03 paired Dice by novel class and setting**, all fold 0; extracted from the eight pair records, baseline → historical full model:

| Novel class | Setting 1 | Setting 2 |
|---|---:|---:|
| 1 | 64.86 → 63.05 | 58.93 → 56.25 |
| 2 | 76.37 → 70.05 | 60.02 → 62.20 |
| 3 | 71.84 → 75.80 | 41.57 → 57.19 |
| 4 | 36.37 → 45.86 | 43.85 → 35.62 |

## Executed recipes and attempts: `pmcr-equations/`

Evidence paths are relative to `../pmcr-equations/experiments/`. All planned training budgets here were 1,000 updates. Dice figures are exploratory, not the teammate's 15k cross-validation scores.

| ID | What we tried | Recorded outcome | Evidence |
|---|---|---|---|
| E01 | COCO → GT, CE/C, PCM and CRR off | 1,000/1,000; Dice 34.43. | `staged-v1/runs/coco-gt-baseline/`; `continuation-v1/baseline-evaluation-v2.json` |
| E02 | SSL teacher training | First run timed out at 465/1,000; fresh run finished 1,000/1,000. Teacher, not a GT test result. | `staged-v1/runs/ssl-teacher/`; `continuation-v1/ssl-teacher/summary.json` |
| E03 | SSL → GT, PCM off, CRR off, Dice loss off | 1,000/1,000; Dice 82.02. | `continuation-v1/runs/control-00/`; `continuation-v1/control-00-evaluation-v1.json` |
| E04 | As E03, Dice loss on | 1,000/1,000; Dice 83.38. | `continuation-v1/runs/control-01/`; `continuation-v1/control-01-evaluation-v1.json` |
| E05 | PCM off, CRR on, Dice loss off | 54/1,000; zero-centroid input stopped bank initialization. No Dice. | `continuation-v1/runs/control-10/failure.json` |
| E06 | PCM off, CRR on, Dice loss on | 54/1,000; same zero-centroid failure. No Dice. | `continuation-v1/runs/control-11/failure.json` |
| E07 | Paired GT PCM-off control, CRR/Dice off | 1,000/1,000; Dice 82.1006 in later fixed-terminal evaluation. | `paired-gt-v1/runs/paired-v1/off/`; `fixed-terminal-eval-v1/runs/eval-off-v1/result.json` |
| E08 | Printed sigmoid/sums, nearest mask, normalized PCM loss | 25/1,000; zero matched absolute-L1 mass. No Dice. | `paired-gt-v1/runs/paired-v1/on/failure.json` |
| E09 | Eq. 5 joint softmax, nearest mask | 113/1,000; projection removed all 35 foreground pixels. No Dice. | `joint-softmax-v1/runs/on/`; `joint-softmax-occupancy-v1/RESULTS.md` |
| E10 | Eq. 5 joint softmax, occupancy mask | 1,000/1,000; Dice 82.1700 vs E07 82.1006, +0.0694 points, two patients higher and two lower. | `joint-softmax-occupancy-v1/runs/on/`; `fixed-terminal-eval-v1/runs/pair-v1/paired-result.json` |
| E11 | Printed sigmoid/sums, occupancy mask, target-temperature Sinkhorn | 22/1,000; 10,000 iterations reached row residual 0.112051 at tolerance 0.001. The iteration budget was ours. No Dice. | `joint-sigmoid-occupancy-v1/runs/on-v1/failure.json` |
| E12 | Context-mean sigmoid, occupancy, fixed CPU-float64 continuation, normalized PCM loss | 1,000/1,000, 14 stages and 3,181 sweeps per update. No evaluation. | `context-mean-sigmoid-training-v1/runs/context-mean-v1/run-record.json` |

## Diagnostics and plans: excluded from the 28 entries

| Test or proposed variant | Recorded result | Evidence |
|---|---|---|
| Printed Eq. 6 | Positive-entropy objective conflicts with the prescribed standard Sinkhorn solver in arXiv v1. Analytic result, not a failed training attempt. | `docs/pmcr-reproduction-report.md`, §§1–2 |
| Eq. 7 marginal probes | Softmax 0/192 (exact zeros), direct L1 0/192 (negative scores), squared-score energy 192/192. These are probe cases, not 192 trained models. | `../pmcr-equations/experiments/pcm-ambiguity-probes-v1/COMPARISON-RESULTS.md` |
| Sigmoid saturation, zero mass and local derivatives | Synthetic reconstructed query logits −28,708 to −299; all 512 weights zero. A separate VJP probe found zero matched-path gradients. Normalized-operand loss has no continuous extension there. | `../pmcr-equations/experiments/sigmoid-fixed-continuation-isolated-v2/synthetic-{attention,mass-vjp}-cpu-v1-result.json` |
| SVD choice through Eqs. 3–9 | Synthetic paired sign flip changed raw loss 2.094 → 1.940 with the same affinity and reference. | Controlled synthetic check; no held-out data. |
| Fixed continuation and differentiation | Post-failure reconstructed operands passed the 14-stage CPU64 solve and float32 cast-back gates (not an exact episode replay). Fixed-unroll derivatives were finite; one captured column direction agreed with the 70-digit reference at roughly 1e−9 relative. | `../pmcr-equations/experiments/sigmoid-sinkhorn-continuation-v1/`; `sigmoid-continuation-{grad,captured-grad,high-precision}-v1/` under the same experiment root |
| Full-model context-mean diagnostics | Synthetic CPU and XPU and one real training episode completed forward/backward with 322 present finite nonzero gradients. No updates. The synthetic printed-sum probe failed the adapted loss at zero matched mass. | `../pmcr-equations/experiments/sigmoid-fixed-continuation-isolated-v2/*-result.json` |
| Preflights, replays and frozen ablations | Included deterministic/SSL replay, conditioning/scale audits, transport/SVD diagnostics, and a five-update catastrophe gate. Replays and guard checks don't add independent method rows. | Historical factorial run directory and `runs/pmcr-matched-baseline-*-verification-v1.json`; equation-workspace `paired-gt-v1/diagnostic-replay-v1/` |
| Frozen mechanism diagnostics (12 development episodes) | Leading SVD mode enriched foreground and ALP false positives; rank-16 truncation barely changed discrimination. Early adapted sigmoid attention weakened the frozen ranking on all 12; independent marginal weights recovered as much AUC as cost-aware weighting under a separate CPU64 diagnostic. One earlier configured OT attempt stopped before producing a plan. No training or 3D evaluation. | `../pmcr-equations/experiments/pcm-spectral-diagnostic-v1/` and `docs/pcm-mechanism-investigation.md` |
| Matched PCM reference intervention | Two separate probes after one frozen-head encoder update per arm; actual and shifted references produced identical FN/FP and small, mixed signed margin differences. Isolated diagnostic steps, not a new training recipe family. | `pcm-spectral-diagnostic-v1/encoder-step-v1.json` under `pmcr-equations/experiments/` |
| Unexecuted plans | Original fixed-continuation integration had no run; 48 planned PCM sweep jobs were blocked. The adapted loss module is counted through its executed arms; the fixed-terminal harness is counted only as evaluation. | `../pmcr-equations/experiments/{sigmoid-fixed-continuation-integration-v1,adapted-pcm-v1,continuation-v1,fixed-terminal-eval-v1}/` |

## Teammate's separate 15k study (reported by teammate)

No raw logs or code for this study were reviewed in the local inventory. The teammate reported 1-way 1-shot, five-fold, 3D Dice for CHAOS and an analysis of 156 run logs.

| Comparison | SSL-ALPNet | PMCR | Result |
|---|---:|---:|---|
| CHAOS setting 1 | 69.6 | 45.2 | PMCR lower in 19/20 fold–organ pairs; paper Table II: 78.84 vs. 87.37 |
| CHAOS setting 2 | 57.5 | 47.8 | PMCR lower in 16/20 fold–organ pairs; paper Table II: 73.02 vs. 81.53 |
| Prostate, preliminary | ~49 | ~20 | Paper Table IV reports a prostate benchmark; protocol match unverified |
| Median late training segmentation loss, 70 matched comparisons | 0.029 | 0.035 | Higher with PMCR in all 70 |

Median PCM loss across the reported 74 PCM runs: 0.43, 0.15, 0.034, 0.012 and 0.006 at 500, 1k, 2k, 5k and 15k updates. The teammate reported that runs reached 10% of their starting PCM loss between 1.5k and 3.5k updates. Reported correlations with run outcome: early PCM magnitude −0.01; training-loss gap 0.35. CRR alone gained about four Dice points in the reported ablation.

| Fold-0 matched ablation | CRR only | CRR + PCM |
|---|---:|---:|
| Segmentation training loss at 1k / 5k / 10k / 15k | 0.056 / 0.030 / 0.022 / 0.021 | 0.083 / 0.045 / 0.033 / 0.028 |
| Right kidney Dice | 83.4 | 31.0 |
| Left kidney Dice | 68.2 | 27.5 |
| Spleen Dice | 61.4 | 38.4 |
| Liver Dice | 80.6 | 67.0 |

## Foreground-aware PCM: fold-0 screen and cross-fold follow-up

**What changed.** The teammate's follow-up (`model.pcm.target=fg`) replaces the singular-value reference with a target that uses the **training query foreground mask**. If $U_{pj}$ is query pixel $p$'s coordinate in the $j$th unit singular vector and $m_q[p]$ is its aligned binary foreground label, define

$$g_j=\sum_p U_{pj}^2m_q[p],\qquad W_{r,ij}^{\mathrm{fg}}=(S T_{ij})g_j.$$

The screenshot describes the corresponding loss as

$$L_{\mathrm{fg}}=\sum_{i,j}(S T_{ij})^2\bigl(\cos(\widehat S_i,\widehat Q_j)-g_j\bigr)^2,$$

where $S$ is the number of prototypes, $T$ is the transport plan, and the two vectors in the cosine are the support and query prototypes used for matching. Since each singular vector has unit norm, $g_j$ is in $[0,1]$: it measures the fraction of its squared mass on foreground. The cosine target now varies with query foreground coverage rather than with whether $i=j$. For fixed transport weights, background-heavy directions are pushed toward **zero** cosine, not toward negative similarity. Squaring $U_{pj}$ makes $g_j$ insensitive to a column sign flip; it does not make the whole attention and transport pipeline invariant. The lower-weight arm sets the outer coefficient $\lambda_{\mathrm{be}}$ to 0.05 rather than 0.5. The shown loss uses cosine and $S T$, so use the code or run manifest to establish what the comparison held fixed. Any query mask used by this objective belongs only in training loss computation, never in test-time predictions or test-time adaptation on the query.

**Reported Dice (%), fold 0, Setting 1.** The two supplied screenshots (19:44:18 results and 19:55:25 method, 26 November 2026) are the source. Training budget, seeds, checkpoint selection and implementation details were not independently verified for this follow-up. The mean is over the two shown organs, not the full CHAOS benchmark.

| Variant (screenshot labels) | Right kidney | Liver | Mean |
|---|---:|---:|---:|
| SSL-ALPNet baseline | 83.9 | 76.7 | 80.3 |
| PMCR without PCM | 86.0 | 73.1 | 79.6 |
| PMCR with paper-target PCM | 21.6 | 67.0 | 44.3 |
| Smaller PCM weight | 81.1 | 76.5 | 78.8 |
| Weight warm-up | 64.6 | 76.4 | 70.5 |
| Separate PCM clipping | 63.6 | 78.6 | 71.1 |
| New foreground target | 83.5 | 81.7 | 82.6 |
| New target + separate clipping | 83.9 | 78.7 | 81.3 |
| New target + smaller weight | **86.9** | **80.8** | **83.9** |

The new target alone was **+2.3 Dice points** on average relative to SSL-ALPNet, driven by liver (+5.0; kidney −0.4). At the smaller weight it was **+3.6 points** overall and better on both organs (+3.0 kidney, +4.1 liver). Weight reduction alone did not reach the baseline. Compare these arms to understand which changes were informative; use unseen folds and organs to test whether the best observed recipe generalizes. The teammate later reported that `target=fg` changed only the reference within his implementation when the outer coefficient was held fixed. At $\lambda_{\mathrm{be}}=0.05$ the equal-weight fold-0 comparison favors the foreground reference by +5.8 right-kidney and +4.3 liver Dice points. This is a narrower contrast than the cross-fold comparison against paper-target PCM at 0.5. The implementation and per-arm configurations were not supplied with the report; the reported target-only match is not independently verified, nor does it establish literal fidelity to arXiv v1 Eq. 9.

**Read the new loss like an objective, not a slogan.** For example, if a direction's squared mass is 0.8 on foreground, then $g_j=0.8$ for every support row in that query column. Which pairs matter depends on $(ST_{ij})^2$; doubling an entry of $T$ quadruples its weight with other inputs fixed. The mask supplies a training label, but $g_j$ still depends on the learned query features through $U$. If gradients flow through $U$ or $T$, they can change the target or the weighting as well as the cosine. The screenshots do not specify detach rules, mask resizing, or that train and test pathways are isolated in code. Before making a causal or generalization claim, confirm these details, the training budget and pairing, and report performance on folds/organs not used to choose the variant.

### Teammate-reported all-fold results

CHAOS Setting 1, 15,000 updates, five folds × four organs. Differences are mean Dice **points** with the named method first; wins count fold–organ cells, not independent patients. A second seed was reported only for fold 0 right kidney and liver. The foreground-aware 0.05 variant was selected using those fold-0 organs; the 20-cell aggregate includes them and is broader evidence, not a fully untouched confirmation. Source: teammate's written summary; raw checkpoints, logs, source and per-cell scores not independently checked.

| Contrast | Mean difference | Wins / 20 |
|---|---:|---:|
| Foreground-aware PCM − paper-target PCM | +24.3 | 19 |
| Foreground-aware PCM − SSL-ALPNet baseline | −0.2 | 14 |
| Foreground-aware PCM − CRR + Dice, no PCM | −3.5 | 7 |
| CRR + Dice, no PCM − SSL-ALPNet baseline | +3.3 | 15 |

The foreground-aware variant recovered much of the observed gap, but the +24.3-point contrast does not isolate the target because the coefficient also dropped from 0.5 to 0.05. The equal-weight screen supports a target effect on the two screened organs. Across folds the teammate reported left kidney 57.0 vs 67.8 and spleen 61.4 vs 66.5 for foreground-aware versus no PCM. Winning more individual cells than the baseline while losing slightly on the mean is possible when losses are larger than gains. To quantify the screen's influence, report the paired aggregate excluding the two cells used for selection if the cell-level table is supplied.

The SVD reference is **image-dependent**, not empty: it supplies a spectral consistency target but no explicit foreground labels. The new target adds mask-derived information and does not remove query background from SVD, attention, or transport. These results do not establish that missing labels caused the B14/B16 numerical failures, that the new objective is merely noisier CE, or that PCM cannot explain any published gain. They support a specific local conclusion: the best reported configuration in this study used CRR and Dice **without** PCM.

## Final meeting: what the evidence supports

1. **Original PMCR:** The reported gains were not reproduced in the matched 15k CHAOS study. Adding PCM alone lowered Dice on all four organs in the fold-0 ablation and left training segmentation loss higher. The equation audit documents why a reproduction also had to choose among materially different implementations.
2. **Foreground-aware redesign:** The broader teammate study supersedes the favorable fold-0 screen for this protocol. The redesign recovered +24.3 Dice points versus tested paper-target PCM, but finished −3.5 behind CRR + Dice without PCM. Keep that target redesign separate from the original reproduction.
3. **Mechanism, not a new ranking:** PCM pulls the jointly attention-refined and transport-weighted correlations toward the same episode's SVD reference. On 12 fixed ALP-only development episodes, the leading mode enriched foreground on 12/12 but also enriched ALP's false positives on 10/10 episodes with false positives. Rank-16 truncation barely altered offline foreground/background discrimination. This is one reason to investigate the foreground-aware target, not proof of what drove its reported Dice recovery. On an early adapted sigmoid checkpoint, both attention stages weakened the offline ranking, and cost-aware transport did not improve on independent weighting under the same marginals. Neither frozen test establishes an encoder-training benefit. In a separate two-pair, one-step test with a frozen PCM head, the actual reference did not improve error counts over a shifted reference at matched auxiliary gradient strength. See the [mechanism investigation](pcm-mechanism-investigation.md) for the controls, precision policies, and distinct centroid-loss hypothesis. Do not repeat the teammate's cross-fold study or extend original PCM to 100k on these results.

## Historical interpretation notes

The inventory above supersedes the older summary below where they conflict. In particular, the 22-update run used direct target-temperature Sinkhorn, the 10,000-iteration budget was ours, the saturation probe used synthetic inputs, and no continuous extension of the normalized loss does not rule out a different epsilon-regularized objective. The historical paired results include numerical gains, so “no variant ever beat baseline” is not supported. Eq. 16's micro-Dice gradient is not in general a constant multiple of CE across samples. The evidence concerns the arXiv v1 text; the final journal text wasn't checked.

**Claim of this document:** PMCR (arXiv:2406.05054v1) cannot be implemented as
printed — and we did not stop at observing that. For every ambiguous or
underspecified element of the method, we enumerated the reasonable readings,
implemented them, and ran them. The result is systematic: **every combination
that stays faithful to the printed equations fails, and every combination that
survives required at least two explicit deviations from the paper.** No
surviving PCM variant beat the PCM-off baseline.

This is not "we could not make it work." This is a coverage matrix of what was
tried, what failed, at which step, and with which evidence.

---

## 1. The decision points the paper forces

The printed specification leaves (at least) six implementation-defining
choices. Two are outright errors in the paper; four are unstated:

| # | Element | What the paper prints | What is missing or wrong |
|---|---|---|---|
| D1 | Eq. 6 transport objective | `min ⟨C,T⟩ + μφ(T)`, `φ = −Σ T log T`, `μ = 0.1` | **Sign error.** Sinkhorn, which the paper prescribes as the solver, minimizes cost *minus* entropy. Proven contradiction (§4.1). |
| D2 | Eq. 7 marginal normalizer `N` | `N` "enforces Σu = Σv = 1" | `N` is never defined. The matrix product it is applied to is `S×N`, not `S` — an unstated reduction is also required. |
| D3 | Eqs. 3–5 attention | sigmoid, `σ(QKᵀ/√d)V`, sum over context | Saturates: at real feature scales the query weights are all exactly 0 and the loss operand is identically zero (§4.2). |
| D4 | Eq. 9 loss | raw squared Frobenius `Σ‖W* − Wr‖²_F`, `λ₁ = 0.5` | Scale: on real data `L_be ≈ 7×10¹⁰` against `L_se ≈ 0.1`. One printed-settings optimizer step destroys the encoder (§4.3). |
| D5 | Mask projection for prototypes | not specified beyond a placeholder | Nearest-pixel projection silently deletes the foreground (§4.4). |
| D6 | Sinkhorn budget | "several iterations" | No count, tolerance, or stopping rule; the natural reading fails mid-run (§4.5). |

Separately, CRR (Eqs. 10–14) has its own underspecifications (softmax axes,
memory labeling); those are catalogued in §5.

---

## 2. Coverage matrix: every interpretation tried

Each row is an implemented and executed variant. "Fails at step N" means the
training run aborted at that optimizer step with the recorded error; there was
**no retry, resume, episode skipping, or silent repair in any run**.

### D1 — Entropy sign (Eq. 6)

| Reading | Tried | Outcome |
|---|---|---|
| Printed `+μφ(T)` | Mathematical analysis | **Contradiction proven** (§4.1): the prescribed solver cannot minimize it. Not trainable as stated. |
| Conventional cost-minus-entropy (hypothetical typo fix) | All training runs | The working hypothesis everywhere below. **Everything below already grants the paper this fix.** |

### D2 — Eq. 7 marginal normalizer

Tested across 192 real episodes (`experiments/pcm-ambiguity-probes-v1/COMPARISON-RESULTS.md`):

| Reading | Outcome |
|---|---|
| Softmax over dot products | **0/192 episodes feasible** — float32 marginals are exactly zero. |
| Raw L1 normalization | **0/192 episodes feasible** — raw similarities are negative. |
| Squared-score energy normalizer (our invention) | **192/192 feasible** — the only survivable reading, and it is not in the paper. |

### D3 — Attention (Eqs. 3–5)

| Reading | Solver | Outcome |
|---|---|---|
| **Sigmoid, printed sums** | per-episode adaptive Sinkhorn | Failed at **step 25**: matched matrix has zero absolute-L1 mass (`paired-gt-v1/runs/paired-v1/on/failure.json`). All 256 prototype pairs zero. |
| **Sigmoid, printed sums** | fixed continuation | Failed at **step 22**: Sinkhorn non-convergence, row residual 0.112 after the full 10,000-iteration budget (`joint-sigmoid-occupancy-v1/runs/on-v1/failure.json`). |
| Sigmoid + **context means** (Eq. 3/4 value projections divided by context length — our deviation) | fixed continuation | **Completed 1000/1000 updates.** Not evaluated for Dice. |
| **Softmax** Eq. 5 (deviation) | adaptive Sinkhorn | With nearest projection: failed at **step 113** — projection deleted all 35 foreground pixels. With occupancy projection: **completed 1000/1000**. |

No variant that keeps printed sigmoid sums completed 1000 updates under any
solver, loss, or projection reading we tried.

### D4 — Eq. 9 loss

| Reading | Outcome |
|---|---|
| **Raw squared Frobenius, λ₁=0.5, lr=0.001 as printed** | One optimizer step: PCM loss `7.18×10¹⁰`, encoder norm **60.13 → 9.16×10⁹**; the next episode's Eq. 7 marginal is non-finite. Run over. (`pmcr-raw-fidelity-replay-v1/report.json`) |
| Absolute-L1-normalized operands, calibrated coefficient `0.0571…` (our deviation) | Trains, but full-stack Dice **0.806 vs 0.860** with PCM off (`pmcr-scale-invariant-f0-n2-s1-1000-v6/summary.json`). |

We additionally **proved** the normalized loss has no continuous extension at
zero matched mass (directional limits differ), so no epsilon-pad fixes the
zero-mass failures in D3.

### D5 — Mask projection

| Reading | Outcome |
|---|---|
| Nearest-pixel (placeholder-faithful) | 35 foreground pixels survive a 256→32 projection as zeros — **failed at step 113** ("mask contains no foreground pixels"). |
| 8×8 occupancy max-pool (our deviation) | Survives; required by every completing run. |

### D6 — Sinkhorn budget

| Reading | Outcome |
|---|---|
| Per-iteration adaptive Sinkhorn, 10,000 iter, tol 1e-3, μ=0.1 (paper's numbers) | Fails mid-run (step 22 above): row L1 residual 0.112 — not converged at the budget. |
| Fixed 14-stage, 3,181-sweep CPU-float64 continuation (our deviation) | Converges every episode to residuals ~10⁻⁷; carried all completing runs. |

---

## 3. What survived, and what it was worth

Only these end-to-end trainings completed, each with **at least two explicit
deviations** from the print:

| Completed run | Deviations required | Dice vs PCM-off |
|---|---|---|
| Softmax Eq. 5 + occupancy, 1000 updates | attention activation, projection | Mean patient Dice **0.8217 vs 0.8210** — +0.069 pp, split 2 patients positive / 2 negative. Not evidence of benefit. |
| Normalized-loss adapted PCM (v6), 1000 updates | loss normalization + coefficient, projection | **0.806 vs 0.860** — PCM hurts by 5.4 Dice even after the fix. |
| Sigmoid + context means + occupancy + fixed continuation, 1000 updates | Eqs. 3/4 semantics, projection, solver | Completed; not evaluated. Demonstrates trainability, nothing more. |

Independent confirmation (teammate implementation, 15k iterations, paper
protocol): PMCR worse than identically-trained SSL-ALPNet in **19/20**
fold/organ pairs (setting 1) and **16/20** (setting 2); ablation attributes the
drop to PCM (**−14 to −52 Dice** by organ); CRR alone gives ~+4 Dice.

**Across two independent implementations, no PCM reading we could construct
beats the baseline.**

---

## 4. Findings that do not depend on training at all

### 4.1 Eq. 6 sign error — proven
Printed: `min ⟨C,T⟩ + 0.1·H(T)`. Sinkhorn solves `min ⟨C,T⟩ − μH(T)`.
Counterexample at the paper's own S=16, uniform marginals, constant cost:
Sinkhorn returns the uniform plan (objective `1 + 0.1·ln 256`), but a feasible
diagonal plan gives `1 + 0.1·ln 16` — strictly smaller. So the prescribed
solver provably cannot minimize the printed objective. Generally: the printed
objective is concave, so its minima are extreme points; entropic Sinkhorn
returns interior strictly-positive plans.

### 4.2 Printed sigmoid attention has a legitimate zero regime — measured
Instrumented forward pass on real features (`synthetic-attention-cpu-v1-result.json`):
query-side logits span **−28,708 to −299**, so every one of the 512 sigmoid
weights is exactly 0 in float32; the reconstructed query attention and the
matched matrix `Mb` are identically zero. This is not implementation error —
it is what the printed equations compute at real feature scales.

### 4.3 Raw Eq. 9 scale — arithmetic, not opinion
CPU-float64 re-evaluation of the captured real-data matrices reproduces
`L_be ≈ 7.18×10¹⁰` exactly (relative error 2.65×10⁻⁸). At λ₁=0.5 this is
~10¹¹× the segmentation loss. One printed-settings step multiplies encoder
parameters by ~10⁸. Squaring is verified visually in the PDF (the unsquared
reading was an extraction artifact).

### 4.4 SVD sign ambiguity — measured
Two mathematically equivalent SVD decompositions of the *same* affinity matrix
(identical singular values, identical reconstruction to 10⁻¹⁹) produce, through
the printed Eqs. 3–9 with identical inputs and weights: **7.3% raw loss
difference** and 80% transport-plan difference. The paper specifies no sign
convention, so the loss is not uniquely defined. (Synthetic CPU test, seed
1234, in-memory; magnitude is illustrative, existence of the ambiguity is the
finding.)

### 4.5 Zero-mass singularity — proven
The normalized adaptation has **no continuous extension** at zero matched
matrix: directional limits differ and gradient magnitudes diverge as mass → 0.
This is why the D3 zero-mass failures are not fixable by epsilon padding, and
why every surviving variant needed the occupancy projection or attention
changes.

---

## 5. CRR (Eqs. 10–14) — audited, underspecified but not disproven

- **Eq. 14 softmax axes unspecified.** Normalizing over either channel axis
  alone *cancels one of the two input branches exactly* (softmax annihilates
  the constant term); only a joint normalization keeps both. Different
  reasonable axes produce materially different models.
- **Eq. 16 reduces to `1 − mean(p_gt)`** for full-class softmax predictions —
  a valid micro-Dice, but its gradient is a constant multiple of the CE
  gradient, so the CE:Dice balance is not what the "Dice" name suggests.
- **Class memory labeling** (which class a SLIC centroid belongs to, update
  trigger, first-episode behavior) is not defined.
- CRR alone was the one positive ablation (+4 Dice, teammate), and is the
  remaining worthwhile direction.

---

## 6. What this establishes — and what it does not

**Established:**
1. The paper contains a provable sign error in its central transport objective
   (§4.1) and leaves four load-bearing choices undefined (D2, D5, D6, and the
   SVD convention of §4.4).
2. Every faithful reading we could construct fails — at steps 22, 25, 113, or
   the second episode of the raw-loss run — and the failure modes are
   measured, not asserted (zero sigmoid mass, foreground deletion, solver
   non-convergence, one-step parameter blow-up).
3. Every surviving reading required at least two deviations, and none of the
   surviving PCM variants beat PCM-off in our runs (0.806 vs 0.860; +0.069 pp
   paired), nor in the teammate's independent 15k-iteration evaluation
   (19/20, 16/20 worse).

**Not established:** that no reading whatsoever of the authors' intent could
work. We enumerated the reasonable readings we could identify in the paper; if
another exists, the paper does not state it. All findings are against the
arXiv v1 text available to us; the final IEEE version was not obtainable.

---

### Note on evaluation numbers cited in this document

Our run-level Dice figures (adapted PCM **0.806 vs 0.860** PCM-off;
paired on/off **+0.069 pp**; softmax-arm 1000-update comparisons) are **fold-0,
1000-update, exploratory evaluations** on a fixed held-out cohort. They do
**not** share the teammate implementation's protocol (15k iterations, full
5-fold, per-fold/organ table) and must not be quoted as if they did. The
number 19/20 and 16/20, the dataset table (69.6/45.2 etc.), and the −14 to
−52 Dice ablation come from the teammate's 15k runs; our numbers are mechanism
evidence at shorter budgets, not endpoint results.


- Raw Eq. 9 one-step destruction: `runs/pmcr-raw-fidelity-replay-v1/report.json`,
  `runs/pmcr-minimal-smoke-1step-xpu-v4/steps.jsonl`, `docs/pcm-fidelity-check-v1.md`
- Marginal-normalizer 192-episode comparison:
  `../pmcr-equations/experiments/pcm-ambiguity-probes-v1/COMPARISON-RESULTS.md`
- Sigmoid saturation (zero Mb): `../pmcr-equations/experiments/sigmoid-fixed-continuation-isolated-v2/synthetic-attention-cpu-v1-result.json`
- Failures at steps 25 / 22 / 113: `../pmcr-equations/experiments/paired-gt-v1/RESULTS.md`,
  `../pmcr-equations/experiments/joint-sigmoid-occupancy-v1/runs/on-v1/failure.json`,
  `../pmcr-equations/experiments/joint-softmax-occupancy-v1/RESULTS.md`
- Surviving runs and their evaluation: `../pmcr-equations/experiments/joint-softmax-occupancy-v1/RESULTS.md`,
  `runs/pmcr-scale-invariant-f0-n2-s1-1000-v6/summary.json`,
  `../pmcr-equations/experiments/context-mean-sigmoid-training-v1/runs/context-mean-v1/run-record.json`
- Eq. 6 counterexample and Eq. 9 squared verification: this document §4,
  `docs/pmcr-reproduction-report.md`
