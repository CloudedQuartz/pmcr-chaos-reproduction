# PMCR paper-to-code audit

## Scope and conclusion

This read-only audit compares the local arXiv v1 paper with the real-data implementation in `pmcr/reproduction`, the historical factorial, and the stopped experimental clip1 recipe. It does not confuse the preserved tiny CPU prototype with the real-data model. No production source, objective, data, checkpoint, or frozen experimental artifact was changed by this audit. No new GPU experiment or correspondence was performed.

**The architecture is substantially paper-structured, but executable equivalence has not been established.** There are actual mathematical departures, consequential unspecified choices, a paper-internal entropy inconsistency, and incomplete training/evaluation equivalence. These are stronger reasons than the generic observation that training was shortened. The stopped experiment establishes a local gradient conflict in this reconstruction, not failure of the published method.

Primary paper: `docs/Prototype Correlation Matching and Class-Relation Reasoning for Few-Shot Medical Image Segmentation IEEE TMI 2024 (1).pdf`, arXiv:2406.05054v1. Page numbers below are the paper's printed pages.

## 1. Confirmed semantic departures

### Historical PCM normalization

Paper Eqs. 1–2 use pixel affinity and SVD-projected prototypes; Eqs. 6, 8 and 9 write enhanced and reference similarities as matrix products. Eq. 9 compares transport-weighted enhanced similarity with **initial**, not enhanced, prototype similarity.

In `pcm.py:RealPCM._forward_shot`, historical `rms_cosine` instead:

- normalizes pixel features before the affinity/SVD;
- RMS-normalizes prototype/context attention inputs and intermediate attention outputs;
- substitutes cosine matrices for both enhanced `Mb` and initial `reference`.

See `pcm.py:173–192` and `326–389`. These are not an algebraically equivalent way to evaluate the printed products. They change feature-scale sensitivity, attention, transport cost, reference geometry, and gradients. The motivation was numerical conditioning; that motivation did not establish semantic fidelity.

For cosine enhanced similarity, `|Mb_ij| <= 1`; with a nonnegative unit-mass transport plan, `sum |Mb*T| <= 1`. There is no corresponding unit-mass constraint on the reference matrix. Earlier saved training-only diagnostics found reference L1 norms around 12–20. This supports the historical recipe's scale/capacity concern; it is not an impossibility proof for every reference or a published-method defect.

### SVD execution and effective rank

`pcm.py:196–231` performs exact CPU float32 SVD on a detached affinity, canonicalizes paired singular-vector signs, and uses `min(16, n_fg, n_query, numerical_rank)` prototypes. The paper specifies S=16 and cites an efficient SVD algorithm; it does not prescribe these differentiation, sign, or rank-deficiency policies.

Detaching bases removes derivative paths while preserving live raw feature projections. That is a real differentiation choice, not merely a hardware relocation. Adaptive rank changes S when its cap binds. The failed clip1 episode had effective S=16, so adaptive-rank reduction does not explain that particular failure. Changing signs is also not automatically innocuous once the bases feed learned nonlinear attention.

### Experimental recipe

`experimental-raw-cos-marginal-fanin-clip1-v1` restores raw affinity, projections, sigmoid sums, and raw `Mb`/reference products. It is therefore closer to those forward equations than historical `rms_cosine`, but it is **not recovered author code**:

- N uses pixel-mean cosine similarities followed by softmax;
- three V matrices receive additional declared fan-in multipliers;
- gradients are globally clipped at 1;
- a proposed-SGD update guard and a local foreground-direction gate are imposed.

These choices are recorded in `fit.py` experimental constants/properties, `pcm.py:initialize_value_fanin_`, `optimization.py`, and the frozen proposal/approval. The gates are engineering criteria, not requirements stated in the paper. Historical defaults and the stopped experimental recipe must not be reported interchangeably.

## 2. Paper inconsistency: entropy sign

Paper p5 Eq. 6 prints minimization of transport cost **plus** `mu*phi(T)`, then defines `phi(T) = -sum T log T`. That is positive Shannon entropy. Its accompanying prescription is Sinkhorn.

`pcm.py:RealPCM._sinkhorn` instead implements standard convex entropic OT: cost **plus** `mu*sum T log T` (equivalently cost **minus** entropy), with kernel `exp(-cost/mu)` and mu=0.1. This does not literally implement the printed sign. It is a disclosed interpretation chosen to follow standard Sinkhorn.

A simple algebraic distinction: with zero cost and row/column marginals (0.5,0.5), uniform transport has entropy log(4), while diagonal transport has entropy log(2). Minimizing the paper's printed positive entropy prefers diagonal over uniform; standard convex entropic OT favors uniform. Thus the signs are not interchangeable. We cannot establish which behavior the authors actually implemented. Replacing standard Sinkhorn with the printed nonconvex objective is not an authorized or justified repair.

## 3. Consequential details not resolved by the paper

### Marginal normalization N

Paper p5 Eq. 7 calls N a normalization function and imposes unit-mass marginals, but does not specify how the prototype-by-pixel similarities reduce to S entries, their normalization, temperature, or epsilon. Pixel mean plus softmax is one construction, not a recovered requirement. Mean versus sum can change softmax sharpness substantially. Cosine inside N is distinct from cosine replacing the Eq. 8/9 products.

### Gradient paths

The paper does not explicitly settle differentiation through SVD, Sinkhorn, or the reference. Its p9 wording obtains T* and then trains the networks; that suggests a solve-then-train interpretation, but does not prove T is detached. The current implementation differentiates through finite Sinkhorn iterations and through the initial-prototype reference, while detaching the SVD bases.

There is no source-grounded basis to declare that the reference **must** be detached. Conversely, keeping it live is not established as author-equivalent. Detaching it would change the objective's derivatives and is not a harmless correction. Earlier cached-feature attribution also found that direct coupled-energy amplification can dominate without relying on the transport-backpropagation path; transport detachment alone is not an established remedy.

### Initialization, feature units, and stages

The paper specifies a COCO-pretrained ResNet101 and a 256×32×32 latent feature for 256² images, but does not fully identify the feature tap, reduction/projection initialization, BN treatment, nine-QKV initialization, or exact SSL-to-full-PMCR staging. The implementation uses TorchVision DeepLabV3 ResNet101's backbone output plus a newly initialized 2048→256 1×1 projection; the shared encoder is trainable and uses training-mode BN.

A delegated bounded architecture-only CPU check in `.venv-xpu212` confirmed a float32 finite output of `[1,256,32,32]` for `[1,3,256,256]`, with a trainable 2048→256 projection and trainable backbone BN affine parameters. No checkpoint or XPU execution was used. An initial post-forward introspection used the wrong attribute path; the helper corrected that path and reported a clean second inspection. This confirms the size contract, not author-identical feature semantics.

The local stages restore shared encoder/classifier weights from the preserved 10,000-step SSL artifact and start fresh supervised SGD/PCM/CRR heads. The paper combines SSL with PMCR, but that does not establish this exact staging. Optimizer momentum/decay and finite Sinkhorn iteration/tolerance conventions are also inherited or chosen rather than fully recovered from PMCR's implementation description.

## 4. Matches and rejected false leads

- **Attention:** `pcm.py:_attention` uses all nine dense projections, sigmoid scores, division by sqrt(C), and unaveraged value sums. With H=1 and d=C=256 this matches Eqs. 3–5. Adding a context-count average would be another departure, not a paper correction.
- **SVD orientation:** query-pixel-by-support-pixel affinity and U/V projections match the self-consistent dimensions of Eqs. 1–2. No support/query swap was established.
- **Loss pairing/reduction:** initial reference versus transport-weighted enhanced similarity, squared Frobenius sum, CE/C, global Dice, lambda_BE=0.5 and lambda_Dice=1 match the printed Eq. 9 and Eqs. 15–17 structure. See `losses.py:ablation_loss`, `full_pmcr_loss` and `pcm.py:414–423`.
- **Clustering:** paper p5 Eq. 10 explicitly uses feature-only squared Euclidean distance, despite calling the procedure SLIC. Eq. 11 divides exponential-weighted sums by total affinity. `crr.py:279–281` uses softmax **over pixels**, which is algebraically that normalization. Feature-only clustering is therefore not a demonstrated Eq. 10/11 bug. Seed placement, minimum-one/count-area conventions and latent caps remain reconstruction choices.
- **CRR axes:** graph/kernel softmax axes are not completely specified in the paper. Production code uses node-axis graph normalization and spatial kernel normalization. README's later joint-channel kernel description belongs to the separately preserved CPU prototype; it is not evidence that production code contradicts its own recipe.
- **Memory/class IDs:** stable organ-minus-one mapping, five slots per class, and explicit updates outside forward are implemented. Exact replacement timing, initialization and sampling behavior remain incompletely specified by the paper.

## 5. Evaluation and benchmark limits

Paper p8 describes P=3 matched support/query chunks, support from a different patient, restacking predictions into volumes, and five-fold evaluation. The current novel-organ evaluator implements partition-matched one-shot support and volume TP/FP/FN aggregation; older SSL reports pooled three support slices and are explicitly not that protocol.

Paper p7 also says unseen-class support images are used to **fine-tune the segmentation model in testing**. `evaluation.py:137–169` instead sets eval mode and runs under `torch.no_grad()` without a support adaptation optimizer. This is a real procedural gap against that wording. However, the paper does not supply a complete adaptation schedule, parameter set, loss, memory policy or stopping rule; the audit cannot invent an author-equivalent replacement. Whether this prose describes the exact reported benchmark procedure remains unresolved without stronger implementation evidence.

The completed historical factorial used a deliberately reduced schedule and one fold/novel-organ configuration, not all paper folds/organs. Budget differences preclude score-parity claims, but do not explain an immediate zero-update derivative conflict. The reproduced architecture is full-size, not the preserved tiny CPU prototype.

### Actual run wiring checked

A delegated read-only trace checked `experiment_spec.json`, `cell-001/manifest.json`, `cell-111/manifest.json`, both `cell-*-eval/eval_fold0_novel2.json` files, `factorial_summary.json`, and the config/factory/CLI paths. The historical cells really used `rms_cosine`, shared `checkpoint-00010000.pt` SSL initialization, 2000 supervised steps, and their explicit `checkpoint-00002000.pt` endpoints. Their evaluator metadata records partition-matched one-shot support. Saved volume Dice fractions were 0.8699595588 for 001 and 0.0872272408 for 111. No evidence of accidentally evaluating an experimental checkpoint or leaking its numerics into those cells was found.

The experimental driver explicitly constructs `PMCRConfig(recipe=EXPERIMENTAL_RECIPE)`; its failed-episode diagnostics confirm `raw_cosine_marginals`. Fresh initialization selects the declared V multiplier; resume restores state rather than reinitializing. The historical CLI/evaluator remains legacy-recipe-specific. These facts support the claimed recipe separation; the trace did not independently rehash large checkpoints. Prior primitive/recipe tests, not this metadata trace, establish the clipping/initializer implementation contracts.

## 6. What the stopped clip1 run actually establishes

`experimental-clip1-pilot-v1/experimental_report.json` records six passing baseline cases, one passing full-model case, then a class-3 full-model failure. On that case, the foreground mean logit-margin derivative under negative segmentation gradient was +8.484349, versus -8,141,264 under negative total gradient. Unweighted BE was 1,699,915.25; CE/2 and Dice losses were 0.00822177 and 0.01351011. The gate failed before clipping or proposed-step preview on that episode. Zero SGD calls, no replay, no pilot.

The first full-model case's decomposition attributed approximately 99.52% signed projection onto the native BE gradient to the reference-energy component. **That attribution was not measured on the failed class-3 case.** It supports concern about the implemented objective geometry without proving the same decomposition for every case or historical training causality.

Confidence is high in the measured local conflict and historical normalization departure. Confidence is substantially lower in any assertion about author-intended hidden normalization, differentiation, staging or adaptation. No newly proven label/sign/axis coding bug was identified that would justify immediately patching and resuming training. Passing 421 CPU tests and numerical/state gates validates chosen contracts, not paper equivalence.

## 7. Authoritative-source limits and next steps

A renewed bounded search verified the arXiv record lists v1 dated 7 June 2024 and did not locate an author-linked PMCR implementation or code-availability statement there. The IEEE version-of-record landing page could not be fully inspected, so its supplementary/code availability and textual differences remain unverified. This is not proof that official code or supplements do not exist.

Sources: https://arxiv.org/abs/2406.05054 ; https://arxiv.org/html/2406.05054v1 ; https://doi.org/10.1109/TMI.2024.3412420 . The ALP reference is a baseline implementation, not PMCR author code.

Priority remains source and path verification, not another stabilizer: trace which checkpoint/mode/initialization/loss/evaluation actually produced each result; resolve the author-intended gradient/normalization and test-time-adaptation contracts where authoritative evidence permits. Any future proposed variant must distinguish an explicit paper correction from a new experimental hypothesis. Do not bypass the frozen failed gate, silently detach a target/transport, average the attention sum, lower lambda, change the architecture, or launch another training run as if these were recovered paper facts. The author query remains unsent.
