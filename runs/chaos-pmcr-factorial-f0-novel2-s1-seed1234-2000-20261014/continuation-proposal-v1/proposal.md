# PMCR continuation proposal v1

**Status: design for approval. No implementation, new numerical experiment, optimizer update, or correspondence has been performed under this proposal.**

The user requested both strict paper recovery and a separately disclosed experimental stabilization proposal. These tracks remain distinct. Passing an engineering gate is not evidence of useful learning or published-score reproduction.

## 1. Strict paper recovery: unsent author draft

The local paper identifies **Dr. Hongliu Li** as corresponding author on page 1. Its affiliation footnote lists `zhymin456@gmail.com` and `hongliuli1994@gmail.com` for Yumin Zhang and Hongliu Li, respectively. The latter address-to-author association follows the footnote ordering; it is not an independently verified current contact. **Nothing has been sent.**

**Proposed recipient:** Dr. Hongliu Li, `hongliuli1994@gmail.com`  
**Subject:** PMCR implementation clarification — TMI 2024 / arXiv:2406.05054

Dear Dr. Li,

We are independently reconstructing PMCR for few-shot medical image segmentation. Before changing any conventions, could you point us to official code, training configurations, checkpoints, or supplementary implementation details, if available?

Several details are important for matching the published method:

1. **Feature units:** Which COCO ResNet-101 feature tap and 2048-to-256 projection are used? Are features normalized before PCM/CRR, and are BN statistics and affine parameters trained?
2. **OT marginals:** What exactly is the normalization function N, including the similarity definition, pixel reduction, axes, epsilon and any temperature?
3. **Attention:** How are the nine Q/K/V matrices initialized, and are there biases or normalization layers? Do the sigmoid attended-value operations remain unaveraged sums, as printed?
4. **PCM loss and derivatives:** Is Eq. 9 summed squared Frobenius error or a mean, and how are shots reduced? Are the reference and enhanced similarities normalized? Which gradients pass through SVD bases, live feature projections, the reference and transport? How are rank and sign choices handled?
5. **Sinkhorn:** What entropy sign, epsilon, iteration count and convergence check are used in the implementation?
6. **Training and evaluation:** Is SSL applied to the full model or followed by GT training with fresh PCM/CRR heads? How is semantic memory handled during SSL? What are the stage lengths, optimizer/clipping settings, patient splits and test-time support adaptation procedure?

A repository or configuration pointer would be extremely helpful. We want to distinguish genuine implementation details from our reconstruction choices, rather than attribute discrepancies to the paper.

Thank you for your time.

Best regards,  
[Your name]

**Source:** local PDF, page 1, corresponding-author and affiliation footnote. DOI: https://doi.org/10.1109/TMI.2024.3412420. No claim is made that public author code does not exist; bounded searches did not verify it. External sending requires separate authorization.

## 2. Experimental stabilization: one clipping-only intervention

This is **not recovered author code or paper-faithful optimization**. It tests whether a bounded SGD step makes the already-defined raw-dot reconstruction trainable. It does not claim that clipping corrects objective geometry or guarantees learning.

### Fixed recipe

- Keep the failed conditioning candidate's **N and initialization unchanged**: live pixel-mean cosine followed by softmax only inside N; the three value-matrix initial multipliers are `1/32`, `1/32`, and `1/sqrt(32)`. Six Q/K matrices and the shared SSL encoder initialization are unchanged. These are declared reconstruction choices, not author-prescribed settings.
- Keep raw pixel affinity, raw enhanced/reference dot products, sigmoid attention **sums**, detached explicit CPU SVD/rank/sign convention and live projections/transport. No feature/output gain, context averaging, extra residual, smaller network, encoder freezing or stop-gradient reference is added.
- Retain full trainable COCO ResNet101/OS8/C256, PCM S=16/H=1/nine dense matrices, and the complete CRR module/memory/reasoning/adaptive kernels. Baseline `001` disables its heads by the existing ablation contract; full `111` trains them.
- Preserve CE/2 + 0.5 summed-squared-Frobenius BE + global Dice, with BE absent in baseline. SGD: LR 0.001, momentum 0.9, weight decay 0.0005, existing StepLR 1000/0.95. Same fixed seed, protocol, one-shot episodes, data and shared SSL pins.
- The **only new optimization intervention** is global active-gradient L2 clipping at **1**, before standard SGD applies decay and momentum. Apply the identical policy to both arms.

### Numerical and state safeguards

1. Reject any nonfinite loss/gradient before clipping. Use a max-scaled norm, avoiding overflow or silently zeroing gradients. For a nonzero norm above 1, divide gradients by their global maximum magnitude, then multiply by the reciprocal scaled L2 norm. Test against an independent float64 synthetic oracle. Log raw/applied norms and clip factor. Zero global gradient is not silently accepted as a successful learning step.
2. Clipping bounds the data-gradient norm, **not** the full momentum/decay update. Before every optimizer step, calculate the actual proposed SGD delta using the current momentum buffers and decay, without mutating optimizer state. Require relative tensor/group update at most **0.1** for all-active, encoder, active PCM, active CRR and each active head tensor. Constructor inspection found no zero-norm trainable head tensors; if such a tensor occurs, fail closed instead of inflating a denominator or introducing another threshold.
3. Keep the earlier foreground-direction gate: on the six pinned training-only preflight episodes, if CE+Dice improves the foreground correct-class margin, the total implemented loss-gradient direction must not reverse it. Positive scalar clipping cannot repair a reversal. Complete this previously unrun gate; do not infer its answer from the failed candidate. Include one exact BE-component attribution on the first full-model case, without changing derivatives.
4. Require finite live XPU transport, valid marginals and combined marginal L1 residual at most 0.001. Check non-collapsed transport on the six fixed preflight episodes. Do not misclassify a mathematically valid small-S coupling on a tiny foreground training slice as a general solver failure.
5. Preserve all prior artifacts. Fresh output directories, exclusive JSON and atomic non-clobber checkpoints; source/data/SSL/configuration pins and semantic bank IDs remain enforced. Explicit XPU failure, no silent CPU fallback; only the disclosed detached CPU SVD exception remains.

### What the proposed clip can and cannot establish

From the existing failed-candidate scalar norms alone, clipping at 1 gives a **fresh-step upper bound including decay** of about `1.71e-5` relative to encoder norms and `3.23e-4` for the query-value tensor, versus the observed unclipped 489 and 9,530. These are analytic bounds, not new model measurements. They exclude accumulated momentum, which is why the actual-step guard is required.

The policy preserves the gradient direction before momentum/decay. It does **not** rebalance CE against BE, repair a bad direction, remove possible feature-scale collapse, establish a valid author convention, or demonstrate segmentation generalization. These are material limitations, not reasons to introduce more variants automatically.

### Real-model replay preflight and fixed pilot budget

After approval, execute sequentially in the main XPU session:

1. Complete the zero-update gates above for both arms. Stop on any failure; no altered clip limit, initializer or normalizer follows automatically.
2. For each arm, compare a real-controller **four-update uninterrupted trajectory** with **two updates + checkpoint/reload + two updates**: eight physical preflight updates per arm. These are explicitly budgeted isolated preflight updates, not checks claimed to occur before any update.
3. Immediate save/load must reproduce every stored tensor and non-tensor state exactly. Continuation must preserve integer/boolean state, protocol, RNG states, sampler state and episode hashes exactly. For floating continuation state, pre-register `rtol=1e-6`, `atol=1e-7`, plus `norm(replay-reference)/norm(reference) <= 1e-6` per tensor, where the reference is the uninterrupted trajectory. If the reference norm is zero, require the replay tensor to be exactly zero; a zero-reference/nonzero-replay mismatch fails. Do not loosen tolerances after a failure.
4. Exercise actual nonzero optimizer momentum, BN buffers/counters, CRR bank and private RNG, global CPU/XPU/Python/NumPy RNG, sampler RNG, scheduler and next-episode identity. The real fixed-seed sampler's first four training organ IDs were checked as **4, 3, 1, 3**, with original support areas **2902, 1662, 507, 1389**; they cover all three base classes. Verify actual latent caps, memory writes, private-RNG advancement, all base rows valid and the novel row empty rather than assuming coverage from those areas.
5. Only if both preflights pass, start each pilot fresh from its declared initialization: **100 GT steps for `001` and 100 for `111`**. Total maximum: **216 physical optimizer updates**, including replay preflights. No held-query access/evaluation, performance-based early stopping, best-checkpoint selection or parameter search.
6. Report training-only loss components, margins, features/ranks, pooling, memory and safety metrics at fixed step 0 and 100. These are engineering/learning diagnostics, not patient-disjoint validation. The SSL source saw the training-patient set; do not describe newly reserved patients as wholly unseen. No broader benchmark is automatically authorized.

All jobs remain main-owned and sequential. Any guard failure, interruption or runtime/storage limit stops the job and queue without automatic resume or advancement. Budget **30 minutes of GPU work** and reserve **4 GiB for new artifacts**, retaining existing free-space safety guards; runtime is an unverified allowance, not a measured forecast.

### Implementation boundary

If approved, first archive and hash the exact production sources to be touched. Add a separately versioned experimental model/optimizer recipe, strict fresh/resume metadata and a fresh-only value initializer, leaving legacy modes and artifacts unchanged. Integrate clipping and the proposed-step guard between the existing finite-gradient scan and `optimizer.step`; keep bank/scheduler/hash updates after a successful step. The current `finite-check-before-step-no-clip` convention must not be silently repurposed.

Approval requested is **implementation plus this single gated 216-update maximum experiment**, not new model families, architecture changes, an unrestricted numerical sweep, full benchmark training or external correspondence.

## Evidence anchors

- Failed candidate: `../diagnostic-raw-conditioning-candidate1-harnessfix1/pmcr_conditioning_candidate.json`, SHA256 `e5175f6ba610308641e9c869d5eda91557001710449377e9ead59a0995bfbc9a`.
- Frozen candidate specification: SHA256 `6a9d10d41680f48c58383d58707dcddb257b3cca174385ad4c0a48fe6a725db4`.
- Shared SSL source: `chaos-alp-f0-g0-10k-20261003-main-recovery/checkpoint-00010000.pt`, SHA256 `77d2612913ae4d2bfcba6b5dbe379d0c35b471feea8265e57b210f5765d0e779`.
- Dataset manifest SHA256 `1ba8ce9560ed8fa23fea3658ce7a62835f7b7b0cce3b2805199bca413d9071d4`.
