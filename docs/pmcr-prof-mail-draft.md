Subject: PMCR reproduction — results, root-cause analysis, and request for guidance

Good evening sir,

Thank you for your patience. We have reproduction results from two independently written PyTorch implementations of PMCR and a mechanism analysis of its prototype correlation matching (PCM) loss. We did not verify an official implementation. Our main question is whether the dominant support–query correlations PCM tries to preserve are the same correlations that help SSL-ALPNet distinguish an organ from look-alike background.

## 1. Endpoint results (15k iterations, paper protocol: 1-way 1-shot, 5-fold, 3D Dice)

| Dataset | SSL-ALPNet (ours) | PMCR (ours) | Paper's claim |
|---|---|---|---|
| CHAOS MRI, setting 1 | 69.6 | 45.2 | PMCR +8.6 over SSL-ALPNet |
| CHAOS MRI, setting 2 | 57.5 | 47.8 | PMCR +8.5 |
| Prostate MRI (preliminary) | ~49 | ~20 | not reported |

PMCR was worse than the identically-trained SSL-ALPNet baseline in **19 of 20**
fold/organ pairs in setting 1 and **16 of 20** in setting 2. An ablation shows
the drop comes from the prototype correlation matching (PCM) module: SSL
pretraining helps, class-relation reasoning (CRR) alone gives a small gain
(~+4 Dice), and adding PCM costs **14–52 Dice points** depending on the organ.

## 2. Why: we did not stop at the Dice numbers

Because a negative result alone is unconvincing — ours or anyone's — the
second team audited and *executed* the printed method systematically. Every
ambiguous or underspecified element was enumerated, each reasonable reading was
implemented, and each was run. The tested recipes expose different failure modes; they do not exhaust possible readings of the paper:

**A provable error in the central transport equation.** Eq. 6 prints a
minimization of cost *plus* entropy (μ=0.1), but the paper prescribes Sinkhorn
as its solver, which minimizes cost *minus* entropy. We verified this with an
explicit counterexample at the paper's own configuration (S=16): the plan
Sinkhorn returns is strictly worse on the printed objective than a trivial
feasible plan. The prescribed solver mathematically cannot minimize the printed
objective. This was found independently by both teams.

**Faithful readings fail; we can show where and why.** With that sign treated as
the obvious intended fix, we ran every reasonable reading of the remaining
unspecified choices:

- The raw Eq. 9 loss at the paper's λ₁=0.5 and lr=0.001 reaches a PCM loss of
  ~10¹⁰ against a segmentation loss of ~0.1, and **one optimizer step inflates
  the encoder parameters ~10⁸-fold**; the run is dead on the next episode. This
  is arithmetic on the printed equations, not a tuning problem.
- The paper's sigmoid attention has a measured zero regime: at real feature
  scales every query-side weight is exactly zero in float32 (logits −28,700 to
  −299), making the loss operand identically zero. We also proved the natural
  normalized adaptation has **no continuous extension** at zero mass — no
  epsilon fix exists.
- Eq. 7 leaves the marginal normalizer unspecified. The tested normalizers behave differently under the chosen precision and solver; this is an implementation choice, not evidence that all but one reading is impossible.
- Printed-sum sigmoid attention fails under every solver we tried: at step 25
  (zero matched mass), at step 22 (Sinkhorn non-convergence at the paper's own
  10,000-iteration budget), and the paper's mask projection destroys the
  foreground by step 113.
- A controlled test showed two mathematically equivalent SVD decompositions of
  the same affinity matrix — identical inputs, identical weights — produce a
  ~7% difference in the PCM loss through the printed equations. The
  specification does not define the loss uniquely.

**What it takes to make it run at all.** Three variants completed 1,000-step
training, and each required **at least two explicit deviations** (loss
normalization with a recalibrated coefficient, occupancy-based mask
projection, a fixed-precision solver continuation, or replacing the printed
attention sums). None of the surviving PCM variants beat the PCM-off baseline
in our shorter-budget exploratory evaluations (e.g., one normalized-loss run
scored 0.806 vs 0.860 with PCM off), consistent with the 15k results above.
So the failure is not an artifact of one implementer's choices — every reading
we could construct either fails outright or needs silent corrections the paper
does not state, and none of them recovers the claimed advantage.

The transport objective and scale findings are specific to the available arXiv v1 text and the named recipes. They do not establish why performance changed in every configuration or rule out an unstated implementation.

## 3. What the mechanism evidence adds

PCM asks correlations after attention and transport to recover the same episode's pre-refinement SVD reference. This could protect genuine matches that recur across many pixels, but repetition is not enough to identify the correct class. On 12 fixed ALP-only development episodes, the leading mode enriched foreground in all 12 and also enriched ALP false positives in all 10 episodes that had them. Rank-16 truncation barely changed class separation on the frozen diagnostic. This supports a plausible reason to add foreground information to the target, not a proof that the PCM training gradient improves segmentation. At an early adapted PCM checkpoint, attention reduced class separation on all 12 episodes even after matching matrix scale. The original transport diagnostic stopped at its marginal validity check; a separately declared float64 diagnostic found that independent marginal weighting recovered as much class separation as cost-aware transport. In two one-step encoder probes, the actual and shifted PCM references produced identical false-positive and false-negative counts. That does not rule out a longer-term effect, but we have not observed a gain specific to preserving the original pairing.

The teammate's same-weight foreground-aware screen improved on the original target in two organs; the reported all-fold foreground-aware recipe still trailed CRR + Dice without PCM by 3.5 Dice points, and its comparison to the original target also changed the weight. Our nearest-centroid loss is an independent label-guided alternative, not a PCM or CRR reproduction. The existing comparisons do not justify promoting it as the final method or claiming patient-volume efficacy.

We recommend reporting which premises survived these checks and which remain unresolved, rather than repeating the full-model sweep. We'd appreciate your guidance on whether the mechanism analysis and bounded negative reproduction should be the project's main contribution.

We can share the full interpretation-coverage document, failure logs, and the
equation counterexample on request.

Thank you,
[Names]
