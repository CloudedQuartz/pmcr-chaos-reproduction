# Strict matched pilot — completed, not paper parity

Source: `experimental-clip1-pilot-v6-strict/experimental_report.json`, native task `bash-rssh6q2m` (exit 0).

## Numerical and state outcome

- All 12 current-policy zero-update episodes passed the retained gates/adjudication. Expanded additivity remained rejected in five full-model cases; the exact-node residual VJP adjudicated those discrepancies at the original bounds. They were not relabeled as expanded-backward passes. Three full-model foreground-direction reversals were recorded under the separately authorized logging-only convention.
- Full-model eight-update replay passed exact initial payload, pre-save midpoint comparison, exact immediate reload, and original continuation tolerances for model, SGD momentum, full scheduler, RNG and next augmented input. The source also required nonzero momentum, all three base-organ memory rows, an empty novel row and changed private CRR RNG.
- Both fresh arms completed the preregistered **94** updates, with matching episode/sampler/next-input identity and final full checkpoints. The original 100- and intermediate 96-update endpoints remain unrun.
- All 16 final integrity checks passed; no finalization/synchronization errors or held-out reads were reported. Aggregate use was **216 attempted/completed optimizer calls**, **1,388.6494 recorded seconds**, and **3,888,846,103 artifact bytes before final-report publication**, below the 1,800-second/4-GiB limits. Earlier failed runs remain closed and preserved.

## Fixed training probes — not held-out or validation scores

These are the same six positive base-training episodes before and after the fixed endpoint. No checkpoint, recipe or duration was selected from them.

| Arm | Mean hard foreground Dice before | After 94 updates |
|---|---:|---:|
| Baseline + Dice (`001`) | 0.739708 | 0.812231 |
| Full PCM+CRR + Dice (`111`) | 0.739586 | 0.701997 |

**Important:** the `dice` field in each per-step `metrics.jsonl` is the **soft Dice loss**, not the Dice score. Treating its approximately 0.04 mean as approximately zero segmentation Dice is incorrect. The scores above come from `pilots[*].before/after[*].metrics.dice` in the report.

All 94 full-model updates were clipped; proposed-step guards passed. Full-model BE loss and feature RMS decreased, but the fixed-probe hard Dice declined while the matched baseline improved. Thus clipping and the strict execution contract repaired tested numerical/state reproducibility, **not the observed segmentation deficit**. This short pilot neither proves convergence/generalization nor identifies the author's intended normalization or implementation.

## Remaining reproduction work

The separate SSL weighted/ignore-255 CE operator subsequently passed strict native-XPU validation (four forwards/four gradients, zero SGD; `diagnostic-ssl-composite-ce-v1/native_report.json`). Its production integration and whole-model replay remain separate prerequisites.

Training-only full-coverage checks also reproduced two infeasible cells under the current cross-patient sampler: folds 2 and 4, held-out liver, Setting 2. Each has only one eligible training patient for base-class spleen, whereas the current sampler requires two. No held-out images were read in their own fold. No class, exclusion rule, fold or patient-disjoint evaluation constraint has been silently relaxed.
