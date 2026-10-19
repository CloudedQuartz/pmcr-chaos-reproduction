# SSL execution follow-up — inspection only

No SSL production code or loss was changed during the supervised strict-execution integration. The supervised profile cannot be represented as verified SSL support.

## Actual SSL loss sites inspected

- `model.py:ssl_loss`: query weighted categorical CE, weights `[0.05, 1.0]`, added to the returned prototype-alignment loss. **No Dice**. Native weighted mean divides by the sum of selected target weights, not the pixel count.
- `model.py:SSLALPNet.alignment_loss`: classify each support shot from predicted query prototypes; bilinear-upsample scores; build support targets with 0/1 and **ignore index 255**. Each shot contributes `cross_entropy(..., ignore_index=255) / shots`; contributions are summed. Shots with no predicted foreground are skipped, never replaced with fabricated foreground. Query ground truth does not construct these alignment prototypes.
- `train.py:SSLController._query_ce`: a second weighted-CE call for logging, in addition to the differentiable loss call. This must also be accounted for under strict execution rather than failing after an otherwise valid forward.
- `train.py:SSLController.train_step`: retains the full alignment path, finite checks, ordinary SGD and scheduler. Do not import the GT stage's clip1 intervention into SSL silently.

## Requirements before extending strict execution to SSL

1. Verify a canonical weighted/ignored categorical CE implementation independently. For unweighted alignment, normalize over valid targets only; for weighted query CE, normalize over the selected target-weight sum. Keep the outer per-shot division exactly once. The verified GT helper supports neither weights nor ignore index and must not be reused blindly.
2. Exercise mixed/ignored/all-background/all-foreground/imbalanced targets, noncontiguous tensors, extreme logits and first/second derivatives against native CPU CE and an independent stable oracle. An all-ignored case must not silently become a successful zero loss; define fail-closed behavior explicitly.
3. Perform one native strict-XPU operator validation before integrating, without a flag fallback. No held-out images, model training or optimizer updates are needed for that operator test.
4. Version SSL execution metadata separately from the GT profile, propagate it through weighted query loss **and alignment and logging**, and validate it before checkpoint restore mutation. Keep existing/default SSL checkpoints and behavior unchanged.
5. Inspect the SSL scheduler checkpoint contract before claiming whole-state continuation; retaining only epoch counters is not automatically sufficient. Validate and restore any new whole-state contract before native replay.
6. Verify fresh initial-state identity, pre-save trajectory identity, immediate serialization identity, continuation, augmented input sequence and RNG state using a bounded native replay before unattended multi-fold SSL training.

These are dependencies, not an approved implementation or an observed SSL failure. Current source-grounded full coverage needs five Setting-1 and twenty novel-specific Setting-2 SSL dependencies, with patient-disjoint training for each fold. Existing fold-0 Setting-1 weights cannot initialize other folds.
