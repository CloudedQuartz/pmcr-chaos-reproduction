# Conditional deterministic-execution integration contract

This is an implementation plan, not a successful native result or a request for repeated approval. The user authorized unattended completion. Production integration remains conditional on the single composite-CE operator validation passing; no held-out score selects this path.

## Why a distinct execution contract is required

The raw-recipe native numerical gates were exercised, but default-execution strict checkpoint replay failed. Reference/split trajectories already differed before reload despite identical augmented input hashes and endpoint RNG states. Strict deterministic execution then stopped **before any SGD update** because `nll_loss2d_forward_xpu` explicitly lacks a deterministic implementation.

The isolated bilinear probe did not identify an atomic root cause: repeats were numerically exact in both modes, while across-mode forward values differed bitwise. Therefore enabling deterministic algorithms is a **changed floating-point execution contract**, not a proven bitwise-neutral fix or recovered author implementation. No replay tolerance is to be loosened.

## Single canonical CE implementation

For the already validated binary, unweighted, no-ignore/no-smoothing GT objective:

`log_p = log_softmax(logits, dim=1)`

`CE = -where(target == 0, log_p[:, 0], log_p[:, 1]).mean()`

This is the same categorical CE objective, not sigmoid BCE on a raw logit. Preserve the production outer division by C=2 **exactly once**. Keep Dice, live PCM reference/transport, loss coefficients, QKV initialization, architecture, clipping and SGD unchanged. Do not toggle deterministic mode off around unsupported operations.

The independent artifact helper has seven passing CPU controls against native CE and a stable logaddexp oracle, including first/second derivatives, confident wrong predictions, near ties, large common offsets, all-background/all-foreground targets, noncontiguous inputs and invalid inputs. Native strict-XPU operator checks remain a separate prerequisite.

## Minimal supervised integration, if validated

1. Archive and verify the current production/test sources before edits; preserve every failed experiment and its original manifests.
2. Add a named, explicit execution-policy field to `PMCRConfig`, defaulting to the legacy unrecorded-global-flags behavior. The new strict policy pins deterministic algorithms enabled, warn-only disabled, float32/float64 without autocast, and composite categorical CE.
3. Add the composite CE as an explicit loss implementation, preserving the native CE default and existing standalone APIs. Propagate the implementation through both full and ablation objectives; do not silently disable any auxiliary term.
4. Record strict execution policy in checkpoint/config/model-recipe metadata. Validate policy and current runtime flags **before restore mutation**. Legacy checkpoints without the new field remain legacy; strict checkpoints must not silently resume under the default profile.
5. Apply strict mode through a scoped entry-point context that restores the caller's prior enabled/warn-only flags. Direct controller use must explicitly satisfy the profile; it must not silently change process-global flags.
6. Add regression tests for legacy/default equivalence, CE value/gradient identity, policy validation, runtime-mode mismatch, missing/tampered checkpoint policy, restore-before-mutation, and context restoration on errors.
7. Repeat fresh native exact-start/midpoint/save-load/continuation replay under unchanged tolerances. A numerical pass is required before a pilot; another unsupported operator or strict mismatch stops that attempt without a flag sweep.

## Stage and coverage constraints

This proposal covers supervised GT loss only. SSL uses weighted categorical CE plus prototype-alignment CE; neither may be dropped or replaced by the unweighted formula. Its deterministic execution path requires its own source inspection, algebraic weighting/normalization controls and native validation before use.

The frozen evaluator has no CE computation but its forward execution mode must match and be recorded with the checkpoint's policy. Author-intended test-time adaptation remains unresolved and must not be invented.

Full CHAOS coverage is inventoried separately as 40 fold × organ × setting configurations and 25 split-compatible SSL dependencies. No failed checkpoint is deleted or repurposed, no held-out score selects a repair/endpoint, and no author email is sent.
