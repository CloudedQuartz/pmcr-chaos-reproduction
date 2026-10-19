# Opt-in strict SSL execution

## Evidence and boundary

The weighted query CE / ignored-label alignment CE candidate passed 12 mathematical CPU tests, three additional probe-harness controls, and native strict-XPU validation (four forwards/four `autograd.grad` calls, zero optimizer updates). Native gradient relative L2 errors against the independent actual-input float64 oracle were `7.195665624052523e-08` (weighted query) and `6.828222877884753e-08` (ignored alignment); both repeats were bitwise exact. This permits explicit integration, not an SSL replay or learning claim.

Pre-integration source archive: `source-before.tar.gz`, SHA-256 `5d0a3149747857f50dd5a7247361cd12a5ab7586f2c66d8b3d3903a393be5cfb` (81 files). The completed GT pilot and every earlier failure remain preserved.

## Locked implementation contract

- Separate SSL policy `strict-deterministic-ssl-weighted-ignore-ce-v1`; preserve `legacy-unrecorded-flags-v1` and all existing defaults. Do not extend the GT policy enum or change GT objectives.
- New `ssl_execution.py` owns SSL policy/CE metadata, validation and the verified weighted/ignored helper. Reuse the existing scoped strict flag context and runtime flag/autocast guard; do not duplicate flag management. Copy the verified operator and input validators exactly, with an AST-binding regression.
- Keep query weights `(0.05, 1.0)` and selected-target-weight denominator. Alignment keeps ignore index 255, valid-target denominator and the existing outer `/shots` once. No Dice, clipping, alternative objective, normalization or pseudo-label semantic memory is introduced during SSL.
- Route differentiable query CE, alignment CE **and logging query CE** through the selected implementation. Keep model/factory positional interfaces; a nonparameter model CE-implementation attribute defaults to native and is explicitly configured for strict controllers/evaluation. Strict model forwards verify runtime flags and actual device before executing.
- Strict direct controllers verify rather than switch global flags. `train` and CLI evaluation own scoped contexts; restore previous deterministic/warn-only settings on success and failure. Reject autocast and parameters other than float32/float64. Strict loss-function injection is unsupported rather than silently changing the declared objective.
- Preserve the existing SSL format and legacy payload shape. Strict checkpoints additionally record coherent configuration/top-level/model-recipe execution identity and complete `StepLR.state_dict()`. Validate all identity and scheduler/optimizer schema, progress, rates and reference SGD policy **before** loading model/optimizer/scheduler/RNG. New code must reject strict/legacy mixing and partial-marker downgrades. Older archived readers are not promised support for the new policy.
- For strict restoration, load the validated whole scheduler state, not only `last_epoch`. Keep the legacy restoration path unchanged. Runtime checks precede source initialization, RNG reseeding/sampling, loop step advancement, payload construction and restore mutation. Transient gradient cleanup belongs at the strict save boundary, not in the payload observer.
- Expose the policy on SSL `train`/`benchmark`, independently of GT `fit`. Evaluation infers and validates the recorded SSL policy; direct loaders require its context and retain an actual-device forward guard. No test-time adaptation or author-specific staging is invented.

## Verification before real SSL training

1. Legacy full CPU suite plus strict metadata/tamper/downgrade/no-mutation/context/precision tests.
2. Exercise actual SSL forward, weighted objective, alignment and logging with native CE patched to raise; prove coefficients and ignored gradients unchanged.
3. Test whole-scheduler immediate roundtrip, continuation and every rejected schema/rate/progress mutation.
4. Fresh bounded native SSL replay (eight physical updates, original tolerances, exact initialization and immediate reload, pre-save trajectory check, full optimizer/scheduler/global+controller RNG and augmented-input identity). Preregister its independent verification budget; no automatic full-study launch from an incomplete or interrupted job.

Full coverage still has two independently verified Setting-2 data-pool blockers under the current cross-patient training sampler (folds 2 and 4, held-out liver). This execution integration does not relax that sampling policy or claim all 40 configurations are complete.
