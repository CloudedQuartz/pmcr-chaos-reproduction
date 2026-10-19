# Detailed diagnosis and correction record

## Status

The training recipe is **not certified fixed** and the full reproduction is incomplete. One concrete diagnostic defect has been repaired and verified. The implemented raw PCM objective's dominant adverse gradient contribution has now been measured on the actual failed training episode under matched CPU conditions. No optimizer updates or additional GPU runs occurred during this investigation.

The earlier native XPU experiment remains closed with `stopped_failed_gate`. None of the later CPU probes retrospectively passes it.

## 1. Exact failure reconstructed

Original fixed failed case: class 3, fingerprint `31c3384b01ae5a6ca15d5ac443a2e1fe42e46d0509aaf3697eb83557db7033dd`.

The original native XPU gate recorded foreground-margin directional derivatives +8.484349 for CE/2 + Dice and -8,141,264 for the total objective. It deliberately stopped before clipping/proposed-step evaluation on this case, with zero attempted SGD updates. A laptop interruption is not the recorded cause.

The first explicit CPU parity attempt matched the complete experimental initial state (including all three V multipliers) and all six frozen episode tensors. After one forward and zero updates, it stopped on a **different diagnostic check**: PCM-head gradient additivity. Its 48.19-second abort report and restored CPU RNG state are preserved in `../diagnostic-failed-case-cpu-parity-v1/`.

## 2. Concrete defect found and fixed

`diagnose_be.decomposition_summary` constructed a detailed scalar/gradient/cancellation report, scanned it for tensors and nonfinite values, then discarded access to it when raising a generic additivity error.

Diagnostic version 2 replaces that final generic error with `DecompositionAdditivityError(RuntimeError)`, preserving:

- the computed plain report;
- the sorted failing-check paths;
- the exact original message and RuntimeError compatibility;
- the original thresholds, arithmetic, rejection and successful return.

No model loss, normalization, gradient boundary or optimizer changed. All 58 pre-change source files were archived and verified before editing. The historical source manifest and failed results are unchanged; a separate v2 source manifest records the one changed original module and one new regression-test file. The new tests compare the entire function AST against the archived baseline except the raise statement, and check that the numerical constants are unchanged.

Verification: **426 full CPU tests passed**, including five reporting tests; fresh Pyright reported zero errors on the five checked source/test/diagnostic paths. Review `387048c3` approved the scoped change by inspection; its independent test attempt used an unsuitable environment, so the executed test evidence is the main session's pinned-environment run.

## 3. Reference-energy identity verified

For raw affinity `W = Q.T @ S = U diag(sigma) Vh`, production projections are `Ps = Vh_k @ S.T` and `Pq = U_k.T @ Q.T`. Therefore:

`R = Ps @ Pq.T = diag(sigma[:k])`

up to SVD floating-point error. The reference-energy contribution `0.5*||R||²` is the leading affinity spectral energy. Under common feature scaling by c, this energy scales as c^4 and its feature gradient as c^3.

Tiny independent float64 oracles, the actual production float32-SVD helper, finite differences, analytic gradients and actual tiny raw-pipeline component gradients were checked. The saved equation-contract report contains **40 passing checks**. Detaching the SVD bases does not remove the reference-energy derivative: for this term its gradient agrees with differentiating the top-k squared singular values at the tested separated spectrum. This rules out a simple “restore SVD backward and the reference gradient disappears” explanation. It says nothing equivalent about every cross/attention/transport derivative.

Evidence: `../diagnostic-equation-contract-v1/equation-contract-report.json`.

## 4. Failed-case CPU attribution recovered

A fresh reporting-only forensic version reused the unchanged model, source initialization, frozen input case and rejection thresholds. It retained the new exception payload while preserving the native rejection. It used one CPU forward, zero updates, 35.37 seconds, and restored CPU RNG state; source and prior-result checks passed.

Measured weighted-BE foreground directional contributions:

| Component | Directional derivative |
|---|---:|
| Reference energy | -7,882,770 |
| Cross term | -284,625.1875 |
| Coupled energy | +26,159.546875 |
| Native weighted BE | -8,141,215 |

The reference-energy contribution is **96.8255% of the adverse native BE direction**. This is now an attribution on the failed class-3 case, not an extrapolation from the earlier passing class-4 case.

Important validation boundary:

- Encoder gradient additivity passed: relative error 1.4138e-6.
- Global gradient, scalar and foreground/background directional additivity passed.
- PCM-head gradient additivity remained **rejected**: L2 error 233.7697 versus allowed 221.1667; relative error 1.05698e-4. No threshold was loosened.
- Thus the supported conclusion is encoder-local/directional attribution, **not a fully validated decomposition or a passed experiment**.

CPU and XPU are distinct evidence: CPU weighted BE was 849,954.375, versus 849,957.625 in the original XPU report. No cross-backend exactness or XPU causal replay is claimed.

Evidence: `../diagnostic-failed-case-cpu-forensic-v2/forensic_report.json`.

## 5. What the numerical check does and does not prove

A deterministic synthetic float32 matrix example of the same squared-residual expansion produced gradient L2 reconstruction error 4.46237e-5, exceeding the unchanged 1.00894e-5 bound, even though the mathematical expressions are identical. Repeating those values in float64 reduced the error to 7.38789e-14 and passed. Summing the already-rounded float32 component gradients in float64 did not remove the discrepancy.

This establishes that separately differentiated float32 expansions can fail this check without a model algebra bug. It **does not prove** that roundoff is the entire cause of the actual-case head error. The actual rejection remains recorded.

Evidence: `synthetic_cancellation.json`, reproducible through `check_cancellation.py`.

## 6. Corrected interpretation of the foreground gate

The gate is a predeclared conservative policy, not a theorem that every useful optimization step must satisfy. A verified two-variable strongly convex counterexample initially reverses the foreground-like margin under total descent, yet its exact minimum improves total loss, segmentation loss and margin. The equation-contract report saves this counterexample.

Therefore the original gate establishes a local objective conflict and a stop under the approved plan—not observed training divergence, inevitable collapse or a defect in the published paper. Positive gradient clipping cannot change a raw direction, but actual momentum/decay trajectories were not exercised.

## 7. Single reference-boundary hypothesis

One further CPU-only diagnostic is preregistered: reuse the same case and forward, and change **only** the differentiation boundary to `R.detach()` in an observational scalar. Forward values must remain bitwise equal; actual native-value comparison and decomposition thresholds remain unchanged. The native rejection remains authoritative regardless of the counterfactual outcome. This is not an adopted production correction or an author-equivalence claim.

The single counterfactual completed its observations in 73.51 seconds using one CPU forward and zero optimizer updates. Its fresh artifacts are under `../diagnostic-reference-boundary-cpu-v1/`.

| Objective direction on the same graph | Foreground-margin derivative |
|---|---:|
| CE/2 + Dice | +8.4844045639 |
| Native total | -8,141,203 |
| Total with reference value detached | -357,139.65625 |

Native and detached-reference reconstructed weighted BE values were bitwise equal at 849,954.375. The constant-reference component's gradient was verified exactly zero. The local reversal **remained**, so detaching the reference is **falsified as a sufficient local remedy** on this case and was not adopted. Detachment removes both reference-energy derivatives and reference-side cross-term derivatives, not merely the reference-energy term.

The counterfactual decomposition also remained rejected under unchanged global/encoder/PCM-head gradient-additivity checks; the original native PCM-head rejection was preserved. No rejection was relabeled as a numerical pass. Private/global restoration, exact initialization and protected prior-artifact checks were recorded. The process exit remained nonzero because the original native additivity exception was rethrown after observation.

No frozen-T comparison, further differentiation-boundary candidate, seed/initializer/normalizer sweep or optimizer step follows automatically.

## 8. Reproduction sequence and outstanding decisions

1. Preserve original/raw/processed data, license/provenance, baseline, factorial, interrupted jobs and failed probes. **Done for this investigation.**
2. Verify exact architecture, input/feature shape, declared source weights and initial heads. **Architecture contract and tested initial-state parity verified; author-identical feature tap/init not established.**
3. Verify paper equations against executable loss and derivatives with independent oracles. **Raw algebra/selected gradients verified; historical cosine departures and paper entropy inconsistency remain disclosed.**
4. Identify the conflicting implemented gradient path on the fixed failed training case. **Dominant reference-energy path measured on CPU, with the head-check qualification above.**
5. Test the one reference-boundary hypothesis without training. **Done as a single CPU observation; it did not remove the reversal and was not adopted.**
6. Resolve a faithful correction versus an explicitly experimental method change. **Unresolved.** Paper silence is not proof that a target or transport should be detached, and the tested detachment failed its local-remedy hypothesis. The existing foreground gate is not a paper requirement; changing that preregistered stop policy or starting another GPU pilot requires an explicit new experimental contract. Neither the observed local conflict nor the failed detachment establishes inevitable training divergence.
7. Only after a justified recipe and newly appropriate safety contract are established, perform native finite-gradient/state guards and real checkpoint/optimizer/BN/bank/RNG continuation replay. **Not performed for a repaired recipe.**
8. Run fresh matched fixed-budget baseline/full-model pilots without held-out selection. **Blocked; the earlier approved gated pilot did not run.**
9. Apply the declared endpoint recipe across required organs/folds/settings and corresponding-support volume evaluation. Resolve the paper's test-time fine-tuning wording rather than inventing an author-equivalent schedule. **Full benchmark incomplete; new compute scope is not silently inferred from the old 216-update cap.**

No repaired-method learning result or published-score reproduction is claimed. The author query remains unsent.
