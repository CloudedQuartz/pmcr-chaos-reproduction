# paired-gt-v1: matched PCM-off / PCM-on GT pair — results

**Status:** exploratory. The PCM-off arm completed 1,000 updates. The PCM-on arm failed on episode index 25 after 25 updates. Offline telemetry observed only steps 0 and 20 and is `partial`. A later, separately authorized one-shot diagnostic replay (§8) executed one XPU forward from the post-failure checkpoint; it is supplemental evidence, not part of the passive review.

**Scope and method.** The review recorded in §§1–7 reads the existing frozen plans and run artifacts listed below. That review performs no training, no XPU execution, no model/weight/array decoding, no held-out evaluation, and no retry, resume, or repair. The only statement in §§1–7 about the contents of `failed-state.pt` is a delegated read-only CPU inspection and is attributed as such. Section 8 documents an already-completed, separately authorized diagnostic execution whose values are read from its own frozen plan and result artifact; that execution performed one forward pass and no training update. Preparing this update itself performed no training, no model/XPU/weight/episode-array access, no held-out evaluation, and no retry. No run artifact or frozen source was modified, and the diagnostic restored the loaded model rather than writing over it.

## 1. Design and chronology

The frozen plan (`frozen-plan-v3.json`) defines one matched pair, seed 1234, 1,000 requested updates, and checkpoints at steps `0, 20, 50, 100, 200, 400, 700, 1000`. Both arms share the frozen GT manifest and the first 1,000 manifest episodes in declared order, the same teacher/COCO initialization, batch size 1, SGD, and no CRR or Dice. `off` uses Eq. 15 `CE/C` only. `on` adds the explicit adapted L1-normalized PCM loss with coefficient `0.05711696582864091`.

Recorded chronology:

1. Frozen plan v3 was in place; its source and protocol hashes match the live sources.
2. Preflight ran on real training episode 54 (rank 1, zero adapted loss), consumed zero updates, and restored state.
3. The `off` arm completed 1,000 updates and saved all eight checkpoints.
4. The `on` arm failed on episode index 25 after 25 completed updates; only checkpoints 0 and 20 exist.
5. Telemetry ran after the arms, observed only steps 0 and 20, and stopped with summary `status: partial`; steps 50, 100, 200, 400, 700, and 1000 are absent for the on arm.

The failure record states `retry_performed: false` and `resume_supported: false`. The telemetry execution record states `retry: false`, `resume: false`, and `repair: false`. No retry, resume, or repair was performed.

## 2. Run outcomes

| Arm | Recorded status | Updates | Checkpoints | Last episode | Peak XPU allocator (allocated / reserved bytes) |
|---|---|---:|---|---:|---|
| `off` | `completed` | 1,000 | 0, 20, 50, 100, 200, 400, 700, 1000 (8) | 999 | 1,389,326,336 / 1,520,435,200 |
| `on` | `failed` | 25 | 0, 20 (2) | attempted 25 | 1,396,412,416 / 1,528,823,808 |

The `off` record has 1,000 forwards, losses, backwards, and optimizer steps. The `on` record has 26 forwards/episodes loaded, 25 losses/backwards/optimizer steps, and zero bank updates in both arms. The on-arm peak is about 1.30 GiB allocated / 1.42 GiB reserved, below the 4,294,967,296-byte guard; the failure is not an OOM/resource failure by the recorded guard and classification.

## 3. Failure at episode index 25

The on arm failed with:

```
ValueError: matched must have a positive absolute L1 mass
```

The failure record classifies it as `implementation`, an operational catch-all rather than a root-cause diagnosis. It occurred on episode index 25 during the 26th episode attempt, before the 26th optimizer step: 25 losses, backwards, and optimizer steps are recorded, and the failing attempt produced no 26th loss or update.

The adapted loss source (`experiments/adapted-pcm-v1/adapted_pcm_loss.py:46-100`, called from `experiments/paired-gt-v1/training.py:512`) first rejects non-finite 2-D operands, then computes each operand's absolute L1 mass, requires that mass finite, and rejects `mass <= 0`. The raised message names `matched`. An absolute sum cannot be negative, so the recorded condition is a zero computed mass. The next operation would divide by that mass, so the normalized loss is mathematically undefined at that point. There is no epsilon, clamp, fallback, or repair in this path.

The precision-policy record shows `accepted: true`, plan mass `1.00000000555349`, and maximum cast-back L1 `2.6815138165492414e-8` at tolerance `0.001`. That is numerical interface completion, not a claim of mathematical exactness. These artifacts do not identify the upstream source of the zero mass; no upstream cause is asserted. A separate supplemental diagnostic (§8) later re-observed the same zero mass and exception from the post-failure checkpoint, but that checkpoint postdates the failing forward, so it does not identify the upstream cause either.

**Delegated payload inspection (not repeated here).** A read-only CPU inspection of `on/failed-state.pt` found it contains 25 optimizer updates and BN buffers already changed by the failing 26th forward, so it is not a clean pre-forward snapshot. All stored parameters and BN buffers inspected were finite. The failing activations are missing, so that inspection cannot diagnose the mechanism. No cause is inferred from it.

## 4. Preflight

`runs/preflight-rank1-v1/preflight.json` records episode 54, expected and observed rank 1, one latent foreground pixel, adapted loss exactly `0.0`, segmentation `1.0088671445846558`, total `1.0088671445846558`, zero optimizer and bank updates, and completed state restoration (model state, buffers, RNG, gradients, and training modes). The preflight used dual autograd and a detached CPU snapshot, so its memory peak is not claimed equivalent to a training step.

This was one earlier episode and one zero-update check. It does not imply that all episodes, including episode 25, have positive operand mass.

## 5. Telemetry at steps 0 and 20

Telemetry used six fixed training-only episodes (`0, 1, 2, 4, 7, 8`) and paired the off/on checkpoints at steps 0 and 20. It is one seed, six repeated measures, not independent trials. Agreement is the adapted agreement loss; Dice is eval-mode foreground hard Dice.

| Step | Mean agreement off | Mean agreement on | On−off | Episodes with lower on agreement | Mean Dice off | Mean Dice on | On−off |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0559721785 | 0.0559721785 | 0.0000000000 | 0 of 6 (6 tied) | 0.5916590006 | 0.5916590006 | 0.0000000000 |
| 20 | 0.0623359988 | 0.0452672010 | −0.0170687977 | 6 of 6 | 0.6413195838 | 0.6396052307 | −0.0017143531 (−0.171435 pp) |

At step 20 the per-episode agreement differences are all negative. The per-episode Dice differences are positive in three episodes and negative in three, so the mean Dice difference of about −0.17 pp is not a uniform direction.

The step-0 equality is consistent with the telemetry head-identity check: both arms start from the same initial PCM head hash `8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b`. At step 20 the off arm uses the frozen-untrained factory PCM head, while the on arm uses the learned checkpoint PCM head (on head changed versus initial; off head did not). A lower on agreement loss may therefore reflect head learning, not an encoder improvement; this is not an isolated encoder effect and supports no causal claim.

## 6. Hypothesis status and limits

The predeclared criterion is a sign-only exploratory pattern requiring two strictly adjacent, completely observed timeline entries with on-minus-off mean adapted agreement loss below zero, followed at a later planned entry by on-minus-off mean eval-mode Dice above zero.

The telemetry record is `criterion: null`, `criterion_met: null`, `evaluability: partial`, `undecidable: true`, with no matched window. No positive window was observed, but the timeline is incomplete: the remaining planned steps (50, 100, 200, 400, 700, 1000) are absent for the on arm, and missing entries could hide a pattern. The hypothesis is therefore neither rejected nor supported.

Only checkpoint steps 0 and 20 are paired. The off arm's 1,000-update endpoint has no on counterpart, and there is no matched checkpoint at the on arm's 25-update stop. The first 25 training-step logs are paired, but the off 1,000 result cannot be compared with on 20/25 as a matched endpoint.

No held-out data, checkpoint selection, promotion, ranking, or user-facing inference was used. The telemetry summary records `heldout_data: false`, `evaluation_started: false`, and all `no_auto_selection` fields false. This run does not alter the historical four-organ cohort or the earlier CE/C controls; they remain separate tracks and are not pooled here.

## 7. Integrity and hashes

Hashes were recomputed from live bytes and canonical JSON during this review. All 1,000 episode archive bytes were rehashed with no mismatch; the manifest raw/canonical hashes, archive mapping digest, and order digest match; the 30-file training source manifest and 33-file telemetry source manifest match; plan and protocol canonical hashes match; teacher/COCO bytes, every checkpoint against its recorded checkpoint hash, and the step 0/20 sidecars against the telemetry-recorded sidecar hashes match. The teacher-state and initial-PCM-head digests are model-state digests: they were cross-checked for consistency across the plan, preflight, recipes, sidecars, and telemetry records, but were not recomputed from model payloads because this review did not decode weights.

| Item | Hash scope | SHA-256 |
|---|---|---|
| Training source manifest | Canonical JSON map of 30 source paths to file-byte SHA-256 | `7f23151e42ab1d02d68a920899028713a759dd421c763792038a7b6630c4b37e` |
| Telemetry source manifest | Canonical JSON map of 33 source paths to file-byte SHA-256 | `bc0d11d4f8606e3ba48eb1524268e74f6233c6e0ebe0d516d33b5144527b93d0` |
| Frozen plan v3 | Canonical JSON excluding its own `plan_sha256` | `696d179f9042b0f2249a6a45d8e5d0c5e261fd1cc85f4e81c14fbc3d7e270c57` |
| Telemetry plan v1 | Canonical JSON excluding its own `plan_sha256` | `07f830a2f98799f8d835f2045ce7c28e531535607b487b5936d69cfc014a1e99` |
| Frozen plan v3 file / telemetry plan v1 file | File bytes | `7a3a12fc8593e56948853dcffb25a8edddb5dda89f4c6d50152aa5cd0533555c` / `4ca3606051d5baa5dd2b973c1028c10b17cc42413d9da15afdfeccd768706785` |
| Training protocol | Canonical JSON | `8272738ccfb8e2c6cfb38b66b625ff2a5d24d8f9fdf975b3c1461e1a3c639862` |
| Telemetry protocol | Canonical JSON | `0a2f09a2152c7c44c25d2099c58ff18733bcdf4ad25190169346cd2ec0f9a28c` |
| GT manifest | Raw file bytes / canonical JSON | `cd10d4817c664a9dd840f08cbfb86011b3fc277885523d1e7fde20852842ab3c` / `6a6d7a4161c50e7c2b016286cfff07f4c5bd7e3e0e6f3f9fac56d4fe3a140f09` |
| Episode archive mapping | Canonical list of 1,000 `{index,path,sha256,bytes}` records | `1d4edd64dfec37b4d8582bdfcdb48305dbe2f880355e6a107b50d2dfcfca9b46` |
| Episode order | Canonical list of 1,000 manifest paths | `5d3195adec606aecc43f0212da87a6f1de3988f71f3db923cca52679f9472c3d` |
| Teacher checkpoint | File bytes / `state_dict_sha256(export_upstream_state())` | `27a2e6c5b00d70828ebca6cc026c2dcb298e2b2943fc4d78dca4de815bd96b28` / `4fc9e9c0d85fa2333e65a7c320e760edf558a3f94cb5640b9c4fd9d214cff5f8` |
| COCO weights | File bytes | `586e9e4e203fcbf17e1ad45533d8d33ab133fc762bf03101c5dd743995c08c0d` |
| Initial PCM head | Sorted PCM named parameters | `8931d0d77b0735127bbd1d3f268dd82f1339ab3731143a1f295cad44155aa81b` |
| Telemetry episode metadata | Canonical list of six episode records | `7e02e6351437cc16f8153ea55e973142acfae3e7cf0ef1d991e9ecda5c061ef5` |
| Off summary | File bytes | `4f01cd952a3ca2b2d0d00a9c4c7b25e14678410c1850392708bdff1b1e4c6fc4` |
| On failure record | File bytes | `4af3dea218bb1c9ea132f2336d7dec07d7a432c39138c280cb2388ed9194964c` |
| On failed-state record | File bytes | `235036a7fabd24360607883d715d2e8d87cec6add4a02c0486068d9e864847cd` |
| On failed-state payload | File bytes | `60c646f55f46229a2d0c34da11c147305998f8f6c649c05629854aa3e945cfe9` |
| Off step 0 / step 20 checkpoint | File bytes | `1c77d904cdaadb5254f612dd070c2f9de733b4b1e0d1d0c885200618ec39b8d4` / `27eb14e72c6fcdbe6f2288411ce7520e17c19d3ec0755be6ab56b9940467c9d2` |
| On step 0 / step 20 checkpoint | File bytes | `138651cc74c9019fc6c5b151c58f360b788f1887e47fb797efc0053b2ec02417` / `3c35180dab48b54be962272d18d5b2a5274c5c8bfb95cae44df530a68b8086a6` |
| Off step 0 / step 20 sidecar | File bytes | `457bf1cd3569ff307ea7045656d35ff8b0a1d0009a32de567f76d52fb0e89a9b` / `3647896e3abd8d4959a9b99655db460f47a74a3da244ada6d3e741964b714dd0` |
| On step 0 / step 20 sidecar | File bytes | `7f135cbd8c2620ae983c379f3219e020dcc0bd0177450834148c8b2cd4c773be` / `1a09d1d73f0187c10441bd2b1d7bcb369e4e63a800e21976579968529c2edaae` |
| Telemetry summary | File bytes | `968d689cf33f20b3cc1205f4b435ce36a8b7b038fddb1132bedaac85eb67a9c5` |
| Telemetry source integrity / execution safety | File bytes | `bebea7f7a572c445d69d05f6092e3ae884f8a1950ad159af1df6449b0015e1c2` / `f99c7dfc68329ca63ec55175d1d943db84b341fa2fe0907d66fa50389c36770f` |
| Preflight record / preflight safety | File bytes | `a1dc6fea353d0ceb8a2d4573b92a2ba9bb2ca06a2eaa7106fc94f98d3abf2418` / `5d74d5172c6b1286f7c47d4aec371e81b35cc4b47ea78600dc703c16f8a3e894` |

The source-integrity records for preflight and both arms report the same training source hash before and after (`7f23151e...`), with `sources_unchanged: true` and `upstream_unchanged: true`.

**Terminal gate caveat.** Process/terminal status is not independently checked by telemetry. `arm_gate.py` is a supplemental operator gate and states explicitly that it cannot prove process exit from disk state and does not inspect processes; its process-exit record is an operator attestation. The operator reports exit code 1 for the telemetry run, but `summary.json` contains no exit-code field. This is not independent process verification.

## 8. Supplemental one-shot diagnostic replay (executed)

**What ran.** After the passive review in §§1–7, a separately authorized diagnostic executed one XPU float32 forward pass from the `on` arm's post-failure checkpoint (step 25). It is diagnostic-only: 1 forward completed, 0 backwards, 0 bank updates, 0 optimizer steps, and 1 adapted-loss re-evaluation; no optimizer or scheduler was constructed. It ran in training mode with gradients enabled, installed nine projection hooks plus a root forward pre-hook and removed them without error; it used the frozen training sources without modification. Its frozen plan is `diagnostic-replay-v1/frozen-diagnostic-plan-v2.json`; its result is `diagnostic-replay-v1/diagnostic-result-v1.json`, which records `status: completed` with one attempt.

**The starting point is not exact.** `failed-state.pt` was written after the failing 26th forward and already carries that forward's BN buffers, so this is not an exact pre-failure replay; the result records `not_exact_prefailure_replay: true`. Parameters were unchanged by the diagnostic forward (parameter digest `01ab14c857a4c9fd402a3b868e321ea9d78a3c859d89ffd54a1e28de3646c6b1` before and after), but BN buffers changed (model-state digest `2fb32737efb908449f398b16dbad71fc186a661e1eca64b864cec930a834ef63` after the forward versus `46b3daed3ccaedf616e1dea61ae8a082e57b1f6b65c37b89e61b761fc1eed849` before). The state was then restored: model state, BN buffers, RNG (digest `fbe0747f182ff1e9168b6dabcff6122e5e067a51519031a53932fc8aa9b3375f` identical before, after forward, and after restore), gradients (0 of 342 non-`None`), and training modes. Nothing was written over the loaded checkpoint; the failed-state payload hash remains `60c646f55f46229a2d0c34da11c147305998f8f6c649c05629854aa3e945cfe9` and the episode hash remains `38f5dea63b3c59710377c5f1f18001ae3a3fd59132a55fcf548f81fbc36a9681`.

**Observation.** The adapted-loss re-evaluation raised `ValueError: matched must have a positive absolute L1 mass`, the same type and message as the original failure; the forward itself completed. The `matched = mb * transport_loss` operand had 256 entries, all exactly zero, and `mb` had 256/256 exactly zero entries. The loss-side transport plan had no zero entries (minimum `2.3154794748236895e-10`), and its absolute L1 mass was `1.00000000555349` when summed in CPU64 versus `0.9999999403953552` in native float32. Native and CPU64 matched masses were both exactly `0.0`. The original and replayed precision-policy metadata are identical, but this comparison is descriptive only: floating transport metrics need not be bitwise identical, and the checkpoint's BN state is post-forward. CPU64 summation here reads already-float32 values; it is not proof of exact arithmetic.

**Raw Eq. 9 and the training gate.** The captured raw Eq. 9 reduction (`pcm_output['loss_be']`) was finite float32 on `xpu:0` with value `3162206.75`. From the frozen training-source order, and assuming the preceding training checks succeed, a finite raw Eq. 9 would let `training.combined_loss` proceed to the adapted objective; the artifact labels this an inference from source order (`training_executed: false`, `preceding_training_checks_assumed_satisfied: true`), not an executed training step.

**Post-hoc attention reconstruction.** Detached CPU copies of the nine projection outputs captured by hooks during the forward were used to reconstruct attention afterward on CPU. In the joint stage (1024 weights), every reconstructed score was negative (maximum `-0.4269990026950836`), 512/1024 sigmoid weights were exactly zero, and 768/1024 were at or below the `1e-6` saturation threshold. This is a post-hoc CPU reconstruction, not a live attention capture. The diagnostic did not capture the per-half attention output and does not establish a causal link between saturation and the zero mass, so the saturation account remains a hypothesis, not a proven mechanism.

**Resources and integrity.** The diagnostic guard's own peak samples were `1,183,349,248` bytes allocated and `1,191,182,336` bytes reserved, below the configured `4,294,967,296`-byte per-process guard threshold; the artifact notes these are per-process allocator peaks, not a shared-device cap. (They are distinct from the `on` training run's peak in §2.) The training source manifest was unchanged before and after the diagnostic (`7f23151e42ab1d02d68a920899028713a759dd421c763792038a7b6630c4b37e`, `sources_unchanged: true`), and the checkpoint and episode bytes were unchanged.

| Diagnostic artifact | Hash scope | SHA-256 |
|---|---|---|
| Frozen diagnostic plan v2 | Canonical JSON excluding its own `plan_sha256` | `3aebe57ba97b90cffd7c6d26a9c907adc6b866630297f5e0c232bb77eff61032` |
| Frozen diagnostic plan v2 | File bytes | `b17a81ca7c7223a421619d09b21841a92f616cdc77473f4ea5bd6408dcb6b3b8` |
| `diagnostic_replay.py` | File bytes | `637dec032bd4646b2e7d7d2784d9f27d2bf3b6afe38f0c9eb07c41a16334350f` |
| `diagnostic-result-v1.json` | File bytes (44,996 bytes) | `c3c6f08a8bd89df23454f01144d3da85be9621a11d95f7d04dea52a312cec118` |

The plan canonical hash was recomputed with the project's canonical JSON rule (sorted keys, compact separators, excluding `plan_sha256`), and the result-file hash was recomputed from raw bytes. The result's `plan` block records the same canonical plan and diagnostic-source hashes, and `source.matches_plan` is true. The result record carries no self-hash.

**Checks and limits.** The operator's execution report records 572 CPU tests, and the independent reviewer's report records 53 focused CPU checks; neither count is independently verified here (no test logs were inspected), and neither suite was re-run for this write-up. They are CPU-only and do not validate XPU arithmetic or the diagnostic's numerical interpretation mathematically. The diagnostic used no held-out data, no checkpoint selection, and no retry, resume, repair, or fallback, and it read episode 25 only. It is one zero-update forward from a post-failure checkpoint: it re-observes the same zero mass and exception but does not establish the original causal mechanism, and it is not evidence for a working PCM method.

## 9. Bottom line

The PCM-off control completed 1,000 updates. The PCM-on arm did not: it failed at episode index 25 in the adapted loss's absolute-L1 normalization, after 25 updates and before the 26th optimizer step. The only paired telemetry points are steps 0 and 20; the exploratory hypothesis is undecidable because the later timeline is absent. The off 1,000-update result is not a matched comparison for on 20/25. The supplemental one-shot diagnostic (§8) re-observed the zero matched mass and the same exception, but it began from a checkpoint written after the failing BN forward and is not an exact replay; it does not establish the original causal mechanism.

Nothing here invalidates the Eq. 9 counterexample or the Eq. 9 claims in the main report. The adapted loss is explicitly not Eq. 9, and the failure is at its normalization gate. No upstream cause is established; the post-hoc attention-saturation account is a hypothesis, not a demonstrated mechanism.

No method tested here beyond the completed PCM-off control is currently demonstrated to work, and no PCM method is demonstrated; the control is not evidence for PCM. The reported CPU test counts (572, and 53 focused checks by the independent review) are CPU-only and do not validate XPU arithmetic mathematically. This report makes no recommendation about whether or how to adapt the method in future work.
