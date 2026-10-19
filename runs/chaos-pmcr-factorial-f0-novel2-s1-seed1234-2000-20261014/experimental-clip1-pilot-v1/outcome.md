# Experimental clip1 outcome: stopped at foreground-direction gate

The approved single-use native XPU workflow executed and stopped as specified. **This is a failed scientific gate, not successful training.** Process exit code 0 means the runner handled the gate correctly.

## Observed result

- Recipe: `experimental-raw-cos-marginal-fanin-clip1-v1`.
- Status: `stopped_failed_gate`; elapsed time 43.328889647 seconds.
- Physical optimizer calls: **0 attempted, 0 completed**.
- Baseline `001`: all six fixed training-only preflight episodes passed.
- Full `111`: first episode (class 4) passed; second episode (class 3, left kidney) failed. No later episodes were evaluated.
- Failure: `total loss reverses positive segmentation foreground direction`.
- Failed episode fingerprint: `31c3384b01ae5a6ca15d5ac443a2e1fe42e46d0509aaf3697eb83557db7033dd`.

The failed episode's foreground directional derivatives were:

| Hypothetical negative-gradient direction | Foreground logit-margin derivative |
|---|---:|
| CE/2 + global Dice | +8.484349250793457 |
| CE/2 + 0.5 BE + global Dice | -8,141,264 |

The margin is mean foreground-logit minus background-logit on GT foreground pixels. The recorded quantity is `-dot(gradient(margin), gradient(loss))` over active model parameters. Positive means a local margin increase under the corresponding negative data-gradient direction. The class-to-bank mapping is `class_id - 1`. Source inspection confirmed the same loss weights and sign convention used in the gate.

Losses on the failed episode: CE/2 = 0.00822177343070507; Dice loss = 0.01351010799407959; unweighted BE = 1,699,915.25; float32 total = 849,957.625. This is local implemented-gradient evidence on a training episode, not a finite-step trajectory, generalization result, or proof of a defect in the published method.

Positive scalar global-norm clipping cannot change the negative data-gradient direction's sign. The failed episode stopped **before** gradient clipping and proposed-SGD preview; neither check is claimed to have run for that episode. Momentum/decay trajectories were not tested.

## Earlier full-model episode

On the first full-model episode, the raw total-gradient norm was 29,564,131.3166; clipping factor was 3.3824771961e-8 and measured applied norm 0.9999998971. Its guards passed without an optimizer step. The segmentation-only foreground derivative was already negative (-1.4684659243), so the conditional nonreversal gate did not require a positive segmentation direction there; total derivative was +523,128,096.

Its BE decomposition passed scalar, gradient and directional additivity checks. The reference component's signed projection fraction onto the native BE gradient was 0.9952409277, with cosine 0.9956008841. **That decomposition belongs to the first, passing class-4 episode, not the failed class-3 episode.** No extra decomposition was run after failure.

## What did not run

Real-model four-versus-two-plus-resume replay and both 100-update pilots were skipped as required. Their report dictionaries are empty; no experimental checkpoints exist. Thus native checkpoint-continuation fidelity and learning remain unverified. No held-query evaluation, selection, additional variant, retry, or author email was performed.

## Integrity and evidence

All nine final integrity checks passed, covering implementation/approval metadata, SSL source, dataset manifest, training NPZ bytes, episode tensors, no held reads, and update/artifact caps. All five failed-episode restoration checks passed. Training byte fingerprints establish before/after stability only; the historical manifest has no payload checksums proving pristine historical provenance. The 1800-second limit uses cooperative operation-boundary checks, not kernel preemption.

- `experimental_report.json`: SHA256 `d1be3261c076c78bdb1a67f314346eb6e58910e36734ef8a3fec65683dd4d48b`.
- Frozen `source-after.json`: SHA256 `6c72751fe947b3b42105a3677caebfa067107311be74ad3165781f48bb3204a0` (58 source entries).
- The completion notification named `/tmp/pi-bg-tasks/bash-d5nnzeph.log`; the read-only investigator subsequently found that temporary log absent. The durable saved JSON, not an available log file, is the evidence for the detailed results above.
- Before this outcome note, the complete experiment directory occupied 352,406 bytes.
- Prelaunch CPU regression: 421 tests passed; fresh Pyright: zero errors. These checks do not establish scientific suitability.

The frozen source snapshot, README, code, failed attempts and data remain unchanged. This new note records the outcome without altering their pins. The clipping-only intervention did not satisfy its predefined direction gate. The approved workflow is stopped: the gate must not be bypassed and no objective/normalization/initialization/clipping variant follows automatically. Strict paper recovery remains unresolved; the author clarification draft remains unsent.
