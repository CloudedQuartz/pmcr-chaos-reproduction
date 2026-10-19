# V3 native outcome: gates exercised, replay rejected

**Status: `stopped_failed_gate`; full reproduction incomplete.** Main-owned XPU job `bash-sljlw5q9` exited normally after 126.145 seconds. It performed eight baseline physical optimizer updates and no full-model optimizer update. Replay continuation failed, so neither matched pilot ran. All nine source/data/metadata/held-isolation/resource checks passed; finalization recorded no errors.

## Exact native BE investigation

The corrected concrete-device comparison allowed the original class-3 case to reach its actual native graph. All six full-arm training episodes and six baseline episodes completed their zero-update safeguards, including empty-gradient/state/RNG restoration audits, live native transport/residual, participating-head gradients, clip1 and actual SGD proposed-step guard.

The direct joint residual VJP used **actual forward A/R nodes**, not recomputed substitutions. It checked actual native node cotangents bitwise, exact connectivity masks, and the original gradient-additivity bounds for every participating parameter tensor and every original group. All six full-arm cases passed these checks.

Four expanded component-gradient decompositions passed. Two class-1 cases retained their original PCM-head additivity rejection but separately passed direct native residual-VJP adjudication. Their expanded results remain rejected and stored in full. The appropriate conclusion is that the native residual gradient is consistent with its joint chain rule while separately expanded backward calculations disagree within this execution—not an assertion that every upstream derivative was independently implemented or that roundoff is the only possible source of disagreement.

The original class-3 fingerprint `31c3384b...` had an expanded decomposition **pass on XPU** as well as passing direct VJP checks. Its native foreground directions exactly reproduced the earlier XPU values: CE/2 + Dice +8.4843492508, total -8,141,264. This conflict was logged under the explicitly authorized new policy; it did not trigger the old gate or silently pass that old workflow.

## Strict replay stop

Baseline replay performed four uninterrupted updates, then two fresh updates plus a real checkpoint/reload and two continuation updates. Immediate save/load equality passed. Final continuation failed at:

`model.encoder.backbone.layer3.7.bn1.bias: continuation tolerance mismatch`

Read-only CPU forensics of the saved checkpoints found:

- all endpoint Python/NumPy/CPU/XPU RNG, sampler RNG, scheduler, complete augmented-episode stream hash, protocol, recipe and initialization-source fields exactly equal;
- one of 644 model tensors failed the unchanged elementwise tolerance: the named BN bias, maximum absolute difference 1.466833055e-7 (one element); its whole-tensor relative L2 was 1.388274982e-7 and passed the separate 1e-6 L2 condition;
- **312 of 313 momentum tensors failed** the strict continuation conditions; the largest relative L2 difference was approximately 0.00471. Therefore this is not appropriately dismissed by looking only at the small parameter discrepancy or loosening a bias tolerance.

Crucially, reference and split streams differed **before checkpoint reload**. At step 2, their equal-input losses were 0.0215724930167 and 0.0215724911541, with gradient norms 0.594113057623 and 0.594112331042. Their complete augmented episode hashes matched at each of the four steps. This rules out attributing all divergence uniquely to serialization. It does not, by itself, prove which kernel or process state causes the discrepancy or exclude an additional restoration issue.

The source seeds all RNGs but does not enable deterministic algorithms. The actual live decoder includes bilinear 32→256 interpolation. XPU upstream evidence describes deterministic mode avoiding atomic bilinear backward in some cases; that motivates a targeted operator probe, not an already verified full-pipeline fix.

## Evidence and next dependency

- Native report: `experimental-clip1-pilot-v3/experimental_report.json`
- Three preserved real replay checkpoints under `replay-001-{a,b,resumed}/`
- Main-session independently executed CPU report: `diagnostic-replay-cpu-v1/replay_forensic_report.json`
- The delegated checkpoint investigation ended without a final response; its intermediate tool outputs were inspected, and the durable findings above were independently reproduced by the main CPU forensic script.

Next: isolate numerical reproducibility without altering model math, loosening replay tolerances or accessing held-out data. The failed workflow is closed; it will not automatically resume or advance. Any fresh deterministic execution experiment must state its resource contract and preserve these failures. No author email was sent.
