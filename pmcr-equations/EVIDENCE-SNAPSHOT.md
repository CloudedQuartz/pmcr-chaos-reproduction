# PCM mechanism evidence snapshot

This directory is a lightweight reference snapshot of the separate `pmcr-equations` workspace used by the reports in [`docs/`](../docs/). It contains source code, frozen plans, JSON run records, failure records, tests, the episode manifest, and the pinned upstream SSL-ALPNet source needed to inspect the investigation.

## Start here

- [`docs/pcm-research-agent-handoff.md`](../docs/pcm-research-agent-handoff.md): consolidated findings, data inventory, decisive comparisons, and next experiments.
- [`docs/pcm-short-mechanism-report.md`](../docs/pcm-short-mechanism-report.md): concise mechanism argument and empirical results.
- [`docs/pcm-mechanism-investigation.md`](../docs/pcm-mechanism-investigation.md): detailed evidence ledger, hashes, failures, and readback.
- [`docs/pmcr-reproduction-report.md`](../docs/pmcr-reproduction-report.md): equation critique and historical reproduction tracks.

## Included

- `equation_pmcr/`: local equation implementation.
- `tests/`: deterministic mechanism tests.
- `experiments/frozen-prototype-probe-v1/`: frozen-feature probe source and result.
- `experiments/nearest-centroid-aux-v1/`: auxiliary-loss source, plans, and JSON results, including the completed 400-update foreground-aware PCM comparison and 1,600-update foreground-CE durability comparison.
- `experiments/pcm-spectral-diagnostic-v1/`: SVD, attention, transport, encoder-step, late-start, and audit source/results.
- `experiments/paired-gt-v1/`: baseline training source, plans, and small run records.
- `experiments/staged-v1/episodes-gt-v2/manifest.json`: hashes and paths for the 1,000 archived training episodes.
- `upstream/ssl-alpnet/`: source archive at the pinned upstream commit.

## Deliberately omitted

The following remain local and are not added by this evidence branch:

- `.pt` model/optimizer/checkpoint files;
- episode `.npz` tensors and frozen affinity/prediction arrays;
- large telemetry case directories and step logs not needed to read the summarized results;
- the in-progress `support_coverage.py` experiment;
- downloaded paper PDFs and external datasets.

Consequently, these two report references are intentionally unavailable in this snapshot:

- `experiments/pcm-spectral-diagnostic-v1/result-v1.npz`
- `experiments/paired-gt-v1/runs/paired-v1/off/checkpoints/step-1000.pt`

The JSON records preserve their expected SHA-256 digests and provenance. Some records also contain local absolute paths from the original execution environment. The snapshot is for inspection and follow-up design, not a self-contained training bundle.

## Verification performed before publication

- Both 1,600-update durability records were read back: 1,600 successful optimizer steps each, matching episode/LR traces, identical starting state, and 25% auxiliary gradient matching on every FG-CE update.
- Fifty-three source hashes, the checkpoint/protocol/manifest hashes, and all 512 unique bound episode archive hashes were rechecked against the local workspace.
- Both durability endpoint checkpoint files were SHA-256 verified locally.
- The fixed 12-episode development cohort and all reported Dice contrasts were recomputed from saved per-slice counts.
- Local Markdown links were checked; only the two deliberately omitted artifacts above remain unresolved.

No new training or held-out patient-volume evaluation was performed for this publication.
