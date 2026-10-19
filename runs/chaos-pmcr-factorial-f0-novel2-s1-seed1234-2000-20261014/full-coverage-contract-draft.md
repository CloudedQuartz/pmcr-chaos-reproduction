# Remaining CHAOS reproduction coverage — source-grounded draft

This is a coverage inventory, not a declaration of completion, an automatic training queue, or authorization to change model mathematics. The current native gate/replay/pilot must finish successfully before a training recipe is considered numerically exercised. No held-out score may choose a recipe, endpoint or checkpoint.

## Target and authoritative evidence

The requested dataset scope is real CHAOS T2SPIR abdominal MRI, not all four datasets in the paper. Full abdominal-MRI coverage comprises five patient folds, each of the four held-out organs, and Settings 1 and 2: **40 fold × organ × setting configurations** at the primary one-way/one-shot setting. Architecture remains full ResNet101/OS8/C256, PCM S16/H1 and full CRR. Training budget may be reduced; folds/organs/evaluation coverage are not to be represented as complete after only one configuration.

The paper's arXiv v1 Sections IV-A/B verify five-fold cross-validation, 256² replicated-intensity input, leave-one-organ-out classes, one-way/one-shot batch size one, LR 0.001 decayed by 0.95 every 1,000 iterations, P=3 corresponding support/query chunks and reconstructed 3D-volume Dice. The PDF/code audit records unresolved details rather than inventing author settings. A renewed source search still did not verify a dedicated author repository; that is absence of verified evidence, not proof that no repository exists.

Source: https://arxiv.org/html/2406.05054v1, Sections IV-A/B; local `paper-code-audit-v1.md`.

## Stage dependency per configuration

1. Verify preprocessed dataset geometry/license/provenance and read-only COCO initialization. Do not overwrite original inputs, pseudo-labels or historical artifacts.
2. Partition patients with the existing pinned protocol. Each fold has four query patients, one separate support patient and fifteen training patients. Verify all three sets are disjoint. Never initialize a fold from an SSL checkpoint trained on that fold's held-out patients.
3. Train self-supervision on that fold's training patients only. Setting 1 permits all unannotated organ-containing training slices, so a Setting-1 SSL artifact may be shared across held-out-organ configurations of the **same fold**. Setting 2 requires a distinct novel-organ-specific exclusion contract and compatible checkpoint metadata. Thus complete coverage needs **five Setting-1 SSL dependencies plus twenty Setting-2 dependencies**; only the existing fold-0 Setting-1 10k artifact is currently established.
4. Start the GT base-organ stage with fresh optimizer/scheduler/semantic memory, preserving stable organ-minus-one IDs and keeping the encoder trainable. Use three base organs; never feed pseudo-label IDs into semantic memory. Setting 2 excludes images containing the held-out organ in both SSL and GT candidate construction, not in query evaluation.
5. Exercise exact/numerical checkpoint continuation before relying on unattended recovery. No interrupted/incomplete job advances its queue automatically. Fixed endpoint selection only; a later explicit recovery must validate every saved state component and provenance.
6. Evaluate the declared fixed endpoint on all four query patients using the separate support patient, middle support slice per P=3 ROI chunk, corresponding query chunk only, and volume-accumulated TP/FP/FN before Dice. Keep semantic memory frozen and record any departure from author-intended adaptation.
7. Report per-organ/per-fold/per-setting outputs and their explicitly defined aggregate. Pair model and baseline runs with the same split, SSL initialization, step budget and episode identity where the comparison requires it. Report all failures and reduced-budget conventions, not only successful configurations.

Implementation references: `protocol.py:patient_split`, `protocol.py:leave_one_organ_classes`, `protocol.py:candidate_ssl_slices`, `episodes.py:SupervisedEpisodes._build_candidates`, `fit.py:PMCRController._validate_ssl_source` and `evaluation.py:evaluate_fold`.

## Requirements that cannot be claimed solved by a pilot

- Author-intended unspecified normalization, initialization, SVD differentiation/rank/sign conventions and stage schedule have not been recovered. The raw-cosine-marginal/fan-in/clip1 recipe is explicitly experimental.
- The paper's test-time fine-tuning wording is not implemented by the current frozen evaluator. The missing adaptation hyperparameters/optimized variables/objective cannot be represented as author-equivalent by guessing.
- Historical cosine/RMS factorial results are failed-recipe evidence. Their fold-0 novel-2 held-out scores cannot be used to choose the new raw recipe, duration or repair.
- Training-only feasibility is now checked: the current sampler can construct 38/40 configurations. Folds 2 and 4, held-out liver, Setting 2 each leave only one eligible training patient/slice for base-class spleen; the production constructor requires two distinct training patients. Both failures were independently reproduced with held-patient access blocked. Do not silently reintroduce novel-containing slices, omit spleen or alter folds.
- The distinct-**training**-patient rule is a local convention, not an explicit paper requirement: Section III-A samples support/query pairs from the training set without specifying patient/slice identity. The paper's different-patient statement occurs in the test-volume protocol. An explicit scarcity policy using independent augmented views of the sole eligible training image is a possible reconstruction convention, not recovered author behavior; it is not currently enabled. Patient-disjoint train/query/support evaluation remains mandatory.
- A matched pilot only verifies its prescribed local numerical/state/training observations. It is not a full benchmark or proof of useful generalization.

## Current execution boundary

The separate pilot completed under `continuation-contract-v6.json`: **216 aggregate attempted/completed optimizer calls**, **1,388.6494 recorded seconds** and less than **4 GiB** of artifacts. Counters include earlier failures and replay work rather than resetting through new roots. Both baseline and full-model replay passed exact initialization/immediate reload and the original continuation tolerances, including momentum, full scheduler and RNG. Both fresh matched pilots completed **94 updates**; the original 100- and intermediate 96-update endpoints remain unrun. Endpoint changes were budget arithmetic, not score selection. All old reports/checkpoints remain preserved.

See `v6-native-outcome.md`: the six fixed training-probe hard Dice means changed from 0.739708 to 0.812231 for baseline and 0.739586 to 0.701997 for full PCM+CRR. Numerical/state success does not repair the measured segmentation deficit or establish paper parity. No held-out evaluation or checkpoint selection was performed.

The SSL stage uses separate weighted query CE and ignored-label alignment CE. Its canonical operator now passed independent CPU and strict-XPU checks; opt-in production integration and whole-model replay remain prerequisites. The completed pilot does not automatically launch an unverified 40-configuration queue. The user's unattended-completion instruction removes repeated approval requests; it does not justify skipping numerical or scientific dependencies.
