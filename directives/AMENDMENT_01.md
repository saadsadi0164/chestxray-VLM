# Amendment 01 to the backup plan (append-only; written 2026-11-29, before any backup test)

`DECISION_RULE.md` is not edited. This file records changes to the backup's *development* procedure (data,
training, validation calibration) after its first validation failure, and freezes them before the single
retrain. Nothing here changes the test set, the parser, or the four test gates.

## Status at the time of writing
- v3.1 was tested on the locked set earlier (FAIL: false alarm 61.0%, macro sensitivity 30.8%).
- Backup run 1 (code `9f0b6b4`, `vision_core.pt` sha256 `9f233c5349a3660946f37859c5d96b574beb1f2c92edaf195c0f27270c514f10`)
  FAILED validation: AUROC gate 0.793 / 0.740 (< 0.85), NO_FEASIBLE_OPERATING_POINT. It stays FAIL. It was
  never tested; no backup test output exists. `STAGE=test` refuses without PASS_VALIDATION.
- Locked test files are unchanged (manifest sha256 `7c3066671fcc...`, held-out patient IDs sha256
  `e2b5e69f27e6...`, per `locked_testset_sha256.json`; `STAGE=check` verifies byte identity).

## Evidence used (validation and public source data only)
Everything was inspected on run 1's `val_calib` (372 studies), which is therefore now a development set,
plus the public Hugging Face source datasets and the official ChestX-Det annotation JSON. The test
manifest's ground-truth labels for ChestX-Det studies were read (no model outputs) to check how many test
"normals" carry the merged nodule/pneumothorax mask ID (8 of 37 sampled).
1. ChestX-Det (HF `natealberti/ChestX-Det`) label masks do not belong to their images. Brightness-excess
   test: Consolidation (n=211) 0.52, Effusion (n=217) 0.49 share brighter on own image, train and test
   splits alike. On validation the model scored ~0.5 within-source AUROC for every ChestX-Det class.
2. Pneumothorax shortcut on NIH-style images (median PTX probability on ChestX-Det normals 0.74 vs 0.25-0.31).
3. Partial-label shortcut: Normal studies did not teach that all findings are absent.
4. The per-class union operating rule cannot be estimated from ~40-64 normals; the pooled selection AUROC
   rewarded telling sources apart.

## Changes (frozen)
Data (`scripts/run_kaggle_backup.sh`, `execution/build_rulebook_dataset.py`)
- ChestX-Det removed from the backup's train and validation data (`--chestx-det` no longer passed).
- `--siim-train-negatives`: SIIM has_pneumo=0 images added to TRAIN only, capped at the number of SIIM
  positive studies in TRAIN, appended after the patient split and balancing; they supervise Pneumothorax only.
- `--max-oversample-factor 5`: rare classes are copied at most 5x their raw count (replaces strict min-class).
- `--val-ratio 0.20` (was 0.10).
- Implied negatives (`execution/vision_data.py`): a Normal non-SIIM study supervises every pathology class
  as negative (Support Devices and uncertain labels excluded).
Training (`execution/train_vision_core.py`)
- Stage A 4 epochs, Stage B 4 epochs, backbone LR 1e-5 (heads LR, unfreeze depth, other constants unchanged).
- ASL gamma_neg 2 (was 4).
- Epoch selection and the training AUROC gate use source-stratified AUROC (pairs only within a source).
Calibration (`execution/calibrate_vision_core.py`)
- Operating rule `study_max_z_crossfit_v1`: per class z = (logit p - mean_normal) / sd_normal; a study is
  abnormal iff max z >= t; listed findings = classes with z >= t (per-class thresholds sigmoid(mean + t*sd)).
- t on a fixed grid 0.5..6.0 step 0.1; chosen only on patient-level 2-fold cross-fitted (out-of-fold)
  metrics: feasible iff OOF false alarm <= 0.18, OOF normal bias <= 0.10, and their 90% patient-bootstrap
  upper bounds < 0.25 / < 0.15; chosen t = highest OOF macro sensitivity (ties -> larger t); final
  thresholds refitted on all val_calib normals at that t.
- Validation AUROC gate: the threshold (>= 0.85 on both halves) is unchanged, but the METRIC changes from
  pooled to source-stratified AUROC (the same metric now used for epoch selection), and implied negatives
  change which validation rows count as negatives. On run 1's val_calib the stratified metric is stricter,
  not more lenient (about 0.772 vs 0.793 pooled without ChestX-Det; 0.621 vs 0.683 with it).
- Unchanged: cross-fitted 8-group sensitivity gate >= 0.72, the four false-alarm / normal-bias limits,
  bootstrap settings, seeds.
- Known limitation: t is chosen on the same pooled out-of-fold records that are then checked against the
  limits and the sensitivity gate, so those figures are slightly optimistic (one parameter only; the old
  rule's per-fold refit had a similar optimism). The locked test remains the only unbiased estimate.
- Added diagnostics only: per-source normal-vs-abnormal and per-class AUROC.
- Rejected (would only flatter in-sample false alarms): flagging with a strict `>` at the top quantile.
Pipeline: calibration summary always printed; PYTHONPATH and trainer import path; package check in
`STAGE=check`; `execution/check_mask_alignment.py` diagnostic.

## Why this is allowed under DECISION_RULE.md
The rule forbids re-running "a failed or partial run ... with changes to gates, parser, thresholds or the test
set to make it pass". That clause concerns runs that were scored on the test. Run 1 was never tested; the
rule's step 2 requires the backup to reach PASS_VALIDATION, so the backup's training/validation loop is its
development phase. Here the validation procedure changes (above, stated openly) for a NEW model trained once,
the four test gates, the parser and the test set do not change, and run 1 stays FAIL. Owner sign-off:
the owner approved this plan and the secondary analysis on 2026-11-29 before any change was run.

## Pre-registered secondary test analysis (owner decision, 2026-11-29)
The 300-study primary analysis stays the only deciding analysis. `run_backup_test.py` also reports, as
NON-DECIDING, both systems on the 175 non-ChestX-Det test studies with the same scoring and gates.
Interpretation fixed now: FAIL on 300 and pass on 175 is FAIL; it can only justify a new pre-registered
study on fresh test data, never a release.

## Known limitations
- Validation has no NIH-style normals (ChestX-Det removed), but 125 of the 300 test studies are ChestX-Det
  images; validation cannot estimate false alarms on that image style.
- SIIM images (including the new negatives) are NIH-derived; same-patient overlap with NIH-derived test
  studies is only guarded by the exact and near-duplicate image checks, not by patient IDs.
- The 8 test "normals" carrying the merged nodule/pneumothorax mask ID are not flagged per study in the
  outputs; they fall inside the excluded ChestX-Det part of the secondary analysis.

## Hard stop
Exactly one retrain with the settings above. If it fails validation, ship neither and stop; no further
tuning on validation. If it passes, it gets the single locked test, decided by `DECISION_RULE.md`.
