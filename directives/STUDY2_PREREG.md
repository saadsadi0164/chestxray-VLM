# Study 2 pre-registration (written 2026-11-29, before any Study 2 model is trained)

Append-only. `DECISION_RULE.md` and `AMENDMENT_01.md` are not edited. Study 1 stays concluded: v3.1 FAILED the
locked test and backup run 2 FAILED validation, so Study 1's decision is **SHIP_NEITHER** and nothing here
changes it. Study 2 is a new study of the backup, approved by the owner on 2026-11-29.

## Why a Study 2, and what it costs
- ChestX-Det (HF `natealberti/ChestX-Det`) label masks do not belong to their images, in its train AND test
  splits (brightness-excess test about 0.5, AMENDMENT_01 evidence 1). 125 of the 300 locked test studies are
  ChestX-Det, so their ground truth is unreliable and no system can be judged fairly on all 300.
- Run 2's validation shortfall was data volume (2,254 train patients; single-digit counts for some classes).
- **Deviation, stated openly:** AMENDMENT_01 said a pass on the 175 non-ChestX-Det studies "can only justify a
  new pre-registered study on fresh test data". No fresh offline test set exists, so the owner decided that
  Study 2 is decided on those same 175 locked studies. They were never scored for any backup model (no backup
  test has ever run), but v3.1 was scored on them, and their ground-truth composition (sources, normals, class
  counts; never any model output) was read while designing Study 2. A pass is therefore weaker evidence than a
  pass on fresh data, and the report must say so.

## Deciding test set
- The locked manifest's studies whose source is not ChestX-Det: **175 studies** (CheXpert-val 93,
  PadChest-GR-test 46, SIIM-test 36; 63 normals). IDs, count and sha256 of the newline-joined sorted IDs are
  committed in `directives/study2_deciding_ids.json` (sha256 `f3c1ab2e644b6391…`).
- `run_backup_test.py` recomputes the set from the byte-verified manifest and refuses to start (before the
  sentinel or any model load) unless it equals that file and the `--decision-rule` file is named
  `STUDY2_PREREG.md` (a filename check; its sha256 is recorded in `preregistration.json`). With this rule file
  it also refuses to run without the deciding-subset flags, so it can never fall back to the Study 1 decision.
- The locked files are unchanged (`locked_testset_sha256.json`; `STAGE=check` and the test verify them).

## Scoring and gates (on the 175 deciding studies)
Scoring is unchanged: report text only, `execution/report_parser.py` as at commit `f39232d`, template reports.
1. Normal bias rate < 0.15
2. Macro sensitivity >= 0.60, averaged over the ground-truth findings with **at least 5 positive studies in the
   deciding set** (10 findings when this was written). Findings with 1-4 cases cannot estimate a sensitivity;
   they are still reported. The all-findings macro (DECISION_RULE.md definition) is reported, non-deciding.
   Disclosed: the threshold 5 was chosen after reading the deciding set's class counts (ground truth only).
3. False alarm rate < 0.25
4. Rulebook compliance >= 0.95 (automatic for template reports; reported as such)

## Decision
1. The backup must reach `PASS_VALIDATION` in `go_no_go_calibrated.json`, which Claude reviews before the test.
2. Then exactly one `STAGE=test`. Backup passes all four gates on the 175 -> **SHIP_BACKUP**; otherwise
   **SHIP_NEITHER**. v3.1 is rescored on the same 175 as a reference only; it already failed and cannot ship.
3. Not deciding: all 300 studies (`full_set_non_deciding`), Wilson intervals, 8-group macro, per-class and
   per-source results, paired v3.1 comparison.
4. A failed or partial Study 2 is never re-run with changed gates, parser, thresholds, deciding set or data.

## Frozen development procedure (code at the commit named in the Kaggle cell)
Data (`scripts/run_kaggle_backup.sh`, `execution/build_rulebook_dataset.py`)
- Sources: CheXpert (HF `danjacobellis/chexpert`, frontal, cap 25,000; U-Ones for Atelectasis and Edema),
  PadChest-GR (cap 10,000), SIIM (train split, cap 3,500 via `--max-per-source`; negatives train-only, as
  Amendment 01), NIH ChestX-ray14 (official Kaggle release; official `train_val_list` only; cap 20,000).
  ChestX-Det is not used. The existing class balancing then applies to the pooled data (normal share capped at
  0.20, rare classes copied at most 5x), so the final per-source counts are lower than these caps.
- NIH sampler: rarest class first, 2,000 per class, <= 3 images per patient; normals (quota 6,000) only from
  patients whose every train_val image is "No Finding", one each, AP/PA share matched to the sampled abnormal
  images.
  Infiltration is unannotated for NIH; on images that carry Infiltration, the negatives of Consolidation,
  Pneumonia and Edema are treated as uncertain. NIH Normals give no implied negatives.
- NIH is TRAINING-ONLY (validation ratio 0); PadChest validation ratio 0.25; others 0.10. Patient-level split.
- Leakage: before the build, every NIH train_val image is hashed against the 300 locked test images (same
  normalized pHash and threshold <= 6 as the duplicate check) and every NIH patient with a match is excluded
  whole (`nih_test_twins.json`, which also lists matches by test source). After the build the duplicate check
  runs again; flagged rows are removed (NIH: whole patient) and a re-check must be clean or the stage stops.
- SIIM validation images are NIH radiographs without NIH patient IDs: every NIH training patient with an image
  within the same pHash distance of a SIIM validation image is removed from training (`val_twin_removed.json`);
  validation itself is not changed.
Training (`execution/train_vision_core.py`): Stage A 3 epochs, Stage B 4 epochs (backbone LR 1e-5), ASL
  gamma_neg 2, epoch selection on source-stratified AUROC, seed 42. The whole run is one Kaggle background
  session with a deadline 11.5 h after setup: the data build is cut off (stage fails) if it would leave training
  less than 180 min; training does not start with less than 180 min; if the next epoch would end after the
  training deadline (deadline minus 60 min for calibration), training stops and finalizes on the best completed
  epoch (`go_no_go.json` `training_schedule.truncated_by_deadline`). A hard time-limit kill is a failure.
Calibration (`execution/calibrate_vision_core.py`): rule `study_max_z_crossfit_v1` unchanged (AMENDMENT_01),
  fitted on val_calib studies from the operating sources CheXpert, PadChest-GR and SIIM (these are the only
  validation sources in this run, so the filter is a safeguard and removes nothing); in addition the
  out-of-fold false alarm of CheXpert and of PadChest-GR must each be <= 0.18 on its own. Validation gates
  unchanged: source-stratified AUROC >= 0.85 on both halves, cross-fitted 8-group sensitivity >= 0.72.

## Before the test: Claude's review of the calibration run
Checks `PASS_VALIDATION`, the twin reports (`nih_test_twins.json` matches by source, `val_twin_removed.json`),
`training_schedule`, and the duplicate re-check, and reports them to the owner with the go/no-go.

## Restarts
One Study 2 run. A restart is allowed only for an infrastructure failure (Kaggle, network, disk) before any
calibration result exists, with identical code; the earlier run's logs are kept and reported.

## Known limitations
- NIH labels are text-mined (about 90% accurate); NIH "No Finding" images are noisy normals.
- Validation has no NIH-style normals; SIIM test studies (36 of the 175) are NIH-derived positives.
- The operating-point t is chosen on the same out-of-fold records that are then checked (one parameter).
