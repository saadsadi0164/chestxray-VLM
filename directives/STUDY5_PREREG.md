# Study 5 pre-registration (written 2026-12-11, before any Study 5 data or training; append-only)

Owner approval: 2026-12-11 (plan approved; VinDr-CXR left out; scoring fix included; GPU hours available).
Basis: research report "Kaggle data to raise CXR accuracy" and an independent code audit (2026-12-11).
Study 4 stays the research model in the app until Study 5 passes validation and the locked test.

## What changes from Study 4 (everything else is Study 4 exactly: model, recipe, U-Ones, parent rule,
RSNA/SIIM/FISABIO data, quality filter, two-stage report rule `two_stage_f1_parent_v1`, gate, locked test)

1. **PadChest labelling bug fixed** (`--padchest-unmapped-fix`). Study 4 kept PadChest studies that also had
   labels the mapping missed and trained those findings as negatives (e.g. "infiltrates", "alveolar pattern",
   "increased density", "ground glass pattern", "mediastinal enlargement"). Now: fixed aliases
   (`PADCHEST_ALIASES`) map them; any other unmapped label marks the classes it could stand for as
   unannotated (`padchest_unannotated_for`: listed related classes, else the lung-opacity family unless the
   label is about bone/spine/aortic wall). Unannotated classes get no training target and are left out of
   validation scoring (item 4).
2. **More CheXpert**: `MAX_CHEXPERT` 75,000 -> 140,000 frontal studies (same stream order, same
   `CHEXPERT_FRESH_AFTER_PATIENT=15810` role rule, same validation ratios). Cached as aspect-kept quality-95
   JPEG (`--chexpert-jpeg-cache`; source files are JPEGs) so the image cache fits Kaggle's 20 GB output.
3. **ChestX-Det training images dropped**: they have no NIH patient IDs, so patients shared with locked-test
   images could not be excluded (audit finding 4). (3,025 images.)
4. **Scoring fix** (`--exclude-uncertain`, owner-approved): CheXpert "uncertain" labels (including U-One
   classes in validation) and unannotated labels are left out of the per-class listing-threshold fit and
   the precision report instead of counting as certain negatives. Positives, sensitivity, false alarm and
   normal bias are computed exactly as before (an uncertain label is never a positive). The locked test's
   CheXpert part (radiologist validation set) has no uncertain labels.
5. **DICOM fix** (app/inference): window before MONOCHROME1 inversion. Training data are unaffected
   (SIIM DICOMs are MONOCHROME2).

Not changed (considered): uncertain-label policy per class (published differences not significant except
atelectasis, already U-Ones); ASL `gamma_pos=1` (kept for comparability); resolution; loss; VinDr-CXR.

## Decision rule (unchanged gate, never relaxed)
Validation (`vision_calib_2s/go_no_go_calibrated.json`, patient 2-fold cross-fit on Study 5's own val_calib):
test-mix false alarm <= 0.18, test-mix normal bias <= 0.10, 10-finding macro sensitivity >= 0.67. PASS_VALIDATION
-> review with the owner -> the one-time locked test with this file as `--decision-rule` (175-study deciding
subset; normal bias < 0.15, macro sensitivity >= 0.60 over findings with >= 5 cases, false alarm < 0.25,
compliance >= 0.95). FAIL -> no locked test; Study 4 remains the research model. No Study 6 without a new
owner decision.

## Expected
Pass chance about 35-45% (owner told before approval). Main expected gains: pneumonia/consolidation/lung opacity
(PadChest negatives removed; more CheXpert), measured precision (scoring fix). Risk: the new val_calib is a new
sample; validation noise is about +-0.03 macro.

## Compute
Session 1 (CPU): check + data. Sessions 2-3 (2xT4): ~175k training rows, ~13-15 h at ~20 img/s with resume
(`last_state.pt`); session 3 links images with `PREV_IMAGES_DIR`. Calibration + recalibration ~1 h.

## Review record (2026-12-11, before any run)
Independent review (separate model) of the Study 5 diff: pipeline and scoring fix confirmed to work end to end
(U-One and unannotated labels reach val_calib; gate metrics unchanged); no locked-test leak. Fixed before the
run: unrelated-label words now match at word starts ("rib" had matched "vascular redistribution", which now
masks Edema and Lung Opacity); a positive parent added by the Cardiomegaly->ECM rule is removed from
`unannotated_labels`; calibration rejects non-list uncertain/unannotated values cleanly; the data stage fails if
the session output exceeds 19 GB (Kaggle's ~20 GB save limit). Session 1 runs without a run deadline so the
build is not cut short to reserve training time.

## Study 5 outcome (recorded 2026-12-19; append-only): FAIL validation, locked test not run
Data session: train 164,388 rows (52,340 patients), val_select 5,109, val_calib 13,605; 645 PadChest studies got
unannotated classes; output 13.8 GB. Training: 6/6 epochs over two sessions (resume worked), best epoch 5
(val_select source-stratified AUROC 0.833; val_calib pooled AUROC 0.814). vision_core.pt sha256 4e422858...4355.
Report-only single-threshold calibration: FAIL (as in Studies 3-4). The cell stopped there, so the deciding
recalibration was replayed from vision_calib/val_calib_probabilities.jsonl (sha256 1992766792396b6d7ef309a70c5e1ceceda1d500b4196c6b3d601228c855ed66) with the same
functions (select_two_stage_crossfit, two_stage_f1_parent_v1, exclude_uncertain=True, suppression < 10):
**no t on the grid meets both safety limits** (t=2.6: FA 0.279 / NB 0.090; t=2.7: FA 0.231 / NB 0.106;
t=2.9: FA 0.166 / NB 0.141). FA falls below 0.18 only where normal bias is above 0.10. Without the scoring fix
the result is the same (macro differs by <= 0.015). Per source at t=2.7: CheXpert FA 0.156 / NB 0.152,
PadChest-GR FA 0.284 / NB 0.185. Per finding at t=2.9 (FA 0.166): Lung Opacity 0.82, ECM 0.55, Pneumothorax
0.62, Edema 0.67, Support Devices 0.81, Cardiomegaly 0.58, Atelectasis 0.57, Effusion 0.87, Consolidation 0.41,
Pneumonia 0.20. Reading: normal and abnormal X-rays separate less cleanly than in Study 4 (the extra CheXpert
data are report-labelled, mostly inpatient); pneumonia and consolidation did not improve. Per this file's
decision rule: no locked test; Study 4 remains the research model in the app; no Study 6 without a new owner
decision.

## Owner decision (2026-12-19)
Stop here. Study 4 is the final research model (research operating point t = 2.5, `results-2/study4_app/`,
NOT VALIDATED). No further studies; the locked test stays unused.
