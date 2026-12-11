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
