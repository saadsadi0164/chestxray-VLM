# Study 3 Amendment A: two-stage reporting (written 2026-11-30, while the Study 3 run is in progress)

Append-only. `STUDY3_PREREG.md` is not edited; everything in it still applies except the report rule and the
deciding calibration folder below.

## Timing and integrity (disclosed)
- Committed to GitHub while the Study 3 Kaggle run (commit 0fa80d0) is training. The commit timestamp precedes
  the run's calibration result; no Study 3 output (training metrics, probabilities, gate) has been seen by the
  owner or by Claude when this file was written.
- The idea and its expected effect were derived from **Study 2's** validation outputs only (already disclosed
  development data). On Study 2's model, replayed through the locked-test scorer, it raised the 10-finding macro
  sensitivity from about 0.60 to about 0.64 at the same test-mix false alarm, with listed-finding precision
  unchanged (0.55) and about 4 findings per abnormal report. Study 2's model still failed the gate with it.
- The owner asked for "what is right for a good working model". A variant that listed every moderately likely
  finding (macro about 0.79, but precision 0.42 and about 7 findings per report) was rejected for that reason.
- No retraining, no new data: the rule only post-processes the val_calib probabilities that Study 3's
  calibration stage saves, and the locked test applies it to the same model.

## The report rule `two_stage_f1_v1` (execution/two_stage.py)
1. Is the study abnormal? Unchanged gate: `study_max_z_crossfit_v1` thresholds gate[c] = sigmoid(mu_c + t sd_c)
   from normal reference studies; abnormal iff any class reaches its gate threshold.
2. Which findings? Only in abnormal studies, each class c is listed iff p_c >= finding[c]; finding[c] is the
   threshold maximising that class's F1 among the gate-flagged fitting studies, on the z grid -2.0..4.0 step
   0.25 of the same normal reference (ties -> higher threshold). Classes with < 5 positives among flagged
   fitting studies keep finding[c] = gate[c]. If an abnormal study lists nothing, the classes that crossed their
   gate thresholds are listed. Suppressed classes (STUDY3_PREREG rule, < 10 positives) are null in both.

## Gate and selection
Unchanged `test_aligned_v1` limits, data minimums, deciding findings and test-mix weights (STUDY3_PREREG.md),
evaluated out-of-fold: for every t on the grid 0.5..6.0, gate AND listing thresholds are fitted on one patient
fold (`calib-fold-v1`) and the other fold is scored with the locked-test scorer (template report -> parser).
Chosen t = feasible t with the highest 10-finding macro (ties -> larger t); final thresholds refitted on all
operating val_calib studies. Reported, not binding: listed-finding precision and findings per abnormal report.

## What decides
- `STAGE=recalibrate` writes `vision_calib_2s/` (two-stage `thresholds.json`, `calibration_report.json`,
  `go_no_go_calibrated.json`) from `vision_calib/val_calib_probabilities.jsonl`.
- **The two-stage result decides** whether the one-time test runs: `vision_calib_2s/go_no_go_calibrated.json`
  must be `PASS_VALIDATION`, and Claude reviews it with the owner first. The single-threshold result in
  `vision_calib/` is reported, not deciding, whichever way it comes out.
- `STAGE=test` uses `vision_calib_2s/` and this file as the decision rule, on the 175-study deciding set with
  the unchanged four targets. Pass all four -> SHIP_BACKUP, else SHIP_NEITHER. Study 3 remains the final study.

## Expectation
Modest gain (about +0.04 macro on Study 2's model). The earlier 20-35% estimate for passing the locked test
becomes roughly 30-45%; it is not 80%.
