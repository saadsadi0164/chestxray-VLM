# TASK 05: calibration and validation gates (do only this)

Base: commit `46d8b1e` on `feat/data-integrity`. Follow `AGENTS.md`.
This file is the spec for Task 05. Where it differs from AUDIT.md or older task files, this file wins.

## Goal
Using ONLY the `val_calib` half written by the trainer, choose each finding's present/absent cut-off so that the
backup's REPORTS meet the study-level targets with a safety margin, and record honest validation gates.
Everything is scored from report text with the same code the test set will use, so validation and test are
measured the same way.

## Out of scope
No training, no test-set use (never open `test_manifest.jsonl`, `heldout_patient_ids.json` or `test_images/`),
no Kaggle script, no app changes. Do not edit `report_parser.py`, `benchmark_baseline.py`,
`build_rulebook_dataset.py`, the trainer files or `report_writer.py`.

## Files
- new `execution/calibrate_vision_core.py` (library + CLI)
- new `tests/test_calibrate_vision_core.py`

## 1. Inputs (fail closed)
CLI: `--train-output-dir` (the trainer's output dir), `--out-dir` (must be new or empty), `--seed` (default 42),
`--device`.
Required in the train output dir: `vision_core.pt`, `val_calib.jsonl`, `val_select.jsonl`, `go_no_go.json`,
`data_split_manifest.json`. Fail if any is missing, if SHA-256 of `vision_core.pt` differs from
`go_no_go.json["vision_core_sha256"]`, if SHA-256 of either split file differs from the manifest/go_no_go split
hashes, if `go_no_go.json` is a dry run or missing, or if any val_calib patient appears in val_select.
Load the model only with `load_vision_core` (no network).

## 2. One pass over val_calib
Run the model once on every val_calib study (eval, no_grad, same preprocessing as `detect_findings`). Keep the
fused-logit probabilities for the 25 finding classes. Save them with study and patient keys to
`val_calib_probabilities.jsonl`. Non-finite outputs abort.

## 3. Ground truth and scoring (same as test)
For each study, `gt_findings` = its `labels` (empty list = normal). Build each report with
`write_report([...])` using zone=None, then score it with `benchmark_baseline._score_record` and
`report_parser.compute_clinical_metrics` exactly as the test run will. Scoring is unmasked, like the test
(document that unlabeled classes from a source count as errors, as on test).
Add a test proving that zone=None and real zone strings give identical scores (the parser ignores the zone).

## 4. Operating-point rule (fixed now, before any results)
- Normal reference set: val_calib studies with empty labels, excluding SIIM.
- For a rate q, each class threshold = the (1 - q) quantile of that class's probability over the normal
  reference set (numpy "higher" method), clipped into (1e-6, 1 - 1e-6). One q for all classes.
- Grid: 60 values of q, log-spaced from 0.0005 to 0.25.
- Metrics per q (from the scored reports): false-alarm rate on normals, normal-bias rate on abnormals, macro
  sensitivity as defined by `compute_clinical_metrics` (the test gate definition), plus the 8-group macro
  sensitivity (Nodule/Mass = either; SIIM excluded) as a secondary figure.
- Feasible q: false alarm <= 0.18 AND normal bias <= 0.10 AND the one-sided 90% patient-bootstrap upper bounds
  (1000 resamples, fixed seed) are < 0.25 and < 0.15.
- Choose the feasible q with the highest code-defined macro sensitivity; ties -> smaller q.
- No feasible q -> status NO_FEASIBLE_OPERATING_POINT: write the full grid table, write NO thresholds file,
  and exit non-zero. Never relax a limit.
- No per-class adjustments in this task.

## 5. Honest estimates (cross-fitting)
Split val_calib by patient into two folds with sha256("calib-fold-v1:" + patient key) parity. Choose q on fold A
with the rule above and score fold B, then the reverse. Report these held-out-fold metrics as the validation
estimates. The final thresholds are then chosen on all of val_calib with the same rule. Label the full-val_calib
metrics as "optimistic: fitted and scored on the same data".

## 6. Validation gates (`go_no_go_calibrated.json`; never overwrite the trainer's `go_no_go.json`)
- AUROC gate: selection metric (same function as the trainer, SIIM excluded) on val_calib. Passes only if
  val_select AND val_calib are both >= 0.85.
- Sensitivity gate: cross-fitted 8-group macro sensitivity >= 0.72.
- `overall`: PASS_VALIDATION only if both pass and a feasible q exists; else FAIL. Validation results do not
  replace the test run.
- Also report (not gates): cross-fitted false alarm, normal bias and code-defined macro sensitivity with Wilson
  95% intervals; per-source and per-class sensitivity with positive counts; classes with fewer than 10 positives
  marked LOW_COUNT; how many val_calib studies each source contributes; the four app targets (normal bias < 15%,
  macro sensitivity >= 0.60, false alarm < 25%, compliance >= 95%) as a preview only, with compliance marked
  "automatic for template reports".

## 7. Outputs (atomic writes)
`thresholds.json` (format accepted by `load_thresholds`: all 25 classes, no nulls in this task),
`calibration_report.json` (full grid, chosen q, fold results, hashes of the checkpoint, split files, thresholds
and this module's source file), `val_calib_reports.jsonl` (study_id + report only), `go_no_go_calibrated.json`.
Every thresholds file must load with `load_thresholds`, and `detect_findings` with it must reproduce the same
present set as the calibration pass on 3 sample studies (test).

## 8. Tests (offline, tiny real Dinov2, synthetic data and a fake trainer output dir)
1. Every input check fails loudly; a correct fake dir passes.
2. Quantile rule matches hand values; q grid is as specified.
3. With synthetic probabilities where the answer is known: the chosen q is the feasible one with the highest
   macro sensitivity; ties pick the smaller q; an infeasible case writes no thresholds and exits non-zero.
4. Bootstrap upper bound is deterministic for a fixed seed and is at least the point estimate.
5. Cross-fit folds are patient-disjoint and order independent; fold A thresholds never see fold B.
6. zone=None vs zone strings give identical `_score_record` results.
7. AUROC gate needs both halves; sensitivity gate uses cross-fitted values; overall never says PASS when a gate
   fails; the trainer's `go_no_go.json` is unchanged byte for byte.
8. The module never opens a path containing "test_manifest", "heldout_patient_ids" or "test_images" (patch
   `open`/`Path.open` and fail if it does).
9. End to end on the fake dir: all outputs written, thresholds load, `detect_findings` agrees.
Show a meaningful failure first (for example test 3 against a version that picks the largest q).
Do not weaken a test. If something here conflicts with the existing scorer, report it and stop.

## 9. Report (`.tmp/task05_review.txt`)
The failing output before the fix and why; full unittest output (baseline: 88 ran, 87 passed, 1 skipped; no new
skips); `git status --short`; `git log --oneline -2`; anything changed from this spec; anything untested.
Do not commit or push.

Stop after showing your plan, and wait for approval before editing.
Last line check: when asked, repeat this exact code: TASK05-END-C6Q1.
