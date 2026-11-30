# TASK 06: one-time locked test runner (do only this)

Base: commit `f39232d` on `feat/data-integrity`. Follow `AGENTS.md` and `directives/DECISION_RULE.md`.
This file is the spec for Task 06. Where it differs from older task files, this file wins.

## Goal
A runner that scores the trained, calibrated backup on the locked 300-study test set exactly once, the same way
v3.1 was scored, applies `DECISION_RULE.md`, and compares the two systems on the same studies.
In this task the runner is only built and tested on fake data. It is NOT run on the real test set.

## Out of scope
No training, no calibration changes, no Kaggle script, no app changes. Do not edit any existing file.

## Files
- new `execution/run_backup_test.py` (library + CLI)
- new `tests/test_run_backup_test.py`
- new `directives/locked_testset_sha256.json` (section 1; this file is data, created once)

## 1. Create the locked hash file (one command, before any code)
Run the repo's own tool on the locked backup copies, read-only:
```
"<old venv python>" execution/verify_locked_testset.py --write \
  --manifest /Users/saadsadi/Desktop/chestxray-locked-backup/test_manifest.jsonl \
  --patient-ids /Users/saadsadi/Desktop/chestxray-locked-backup/heldout_patient_ids.json \
  --images-dir /Users/saadsadi/Desktop/chestxray-locked-backup/test_images \
  --hash-file directives/locked_testset_sha256.json
```
Then run the same command with `--verify` instead of `--write` and show both outputs. If either fails, stop.
Nothing in the backup folder may change.

## 2. CLI
`--calib-dir` (Task 05 output), `--train-output-dir` (Task 03 output), `--reports-dir` (folder holding
`test_manifest.jsonl`, `heldout_patient_ids.json`, `test_images/`), `--hash-file`, `--decision-rule`
(path to DECISION_RULE.md), `--v31-results` (v3.1's `v3_test.json`, required), `--out-dir` (must not exist),
`--device`.

## 3. Checks before any model is loaded (fail closed, non-zero exit)
1. `verify_locked_hashes` passes for the manifest, patient ids and every image against `--hash-file`.
2. `go_no_go_calibrated.json` in calib-dir has `overall == "PASS_VALIDATION"`. Otherwise refuse: the decision
   rule only allows a test run after validation passes. Print the reason.
3. SHA-256 of calib-dir `thresholds.json` equals the hash recorded in `calibration_report.json` and in
   `go_no_go_calibrated.json`; SHA-256 of train-output-dir `vision_core.pt` equals the hash in both the trainer's
   `go_no_go.json` and the calibration hashes.
4. `--v31-results` has exactly the manifest's study ids with identical `gt_findings`, `patient_id` and `source`,
   and image file names that match by basename.
5. `--out-dir` does not exist. The runner creates it and immediately writes `TEST_RUN_STARTED.json` (time, all
   hashes). If that file exists anywhere it is asked to write, refuse. This makes a second run on the same output
   impossible; say in the docstring that it cannot stop someone from running again into a new folder, which is
   why the pre-registration record below exists.

## 4. Pre-registration record (written before inference)
`preregistration.json`: SHA-256 of `DECISION_RULE.md`, `thresholds.json`, `vision_core.pt`,
`execution/report_writer.py`, `execution/report_parser.py`, `execution/benchmark_baseline.py`,
`execution/vision_inference.py`, this module, the manifest, patient ids and hash file; git commit hash if
available; the four gate values copied from the decision rule as constants in this module.

## 5. Run and score
- Images: resolve each manifest `image_path` by basename inside `<reports-dir>/test_images/`. Missing -> abort.
- Model only via `load_vision_core`; thresholds only via `load_thresholds`; reports via `detect_findings`
  (real zones). Write `backup_reports.jsonl` with study_id and report only.
- Build a benchmark-format input (`metadata`, `records` with study fields from `benchmark_baseline.load_manifest`
  and the report text, latency 0) and score it with `benchmark_baseline.rescore_report_file`, the same function
  used to rescore v3.1. Output: `backup_test.json`.
- Also rescore `--v31-results` with `rescore_report_file` into `v31_rescored.json` (never modify the input).

## 6. Decision and comparison (`decision.json`, `backup_vs_v31.md`)
- Gates per DECISION_RULE.md: normal bias < 0.15, macro sensitivity >= 0.60, false alarm < 0.25,
  compliance >= 0.95 (backup compliance labeled "automatic for template reports"). Use exact count ratios for
  the two rates (not rounded values).
- Rule: v3.1 passes all four -> "SHIP_V31"; else backup passes all four -> "SHIP_BACKUP"; else "SHIP_NEITHER".
- Reported, not deciding: Wilson 95% intervals for both rates; 8-group macro sensitivity (Nodule/Mass = either,
  SIIM excluded); per-class and per-source sensitivity with counts; exact McNemar test (two-sided binomial on
  discordant pairs) for normal bias on abnormal studies and false alarm on normal studies; paired bootstrap
  (1000 resamples over studies, seed 42) 95% interval for the difference in macro sensitivity.
- The markdown shows both systems side by side with the same columns as `compare_runs.py` plus the decision.

## 7. Tests (offline, tiny real Dinov2, fake dirs; never the real test files)
1. Every check in section 3 fails loudly; a valid fake setup passes.
2. A refused run (validation FAIL) never loads the model (patch `load_vision_core` and assert not called).
3. Second run into the same out-dir is refused; TEST_RUN_STARTED.json is written before inference.
4. Preregistration hashes match the files; it is written before the first `detect_findings` call.
5. Backup scoring equals `rescore_report_file` on the same reports; `backup_reports.jsonl` has only study_id and
   report.
6. Decision rule on synthetic summaries: all three outcomes, boundary values (0.15 fails normal bias, 0.60
   passes sensitivity, 0.25 fails false alarm, 0.95 passes compliance).
7. McNemar and Wilson match hand values; paired bootstrap is deterministic.
8. Input files (`v3_test.json`, manifest, hash file) are byte-identical after a run.
Show test 6 failing first against a version using `<=` for the normal-bias gate.

## 8. Report (`.tmp/task06_review.txt`)
Both outputs of section 1; the failing output before the fix and why; full unittest output (baseline 97 ran,
96 passed, 1 skipped; no new skips); `git status --short`; `git log --oneline -2`; changes from this spec;
anything untested. Do not commit or push.

Stop after showing your plan, and wait for approval before editing.
Last line check: when asked, repeat this exact code: TASK06-END-L8T5.
