# TASK 07: Kaggle runner and runbook for the backup (do only this)

Base: commit `ea03211` on `feat/data-integrity`. Follow `AGENTS.md` and `directives/DECISION_RULE.md`.
This file is the spec for Task 07. Where it differs from older task files, this file wins.

## Goal
Everything needed to train, calibrate and (only if validation passes) test the backup on a free Kaggle T4,
split into stages that each fit one Kaggle session, and a plain-language runbook for the owner.
Nothing is run on Kaggle in this task. Do not edit any existing file.

## Files
- new `scripts/run_kaggle_backup.sh`
- new `scripts/make_kaggle_bundle.sh`
- new `directives/KAGGLE_BACKUP_RUNBOOK.md`
- new `tests/test_kaggle_backup_scripts.py`

## 1. `scripts/make_kaggle_bundle.sh` (runs on the Mac)
`git archive` of HEAD (committed files only) into `.tmp/kaggle_bundle/chestxray_code_<short sha>.zip`, plus a
`BUNDLE_COMMIT.txt` inside the zip with the full commit hash. Refuse if the zip already exists. Print the path
and the SHA-256 of the zip. It never includes `.tmp/`, weights or data.

## 2. `scripts/run_kaggle_backup.sh`
`set -euo pipefail`. One stage per call: `STAGE=<name> bash scripts/run_kaggle_backup.sh`.
Fixed paths (env overridable, defaults shown), so later sessions find the same absolute paths:
```
WORK=/kaggle/working
IMG_DIR=$WORK/vision_images          DATA_DIR=$WORK/vision_dataset
SMOKE_DIR=$WORK/vision_smoke         TRAIN_DIR=$WORK/vision_train
CALIB_DIR=$WORK/vision_calib         TEST_DIR=$WORK/vision_test
LOCKED_DIR=/kaggle/input/chestxray-locked-testset   (test_manifest.jsonl, heldout_patient_ids.json, test_images/)
V31_JSON=/kaggle/input/chestxray-v31-outputs/v3_test.json
PREV_DIR=  (a previous session's output, for STAGE=restore)
PYTHON_BIN=python3
```
Stages:
- `check`: print the bundle commit (from BUNDLE_COMMIT.txt if present), GPU name, free disk in $WORK; verify the
  locked set with `verify_locked_testset.py --verify --hash-file directives/locked_testset_sha256.json` against
  $LOCKED_DIR. Stop on failure.
- `data`: refuse if $DATA_DIR exists. Build with `execution/build_rulebook_dataset.py` using exactly the v3.1
  data flags from `scripts/run_kaggle_v3.sh` (same sources, caps, ratios, min-class settings, seed defaults)
  PLUS `--vision-cache`, `--img-cache-dir $IMG_DIR`, `--out-dir $DATA_DIR`,
  `--exclude-patients-json $LOCKED_DIR/heldout_patient_ids.json`. Then run
  `verify_locked_testset.py --check-duplicates --compare-jsonl $DATA_DIR/train.jsonl $DATA_DIR/val.jsonl`
  against the locked set, writing `$DATA_DIR/test_duplicate_check.json`; stop if any EXACT duplicate is found
  and print the near-duplicate candidate count (for manual review). Then the `preflight` checks below.
- `preflight`: run only the trainer's fail-closed input checks and val split counts, without loading a model
  (call the vision_data / vision_metrics functions from a small `python -c` or a helper in the script). Print a
  clear message if ChestX-Det rows use fallback ids (official labels failed), CheXpert rows lack real patient
  ids, or a priority group is INSUFFICIENT_DATA, and exit non-zero.
- `smoke`: trainer `--dry-run-steps 20` into $SMOKE_DIR (refuse if it exists); print the projected full-run time.
- `train`: trainer full run into $TRAIN_DIR; add `--resume` automatically when `$TRAIN_DIR/last_state.pt`
  exists, otherwise require $TRAIN_DIR to be absent or empty.
- `calibrate`: `calibrate_vision_core.py --train-output-dir $TRAIN_DIR --out-dir $CALIB_DIR`; print overall
  status and the gate values from `go_no_go_calibrated.json`.
- `test`: only if `$CALIB_DIR/go_no_go_calibrated.json` says `PASS_VALIDATION` (check in the script too, before
  calling Python). Run `run_backup_test.py` with $CALIB_DIR, $TRAIN_DIR, $LOCKED_DIR,
  `directives/locked_testset_sha256.json`, `directives/DECISION_RULE.md`, $V31_JSON, `--out-dir $TEST_DIR`.
  Print only the decision line; the owner reads `backup_vs_v31.md`.
- `restore`: copy `$PREV_DIR/{vision_images,vision_dataset,vision_smoke,vision_train,vision_calib}` that exist
  into $WORK with the same names, preserving files, and refuse if a target already exists. Verify after copying
  that every image path in `$DATA_DIR/train.jsonl` and `val.jsonl` exists.
- Unknown stage: print the list and exit 2.
Every stage logs to `$WORK/logs/<stage>_<UTC time>.log` as well as the screen. No stage ever writes into
$LOCKED_DIR or reads the test set except `check`, `data` (duplicate check only) and `test`.

## 3. `directives/KAGGLE_BACKUP_RUNBOOK.md` (for the owner, plain language)
One-time setup: make the bundle; create three private Kaggle datasets (code bundle; `chestxray-locked-testset`
from the Desktop backup folder; `chestxray-v31-outputs` with `v3_test.json`); notebook settings (GPU T4,
internet on, the same HF token secret as the v3.1 notebook); the exact first cells (unzip the bundle into
/kaggle/working/code, cd there). Then one section per session: which STAGE commands to run, how to save the
version (Save Version -> Save & Run All), and how to restore in the next session (add the previous version's
output as an input, run STAGE=restore with PREV_DIR). Include: what to send back to Claude after `smoke`,
`calibrate` and `test`; that `test` is run exactly once; what to do if `preflight` stops. Never ask the owner
to edit code.

## 4. Tests (`tests/test_kaggle_backup_scripts.py`, offline, no Kaggle, no network)
Run the shell script with `bash` and a fake `PYTHON_BIN` that records its arguments to a file and exits 0 (or a
given code), with all paths pointed at temp dirs:
1. `data` passes `--vision-cache`, the locked exclusion list and the same data flags as `run_kaggle_v3.sh`
   (parse them from that file, so the test fails if they drift).
2. `data` and `smoke` refuse an existing output dir; `train` adds `--resume` only when last_state.pt exists.
3. `test` refuses (without calling Python) when go_no_go_calibrated.json is missing or not PASS_VALIDATION, and
   calls `run_backup_test.py` with every required argument when it passes.
4. `restore` copies and refuses existing targets; detects a missing image path.
5. Unknown stage exits 2; every stage writes a log file.
6. No stage other than check/data/test references $LOCKED_DIR (assert on recorded arguments).
7. `make_kaggle_bundle.sh` in a temp git repo: zip contains only committed files plus BUNDLE_COMMIT.txt and
   refuses to overwrite.
8. `bash -n` passes for both scripts; shellcheck if available (skip that one check only if shellcheck is not
   installed, and say so; this is the only allowed skip).
Show test 3 failing first against a version that does not check PASS_VALIDATION in the shell.

## 5. Report (`.tmp/task07_review.txt`)
Failing output first and why; full unittest output (baseline 105 ran, 104 passed, 1 skipped); `git status
--short`; `git log --oneline -2`; changes from this spec; untested items. Do not commit or push.

Stop after showing your plan, and wait for approval before editing.
Last line check: when asked, repeat this exact code: TASK07-END-K2B9.
