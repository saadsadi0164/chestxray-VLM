# Kaggle Backup Runbook (Owner Guide)

This guide walks through training, validating, and (only if validation passes) testing the Vision Core backup on a Kaggle T4 GPU without editing code.

> **Important Live Session Warning**
> - **Files disappear when a live (interactive) Kaggle session ends**, so you MUST download all output folders before closing the session.
> - **Kaggle stops any session automatically after 12 hours.** Do not start `STAGE=train` in a live session unless Claude confirms from your `STAGE=smoke` timing projection that the full run + calibration + test will finish well inside your remaining 12-hour window (otherwise use the Fallback Saved-Version method at the bottom).

---

## Recommended Path (Study 3, `STUDY3_PREREG.md`, the final study): One Background Run, Two Cells

Use this instead of the live-session steps below. It runs on Kaggle's machine, so you can close the tab.
Inputs: `chestxray-locked-testset`, `chestxray-v31-outputs`, and the public Kaggle dataset **NIH Chest X-rays**
(`nih-chest-xrays/data`, found with "+ Add Input" -> search "NIH Chest X-rays"). GPU T4, Internet ON,
`HF_TOKEN` secret. Replace `<COMMIT>` with the full commit hash Claude gives you. Adjust the two
`/kaggle/input/...` paths if `!find /kaggle/input -maxdepth 3` shows them elsewhere. The NIH folder is found
automatically (the run stops with a clear message if it is missing).

Cell A (setup; also sets the run deadline 11.5 h from now, so training leaves time for calibration):

```python
import os, pathlib, shutil, subprocess, time
os.chdir("/kaggle/working")
subprocess.run(["pip", "install", "-q", "torchxrayvision", "pydicom", "peft"], check=True)
SHA = "<COMMIT>"
code_dir = pathlib.Path("/kaggle/working/code")
if code_dir.exists():
    shutil.rmtree(code_dir)
subprocess.run(["git", "clone", "-q", "--branch", "feat/data-integrity",
                "https://github.com/saadsadi0164/chestxray-VLM.git", str(code_dir)], check=True)
subprocess.run(["git", "-C", str(code_dir), "-c", "advice.detachedHead=false", "checkout", "-q", SHA], check=True)
(code_dir / "BUNDLE_COMMIT.txt").write_text(SHA + "\n")
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("HF_TOKEN")
os.environ.update({
    "HF_TOKEN": tok, "HUGGINGFACE_HUB_TOKEN": tok,
    "LOCKED_DIR": "/kaggle/input/datasets/saadsadi/chestxray-locked-testset",
    "V31_JSON": "/kaggle/input/datasets/saadsadi/chestxray-v31-outputs/v3_test.json",
    "RUN_DEADLINE_UNIX": str(int(time.time() + 11.5 * 3600)),
})
print("Code at", SHA)
```

Cell B (stages in order; stops at the first failure; never runs the test). Bulky files are removed only once
calibration has produced a result, so an interrupted training keeps what it needs to resume:

```bash
%%bash
cd /kaggle/working/code
rc=0
for s in check data train calibrate; do
  echo "########## STAGE=$s  $(date -u)"
  if ! STAGE=$s bash scripts/run_kaggle_backup.sh; then rc=1; echo "########## STAGE=$s FAILED"; break; fi
done
if [[ -f /kaggle/working/vision_calib/go_no_go_calibrated.json ]]; then
  STAGE=cleanup bash scripts/run_kaggle_backup.sh
fi
echo "########## END (exit status $rc; test NOT run)  $(date -u)"
```

Then **Save Version -> Save & Run All (Commit) -> Save**, stop any live session, close the tab. When the version
is complete, download the version's Output (about 0.9 GB after cleanup: it keeps both checkpoints) and send Claude
the folder, or at least: the log from `STAGE=calibrate` onwards, `vision_calib/go_no_go_calibrated.json`,
`vision_calib/calibration_report.json`, `vision_calib/val_calib_probabilities.jsonl`,
`vision_dataset/nih_test_twins.json`, `vision_dataset/val_twin_removed.json` and `vision_train/epoch_metrics.jsonl`.
The gate is `test_aligned_v1`; every stage prints `[Timing]` and `[Disk]` lines. The one-time test runs only after
Claude reviews a `PASS_VALIDATION` with the owner; it is decided on the 175 non-ChestX-Det studies
(`STUDY3_PREREG.md`). Study 3 is final: a FAIL means the backup is not shipped and the test stays unscored.

---

## One-Time Setup (Before Starting)

### 1. Build the code bundle on your Mac
In Terminal inside `/Users/saadsadi/Desktop/chestxray-task01`, run:

```bash
bash scripts/make_kaggle_bundle.sh
```

Note the printed zip path (`.tmp/kaggle_bundle/chestxray_code_<short sha>.zip`) and its SHA-256. The bundle includes only committed code files (never `.tmp/`, weights, or data).

### 2. Create three private Kaggle datasets
Upload these as **private** datasets on Kaggle:

1. **Code bundle** (`chestxray-backup-code`): upload the `.zip` file created in Step 1.
2. **`chestxray-locked-testset`**: upload all files from `/Users/saadsadi/Desktop/chestxray-locked-backup` (`test_manifest.jsonl`, `heldout_patient_ids.json`, and the `test_images/` folder).
3. **`chestxray-v31-outputs`**: upload `v3_test.json` from `/Users/saadsadi/Desktop/chestxray-v31-results/v3_test.json`.

### 3. Notebook settings
In your Kaggle notebook:
- **Accelerator**: **GPU T4** (or T4 x2; the trainer uses `cuda:0` automatically).
- **Internet**: **ON** (needed for streaming HuggingFace datasets in `STAGE=data` and downloading RAD-DINO weights).
- **Secrets**: attach the **exact same HuggingFace token secret** (`HF_TOKEN`) as your v3.1 notebook.
- **Inputs**: attach `chestxray-backup-code`, `chestxray-locked-testset`, and `chestxray-v31-outputs`.

---

## Main Path: Single Live (Interactive) Kaggle Session

Open **one live (interactive) notebook session** with **GPU T4** and **Internet ON**, and run the cells below **by hand, one cell at a time**.

### Step 1: Setup Cells (Run First)

Cell 1 (Python) loads `HF_TOKEN` from your Kaggle secret into the environment, unpacks the code bundle into `/kaggle/working/code`, and sets the working directory:

```python
import os
import pathlib
import shutil
import zipfile
from kaggle_secrets import UserSecretsClient

# Load HF token from the same Kaggle secret used by v3.1
secret_client = UserSecretsClient()
hf_token = secret_client.get_secret("HF_TOKEN")
os.environ["HF_TOKEN"] = hf_token
os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token

code_dir = pathlib.Path("/kaggle/working/code")
if code_dir.exists():
    shutil.rmtree(code_dir)
code_dir.mkdir(parents=True, exist_ok=True)

bundle_mount = pathlib.Path("/kaggle/input/chestxray-backup-code")
zips = sorted(bundle_mount.rglob("*.zip"))
if zips:
    with zipfile.ZipFile(zips[0], "r") as zf:
        zf.extractall(code_dir)
    print(f"Unzipped code bundle {zips[0]} -> {code_dir}")
else:
    # Handle Kaggle datasets that were auto-unpacked on upload
    candidates = [p for p in bundle_mount.rglob("execution") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"Could not locate code bundle inside {bundle_mount}")
    src_root = candidates[0].parent
    for item in src_root.iterdir():
        dst = code_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    print(f"Copied unpacked code folder {src_root} -> {code_dir}")

os.chdir(code_dir)
print("Working directory:", os.getcwd())
```

Cell 2 (diagnostic path check — copy and send this to Claude if any input path error occurs):

```bash
!find /kaggle/input -maxdepth 3
```

### Step 2: Check, Data Build, and Smoke Run (One Cell at a Time)

Run each cell and wait for it to finish before running the next:

```bash
!cd /kaggle/working/code && STAGE=check bash scripts/run_kaggle_backup.sh
```

```bash
!cd /kaggle/working/code && STAGE=data bash scripts/run_kaggle_backup.sh
```

```bash
!cd /kaggle/working/code && STAGE=smoke bash scripts/run_kaggle_backup.sh
```

#### If `STAGE=preflight` (run automatically at the end of `STAGE=data`) stops:
Do **not** edit any code or manifests. Copy the screen output, `/kaggle/working/logs/data_*.log`, and the output of `!find /kaggle/input -maxdepth 3`, and send them to Claude:
- **ChestX-Det fallback IDs without guards**: the dataset was built with older code. ChestX-Det mask-fallback rows must carry `unannotated_labels` (Nodule, Pneumothorax); rebuild with the current code.
- **CheXpert real patient IDs missing**: a streamed CheXpert row lacked a real patient identifier.
- **`INSUFFICIENT_DATA`**: one of the priority pathology groups had 0 positives or 0 negatives in `val_select` or `val_calib`.
- **Duplicates remain after removal**: `STAGE=data` removes every train/val image flagged as an exact or near match of a locked test image (originals kept as `*.pre_dedup`, list in `dedup_removed.json`), then re-checks into `test_duplicate_check_after.json`. It stops if anything is still flagged. The locked test set is never changed.

#### **STOP HERE** after `smoke` finishes:
Keep your live session open and send Claude:
1. The printed output from `check`, `data`, and `smoke` (especially near-duplicate counts and the **projected full-run time**).
2. `/kaggle/working/vision_smoke/run_config.json` (and `/kaggle/working/logs/smoke_*.log`).

Wait for Claude to confirm whether full training + calibration fits comfortably inside your remaining 12-hour live session. (If it will **not** fit, switch to the Fallback Saved-Version method below.)

### Step 3: Train and Calibrate (Same Live Session, Only After Claude Confirms Timing Fits)

Run these two cells one at a time in the **same live session**:

```bash
!cd /kaggle/working/code && STAGE=train bash scripts/run_kaggle_backup.sh
```

```bash
!cd /kaggle/working/code && STAGE=calibrate bash scripts/run_kaggle_backup.sh
```

#### **STOP HERE** after `calibrate` finishes:
**Keep the live session open** and send Claude:
1. The printed `Calibration overall`, `AUROC gate`, `Sensitivity gate`, and `Operating point` output.
2. `/kaggle/working/vision_calib/go_no_go_calibrated.json`
3. `/kaggle/working/vision_calib/calibration_report.json`
4. `/kaggle/working/logs/calibrate_*.log`

**Do NOT run `STAGE=test` until Claude reviews and approves the `calibrate` results.**
If `go_no_go_calibrated.json` says `FAIL`, do **not** run `STAGE=test` — proceed straight to Step 5 to download your training/calibration outputs.

#### Study 3 Amendment A (two-stage report): run `recalibrate` after `calibrate`
Since `directives/STUDY3_AMENDMENT_A.md`, the **two-stage** result decides, not the single-threshold one above.
After `calibrate` (same session, or a new session after `PREV_DIR=... STAGE=restore`), run once:

```bash
!cd /kaggle/working/code && STAGE=recalibrate bash scripts/run_kaggle_backup.sh
```

It reads `vision_calib/val_calib_probabilities.jsonl` (no model re-run) and writes `vision_calib_2s/`
(`thresholds.json`, `calibration_report.json`, `go_no_go_calibrated.json`); it refuses if that folder exists.
Send Claude `vision_calib_2s/go_no_go_calibrated.json` and `vision_calib_2s/calibration_report.json` together
with the `vision_calib/` files. `STAGE=test` requires `vision_calib_2s/go_no_go_calibrated.json` =
`PASS_VALIDATION` and Claude's review with the owner; the code is pinned to a commit that contains the amendment.

### Step 4: One-Time Locked Test (Same Live Session, Only After Claude Approves `calibrate`)

> **One-Time Rule**
> `STAGE=test` must be run **once and only once**. Never re-run `STAGE=test` if it fails or returns `SHIP_NEITHER`.

```bash
!cd /kaggle/working/code && STAGE=test bash scripts/run_kaggle_backup.sh
```

`STAGE=test` verifies `PASS_VALIDATION` before loading the model, scores both the backup and v3.1 identically from report text, and prints only the `DECISION:` line.

### Step 5: Download Everything Before Closing the Live Session

Files in `/kaggle/working` **disappear as soon as the live session closes** (or when Kaggle stops it at 12 hours). Before ending the session, download all of these from `/kaggle/working`:

- `/kaggle/working/vision_test/` (all files: `backup_vs_v31.md`, `decision.json`, `backup_test.json`, `v31_rescored.json`, `backup_reports.jsonl`, `preregistration.json`, `TEST_RUN_STARTED.json`)
- `/kaggle/working/vision_calib/` (all files: `go_no_go_calibrated.json`, `calibration_report.json`, `thresholds.json`, `val_calib_probabilities.jsonl`, `val_calib_reports.jsonl`)
- `/kaggle/working/vision_train/`:
  - `go_no_go.json`
  - `run_config.json`
  - `epoch_metrics.jsonl`
  - `vision_core.pt`
- `/kaggle/working/logs/` (all stage log files)

Optional single-archive convenience cell to bundle those exact deliverables in `/kaggle/working/backup_deliverables.tar.gz` for one-click download from Kaggle's `/kaggle/working` file browser:

```bash
!tar -czvf /kaggle/working/backup_deliverables.tar.gz -C /kaggle/working \
  vision_test vision_calib logs \
  vision_train/go_no_go.json \
  vision_train/run_config.json \
  vision_train/epoch_metrics.jsonl \
  vision_train/vision_core.pt
```

Send `backup_vs_v31.md`, `decision.json`, and the logs to Claude.

---

## Fallback Method: Multi-Session Saved Versions (`Save & Run All` + `STAGE=restore`)

Use this **only if** `STAGE=smoke` shows training will not fit in one 12-hour live session.
With this method, **each session is run via `Save Version -> Save & Run All (Commit)`** with **only that session's cells enabled**, because interactive runs without saving a version do not persist `/kaggle/working` into a new session's input dataset.

1. **Session 1 (Check + Data + Smoke)**: keep Setup cells + `STAGE=check`, `STAGE=data`, `STAGE=smoke` -> **Save Version -> Save & Run All (Commit)**. Send `smoke` timing to Claude.
2. **Session 2 (Training — repeat until all 10 epochs complete)**: attach the previous saved version's output as an input dataset (`find /kaggle/input -maxdepth 3` to verify its mount path), keep Setup cells + `PREV_DIR=/kaggle/input/<PREV_VERSION_DIR> STAGE=restore bash scripts/run_kaggle_backup.sh` + `STAGE=train bash scripts/run_kaggle_backup.sh` enabled, and **Save Version -> Save & Run All (Commit)**.
   - `STAGE=train` runs under `timeout ${TRAIN_TIME_LIMIT:-11h}` so the commit finishes cleanly before 12 hours and saves `last_state.pt`.
   - If training stopped at the 11-hour cutoff, repeat Session 2 restoring the newest Session 2 output (`--resume` is added automatically when `last_state.pt` exists) until `vision_core.pt` and `go_no_go.json` exist.
3. **Session 3 (Calibration)**: attach the completed training version's output, run `STAGE=restore` + `STAGE=calibrate` via **Save & Run All (Commit)**. Send calibration files to Claude and wait for approval.
4. **Session 4 (One-Time Locked Test — only after Claude approves)**: attach the calibration version's output (keeping `chestxray-locked-testset` and `chestxray-v31-outputs` attached), run `STAGE=restore` + `STAGE=test` **once** via **Save & Run All (Commit)**, then download the saved outputs (`vision_test/`, `vision_calib/`, `vision_train/`, `logs/`).

## Study 4 (`directives/STUDY4_PREREG.md`; Study 3 ended SHIP_NEITHER)
Study 4 does NOT use the single-session Cell B above. `STUDY=4` fixes `CHEXPERT_FRESH_AFTER_PATIENT=15810` and
75,000 CheXpert studies itself. It runs in sessions:

**Inputs** (the data stage checks them, and their label files, before streaming anything):
- `RSNA_DIR`: competition "RSNA Pneumonia Detection Challenge" (accept its rules) - `stage_2_detailed_class_info.csv`.
- `RSNA_MAPPING_JSON`: RSNA's "Mapping of the RSNA dataset to the original NIH dataset" JSON, uploaded as a private dataset.
- `SIIM_FULL_DIR`: dataset `jesperdramsch/siim-acr-pneumothorax-segmentation-data` (`train-rle.csv` + DICOM).
- `CHESTXDET_DIR`: dataset `mathurinache/chestxdetdataset` (images). Its Kaggle copy has no label file:
  `CHESTXDET_JSON` = `ChestX_Det_train.json` downloaded from Deepwise's GitHub at commit d82eb07 (sha256-checked).
- `FISABIO_LABELS_DIR`: competition "SIIM-FISABIO-RSNA COVID-19 Detection" (accept its rules).
- `FISABIO_IMAGES_DIR`: dataset `xhlulu/siim-covid19-resized-to-512px-png`.

**Session 1 (CPU is enough):** `STUDY=4` with `STAGE=check`, then `STAGE=data`. Save the version. The data stage
also runs the quality filter (`quality_filter.json`), deletes cached images no split uses (`[Prune]`), and writes
`supplementary_pneumonia.jsonl` (held-out patients, report-only).

**Session 2 (GPU):** attach session 1's output and set `PREV_DIR` to it; then `STUDY=4` with `STAGE=restore`
(the image cache is linked, not copied), `train`, `calibrate`, `recalibrate`. `calibrate` exits 1 when the
single-threshold rule fails; that result is report-only, so continue to `recalibrate` as long as
`vision_calib/val_calib_probabilities.jsonl` exists. `vision_calib_2s/go_no_go_calibrated.json` decides.

**Session 3 (only if `vision_calib_2s` says PASS_VALIDATION and Claude has reviewed it with the owner):**
`STUDY=4 STAGE=restore` then `STUDY=4 STAGE=test`. Download `vision_test/` (including
`supplementary_pneumonia.json`), `vision_calib/`, `vision_calib_2s/` and `logs/`.

## App: backup report mode
`BACKUP_MODEL_DIR=<folder with vision_core.pt, thresholds.json[, go_no_go_calibrated.json]> python app.py`
adds a "Backup Vision Core" mode that runs exactly the tested path (Vision Core -> thresholds -> template report).

## Running the Study 4 research model in the app (2026-12-10)
1. From the Kaggle session 2 notebook output, download `vision_train/vision_core.pt` (sha256 must be
   3dbb85f1b4a969db827ffee2a2dc0d599e8790900a49a5837d1eed08159007e0; `shasum -a 256 vision_core.pt`).
2. Put it in `results-2/study4_app/` next to `thresholds.json` and `go_no_go_calibrated.json`.
3. `BACKUP_MODEL_DIR=<path>/results-2/study4_app python app.py`, choose the "Backup Vision Core" mode.
The app shows NOT VALIDATED and refuses any other weights. Do not run the locked test with this folder.

## Study 5 (`directives/STUDY5_PREREG.md`)
Same inputs as Study 4 except `CHESTXDET_DIR`/`CHESTXDET_JSON` (not used). `STUDY=5` sets everything else.
- **Session 1 (CPU):** `STUDY=5` `STAGE=check`, then `STAGE=data`, with NO `RUN_DEADLINE_UNIX` (the build may take most of the 12 h). Save version.
- **Session 2 (GPU 2xT4):** attach session 1 output; `PREV_DIR=<session 1>` `STAGE=restore`, then `STAGE=train`
  (stops cleanly at the 11 h limit and keeps `last_state.pt`). Save version.
- **Session 3 (GPU):** attach sessions 1 and 2; `PREV_DIR=<session 2> PREV_IMAGES_DIR=<session 1>` `STAGE=restore`,
  then `STAGE=train` (resumes), `STAGE=calibrate`, `STAGE=recalibrate`. `vision_calib_2s/go_no_go_calibrated.json`
  decides. If training is still not finished, save and repeat session 3 with the newest output as `PREV_DIR`.
- **Session 4 (only after PASS_VALIDATION and review with the owner):** `STAGE=restore` then `STAGE=test`.
