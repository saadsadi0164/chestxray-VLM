#!/usr/bin/env bash
set -euo pipefail

# ChestXStudio-VLM: One-stage-per-session Kaggle runner for Vision Core backup.
# Usage: STAGE=<check|data|preflight|smoke|train|calibrate|recalibrate|test|restore|cleanup> bash scripts/run_kaggle_backup.sh

WORK="${WORK:-/kaggle/working}"
IMG_DIR="${IMG_DIR:-${WORK}/vision_images}"
DATA_DIR="${DATA_DIR:-${WORK}/vision_dataset}"
SMOKE_DIR="${SMOKE_DIR:-${WORK}/vision_smoke}"
TRAIN_DIR="${TRAIN_DIR:-${WORK}/vision_train}"
CALIB_DIR="${CALIB_DIR:-${WORK}/vision_calib}"
# Study 3 Amendment A: two-stage re-calibration output; the one-time test reads this folder.
CALIB2_DIR="${CALIB2_DIR:-${WORK}/vision_calib_2s}"
# Study selector (default 3 = the running Study 3; 4 = directives/STUDY4_PREREG.md rules 1-3).
STUDY="${STUDY:-3}"
case "${STUDY}" in
  3) U_ONES="Atelectasis,Edema"; PARENT_FLAG=(); REPORT_RULE="two_stage_f1_v1"; DECISION_RULE="directives/STUDY3_AMENDMENT_A.md"
     MAX_CHEXPERT=50000 ;;
  4) U_ONES="Atelectasis,Edema,Cardiomegaly,Enlarged Cardiomediastinum"; PARENT_FLAG=(--parent-ecm-from-cardiomegaly)
     REPORT_RULE="two_stage_f1_parent_v1"; DECISION_RULE="directives/STUDY4_PREREG.md"
     # Fixed in STUDY4_PREREG.md from Study 3's data (highest CheXpert patient used: 15810): calibration patients
     # are never Study 2/3 patients, and the CheXpert stream is long enough to reach them.
     CHEXPERT_FRESH_AFTER_PATIENT=15810; MAX_CHEXPERT=75000 ;;
  5) # directives/STUDY5_PREREG.md: Study 4 rules + bug fixes + more CheXpert; ChestX-Det training dropped
     # (no NIH patient IDs, so locked-test patients could not be excluded); uncertain/unannotated labels are
     # left out of listing-threshold fits.
     U_ONES="Atelectasis,Edema,Cardiomegaly,Enlarged Cardiomediastinum"; PARENT_FLAG=(--parent-ecm-from-cardiomegaly)
     REPORT_RULE="two_stage_f1_parent_v1"; DECISION_RULE="directives/STUDY5_PREREG.md"
     CHEXPERT_FRESH_AFTER_PATIENT=15810; MAX_CHEXPERT=140000
     PADCHEST_FIX=(--padchest-unmapped-fix --chexpert-jpeg-cache); RECAL_EXTRA=(--exclude-uncertain --decision-rule "${DECISION_RULE}")
     USE_CHESTXDET=0 ;;
  *) echo "ERROR: STUDY must be 3, 4 or 5 (got '${STUDY}')." >&2; exit 2 ;;
esac
PADCHEST_FIX=(${PADCHEST_FIX[@]+"${PADCHEST_FIX[@]}"}); RECAL_EXTRA=(${RECAL_EXTRA[@]+"${RECAL_EXTRA[@]}"})
USE_CHESTXDET="${USE_CHESTXDET:-1}"
TEST_DIR="${TEST_DIR:-${WORK}/vision_test}"
LOCKED_DIR="${LOCKED_DIR:-/kaggle/input/chestxray-locked-testset}"
V31_JSON="${V31_JSON:-/kaggle/input/chestxray-v31-outputs/v3_test.json}"
PREV_DIR="${PREV_DIR:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_TIME_LIMIT="${TRAIN_TIME_LIMIT:-11h}"
STAGE="${STAGE:-}"

# Make `from execution...` imports work for every script, whatever the caller's environment.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Hugging Face streaming over several hours: longer timeouts (the CheXpert loader also retries and resumes).
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"

# Study 2 (directives/STUDY2_PREREG.md). NIH ChestX-ray14 official release attached as a Kaggle input;
# auto-detected below unless NIH_DIR is set.
NIH_DIR="${NIH_DIR:-}"
MIN_FREE_GB_DATA="${MIN_FREE_GB_DATA:-16}"
# Study 3: free space needed after the build / before training (checkpoints + last_state.pt atomic save ~3 GB).
MIN_FREE_GB_TRAIN="${MIN_FREE_GB_TRAIN:-5}"
# Run deadline (Unix seconds) for one background run of every stage; see stage_train.
RUN_DEADLINE_UNIX="${RUN_DEADLINE_UNIX:-}"
POST_TRAIN_RESERVE_MIN="${POST_TRAIN_RESERVE_MIN:-60}"
TRAIN_FINALIZE_SLACK_MIN="${TRAIN_FINALIZE_SLACK_MIN:-15}"
# Training must have at least this long, or it does not start (and the data build is cut off to leave it).
MIN_TRAIN_MIN="${MIN_TRAIN_MIN:-180}"
MIN_DATA_MIN="${MIN_DATA_MIN:-30}"
# Study 3: CheXpert patients numbered above this were never used by Study 2 (it streamed patients 1-8024).
CHEXPERT_FRESH_AFTER_PATIENT="${CHEXPERT_FRESH_AFTER_PATIENT:-8024}"

# Backup training recipe (Study 3, directives/STUDY3_PREREG.md): Stage A 2 epochs, Stage B 4 epochs, top
# backbone LR 2e-5 with layer-wise decay 0.75, EMA 0.999 of weights, mild non-flip augmentation, ASL gamma_neg 2,
# epoch selection on source-stratified AUROC. Used by both smoke and train.
BACKUP_TRAIN_ARGS=(
  --stage-a-epochs 2
  --stage-b-epochs 4
  --stage-b-backbone-lr 2e-5
  --stage-b-llrd 0.75
  --ema-decay 0.999
  --augmentation mild
  --asl-gamma-neg 2
  --selection-metric source_stratified
)

VALID_STAGES="check data preflight smoke train calibrate cleanup test restore recalibrate"
RESOLVED_LOCKED_DIR=""
RESOLVED_V31_JSON=""

print_valid_stages() {
  echo "Supported STAGE values: ${VALID_STAGES}" >&2
}

is_valid_stage() {
  local s="$1"
  local item=""
  for item in ${VALID_STAGES}; do
    if [[ "${item}" == "${s}" ]]; then
      return 0
    fi
  done
  return 1
}

resolve_nih_dir() {
  if [[ -n "${NIH_DIR}" ]]; then
    if [[ ! -d "${NIH_DIR}" ]]; then
      echo "ERROR: NIH_DIR does not exist: ${NIH_DIR}" >&2
      return 1
    fi
    return 0
  fi
  local matches=()
  local f=""
  while IFS= read -r f; do
    matches+=("$(dirname "${f}")")
  done < <(find /kaggle/input -maxdepth 6 -name 'Data_Entry_2017*.csv' 2>/dev/null | sort)
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "ERROR: expected exactly one NIH ChestX-ray14 release (Data_Entry_2017*.csv) under /kaggle/input, found ${#matches[@]}." >&2
    echo "       Add the Kaggle dataset 'NIH Chest X-rays' as an input, or set NIH_DIR." >&2
    return 1
  fi
  NIH_DIR="${matches[0]}"
}

check_free_disk_gb() {
  local need="$1"
  local avail_kb=""
  avail_kb="$(df -Pk "${WORK}" | awk 'NR==2 {print $4}')"
  if [[ -z "${avail_kb}" ]] || (( avail_kb / 1048576 < need )); then
    echo "ERROR: need at least ${need} GB free in ${WORK} (have $(( ${avail_kb:-0} / 1048576 )) GB)." >&2
    return 1
  fi
}

resolve_locked_dir() {
  if [[ -f "${LOCKED_DIR}/test_manifest.jsonl" ]]; then
    if [[ ! -f "${LOCKED_DIR}/heldout_patient_ids.json" || ! -d "${LOCKED_DIR}/test_images" ]]; then
      echo "ERROR: ${LOCKED_DIR} contains test_manifest.jsonl but is missing heldout_patient_ids.json or test_images/." >&2
      return 1
    fi
    RESOLVED_LOCKED_DIR="${LOCKED_DIR}"
    echo "Locked test set directory: ${RESOLVED_LOCKED_DIR}"
    return 0
  fi

  if [[ ! -d "${LOCKED_DIR}" ]]; then
    echo "ERROR: LOCKED_DIR does not exist: ${LOCKED_DIR}. Run 'find /kaggle/input -maxdepth 3' to inspect mounts." >&2
    return 1
  fi

  local matches=()
  local candidate=""
  local dir_path=""
  while IFS= read -r candidate; do
    dir_path="$(dirname "${candidate}")"
    if [[ -f "${dir_path}/heldout_patient_ids.json" && -d "${dir_path}/test_images" ]]; then
      matches+=("${dir_path}")
    fi
  done < <(find "${LOCKED_DIR}" -maxdepth 3 -type f -name "test_manifest.jsonl" | sort)

  if [[ "${#matches[@]}" -eq 0 ]]; then
    echo "ERROR: No locked test set directory (containing test_manifest.jsonl, heldout_patient_ids.json, test_images/) found under ${LOCKED_DIR} (maxdepth 3)." >&2
    return 1
  fi
  if [[ "${#matches[@]}" -gt 1 ]]; then
    echo "ERROR: Ambiguous locked test set directories under ${LOCKED_DIR} (${#matches[@]} matches; expected 1):" >&2
    printf '  - %s\n' "${matches[@]}" >&2
    return 1
  fi

  RESOLVED_LOCKED_DIR="${matches[0]}"
  echo "Located nested locked test set directory: ${RESOLVED_LOCKED_DIR}"
}

resolve_v31_json() {
  if [[ -f "${V31_JSON}" ]]; then
    RESOLVED_V31_JSON="${V31_JSON}"
    echo "v3.1 results file: ${RESOLVED_V31_JSON}"
    return 0
  fi

  local search_dir="${V31_DIR:-$(dirname "${V31_JSON}")}"
  if [[ ! -d "${search_dir}" ]]; then
    echo "ERROR: V31_JSON not found at ${V31_JSON} and directory ${search_dir} does not exist." >&2
    return 1
  fi

  local matches=()
  local candidate=""
  while IFS= read -r candidate; do
    matches+=("${candidate}")
  done < <(find "${search_dir}" -maxdepth 3 -type f -name "v3_test.json" | sort)

  if [[ "${#matches[@]}" -eq 0 ]]; then
    echo "ERROR: No v3_test.json found under ${search_dir} (maxdepth 3)." >&2
    return 1
  fi
  if [[ "${#matches[@]}" -gt 1 ]]; then
    echo "ERROR: Ambiguous v3_test.json files under ${search_dir} (${#matches[@]} matches; expected 1):" >&2
    printf '  - %s\n' "${matches[@]}" >&2
    return 1
  fi

  RESOLVED_V31_JSON="${matches[0]}"
  echo "Located nested v3.1 results file: ${RESOLVED_V31_JSON}"
}

parse_duration_seconds() {
  local raw="$1"
  if [[ "${raw}" =~ ^([0-9]+([.][0-9]+)?)([smhd]?)$ ]]; then
    local num="${BASH_REMATCH[1]}"
    local unit="${BASH_REMATCH[3]}"
    awk -v n="${num}" -v u="${unit}" 'BEGIN {
      if (u == "m") printf "%.6f\n", n * 60;
      else if (u == "h") printf "%.6f\n", n * 3600;
      else if (u == "d") printf "%.6f\n", n * 86400;
      else printf "%.6f\n", n;
    }'
    return 0
  fi
  echo "ERROR: Invalid TRAIN_TIME_LIMIT format: ${raw}" >&2
  return 1
}

run_with_timeout() {
  local limit="$1"
  shift
  local rc=0

  if command -v timeout >/dev/null 2>&1; then
    if timeout "${limit}" "$@"; then
      rc=0
    else
      rc=$?
    fi
    return "${rc}"
  fi

  if command -v gtimeout >/dev/null 2>&1; then
    if gtimeout "${limit}" "$@"; then
      rc=0
    else
      rc=$?
    fi
    return "${rc}"
  fi

  local secs=""
  secs="$(parse_duration_seconds "${limit}")"
  local marker_dir=""
  marker_dir="$(mktemp -d)"
  local timed_out_file="${marker_dir}/timed_out"

  "$@" &
  local cmd_pid=$!

  (
    sleep "${secs}" >/dev/null 2>&1 &
    local sleep_pid=$!
    trap 'kill "${sleep_pid}" 2>/dev/null || true; exit 0' TERM INT
    wait "${sleep_pid}" 2>/dev/null || true
    : > "${timed_out_file}"
    kill -TERM "${cmd_pid}" 2>/dev/null || true
    sleep 1 >/dev/null 2>&1 || true
    kill -KILL "${cmd_pid}" 2>/dev/null || true
  ) >/dev/null 2>&1 &
  local watcher_pid=$!

  if wait "${cmd_pid}"; then
    rc=0
  else
    rc=$?
  fi

  kill -TERM "${watcher_pid}" 2>/dev/null || true
  wait "${watcher_pid}" 2>/dev/null || true

  if [[ -f "${timed_out_file}" ]]; then
    rc=124
  fi
  rm -rf "${marker_dir}"
  return "${rc}"
}

stage_check() {
  echo "=== [STAGE=check] Environment & Locked Test Set Verification ==="
  if [[ -f "BUNDLE_COMMIT.txt" ]]; then
    echo "Bundle commit: $(cat BUNDLE_COMMIT.txt)"
  else
    echo "Bundle commit: (BUNDLE_COMMIT.txt not present)"
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU(s):"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "  (nvidia-smi query failed)"
  else
    echo "GPU(s): (nvidia-smi unavailable)"
  fi

  mkdir -p "${WORK}"
  echo "Disk space (${WORK}):"
  df -h "${WORK}"

  if ! "${PYTHON_BIN}" -c 'import torch, datasets, torchxrayvision, pydicom, peft, execution.vision_core; print("Python packages: OK (torch " + torch.__version__ + ", cuda " + str(torch.cuda.is_available()) + ")")'; then
    echo "ERROR: missing Python packages. Run first: pip install -q torchxrayvision pydicom peft" >&2
    return 1
  fi

  resolve_locked_dir
  if [[ -e "${V31_JSON}" || -d "${V31_DIR:-$(dirname "${V31_JSON}")}" ]]; then
    resolve_v31_json
  else
    echo "v3.1 results mount not present yet (${V31_JSON}); will be required in STAGE=test."
  fi

  "${PYTHON_BIN}" execution/verify_locked_testset.py \
    --verify \
    --manifest "${RESOLVED_LOCKED_DIR}/test_manifest.jsonl" \
    --patient-ids "${RESOLVED_LOCKED_DIR}/heldout_patient_ids.json" \
    --images-dir "${RESOLVED_LOCKED_DIR}/test_images" \
    --hash-file directives/locked_testset_sha256.json
}

stage_preflight() {
  echo "=== [STAGE=preflight] Fail-Closed Input & Val-Split Checks (No Model Load) ==="
  "${PYTHON_BIN}" -c '
import sys
from execution.vision_data import validate_and_split_inputs
from execution.vision_metrics import InsufficientDataError, check_val_group_counts

train_jsonl, val_jsonl, excl_json = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    split_res = validate_and_split_inputs(
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        exclude_patients_json=excl_json,
        write_outputs=False,
    )
    group_counts = check_val_group_counts(
        split_res["val_select_records"],
        split_res["val_calib_records"],
    )
except InsufficientDataError as exc:
    print(f"PREFLIGHT FAILED (insufficient validation data): {exc}", file=sys.stderr)
    raise SystemExit(1)
except Exception as exc:
    msg = str(exc)
    if "ChestX-Det fallback ID" in msg:
        print(f"PREFLIGHT FAILED (ChestX-Det official labels failed to load): {msg}", file=sys.stderr)
    elif "CheXpert fallback ID" in msg:
        print(f"PREFLIGHT FAILED (CheXpert rows lack real patient_id): {msg}", file=sys.stderr)
    else:
        print(f"PREFLIGHT FAILED: {msg}", file=sys.stderr)
    raise SystemExit(1)

counts = split_res["manifest"]["counts"]
tr = counts["train"]
vs = counts["val_select"]
vc = counts["val_calib"]
print(
    "Preflight OK: train=%s rows (%s patients), val_select=%s rows, val_calib=%s rows"
    % (tr["rows"], tr["unique_patients"], vs["rows"], vc["rows"])
)
print(
    "Priority groups status: %s (low_count_groups=%s)"
    % (group_counts["low_count_flag"], group_counts["low_count_groups"])
)
' "${DATA_DIR}/train.jsonl" "${DATA_DIR}/val.jsonl" "${DATA_DIR}/heldout_patient_ids.json"
}

stage_data() {
  echo "=== [STAGE=data] Building Leak-Free Vision Cache Dataset ==="
  if [[ -e "${DATA_DIR}" ]]; then
    echo "ERROR: Refuse to overwrite existing DATA_DIR: ${DATA_DIR}" >&2
    return 1
  fi

  resolve_locked_dir

  mkdir -p "${WORK}"
  check_free_disk_gb "${MIN_FREE_GB_DATA}"
  resolve_nih_dir
  echo "NIH ChestX-ray14 release: ${NIH_DIR}"
  # Study 4 data additions (STUDY4_PREREG.md): RSNA radiologist labels on NIH images + full SIIM training set.
  local -a SIIM_FLAGS=(--siim-pneumo)
  # RSNA rows are NIH patients too: a flagged RSNA image removes that whole NIH patient (Study 4).
  local -a STUDY4_EXPAND=()
  if (( STUDY >= 4 )); then STUDY4_EXPAND=(--expand-patient-source rsna); fi
  local -a S4_FLAGS=()
  if (( STUDY >= 4 )); then
    local missing=""
    [[ -d "${RSNA_DIR:-}" ]] || missing+=" RSNA_DIR"
    [[ -f "${RSNA_MAPPING_JSON:-}" ]] || missing+=" RSNA_MAPPING_JSON"
    [[ -d "${SIIM_FULL_DIR:-}" ]] || missing+=" SIIM_FULL_DIR"
    if [[ "${USE_CHESTXDET}" == "1" ]]; then [[ -d "${CHESTXDET_DIR:-}" ]] || missing+=" CHESTXDET_DIR"; fi
    [[ -d "${FISABIO_LABELS_DIR:-}" ]] || missing+=" FISABIO_LABELS_DIR"
    [[ -d "${FISABIO_IMAGES_DIR:-}" ]] || missing+=" FISABIO_IMAGES_DIR"
    if [[ -n "${missing}" ]]; then
      echo "ERROR: STUDY=${STUDY} needs these inputs (see KAGGLE_BACKUP_RUNBOOK.md):${missing}" >&2
      return 1
    fi
    SIIM_FLAGS=(--siim-full-dir "${SIIM_FULL_DIR}" --siim-exclude-manifest "${RESOLVED_LOCKED_DIR}/test_manifest.jsonl")
    S4_FLAGS=(--rsna-dir "${RSNA_DIR}" --rsna-mapping-json "${RSNA_MAPPING_JSON}" --source-val-ratio rsna=0
              --fisabio-labels-dir "${FISABIO_LABELS_DIR}" --fisabio-images-dir "${FISABIO_IMAGES_DIR}"
              --source-val-ratio fisabio=0 --supplementary-out "${DATA_DIR}/supplementary_pneumonia.jsonl")
    if [[ "${USE_CHESTXDET}" == "1" ]]; then
      S4_FLAGS+=(--chestx-det-official-dir "${CHESTXDET_DIR}" --source-val-ratio chestx-det=0)
      if [[ -n "${CHESTXDET_JSON:-}" ]]; then
        S4_FLAGS+=(--chestx-det-labels-json "${CHESTXDET_JSON}")
      fi
    fi
    # Fail in minutes, not hours: the label files every Study 4 loader needs must exist before streaming starts.
    local f
    for f in "${RSNA_DIR}:stage_2_detailed_class_info.csv" "${SIIM_FULL_DIR}:train-rle.csv" \
             "${FISABIO_LABELS_DIR}:train_study_level.csv" "${FISABIO_LABELS_DIR}:train_image_level.csv"; do
      if [[ -z "$(find -L "${f%%:*}" -name "${f##*:}" -print -quit 2>/dev/null)" ]]; then
        echo "ERROR: STUDY=${STUDY} input ${f%%:*} has no ${f##*:}" >&2
        return 1
      fi
    done
    if [[ "${USE_CHESTXDET}" == "1" && -z "${CHESTXDET_JSON:-}" && -z "$(find -L "${CHESTXDET_DIR}" -iname 'ChestX_Det_train.json' -print -quit 2>/dev/null)" ]]; then
      echo "ERROR: ChestX-Det train labels not found; set CHESTXDET_JSON (see KAGGLE_BACKUP_RUNBOOK.md)" >&2
      return 1
    fi
  fi

  # Study 2: NIH patients with a (near-)twin of any locked-test image are excluded up front (whole patient).
  # The result is derived and deterministic, so a leftover from an interrupted attempt is recomputed.
  local excl_dir="${WORK}/study2_exclusions"
  rm -rf -- "${excl_dir}"
  mkdir -p "${excl_dir}"
  "${PYTHON_BIN}" execution/nih_test_twins.py \
    --nih-root "${NIH_DIR}" \
    --manifest "${RESOLVED_LOCKED_DIR}/test_manifest.jsonl" \
    --images-dir "${RESOLVED_LOCKED_DIR}/test_images" \
    --heldout-patient-ids "${RESOLVED_LOCKED_DIR}/heldout_patient_ids.json" \
    --out-report "${excl_dir}/nih_test_twins.json" \
    --out-exclusions "${excl_dir}/train_exclusion_patient_ids.json" \
    --source-threshold chexpert=none \
    --source-threshold padchest=none \
    --source-threshold chestx-det=2 \
    --source-threshold siim=6
  local f=""
  for f in nih_test_twins.json train_exclusion_patient_ids.json; do
    if [[ ! -s "${excl_dir}/${f}" ]]; then
      echo "ERROR: the NIH twin check did not write ${excl_dir}/${f}" >&2
      return 1
    fi
  done

  # With a run deadline, the build (hours of HF streaming) is bounded so training keeps MIN_TRAIN_MIN; a stalled
  # stream then fails clearly instead of silently eating the whole session.
  local build_limit="24h"
  if [[ -n "${RUN_DEADLINE_UNIX:-}" ]]; then
    if [[ ! "${RUN_DEADLINE_UNIX}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
      echo "ERROR: RUN_DEADLINE_UNIX must be a Unix time in seconds, got '${RUN_DEADLINE_UNIX}'." >&2
      return 1
    fi
    local data_secs=$(( ${RUN_DEADLINE_UNIX%.*} - $(date +%s) - (POST_TRAIN_RESERVE_MIN + MIN_TRAIN_MIN + 20) * 60 ))
    if (( data_secs < MIN_DATA_MIN * 60 || data_secs < 1 )); then
      echo "ERROR: only $(( data_secs / 60 )) min left for the data build before the run deadline." >&2
      return 1
    fi
    build_limit="${data_secs}s"
    echo "Data build time limit: $(( data_secs / 60 )) min (leaves >= ${MIN_TRAIN_MIN} min for training)."
  fi

  # Amendment 01: ChestX-Det is NOT used (its HF label masks are not aligned with its images).
  local build_rc=0
  run_with_timeout "${build_limit}" "${PYTHON_BIN}" execution/build_rulebook_dataset.py \
    --padchest-gr \
    --chexpert-hf \
    ${SIIM_FLAGS[@]+"${SIIM_FLAGS[@]}"} \
    ${S4_FLAGS[@]+"${S4_FLAGS[@]}"} \
    --max-per-source 3500 \
    --exclude-patients-json "${excl_dir}/train_exclusion_patient_ids.json" \
    --format-version v3 \
    --pure-ratio 0.80 \
    --cad-aligned-ratio 0.10 \
    --max-normal-ratio 0.20 \
    --min-class-count 400 \
    --strict-min-class \
    --image-size 512 \
    --vision-cache \
    --siim-train-negatives \
    --max-oversample-factor 5 \
    --val-ratio 0.10 \
    --source-val-ratio padchest=0.25 \
    --source-val-ratio nih=0 \
    --source-val-ratio chexpert-fresh=0.15 \
    --nih-root "${NIH_DIR}" \
    --max-nih 20000 \
    --max-chexpert "${MAX_CHEXPERT}" \
    --max-padchest 10000 \
    --chexpert-u-ones "${U_ONES}" \
    ${PADCHEST_FIX[@]+"${PADCHEST_FIX[@]}"} \
    ${PARENT_FLAG[@]+"${PARENT_FLAG[@]}"} \
    --defer-chexpert-u-ones \
    --chexpert-fresh-after-patient "${CHEXPERT_FRESH_AFTER_PATIENT}" \
    --img-cache-dir "${IMG_DIR}" \
    --out-dir "${DATA_DIR}" || build_rc=$?
  if [[ "${build_rc}" -eq 124 ]]; then
    echo "ERROR: the data build did not finish within ${build_limit} (stalled or too slow); stopping." >&2
    return 1
  elif [[ "${build_rc}" -ne 0 ]]; then
    echo "ERROR: the data build failed (exit code ${build_rc})." >&2
    return "${build_rc}"
  fi

  mkdir -p "${DATA_DIR}"
  if [[ -f "${RESOLVED_LOCKED_DIR}/heldout_patient_ids.json" ]]; then
    cp "${RESOLVED_LOCKED_DIR}/heldout_patient_ids.json" "${DATA_DIR}/heldout_patient_ids.json"
  fi
  cp "${excl_dir}/nih_test_twins.json" "${excl_dir}/train_exclusion_patient_ids.json" "${DATA_DIR}/"

  "${PYTHON_BIN}" execution/verify_locked_testset.py \
    --check-duplicates \
    --manifest "${RESOLVED_LOCKED_DIR}/test_manifest.jsonl" \
    --patient-ids "${RESOLVED_LOCKED_DIR}/heldout_patient_ids.json" \
    --images-dir "${RESOLVED_LOCKED_DIR}/test_images" \
    --compare-jsonl "${DATA_DIR}/train.jsonl" "${DATA_DIR}/val.jsonl" \
    --dup-report-json "${DATA_DIR}/test_duplicate_check.json"

  "${PYTHON_BIN}" -c '
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print(f"ERROR: Missing duplicate report JSON: {p}", file=sys.stderr)
    raise SystemExit(1)
with open(p, "r", encoding="utf-8") as fh:
    rep = json.load(fh)
exact = int(rep.get("exact_match_count", 0))
near = int(rep.get("perceptual_match_count", 0))
print(f"Before removal: exact duplicate matches: {exact}, near-duplicate candidates: {near}")
' "${DATA_DIR}/test_duplicate_check.json"

  # Remove every flagged train/val image (exact or near match). The locked test set is never changed.
  "${PYTHON_BIN}" execution/remove_test_duplicates.py \
    --report "${DATA_DIR}/test_duplicate_check.json" \
    --data-dir "${DATA_DIR}" \
    --expand-patient-source nih ${STUDY4_EXPAND[@]+"${STUDY4_EXPAND[@]}"}

  "${PYTHON_BIN}" execution/verify_locked_testset.py \
    --check-duplicates \
    --manifest "${RESOLVED_LOCKED_DIR}/test_manifest.jsonl" \
    --patient-ids "${RESOLVED_LOCKED_DIR}/heldout_patient_ids.json" \
    --images-dir "${RESOLVED_LOCKED_DIR}/test_images" \
    --compare-jsonl "${DATA_DIR}/train.jsonl" "${DATA_DIR}/val.jsonl" \
    --dup-report-json "${DATA_DIR}/test_duplicate_check_after.json"

  "${PYTHON_BIN}" -c '
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print(f"ERROR: Missing duplicate report JSON: {p}", file=sys.stderr)
    raise SystemExit(1)
with open(p, "r", encoding="utf-8") as fh:
    rep = json.load(fh)
exact = int(rep.get("exact_match_count", 0))
near = int(rep.get("perceptual_match_count", 0))
print(f"After removal: exact duplicate matches: {exact}, near-duplicate candidates: {near}")
if exact > 0 or near > 0:
    print(f"ERROR: duplicates remain against the locked test set after removal; see {p}", file=sys.stderr)
    raise SystemExit(1)
' "${DATA_DIR}/test_duplicate_check_after.json"

  # Study 2: SIIM validation images are NIH radiographs without NIH patient IDs; NIH training patients with a
  # twin of one are removed from training (validation is never changed).
  local -a twin_train=(--train-source NIH-CXR14)
  if (( STUDY >= 4 )); then twin_train+=(--train-source RSNA); fi
  if (( STUDY >= 4 )) && [[ "${USE_CHESTXDET}" == "1" ]]; then twin_train+=(--train-source ChestX-Det); fi
  "${PYTHON_BIN}" execution/remove_val_twins.py --data-dir "${DATA_DIR}" --val-source SIIM ${twin_train[@]+"${twin_train[@]}"}
  if [[ ! -s "${DATA_DIR}/val_twin_removed.json" ]]; then
    echo "ERROR: the validation-twin check did not write ${DATA_DIR}/val_twin_removed.json" >&2
    return 1
  fi

  # Study 4 rule 5: data-quality filter (unreadable/blank images, contradictory duplicate labels, train=val images).
  if (( STUDY >= 4 )); then
    "${PYTHON_BIN}" execution/quality_filter.py --data-dir "${DATA_DIR}"
    if [[ ! -s "${DATA_DIR}/quality_filter.json" ]]; then
      echo "ERROR: the quality filter did not write ${DATA_DIR}/quality_filter.json" >&2
      return 1
    fi
    # Free disk: delete cached images no split references (dropped NIH/SIIM-negative/filtered rows).
    "${PYTHON_BIN}" execution/quality_filter.py --data-dir "${DATA_DIR}" --prune-images "${IMG_DIR}"
  fi

  du -sh "${IMG_DIR}" 2>/dev/null | awk '{print "[Disk] image cache " $1}' || true
  # Study 5: Kaggle saves at most ~20 GB of a session's output; a bigger data session would save partially.
  if (( STUDY >= 5 )); then
    local out_kb
    out_kb="$(du -sk "${WORK}" 2>/dev/null | awk '{print $1}')"
    echo "[Disk] session output ${out_kb:-?} KB (limit for saving: ${MAX_OUTPUT_GB:-19} GB)"
    if [[ -n "${out_kb}" ]] && (( out_kb > ${MAX_OUTPUT_GB:-19} * 1024 * 1024 )); then
      echo "ERROR: the data session output is over ${MAX_OUTPUT_GB:-19} GB and would not save completely." >&2
      return 1
    fi
  fi
  check_free_disk_gb "${MIN_FREE_GB_TRAIN}"
  stage_preflight
}

stage_smoke() {
  echo "=== [STAGE=smoke] 20-Step Dry Run & Timing Projection ==="
  if [[ -e "${SMOKE_DIR}" ]]; then
    echo "ERROR: Refuse to overwrite existing SMOKE_DIR: ${SMOKE_DIR}" >&2
    return 1
  fi

  "${PYTHON_BIN}" execution/train_vision_core.py \
    --train-jsonl "${DATA_DIR}/train.jsonl" \
    --val-jsonl "${DATA_DIR}/val.jsonl" \
    --exclude-patients-json "${DATA_DIR}/heldout_patient_ids.json" \
    --output-dir "${SMOKE_DIR}" \
    "${BACKUP_TRAIN_ARGS[@]}" \
    --dry-run-steps 20

  "${PYTHON_BIN}" -c '
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print(f"ERROR: Missing smoke run_config.json: {p}", file=sys.stderr)
    raise SystemExit(1)
with open(p, "r", encoding="utf-8") as fh:
    cfg = json.load(fh)
sec = float(cfg.get("dry_run_profile", {}).get("total_projected_seconds", 0.0))
print(f"Projected full training run time: {sec / 3600.0:.2f} hours ({sec / 60.0:.1f} minutes, {sec:.1f}s)")
' "${SMOKE_DIR}/run_config.json"
}

stage_train() {
  check_free_disk_gb "${MIN_FREE_GB_TRAIN}"
  echo "=== [STAGE=train] Full Vision Core Training (Limit: ${TRAIN_TIME_LIMIT}) ==="
  local train_args=(
    execution/train_vision_core.py
    --train-jsonl "${DATA_DIR}/train.jsonl"
    --val-jsonl "${DATA_DIR}/val.jsonl"
    --exclude-patients-json "${DATA_DIR}/heldout_patient_ids.json"
    --output-dir "${TRAIN_DIR}"
    "${BACKUP_TRAIN_ARGS[@]}"
  )

  if [[ -f "${TRAIN_DIR}/last_state.pt" ]]; then
    echo "Resuming from ${TRAIN_DIR}/last_state.pt"
    train_args+=(--resume)
  else
    if [[ -e "${TRAIN_DIR}" ]]; then
      if [[ ! -d "${TRAIN_DIR}" ]]; then
        echo "ERROR: TRAIN_DIR exists and is not a directory: ${TRAIN_DIR}" >&2
        return 1
      fi
      if [[ -n "$(ls -A "${TRAIN_DIR}")" ]]; then
        echo "ERROR: TRAIN_DIR is not empty and has no last_state.pt: ${TRAIN_DIR}" >&2
        return 1
      fi
    fi
  fi

  # Study 2: one background run holds every stage. With RUN_DEADLINE_UNIX (set by the notebook's first cell),
  # training must finish POST_TRAIN_RESERVE_MIN before that deadline so calibrate + cleanup still run; the trainer
  # stops before an epoch that would not fit and finalizes on its best completed epoch. The timeout is a backstop.
  local limit="${TRAIN_TIME_LIMIT}"
  if [[ -n "${RUN_DEADLINE_UNIX:-}" ]]; then
    if [[ ! "${RUN_DEADLINE_UNIX}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
      echo "ERROR: RUN_DEADLINE_UNIX must be a Unix time in seconds, got '${RUN_DEADLINE_UNIX}'." >&2
      return 1
    fi
    local now_s="" train_end="" avail="" hard="" cap=""
    now_s="$(date +%s)"
    train_end=$(( ${RUN_DEADLINE_UNIX%.*} - POST_TRAIN_RESERVE_MIN * 60 ))
    avail=$(( train_end - now_s ))
    if (( avail < MIN_TRAIN_MIN * 60 )); then
      echo "ERROR: only $(( avail / 60 )) min left for training before the run deadline (need >= ${MIN_TRAIN_MIN})." >&2
      return 1
    fi
    cap="$(parse_duration_seconds "${TRAIN_TIME_LIMIT}")"
    cap="${cap%.*}"
    hard=$(( avail + TRAIN_FINALIZE_SLACK_MIN * 60 ))
    if (( hard > cap )); then hard="${cap}"; fi
    limit="${hard}s"
    train_args+=(--deadline-unix "${train_end}")
    echo "Run deadline: training finalizes by $(date -u -d "@${train_end}" 2>/dev/null || echo "${train_end}") ($(( avail / 60 )) min available; hard stop after ${hard}s)."
  fi

  local rc=0
  if run_with_timeout "${limit}" "${PYTHON_BIN}" "${train_args[@]}"; then
    rc=0
  else
    rc=$?
  fi

  if [[ "${rc}" -eq 124 ]]; then
    if [[ -n "${RUN_DEADLINE_UNIX:-}" ]]; then
      echo "ERROR: training was stopped by the hard time limit before it could finalize; no go_no_go.json." >&2
      echo "       last_state.pt is kept (cleanup does not run), so training can be resumed in a new session." >&2
      return 1
    fi
    echo "Time limit reached; last completed epoch is saved. Run STAGE=restore then STAGE=train in the next session."
    return 0
  fi
  if [[ "${rc}" -ne 0 ]]; then
    echo "ERROR: Training exited with code ${rc}" >&2
    return "${rc}"
  fi
}

stage_calibrate() {
  echo "=== [STAGE=calibrate] Offline val_calib Calibration & Validation Gates ==="
  local calib_rc=0
  "${PYTHON_BIN}" execution/calibrate_vision_core.py \
    --train-output-dir "${TRAIN_DIR}" \
    --out-dir "${CALIB_DIR}" \
    --operating-source CheXpert \
    --operating-source PadChest-GR \
    --operating-source SIIM \
    --per-source-fa CheXpert \
    --per-source-fa PadChest-GR \
    --gate-rule test_aligned_v1 \
    --suppress-classes-below 10 || calib_rc=$?

  if [[ ! -f "${CALIB_DIR}/go_no_go_calibrated.json" ]]; then
    echo "ERROR: calibration produced no go_no_go_calibrated.json (exit code ${calib_rc})" >&2
    if [[ "${calib_rc}" -eq 0 ]]; then calib_rc=1; fi
    return "${calib_rc}"
  fi
  if [[ "${calib_rc}" -ne 0 ]]; then
    echo "NOTE: calibration exited with code ${calib_rc}. If it refused to start (for example a non-empty"
    echo "      ${CALIB_DIR}), the summary below may be from an EARLIER run; check the log above."
  fi

  "${PYTHON_BIN}" -c '
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print(f"ERROR: Missing calibration output: {p}", file=sys.stderr)
    raise SystemExit(1)
with open(p, "r", encoding="utf-8") as fh:
    rep = json.load(fh)
ag = rep.get("auroc_gate", {})
sg = rep.get("sensitivity_gate", {})
op = rep.get("operating_point", {})
print("Calibration overall :", rep.get("overall"))
print("Calibration status  :", rep.get("status"))
ta = rep.get("test_aligned_gate")
if ta:
    ce = (ta.get("chosen_entry") or {}).get("test_aligned") or {}
    print("Test-aligned gate   : %s (binding; FA_mix=%s NB_mix=%s macro10=%s)" % (
        ta.get("status"), ce.get("false_alarm_test_mix"), ce.get("normal_bias_test_mix"), ce.get("macro_sensitivity_10")))
    print("Suppressed classes  :", ta.get("suppressed_classes"))
    print("(AUROC and 8-group sensitivity gates below are reported, not binding.)")
print("AUROC gate          : %s (val_select=%s, val_calib=%s)" % (ag.get("status"), ag.get("val_select"), ag.get("val_calib")))
if sg.get("reason"):
    print("Sensitivity gate    : %s (value=%s, reason=%s)" % (sg.get("status"), sg.get("value"), sg.get("reason")))
else:
    print("Sensitivity gate    : %s (value=%s)" % (sg.get("status"), sg.get("value")))
print("Operating point     : feasible_q_exists=%s (chosen_q=%s)" % (op.get("feasible_q_exists"), op.get("chosen_q")))
if op.get("rule"):
    print("Operating rule      : %s (chosen_t=%s)" % (op.get("rule"), op.get("chosen_t")))
' "${CALIB_DIR}/go_no_go_calibrated.json"
  return "${calib_rc}"
}

stage_recalibrate() {
  echo "=== [STAGE=recalibrate] Study ${STUDY}: two-stage re-calibration, rule ${REPORT_RULE} (saved probabilities only) ==="
  if [[ -e "${CALIB2_DIR}" ]]; then
    echo "ERROR: ${CALIB2_DIR} already exists; refusing to overwrite a re-calibration." >&2
    return 1
  fi
  local rc=0
  "${PYTHON_BIN}" execution/recalibrate_two_stage.py \
    --train-output-dir "${TRAIN_DIR}" \
    --calib-dir "${CALIB_DIR}" \
    --out-dir "${CALIB2_DIR}" \
    --operating-source CheXpert \
    --operating-source PadChest-GR \
    --operating-source SIIM \
    --suppress-classes-below 10 \
    --report-rule "${REPORT_RULE}" ${RECAL_EXTRA[@]+"${RECAL_EXTRA[@]}"} || rc=$?
  if [[ "${rc}" -ne 0 && "${rc}" -ne 1 ]]; then
    echo "ERROR: re-calibration failed (exit code ${rc})." >&2
    return "${rc}"
  fi
  echo "Two-stage go/no-go: ${CALIB2_DIR}/go_no_go_calibrated.json (exit code ${rc}: 0 = PASS_VALIDATION, 1 = FAIL)"
  return 0
}

stage_test() {
  echo "=== [STAGE=test] One-Time Locked Test Evaluation (Study ${STUDY}, ${DECISION_RULE}) ==="
  local go_no_go_path="${CALIB2_DIR}/go_no_go_calibrated.json"
  if [[ ! -f "${go_no_go_path}" ]]; then
    echo "ERROR: Refusing STAGE=test (without calling Python): missing ${go_no_go_path}." >&2
    return 1
  fi
  local compact_json=""
  compact_json="$(tr -d '[:space:]' < "${go_no_go_path}")"
  if [[ "${compact_json}" != *'"overall":"PASS_VALIDATION"'* || "${compact_json}" == *'"overall":"FAIL"'* ]]; then
    echo "ERROR: Refusing STAGE=test (without calling Python): ${go_no_go_path} does not report PASS_VALIDATION." >&2
    return 1
  fi

  resolve_locked_dir
  resolve_v31_json

  "${PYTHON_BIN}" execution/run_backup_test.py \
    --calib-dir "${CALIB2_DIR}" \
    --train-output-dir "${TRAIN_DIR}" \
    --reports-dir "${RESOLVED_LOCKED_DIR}" \
    --hash-file directives/locked_testset_sha256.json \
    --decision-rule "${DECISION_RULE}" \
    --v31-results "${RESOLVED_V31_JSON}" \
    --out-dir "${TEST_DIR}" \
    --deciding-exclude-source ChestX-Det \
    --deciding-ids-file directives/study2_deciding_ids.json

  "${PYTHON_BIN}" -c '
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print(f"ERROR: Missing decision.json: {p}", file=sys.stderr)
    raise SystemExit(1)
with open(p, "r", encoding="utf-8") as fh:
    dec = json.load(fh)
print("DECISION:", dec.get("decision"))
' "${TEST_DIR}/decision.json"

  # Study 4: supplementary pneumonia check on held-out RSNA/FISABIO patients (report-only, after the decision).
  if (( STUDY >= 4 )); then
    "${PYTHON_BIN}" execution/supplementary_eval.py \
      --train-output-dir "${TRAIN_DIR}" \
      --calib-dir "${CALIB2_DIR}" \
      --manifest "${DATA_DIR}/supplementary_pneumonia.jsonl" \
      --out "${TEST_DIR}/supplementary_pneumonia.json" || echo "WARNING: supplementary check failed (report-only)." >&2
  fi
}

stage_cleanup() {
  echo "=== [STAGE=cleanup] Removing bulky intermediates so the saved Kaggle output stays small ==="
  local p=""
  # Study 3 keeps vision_core_last.pt (EMA weights of the final epoch) for later diagnosis; ~350 MB.
  for p in "${IMG_DIR}" "${SMOKE_DIR}" "${TRAIN_DIR}/last_state.pt"; do
    if [[ -e "${p}" ]]; then
      rm -rf -- "${p}"
      echo "Removed ${p}"
    fi
  done
  if [[ -d "${DATA_DIR}" ]]; then
    find "${DATA_DIR}" -maxdepth 1 \( -name '*.pre_dedup' -o -name '*.pre_valtwin' -o -name '*.pre_quality' \) -type f -print -delete
  fi
  du -sh "${WORK}" 2>/dev/null || true
}

stage_restore() {
  echo "=== [STAGE=restore] Restoring Session State from PREV_DIR ==="
  if [[ -z "${PREV_DIR}" || ! -d "${PREV_DIR}" ]]; then
    echo "ERROR: PREV_DIR must point to an existing previous session directory (got: '${PREV_DIR}')." >&2
    return 1
  fi

  local dirs=("vision_images" "vision_dataset" "vision_smoke" "vision_train" "vision_calib" "vision_calib_2s")
  local d=""
  local found=0

  for d in "${dirs[@]}"; do
    if [[ -d "${PREV_DIR}/${d}" ]]; then
      found=$((found + 1))
      if [[ -e "${WORK}/${d}" ]]; then
        echo "ERROR: Refuse to overwrite existing restore target: ${WORK}/${d}" >&2
        return 1
      fi
    fi
  done

  if [[ "${found}" -eq 0 ]]; then
    echo "ERROR: No restorable session folders found inside ${PREV_DIR} (expected any of: ${dirs[*]})." >&2
    return 1
  fi

  mkdir -p "${WORK}"
  for d in "${dirs[@]}"; do
    if [[ -d "${PREV_DIR}/${d}" ]]; then
      if [[ "${d}" == "vision_images" ]]; then
        # The image cache is read-only after the data stage and can exceed half of Kaggle's 20 GB working disk
        # (Study 4: ~16 GB), so it is linked, not copied. Dataset paths (WORK/vision_images/...) still resolve.
        ln -s "${PREV_DIR}/${d}" "${WORK}/${d}"
        echo "Linked ${PREV_DIR}/${d} -> ${WORK}/${d} (read-only image cache, not copied)"
      else
        cp -a "${PREV_DIR}/${d}" "${WORK}/${d}"
        echo "Restored ${PREV_DIR}/${d} -> ${WORK}/${d}"
      fi
    fi
  done

  # Study 5: a training-resume session restores PREV_DIR = the previous training session's output (whose image
  # link does not survive saving) and links the image cache from PREV_IMAGES_DIR = the data session's output.
  if [[ ! -d "${IMG_DIR}" && -n "${PREV_IMAGES_DIR:-}" ]]; then
    if [[ ! -d "${PREV_IMAGES_DIR}/vision_images" ]]; then
      echo "ERROR: PREV_IMAGES_DIR has no vision_images: ${PREV_IMAGES_DIR}" >&2
      return 1
    fi
    rm -f -- "${IMG_DIR}"  # a dangling link saved by the previous session
    ln -s "${PREV_IMAGES_DIR}/vision_images" "${IMG_DIR}"
    echo "Linked ${PREV_IMAGES_DIR}/vision_images -> ${IMG_DIR} (read-only image cache, not copied)"
  fi
  if [[ ! -d "${IMG_DIR}" ]]; then
    echo "NOTE: no ${IMG_DIR} restored (removed by STAGE=cleanup); only STAGE=test can follow, which needs no training images."
  elif [[ -f "${DATA_DIR}/train.jsonl" || -f "${DATA_DIR}/val.jsonl" ]]; then
    "${PYTHON_BIN}" -c '
import json, os, sys
checked = 0
missing = []
for jp in sys.argv[1:]:
    if not os.path.isfile(jp):
        continue
    with open(jp, "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            img = obj.get("image_path")
            checked += 1
            if not isinstance(img, str) or not os.path.isfile(img):
                missing.append(f"{jp}:{idx} -> {img!r}")
if missing:
    print(f"ERROR: Restore missing {len(missing)} image file(s):", file=sys.stderr)
    for item in missing[:10]:
        print(f"  - {item}", file=sys.stderr)
    raise SystemExit(1)
print(f"Verified {checked} restored dataset image paths exist on disk.")
' "${DATA_DIR}/train.jsonl" "${DATA_DIR}/val.jsonl"
  fi
}

run_stage() {
  case "$1" in
    check) stage_check ;;
    data) stage_data ;;
    preflight) stage_preflight ;;
    smoke) stage_smoke ;;
    train) stage_train ;;
    calibrate) stage_calibrate ;;
    recalibrate) stage_recalibrate ;;
    cleanup) stage_cleanup ;;
    test) stage_test ;;
    restore) stage_restore ;;
    *)
      echo "ERROR: Unknown STAGE '$1'." >&2
      print_valid_stages
      return 2
      ;;
  esac
}

if [[ -z "${STAGE}" ]] || ! is_valid_stage "${STAGE}"; then
  echo "ERROR: Unknown or empty STAGE='${STAGE}'." >&2
  print_valid_stages
  exit 2
fi

LOG_DIR="${WORK}/logs"
mkdir -p "${LOG_DIR}"
UTC_TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="${LOG_DIR}/${STAGE}_${UTC_TS}.log"

stage_footer() {
  # Runs from an EXIT trap so `set -e` keeps aborting stages on the first failing command.
  local rc="$1" t0="$2"
  echo "[Timing] STAGE=${STAGE} finished in $(( ($(date +%s) - t0) / 60 )) min (exit code ${rc})"
  df -h "${WORK}" 2>/dev/null | tail -1 | awk '{print "[Disk] used " $3 " of " $2 ", free " $4}' || true
}

(
  STAGE_T0="$(date +%s)"
  trap 'stage_footer "$?" "${STAGE_T0}"' EXIT
  run_stage "${STAGE}"
) 2>&1 | tee -a "${LOG_FILE}"
