"""
ChestXStudio-VLM: Vision Core Threshold Calibration and Validation Gates (Task 05)
Path: execution/calibrate_vision_core.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import execution.benchmark_baseline as benchmark_baseline
from execution.build_rulebook_dataset import _record_patient_key
from execution.report_parser import compute_clinical_metrics
from execution.report_writer import write_report
from execution.train_rulebook_vlm import AUX_CLASSES, AUX_CLASS_TO_IDX
from execution.train_vision_core import resolve_device
from execution.vision_core import (
    RAD_DINO_IMAGE_SIZE,
    RadDinoVisionCore,
    load_vision_core,
    preprocess_for_vision_core,
)
from execution.vision_data import (
    atomic_write_json,
    atomic_write_text,
    canonical_source,
    load_jsonl_records,
    sha256_file,
)
from execution.vision_inference import FINDING_CLASSES
from execution.vision_metrics import (
    AUROC_GATE,
    PRIORITY_GROUPS,
    SENSITIVITY_GATE,
    evaluate_val_select,
    mann_whitney_auroc,
)

LOGGER = logging.getLogger(__name__)

Q_MIN = 0.0005
Q_MAX = 0.25
Q_GRID_SIZE = 60
CALIB_FOLD_SALT = "calib-fold-v1:"
THRESHOLD_CLIP_EPS = 1e-6

# Amendment 01 operating rule: one study-level score. Per class, z = (logit p - mean)/sd over the normal
# reference studies; a study is abnormal iff max_c z_c >= t; listed findings are the classes with z_c >= t.
# Equivalent per-class thresholds sigmoid(mean_c + t * sd_c), so inference is unchanged. t is chosen on
# patient-level 2-fold cross-fitted (out-of-fold) metrics only.
OPERATING_RULE = "study_max_z_crossfit_v1"
T_MIN = 0.5
T_MAX = 6.0
T_STEP = 0.1
MIN_REF_NORMALS_PER_FOLD = 5
Z_SD_FLOOR = 1e-3

MAX_FALSE_ALARM_RATE = 0.18
MAX_NORMAL_BIAS_RATE = 0.10
MAX_FALSE_ALARM_BOOT90_UB = 0.25
MAX_NORMAL_BIAS_BOOT90_UB = 0.15
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_UPPER_QUANTILE = 0.90

CLASS_LOW_COUNT_MIN_POSITIVES = 10

APP_TARGET_NORMAL_BIAS_LT = 0.15
APP_TARGET_MACRO_SENS_GE = 0.60
APP_TARGET_FALSE_ALARM_LT = 0.25
APP_TARGET_COMPLIANCE_GE = 0.95

# Study 3 (STUDY3_PREREG.md): test-aligned gate. Out-of-fold estimates of the locked-test metrics themselves,
# weighted to the 175-study deciding set's source mix, with margins of about 90% pass probability per target.
GATE_RULES = ("amendment01", "test_aligned_v1")
DECIDING_FINDINGS = (
    "Lung Opacity", "Enlarged Cardiomediastinum", "Pneumothorax", "Edema", "Support Devices",
    "Cardiomegaly", "Atelectasis", "Effusion", "Consolidation", "Pneumonia",
)
TEST_NORMAL_MIX = {"CheXpert": 26, "PadChest-GR": 37}
TEST_ABNORMAL_MIX = {"CheXpert": 67, "PadChest-GR": 9, "SIIM": 36}
TA_MAX_FALSE_ALARM = 0.18
TA_MAX_NORMAL_BIAS = 0.10
TA_MIN_MACRO10 = 0.67
TA_MIN_FINDING_SUPPORT = 5
TA_MIN_NORMALS = {"CheXpert": 100, "PadChest-GR": 50}
TA_MIN_ABNORMALS = {"CheXpert": 100, "PadChest-GR": 10, "SIIM": 10}
SUPPRESS_MIN_POSITIVES_DEFAULT = 10

_FORBIDDEN_TEST_PATH_TOKENS = ("test_manifest", "heldout_patient_ids", "test_images")

UNMASKED_SCORING_NOTE = (
    "Scoring is unmasked, like the test run: unlabeled classes from partial-label "
    "sources (CheXpert, ChestX-Det, SIIM) count as errors when predicted."
)
OPTIMISTIC_FULL_VAL_CALIB_LABEL = "optimistic: fitted and scored on the same data"


class CalibrationInputError(ValueError):
    """Raised when required trainer outputs, hashes, splits, or records fail validation."""


class CalibrationFeasibilityError(RuntimeError):
    """Raised when no q in the operating-point grid satisfies all feasibility constraints."""


def _ensure_no_forbidden_test_path(path_like: str | os.PathLike[str], context: str = "path") -> None:
    raw = str(path_like)
    low = raw.lower()
    for token in _FORBIDDEN_TEST_PATH_TOKENS:
        if token in low:
            raise CalibrationInputError(
                f"Refusing to access forbidden test-set {context} containing {token!r}: {raw}"
            )


def _read_json_dict(path: Path, name: str) -> dict[str, Any]:
    _ensure_no_forbidden_test_path(path, context=name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing required {name}: {path}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationInputError(f"Invalid JSON in {name} ({path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise CalibrationInputError(f"Expected JSON object in {name} ({path}), got {type(parsed).__name__}")
    return parsed


def _extract_split_sha(container: dict[str, Any], split_key: str, source_name: str) -> tuple[str, int | None]:
    entry = container.get(split_key)
    if not isinstance(entry, dict):
        raise CalibrationInputError(f"{source_name} missing dict entry for {split_key!r}")
    sha = entry.get("sha256")
    if not isinstance(sha, str) or not sha.strip():
        raise CalibrationInputError(f"{source_name}[{split_key!r}] missing valid 'sha256'")
    rows = entry.get("rows")
    if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int)):
        raise CalibrationInputError(f"{source_name}[{split_key!r}] invalid 'rows': {rows!r}")
    return sha.strip().lower(), rows


def _extract_record_patient_ids(rec: dict[str, Any], idx: int, split_name: str) -> tuple[str, set[str]]:
    raw_pid = rec.get("patient_id")
    if not isinstance(raw_pid, str) or not raw_pid.strip():
        raise CalibrationInputError(
            f"{split_name} row {idx}: missing or non-string/empty 'patient_id': {raw_pid!r}"
        )
    pid = raw_pid.strip()
    ids = {pid}
    raw_gid = rec.get("group_id")
    if raw_gid is not None:
        if not isinstance(raw_gid, str):
            raise CalibrationInputError(
                f"{split_name} row {idx}: non-string 'group_id': {raw_gid!r}"
            )
        gid = raw_gid.strip()
        if gid:
            ids.add(gid)
    pkey = _record_patient_key(rec, idx).strip()
    if pkey:
        ids.add(pkey)
    return pkey, ids


def _normalize_record_study(rec: dict[str, Any], idx: int, seen_study_ids: set[str],
                            require_image: bool = True) -> dict[str, Any]:
    pkey, _ = _extract_record_patient_ids(rec, idx, "val_calib")
    src = canonical_source(rec.get("source"))

    raw_labels = rec.get("labels")
    if not isinstance(raw_labels, list):
        raise CalibrationInputError(f"val_calib row {idx}: 'labels' must be a list")
    cleaned_labels: set[str] = set()
    for lbl in raw_labels:
        if not isinstance(lbl, str) or lbl not in AUX_CLASS_TO_IDX:
            raise CalibrationInputError(f"val_calib row {idx}: unknown label {lbl!r} not in AUX_CLASSES")
        if lbl == "Normal":
            raise CalibrationInputError(
                f"val_calib row {idx}: 'labels' must not contain 'Normal' (use [] for normal studies)"
            )
        cleaned_labels.add(lbl)
    gt_findings = sorted(cleaned_labels)
    raw_unc: list[Any] = []
    for key in ("uncertain_labels", "unannotated_labels"):
        val = rec.get(key) or []
        if not isinstance(val, list):
            raise CalibrationInputError(f"val_calib row {idx}: '{key}' must be a list")
        raw_unc += val
    gt_uncertain = sorted({u for u in raw_unc if isinstance(u, str) and u in AUX_CLASS_TO_IDX} - cleaned_labels - {"Normal"})

    raw_img = rec.get("image_path")
    if not isinstance(raw_img, str) or not raw_img.strip():
        raise CalibrationInputError(f"val_calib row {idx}: missing or empty 'image_path'")
    _ensure_no_forbidden_test_path(raw_img, context="image_path")
    if require_image and not Path(raw_img).is_file():
        raise FileNotFoundError(f"val_calib row {idx}: missing image file {raw_img}")

    raw_sid = rec.get("study_id") or rec.get("id")
    if raw_sid is not None:
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise CalibrationInputError(f"val_calib row {idx}: invalid 'study_id': {raw_sid!r}")
        study_id = raw_sid.strip()
    else:
        study_id = f"study_{idx:06d}"
    if study_id in seen_study_ids:
        raise CalibrationInputError(f"Duplicate study_id in val_calib: {study_id!r}")
    seen_study_ids.add(study_id)

    return {
        "study_id": study_id,
        "patient_key": pkey,
        "patient_id": str(rec["patient_id"]).strip(),
        "source": src,
        "image_path": raw_img,
        "gt_findings": gt_findings,
        "gt_is_normal": len(gt_findings) == 0,
        "gt_uncertain": gt_uncertain,
    }


def validate_calibration_inputs(
    train_output_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    require_images: bool = True,
) -> dict[str, Any]:
    """
    Fail-closed validation of trainer outputs before loading any model.
    Verifies required files, non-dry-run status, checkpoint & split SHA-256 hashes,
    patient disjointness between val_calib and val_select, and non-empty normal/abnormal sets.
    """
    _ensure_no_forbidden_test_path(train_output_dir, context="train_output_dir")
    _ensure_no_forbidden_test_path(out_dir, context="out_dir")

    train_dir = Path(train_output_dir)
    out_p = Path(out_dir)

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Train output directory does not exist: {train_dir}")

    if out_p.exists():
        if not out_p.is_dir():
            raise FileExistsError(f"--out-dir exists and is not a directory: {out_p}")
        if any(out_p.iterdir()):
            raise FileExistsError(f"--out-dir must be new or empty: {out_p}")

    ckpt_path = train_dir / "vision_core.pt"
    val_calib_path = train_dir / "val_calib.jsonl"
    val_select_path = train_dir / "val_select.jsonl"
    go_no_go_path = train_dir / "go_no_go.json"
    manifest_path = train_dir / "data_split_manifest.json"
    run_config_path = train_dir / "run_config.json"

    for p in (ckpt_path, val_calib_path, val_select_path, go_no_go_path, manifest_path):
        _ensure_no_forbidden_test_path(p, context="input file")
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file in train_output_dir: {p}")

    go_no_go = _read_json_dict(go_no_go_path, "go_no_go.json")
    manifest = _read_json_dict(manifest_path, "data_split_manifest.json")

    if go_no_go.get("dry_run") is True:
        raise CalibrationInputError("Refusing dry-run go_no_go.json")
    selection_metric = "pooled"
    if run_config_path.is_file():
        run_cfg = _read_json_dict(run_config_path, "run_config.json")
        if run_cfg.get("dry_run") is True:
            raise CalibrationInputError("Refusing dry-run trainer directory (run_config.json dry_run=True)")
        sig = run_cfg.get("config_signature")
        if isinstance(sig, dict) and sig.get("selection_metric") is not None:
            selection_metric = str(sig["selection_metric"])
            if selection_metric not in ("pooled", "source_stratified"):
                raise CalibrationInputError(f"Unknown selection_metric in run_config.json: {selection_metric!r}")

    expected_ckpt_sha = go_no_go.get("vision_core_sha256")
    if not isinstance(expected_ckpt_sha, str) or not expected_ckpt_sha.strip():
        raise CalibrationInputError("go_no_go.json missing valid 'vision_core_sha256'")
    actual_ckpt_sha = sha256_file(ckpt_path).lower()
    if actual_ckpt_sha != expected_ckpt_sha.strip().lower():
        raise CalibrationInputError(
            f"SHA-256 mismatch for vision_core.pt: expected {expected_ckpt_sha!r}, got {actual_ckpt_sha!r}"
        )

    auroc_gate = go_no_go.get("auroc_gate")
    if not isinstance(auroc_gate, dict):
        raise CalibrationInputError("go_no_go.json missing dict 'auroc_gate'")
    val_select_auroc = auroc_gate.get("value")
    if isinstance(val_select_auroc, bool) or not isinstance(val_select_auroc, (int, float)):
        raise CalibrationInputError(f"go_no_go.json missing numeric auroc_gate['value']: {val_select_auroc!r}")
    val_select_auroc_f = float(val_select_auroc)
    if not math.isfinite(val_select_auroc_f):
        raise CalibrationInputError(f"go_no_go.json auroc_gate['value'] is not finite: {val_select_auroc!r}")
    if auroc_gate.get("split") != "val_select":
        raise CalibrationInputError(
            f"go_no_go.json auroc_gate['split'] must be 'val_select', got {auroc_gate.get('split')!r}"
        )

    manifest_splits = manifest.get("splits")
    if not isinstance(manifest_splits, dict):
        raise CalibrationInputError("data_split_manifest.json missing dict 'splits'")
    gng_splits = go_no_go.get("split_hashes")
    if not isinstance(gng_splits, dict):
        raise CalibrationInputError("go_no_go.json missing dict 'split_hashes'")

    actual_calib_sha = sha256_file(val_calib_path).lower()
    actual_select_sha = sha256_file(val_select_path).lower()

    man_calib_sha, man_calib_rows = _extract_split_sha(manifest_splits, "val_calib_jsonl", "data_split_manifest.json['splits']")
    man_select_sha, man_select_rows = _extract_split_sha(manifest_splits, "val_select_jsonl", "data_split_manifest.json['splits']")
    gng_calib_sha, gng_calib_rows = _extract_split_sha(gng_splits, "val_calib_jsonl", "go_no_go.json['split_hashes']")
    gng_select_sha, gng_select_rows = _extract_split_sha(gng_splits, "val_select_jsonl", "go_no_go.json['split_hashes']")

    if actual_calib_sha != man_calib_sha or actual_calib_sha != gng_calib_sha:
        raise CalibrationInputError(
            f"SHA-256 mismatch for val_calib.jsonl (disk={actual_calib_sha}, manifest={man_calib_sha}, go_no_go={gng_calib_sha})"
        )
    if actual_select_sha != man_select_sha or actual_select_sha != gng_select_sha:
        raise CalibrationInputError(
            f"SHA-256 mismatch for val_select.jsonl (disk={actual_select_sha}, manifest={man_select_sha}, go_no_go={gng_select_sha})"
        )

    val_calib_records = load_jsonl_records(val_calib_path, name="val_calib")
    val_select_records = load_jsonl_records(val_select_path, name="val_select")

    for expected_rows, actual_len, label in (
        (man_calib_rows, len(val_calib_records), "data_split_manifest val_calib"),
        (gng_calib_rows, len(val_calib_records), "go_no_go val_calib"),
        (man_select_rows, len(val_select_records), "data_split_manifest val_select"),
        (gng_select_rows, len(val_select_records), "go_no_go val_select"),
    ):
        if expected_rows is not None and int(expected_rows) != actual_len:
            raise CalibrationInputError(f"Row count mismatch for {label}: expected {expected_rows}, got {actual_len}")

    select_patient_ids: set[str] = set()
    for idx, rec in enumerate(val_select_records):
        _, ids = _extract_record_patient_ids(rec, idx, "val_select")
        select_patient_ids.update(ids)

    seen_study_ids: set[str] = set()
    val_calib_studies: list[dict[str, Any]] = []
    for idx, rec in enumerate(val_calib_records):
        _, ids = _extract_record_patient_ids(rec, idx, "val_calib")
        overlap = ids.intersection(select_patient_ids)
        if overlap:
            raise CalibrationInputError(
                f"Patient leakage: val_calib row {idx} patient {sorted(overlap)} appears in val_select"
            )
        val_calib_studies.append(_normalize_record_study(rec, idx, seen_study_ids, require_images))

    norm_ref_count = sum(1 for s in val_calib_studies if s["gt_is_normal"] and s["source"] != "SIIM")
    abn_count = sum(1 for s in val_calib_studies if not s["gt_is_normal"])
    if norm_ref_count == 0:
        raise CalibrationInputError("val_calib has zero normal reference studies (empty labels, excluding SIIM)")
    if abn_count == 0:
        raise CalibrationInputError("val_calib has zero abnormal studies")

    return {
        "train_output_dir": train_dir,
        "out_dir": out_p,
        "ckpt_path": ckpt_path,
        "go_no_go": go_no_go,
        "manifest": manifest,
        "val_select_auroc": val_select_auroc_f,
        "selection_metric": selection_metric,
        "val_calib_records": val_calib_records,
        "val_calib_studies": val_calib_studies,
        "hashes": {
            "vision_core_pt_sha256": actual_ckpt_sha,
            "val_calib_jsonl_sha256": actual_calib_sha,
            "val_select_jsonl_sha256": actual_select_sha,
        },
    }


def collect_val_calib_probabilities(
    model: RadDinoVisionCore,
    val_calib_studies: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, list[dict[str, Any]]]:
    """
    Runs one offline pass over val_calib (eval, no_grad, exact detect_findings preprocessing)
    and returns `(raw_logits [N, 26], probs_25 [N, 25], prob_jsonl_rows)`. Aborts on non-finite outputs.
    """
    model_classes = list(getattr(model, "classes", []))
    if model_classes != list(AUX_CLASSES):
        raise CalibrationInputError(
            f"Model classes mismatch: expected {len(AUX_CLASSES)} AUX_CLASSES, got {len(model_classes)}"
        )

    img_size = int(getattr(model, "image_size", RAD_DINO_IMAGE_SIZE))
    model = model.to(device=device, dtype=torch.float32)
    model.eval()

    raw_logits_list: list[torch.Tensor] = []
    probs_rows: list[list[float]] = []
    jsonl_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for study in val_calib_studies:
            _ensure_no_forbidden_test_path(study["image_path"], context="image_path")
            pixel_values = preprocess_for_vision_core(study["image_path"], image_size=img_size).unsqueeze(0)
            pixel_values = pixel_values.to(device=device, dtype=torch.float32)
            logits, spatial_maps = model(pixel_values)

            if logits.ndim != 2 or logits.shape != (1, len(AUX_CLASSES)):
                raise ValueError(f"Expected logits shape (1, {len(AUX_CLASSES)}), got {tuple(logits.shape)}")
            if spatial_maps.ndim != 4 or spatial_maps.shape[:2] != (1, len(AUX_CLASSES)):
                raise ValueError(
                    f"Expected spatial_maps shape (1, {len(AUX_CLASSES)}, H, W), got {tuple(spatial_maps.shape)}"
                )
            if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(spatial_maps).all()):
                raise ValueError(f"Model produced non-finite outputs on study {study['study_id']!r}")

            logits_1d = logits[0].detach().float().cpu()
            probs_26 = torch.sigmoid(logits_1d)
            if not bool(torch.isfinite(probs_26).all()):
                raise ValueError(f"Non-finite sigmoid probabilities on study {study['study_id']!r}")

            prob_map: dict[str, float] = {}
            row_vec: list[float] = []
            for cls in FINDING_CLASSES:
                p_val = float(probs_26[AUX_CLASS_TO_IDX[cls]].item())
                if not math.isfinite(p_val):
                    raise ValueError(f"Non-finite probability for {cls!r} on study {study['study_id']!r}")
                prob_map[cls] = p_val
                row_vec.append(p_val)

            raw_logits_list.append(logits_1d)
            probs_rows.append(row_vec)
            jsonl_rows.append({
                "study_id": study["study_id"],
                "patient_key": study["patient_key"],
                "patient_id": study["patient_id"],
                "source": study["source"],
                "labels": list(study["gt_findings"]),
                "uncertain_labels": list(study.get("gt_uncertain", [])),
                "probabilities": prob_map,
            })

    raw_logits = torch.stack(raw_logits_list, dim=0)
    probs_matrix = np.asarray(probs_rows, dtype=np.float64)
    return raw_logits, probs_matrix, jsonl_rows


def build_q_grid() -> np.ndarray:
    """Returns the fixed 60-point log-spaced q grid from 0.0005 to 0.25."""
    return np.geomspace(Q_MIN, Q_MAX, num=Q_GRID_SIZE, dtype=np.float64)


def compute_quantile_thresholds(ref_probs: np.ndarray, q: float) -> dict[str, float]:
    """
    Computes per-class thresholds as the `(1 - q)` quantile (NumPy 'higher' method)
    over the normal reference set, clipped strictly into `[1e-6, 1 - 1e-6]`.
    """
    arr = np.asarray(ref_probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != len(FINDING_CLASSES):
        raise ValueError(
            f"Expected ref_probs shape [N_ref>0, {len(FINDING_CLASSES)}], got {tuple(arr.shape)}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Normal reference probabilities contain non-finite values.")
    qf = float(q)
    if not math.isfinite(qf) or qf <= 0.0 or qf >= 1.0:
        raise ValueError(f"q must be strictly in (0, 1), got {q!r}")

    raw = np.quantile(arr, 1.0 - qf, axis=0, method="higher")
    clipped = np.clip(raw, THRESHOLD_CLIP_EPS, 1.0 - THRESHOLD_CLIP_EPS)
    return {cls: float(clipped[idx]) for idx, cls in enumerate(FINDING_CLASSES)}


def build_t_grid() -> np.ndarray:
    """Fixed t grid 0.5, 0.6, ..., 6.0 (56 points) in normal-reference z units."""
    n = int(round((T_MAX - T_MIN) / T_STEP)) + 1
    return np.round(T_MIN + T_STEP * np.arange(n, dtype=np.float64), 6)


def fit_max_z_reference(ref_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class mean and sd (ddof=1, floored) of logit(p) over the normal reference studies."""
    arr = np.asarray(ref_probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(FINDING_CLASSES):
        raise ValueError(f"Expected ref_probs shape [N_ref, {len(FINDING_CLASSES)}], got {tuple(arr.shape)}")
    if arr.shape[0] < 2:
        raise ValueError(f"Need at least 2 normal reference studies, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Normal reference probabilities contain non-finite values.")
    p = np.clip(arr, THRESHOLD_CLIP_EPS, 1.0 - THRESHOLD_CLIP_EPS)
    logit = np.log(p) - np.log1p(-p)
    mu = logit.mean(axis=0)
    sd = np.maximum(logit.std(axis=0, ddof=1), Z_SD_FLOOR)
    return mu, sd


def compute_max_z_thresholds(ref_probs: np.ndarray, t: float) -> dict[str, float]:
    """Per-class thresholds sigmoid(mean_c + t * sd_c), clipped strictly into (0, 1)."""
    tf = float(t)
    if not math.isfinite(tf):
        raise ValueError(f"t must be finite, got {t!r}")
    mu, sd = fit_max_z_reference(ref_probs)
    z_logit = mu + tf * sd
    thr = 1.0 / (1.0 + np.exp(-z_logit))
    clipped = np.clip(thr, THRESHOLD_CLIP_EPS, 1.0 - THRESHOLD_CLIP_EPS)
    return {cls: float(clipped[idx]) for idx, cls in enumerate(FINDING_CLASSES)}


def compute_eight_group_sensitivity(scored_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Computes 8-priority-group macro sensitivity from scored report records:
    - Excludes SIIM studies.
    - Nodule/Mass is positive if Nodule or Mass is in gt_findings, and predicted positive
      if Nodule or Mass is in pred_findings.
    """
    non_siim = [r for r in scored_records if canonical_source(r.get("source")) != "SIIM"]
    groups: dict[str, dict[str, Any]] = {}
    defined_sens: list[float] = []

    for group_name in PRIORITY_GROUPS:
        tp = 0
        fn = 0
        for rec in non_siim:
            gt_set = set(rec.get("gt_findings", []))
            pred_set = set(rec.get("pred_findings", []))
            if group_name == "Nodule/Mass":
                gt_pos = ("Nodule" in gt_set) or ("Mass" in gt_set)
                pred_pos = ("Nodule" in pred_set) or ("Mass" in pred_set)
            else:
                gt_pos = group_name in gt_set
                pred_pos = group_name in pred_set

            if gt_pos:
                if pred_pos:
                    tp += 1
                else:
                    fn += 1

        support = tp + fn
        sens = (float(tp) / float(support)) if support > 0 else None
        if sens is not None:
            defined_sens.append(sens)
        groups[group_name] = {
            "tp": tp,
            "fn": fn,
            "support": support,
            "sensitivity": sens,
            "low_count": bool(support < CLASS_LOW_COUNT_MIN_POSITIVES),
            "status": "LOW_COUNT" if support < CLASS_LOW_COUNT_MIN_POSITIVES else "OK",
        }

    macro = (sum(defined_sens) / float(len(defined_sens))) if defined_sens else None
    missing_groups = [g for g, info in groups.items() if info["support"] == 0]
    return {
        "macro_sensitivity": macro,
        "groups_evaluated": len(defined_sens),
        "missing_groups": missing_groups,
        "non_siim_studies": len(non_siim),
        "groups": groups,
    }


def score_studies_with_thresholds(
    studies: Sequence[dict[str, Any]],
    probs_matrix: np.ndarray,
    thresholds: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """
    Builds template reports with `write_report(..., zone=None)` and scores them using
    `benchmark_baseline._score_record` and `report_parser.compute_clinical_metrics`.
    """
    if len(studies) != probs_matrix.shape[0]:
        raise ValueError(f"studies ({len(studies)}) != probs_matrix rows ({probs_matrix.shape[0]})")
    if probs_matrix.shape[1] != len(FINDING_CLASSES):
        raise ValueError(f"Expected {len(FINDING_CLASSES)} columns in probs_matrix, got {probs_matrix.shape[1]}")

    # A threshold of None means the class is suppressed (never reported), as in vision_inference.
    thresh_arr = np.asarray([np.inf if thresholds[cls] is None else float(thresholds[cls]) for cls in FINDING_CLASSES],
                            dtype=np.float64)
    scored_records: list[dict[str, Any]] = []
    for idx, study in enumerate(studies):
        row = probs_matrix[idx]
        findings = [
            {"label": FINDING_CLASSES[c_idx], "zone": None}
            for c_idx in range(len(FINDING_CLASSES))
            if float(row[c_idx]) >= float(thresh_arr[c_idx])
        ]
        report_text = write_report(findings)
        scored_records.append(benchmark_baseline._score_record(study, report_text, 0.0))

    clinical = compute_clinical_metrics(scored_records)
    eight_group = compute_eight_group_sensitivity(scored_records)
    return scored_records, clinical, eight_group


def compute_patient_bootstrap_upper_bounds(
    scored_records: Sequence[dict[str, Any]],
    patient_keys: Sequence[str],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
    quantile: float = BOOTSTRAP_UPPER_QUANTILE,
) -> dict[str, Any]:
    """
    Computes one-sided 90% patient-clustered bootstrap upper bounds (1000 resamples,
    fixed seed) for false-alarm rate (normal studies) and normal-bias rate (abnormal studies).
    """
    if len(scored_records) != len(patient_keys):
        raise ValueError(
            f"scored_records ({len(scored_records)}) != patient_keys ({len(patient_keys)})"
        )
    if not scored_records:
        raise ValueError("Cannot compute bootstrap upper bounds on empty records.")

    per_patient: dict[str, list[int]] = {}
    for rec, pkey in zip(scored_records, patient_keys):
        counts = per_patient.setdefault(str(pkey), [0, 0, 0, 0])
        if rec["gt_is_normal"]:
            counts[0] += 1
            if rec["false_alarm"]:
                counts[1] += 1
        else:
            counts[2] += 1
            if rec["normal_bias"]:
                counts[3] += 1

    pat_ids = sorted(per_patient)
    mat = np.asarray([per_patient[pid] for pid in pat_ids], dtype=np.int64)
    n_pats = mat.shape[0]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_pats, size=(int(n_resamples), n_pats))
    totals = mat[idx].sum(axis=1)

    norm_totals = totals[:, 0]
    fa_totals = totals[:, 1]
    abn_totals = totals[:, 2]
    nb_totals = totals[:, 3]

    valid_fa = norm_totals > 0
    valid_nb = abn_totals > 0

    fa_boots = (
        fa_totals[valid_fa].astype(np.float64) / norm_totals[valid_fa].astype(np.float64)
        if np.any(valid_fa)
        else np.asarray([], dtype=np.float64)
    )
    nb_boots = (
        nb_totals[valid_nb].astype(np.float64) / abn_totals[valid_nb].astype(np.float64)
        if np.any(valid_nb)
        else np.asarray([], dtype=np.float64)
    )

    fa_ub = float(np.quantile(fa_boots, float(quantile))) if fa_boots.size > 0 else None
    nb_ub = float(np.quantile(nb_boots, float(quantile))) if nb_boots.size > 0 else None

    return {
        "false_alarm_upper_bound": fa_ub,
        "normal_bias_upper_bound": nb_ub,
        "n_resamples": int(n_resamples),
        "n_valid_fa_resamples": int(fa_boots.size),
        "n_valid_nb_resamples": int(nb_boots.size),
        "seed": int(seed),
        "quantile": float(quantile),
    }


def _normal_reference_mask(studies: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [bool(s["gt_is_normal"] and canonical_source(s["source"]) != "SIIM") for s in studies],
        dtype=bool,
    )


def select_operating_point(
    studies: Sequence[dict[str, Any]],
    probs_matrix: np.ndarray,
    seed: int = 42,
    q_grid: Sequence[float] | np.ndarray | None = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """
    Evaluates the 60-point q grid over `studies`, checks feasibility against point
    limits and 90% one-sided patient-bootstrap upper bounds, and selects the feasible q
    with highest code-defined macro sensitivity (ties -> smaller q).
    """
    ref_mask = _normal_reference_mask(studies)
    if not np.any(ref_mask):
        raise CalibrationInputError("Normal reference set (empty labels, excluding SIIM) is empty.")
    n_abn = sum(1 for s in studies if not s["gt_is_normal"])
    if n_abn == 0:
        raise CalibrationInputError("Cannot select operating point: zero abnormal studies.")

    ref_probs = probs_matrix[ref_mask]
    patient_keys = [s["patient_key"] for s in studies]
    grid_vals = [float(q) for q in (build_q_grid() if q_grid is None else q_grid)]

    grid_entries: list[dict[str, Any]] = []
    feasible_entries: list[dict[str, Any]] = []

    for q_val in grid_vals:
        thresholds = compute_quantile_thresholds(ref_probs, q_val)
        scored, clinical, eight_group = score_studies_with_thresholds(studies, probs_matrix, thresholds)
        boot = compute_patient_bootstrap_upper_bounds(
            scored,
            patient_keys=patient_keys,
            n_resamples=int(n_resamples),
            seed=int(seed),
            quantile=BOOTSTRAP_UPPER_QUANTILE,
        )

        norm_n = int(clinical["normal_studies"])
        abn_n = int(clinical["abnormal_studies"])
        fa_cnt = int(clinical["false_alarm_count"])
        nb_cnt = int(clinical["normal_bias_count"])
        fa_exact = (float(fa_cnt) / float(norm_n)) if norm_n > 0 else 1.0
        nb_exact = (float(nb_cnt) / float(abn_n)) if abn_n > 0 else 1.0

        fa_ub = boot["false_alarm_upper_bound"]
        nb_ub = boot["normal_bias_upper_bound"]

        reasons: list[str] = []
        if norm_n <= 0 or fa_exact > MAX_FALSE_ALARM_RATE:
            reasons.append(f"false_alarm_rate {fa_exact:.4f} > {MAX_FALSE_ALARM_RATE:.2f}")
        if abn_n <= 0 or nb_exact > MAX_NORMAL_BIAS_RATE:
            reasons.append(f"normal_bias_rate {nb_exact:.4f} > {MAX_NORMAL_BIAS_RATE:.2f}")
        if fa_ub is None or fa_ub >= MAX_FALSE_ALARM_BOOT90_UB:
            reasons.append(f"false_alarm_boot90_ub {fa_ub} >= {MAX_FALSE_ALARM_BOOT90_UB:.2f}")
        if nb_ub is None or nb_ub >= MAX_NORMAL_BIAS_BOOT90_UB:
            reasons.append(f"normal_bias_boot90_ub {nb_ub} >= {MAX_NORMAL_BIAS_BOOT90_UB:.2f}")

        feasible = len(reasons) == 0
        entry = {
            "q": q_val,
            "thresholds": thresholds,
            "false_alarm_rate": fa_exact,
            "false_alarm_count": fa_cnt,
            "normal_studies": norm_n,
            "false_alarm_boot_90_ub": fa_ub,
            "normal_bias_rate": nb_exact,
            "normal_bias_count": nb_cnt,
            "abnormal_studies": abn_n,
            "normal_bias_boot_90_ub": nb_ub,
            "macro_sensitivity": float(clinical["macro_sensitivity"]),
            "eight_group_macro_sensitivity": eight_group["macro_sensitivity"],
            "rulebook_compliance": float(clinical["rulebook_compliance"]),
            "feasible": feasible,
            "infeasibility_reasons": reasons,
        }
        grid_entries.append(entry)
        if feasible:
            feasible_entries.append(entry)

    if not feasible_entries:
        return {
            "status": "NO_FEASIBLE_OPERATING_POINT",
            "feasible": False,
            "chosen_q": None,
            "chosen_thresholds": None,
            "chosen_entry": None,
            "grid": grid_entries,
        }

    best_entry = max(
        feasible_entries,
        key=lambda item: (item["macro_sensitivity"], -item["q"]),
    )
    return {
        "status": "OK",
        "feasible": True,
        "chosen_q": float(best_entry["q"]),
        "chosen_thresholds": dict(best_entry["thresholds"]),
        "chosen_entry": best_entry,
        "grid": grid_entries,
    }


def assign_calib_fold(patient_key: str) -> str:
    """
    Deterministic, row-order-independent fold assignment for val_calib cross-fitting:
    `sha256("calib-fold-v1:" + patient_key)[0] % 2 == 0` -> `"A"`, else `"B"`.
    """
    digest = hashlib.sha256(f"{CALIB_FOLD_SALT}{patient_key}".encode("utf-8")).digest()
    return "A" if (digest[0] % 2) == 0 else "B"


def _fit_fold_and_score_other(
    fit_name: str,
    eval_name: str,
    fit_studies: list[dict[str, Any]],
    fit_probs: np.ndarray,
    eval_studies: list[dict[str, Any]],
    eval_probs: np.ndarray,
    seed: int,
    q_grid: Sequence[float] | np.ndarray | None,
    n_resamples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    if not fit_studies or not eval_studies:
        reason = f"Fold {fit_name} or {eval_name} is empty (fit={len(fit_studies)}, eval={len(eval_studies)})."
        return {
            "fit_fold": fit_name,
            "eval_fold": eval_name,
            "fit_studies": len(fit_studies),
            "eval_studies": len(eval_studies),
            "status": "NO_FEASIBLE_OPERATING_POINT",
            "feasible": False,
            "reason": reason,
            "chosen_q": None,
            "chosen_thresholds": None,
            "eval_metrics": None,
            "grid": [],
        }, None

    ref_mask = _normal_reference_mask(fit_studies)
    abn_cnt = sum(1 for s in fit_studies if not s["gt_is_normal"])
    if not np.any(ref_mask) or abn_cnt == 0:
        reason = (
            f"Fold {fit_name} lacks normal reference studies ({int(np.sum(ref_mask))}) "
            f"or abnormal studies ({abn_cnt})."
        )
        return {
            "fit_fold": fit_name,
            "eval_fold": eval_name,
            "fit_studies": len(fit_studies),
            "eval_studies": len(eval_studies),
            "status": "NO_FEASIBLE_OPERATING_POINT",
            "feasible": False,
            "reason": reason,
            "chosen_q": None,
            "chosen_thresholds": None,
            "eval_metrics": None,
            "grid": [],
        }, None

    fit_res = select_operating_point(
        fit_studies,
        fit_probs,
        seed=seed,
        q_grid=q_grid,
        n_resamples=n_resamples,
    )
    if not fit_res["feasible"]:
        reason = f"Fold {fit_name} had no feasible operating point under the calibration rule."
        return {
            "fit_fold": fit_name,
            "eval_fold": eval_name,
            "fit_studies": len(fit_studies),
            "eval_studies": len(eval_studies),
            "status": "NO_FEASIBLE_OPERATING_POINT",
            "feasible": False,
            "reason": reason,
            "chosen_q": None,
            "chosen_thresholds": None,
            "eval_metrics": None,
            "grid": fit_res["grid"],
        }, None

    thresholds = fit_res["chosen_thresholds"]
    eval_scored, eval_clinical, eval_eight = score_studies_with_thresholds(eval_studies, eval_probs, thresholds)
    fa_cnt = int(eval_clinical["false_alarm_count"])
    norm_n = int(eval_clinical["normal_studies"])
    nb_cnt = int(eval_clinical["normal_bias_count"])
    abn_n = int(eval_clinical["abnormal_studies"])

    return {
        "fit_fold": fit_name,
        "eval_fold": eval_name,
        "fit_studies": len(fit_studies),
        "eval_studies": len(eval_studies),
        "status": "OK",
        "feasible": True,
        "reason": None,
        "chosen_q": fit_res["chosen_q"],
        "chosen_thresholds": thresholds,
        "eval_metrics": {
            "false_alarm_rate": (float(fa_cnt) / float(norm_n)) if norm_n > 0 else None,
            "false_alarm_count": fa_cnt,
            "normal_studies": norm_n,
            "normal_bias_rate": (float(nb_cnt) / float(abn_n)) if abn_n > 0 else None,
            "normal_bias_count": nb_cnt,
            "abnormal_studies": abn_n,
            "macro_sensitivity": float(eval_clinical["macro_sensitivity"]),
            "eight_group_macro_sensitivity": eval_eight["macro_sensitivity"],
            "rulebook_compliance": float(eval_clinical["rulebook_compliance"]),
            "clinical_summary": eval_clinical,
            "eight_group_details": eval_eight,
        },
        "grid": fit_res["grid"],
    }, eval_scored


def run_cross_fitting(
    studies: Sequence[dict[str, Any]],
    probs_matrix: np.ndarray,
    seed: int = 42,
    q_grid: Sequence[float] | np.ndarray | None = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """
    Splits `studies` by patient into Fold A and Fold B via `calib-fold-v1:` parity,
    fits q on A -> scores B, fits q on B -> scores A, and pools out-of-fold scored
    reports ONLY when both folds find a feasible q.
    """
    fold_a_idx: list[int] = []
    fold_b_idx: list[int] = []
    for idx, study in enumerate(studies):
        if assign_calib_fold(study["patient_key"]) == "A":
            fold_a_idx.append(idx)
        else:
            fold_b_idx.append(idx)

    fold_a_studies = [studies[i] for i in fold_a_idx]
    fold_b_studies = [studies[i] for i in fold_b_idx]
    fold_a_probs = probs_matrix[fold_a_idx] if fold_a_idx else np.zeros((0, len(FINDING_CLASSES)), dtype=np.float64)
    fold_b_probs = probs_matrix[fold_b_idx] if fold_b_idx else np.zeros((0, len(FINDING_CLASSES)), dtype=np.float64)

    res_a_to_b, scored_b = _fit_fold_and_score_other(
        "A", "B", fold_a_studies, fold_a_probs, fold_b_studies, fold_b_probs, seed, q_grid, n_resamples
    )
    res_b_to_a, scored_a = _fit_fold_and_score_other(
        "B", "A", fold_b_studies, fold_b_probs, fold_a_studies, fold_a_probs, seed, q_grid, n_resamples
    )

    if scored_b is not None and scored_a is not None:
        oof_by_idx: dict[int, dict[str, Any]] = {}
        for orig_i, rec in zip(fold_b_idx, scored_b):
            oof_by_idx[orig_i] = rec
        for orig_i, rec in zip(fold_a_idx, scored_a):
            oof_by_idx[orig_i] = rec
        oof_scored = [oof_by_idx[i] for i in range(len(studies))]
        oof_clinical = compute_clinical_metrics(oof_scored)
        oof_eight = compute_eight_group_sensitivity(oof_scored)
        return {
            "available": True,
            "reason": None,
            "fold_rule": f'sha256("{CALIB_FOLD_SALT}" + patient_key)[0] % 2 == 0 -> A else B',
            "fold_a_patients": len({s["patient_key"] for s in fold_a_studies}),
            "fold_b_patients": len({s["patient_key"] for s in fold_b_studies}),
            "fold_a_fit_score_b": res_a_to_b,
            "fold_b_fit_score_a": res_b_to_a,
            "oof_scored_records": oof_scored,
            "oof_clinical": oof_clinical,
            "oof_eight_group": oof_eight,
        }

    reasons = [r["reason"] for r in (res_a_to_b, res_b_to_a) if not r["feasible"] and r["reason"]]
    return {
        "available": False,
        "reason": "Cross-fitted estimates unavailable: " + " ".join(reasons),
        "fold_rule": f'sha256("{CALIB_FOLD_SALT}" + patient_key)[0] % 2 == 0 -> A else B',
        "fold_a_patients": len({s["patient_key"] for s in fold_a_studies}),
        "fold_b_patients": len({s["patient_key"] for s in fold_b_studies}),
        "fold_a_fit_score_b": res_a_to_b,
        "fold_b_fit_score_a": res_b_to_a,
        "oof_scored_records": None,
        "oof_clinical": None,
        "oof_eight_group": None,
    }


def _feasibility_reasons(fa: float | None, nb: float | None, fa_ub: float | None, nb_ub: float | None) -> list[str]:
    reasons: list[str] = []
    if fa is None or fa > MAX_FALSE_ALARM_RATE:
        reasons.append(f"cross_fitted_false_alarm_rate {fa} > {MAX_FALSE_ALARM_RATE:.2f}")
    if nb is None or nb > MAX_NORMAL_BIAS_RATE:
        reasons.append(f"cross_fitted_normal_bias_rate {nb} > {MAX_NORMAL_BIAS_RATE:.2f}")
    if fa_ub is None or fa_ub >= MAX_FALSE_ALARM_BOOT90_UB:
        reasons.append(f"cross_fitted_false_alarm_boot90_ub {fa_ub} >= {MAX_FALSE_ALARM_BOOT90_UB:.2f}")
    if nb_ub is None or nb_ub >= MAX_NORMAL_BIAS_BOOT90_UB:
        reasons.append(f"cross_fitted_normal_bias_boot90_ub {nb_ub} >= {MAX_NORMAL_BIAS_BOOT90_UB:.2f}")
    return reasons


def apply_suppression(thresholds: dict[str, float], suppressed: Sequence[str]) -> dict[str, float | None]:
    """Sets suppressed classes to None (never reported); every other threshold unchanged."""
    sup = set(suppressed)
    return {cls: (None if cls in sup else thr) for cls, thr in thresholds.items()}


def choose_suppressed_classes(
    studies: Sequence[dict[str, Any]], min_positives: int = SUPPRESS_MIN_POSITIVES_DEFAULT
) -> list[str]:
    """
    Study 3 frozen rule: a finding class with fewer than `min_positives` positive studies in the operating
    val_calib studies cannot be calibrated, so it is suppressed from the abnormal decision and the report.
    The 10 deciding findings are never suppressed.
    """
    counts = Counter(lbl for st in studies for lbl in st["gt_findings"])
    return sorted(c for c in FINDING_CLASSES if c not in DECIDING_FINDINGS and counts.get(c, 0) < int(min_positives))


def test_aligned_metrics(oof_scored: Sequence[dict[str, Any]], studies: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Out-of-fold estimates of the locked-test metrics, weighted to the deciding set's source mix:
    false alarm = sum_s w_s * FA_s over TEST_NORMAL_MIX; normal bias = sum_s w_s * NB_s over TEST_ABNORMAL_MIX;
    macro sensitivity over DECIDING_FINDINGS (a finding counts as detected iff it is in the predicted report).
    """
    by_src_norm: dict[str, list[bool]] = defaultdict(list)
    by_src_abn: dict[str, list[bool]] = defaultdict(list)
    tp: Counter = Counter()
    sup: Counter = Counter()
    for rec, st in zip(oof_scored, studies):
        src = canonical_source(st["source"])
        if st["gt_is_normal"]:
            by_src_norm[src].append(bool(rec["false_alarm"]))
        else:
            by_src_abn[src].append(not rec["pred_findings"])
        for f in DECIDING_FINDINGS:
            if f in st["gt_findings"]:
                sup[f] += 1
                tp[f] += int(f in rec["pred_findings"])
    problems: list[str] = []

    def _mix(mix: dict[str, int], data: dict[str, list[bool]], minimum: dict[str, int], what: str):
        rates = {}
        for src in mix:
            vals = data.get(src, [])
            rates[src] = {"n": len(vals), "rate": (sum(vals) / len(vals)) if vals else None}
            if len(vals) < minimum.get(src, 1):
                problems.append(f"{what}: {src} has {len(vals)} studies (need >= {minimum.get(src, 1)})")
        tot = float(sum(mix.values()))
        if any(r["rate"] is None for r in rates.values()):
            return None, rates
        return sum(mix[s] / tot * rates[s]["rate"] for s in mix), rates

    fa, fa_src = _mix(TEST_NORMAL_MIX, by_src_norm, TA_MIN_NORMALS, "normals")
    nb, nb_src = _mix(TEST_ABNORMAL_MIX, by_src_abn, TA_MIN_ABNORMALS, "abnormal studies")
    per_finding = {f: {"tp": int(tp[f]), "support": int(sup[f]),
                       "sensitivity": (tp[f] / sup[f]) if sup[f] else None} for f in DECIDING_FINDINGS}
    thin = [f for f, v in per_finding.items() if v["support"] < TA_MIN_FINDING_SUPPORT]
    if thin:
        problems.append(f"deciding findings with < {TA_MIN_FINDING_SUPPORT} validation positives: {thin}")
    defined = [v["sensitivity"] for v in per_finding.values() if v["sensitivity"] is not None]
    macro = None if (thin or not defined) else sum(defined) / len(defined)
    return {"false_alarm_test_mix": fa, "normal_bias_test_mix": nb, "macro_sensitivity_10": macro,
            "false_alarm_by_source": fa_src, "normal_bias_by_source": nb_src, "per_finding": per_finding,
            "data_problems": problems}


def _test_aligned_reasons(ta: dict[str, Any]) -> list[str]:
    reasons = list(ta["data_problems"])
    fa, nb, m = ta["false_alarm_test_mix"], ta["normal_bias_test_mix"], ta["macro_sensitivity_10"]
    if fa is None or fa > TA_MAX_FALSE_ALARM:
        reasons.append(f"test-mix false alarm {fa} > {TA_MAX_FALSE_ALARM:.2f}")
    if nb is None or nb > TA_MAX_NORMAL_BIAS:
        reasons.append(f"test-mix normal bias {nb} > {TA_MAX_NORMAL_BIAS:.2f}")
    if m is None or m < TA_MIN_MACRO10:
        reasons.append(f"macro sensitivity over the 10 deciding findings {m} < {TA_MIN_MACRO10:.2f}")
    return reasons


def select_operating_point_crossfit(
    studies: Sequence[dict[str, Any]],
    probs_matrix: np.ndarray,
    seed: int = 42,
    t_grid: Sequence[float] | np.ndarray | None = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    per_source_fa_sources: Sequence[str] = (),
    gate_rule: str = "amendment01",
    suppressed_classes: Sequence[str] = (),
) -> dict[str, Any]:
    """
    `gate_rule` (Study 3): "test_aligned_v1" makes feasibility = `_test_aligned_reasons` (test-mix false alarm,
    test-mix normal bias, macro over the 10 deciding findings) and chooses the feasible t with the highest
    10-finding macro; pooled limits, bootstrap bounds and per-source false alarms are then reported, not binding.
    `suppressed_classes` are never reported (threshold None) at any t, nor in the final thresholds.

    `per_source_fa_sources` (Study 2): each listed source must also meet the false-alarm limit on its own
    out-of-fold normals (in addition to the pooled limits).

    Amendment 01 operating-point selection. Patients are split into folds A/B (`calib-fold-v1:` parity).
    For every t: max-z thresholds fitted on A's normals score B, and fitted on B's normals score A; the
    pooled out-of-fold (OOF) reports give false alarm, normal bias, macro sensitivity and the
    patient-bootstrap 90% upper bounds. Feasible iff all four limits hold on the OOF metrics. Chosen t =
    feasible t with the highest OOF macro sensitivity (ties -> larger t). Final thresholds are refitted on
    all val_calib normals at the chosen t. In-sample metrics are reported only as optimistic diagnostics.
    """
    fold_idx: dict[str, list[int]] = {"A": [], "B": []}
    for idx, study in enumerate(studies):
        fold_idx[assign_calib_fold(study["patient_key"])].append(idx)
    fold_rule = f'sha256("{CALIB_FOLD_SALT}" + patient_key)[0] % 2 == 0 -> A else B'
    base = {
        "rule": OPERATING_RULE,
        "fold_rule": fold_rule,
        "fold_a_patients": len({studies[i]["patient_key"] for i in fold_idx["A"]}),
        "fold_b_patients": len({studies[i]["patient_key"] for i in fold_idx["B"]}),
    }
    grid_vals = [float(t) for t in (build_t_grid() if t_grid is None else t_grid)]
    if gate_rule not in GATE_RULES:
        raise ValueError(f"gate_rule must be one of {GATE_RULES}, got {gate_rule!r}")
    test_aligned = gate_rule == "test_aligned_v1"
    base["gate_rule"] = gate_rule
    base["suppressed_classes"] = sorted(suppressed_classes)

    ref_mask = _normal_reference_mask(studies)
    probs_matrix = np.asarray(probs_matrix, dtype=np.float64)
    fold_refs: dict[str, np.ndarray] = {}
    problems: list[str] = []
    for f in ("A", "B"):
        idxs = fold_idx[f]
        refs = [i for i in idxs if ref_mask[i]]
        abn = [i for i in idxs if not studies[i]["gt_is_normal"]]
        if len(refs) < MIN_REF_NORMALS_PER_FOLD or not abn:
            problems.append(f"Fold {f} has {len(refs)} normal reference studies (need >= {MIN_REF_NORMALS_PER_FOLD}) "
                            f"and {len(abn)} abnormal studies (need >= 1).")
        fold_refs[f] = probs_matrix[refs] if refs else np.zeros((0, len(FINDING_CLASSES)))
    if problems or int(np.sum(ref_mask)) < 2:
        return {**base, "status": "NO_FEASIBLE_OPERATING_POINT", "feasible": False, "reason": " ".join(problems),
                "chosen_t": None, "chosen_thresholds": None, "chosen_entry": None, "grid": [],
                "oof_scored_records": None, "oof_clinical": None, "oof_eight_group": None}

    patient_keys = [s["patient_key"] for s in studies]
    grid_entries: list[dict[str, Any]] = []
    oof_by_t: dict[float, tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]] = {}
    for t_val in grid_vals:
        oof: dict[int, dict[str, Any]] = {}
        for fit_f, eval_f in (("A", "B"), ("B", "A")):
            thr = apply_suppression(compute_max_z_thresholds(fold_refs[fit_f], t_val), suppressed_classes)
            e_idx = fold_idx[eval_f]
            scored, _, _ = score_studies_with_thresholds([studies[i] for i in e_idx], probs_matrix[e_idx], thr)
            for i, rec in zip(e_idx, scored):
                oof[i] = rec
        oof_scored = [oof[i] for i in range(len(studies))]
        clinical = compute_clinical_metrics(oof_scored)
        eight = compute_eight_group_sensitivity(oof_scored)
        boot = compute_patient_bootstrap_upper_bounds(
            oof_scored, patient_keys=patient_keys, n_resamples=int(n_resamples), seed=int(seed),
            quantile=BOOTSTRAP_UPPER_QUANTILE,
        )
        norm_n = int(clinical["normal_studies"])
        abn_n = int(clinical["abnormal_studies"])
        fa = (int(clinical["false_alarm_count"]) / norm_n) if norm_n > 0 else None
        nb = (int(clinical["normal_bias_count"]) / abn_n) if abn_n > 0 else None
        pooled_reasons = _feasibility_reasons(fa, nb, boot["false_alarm_upper_bound"], boot["normal_bias_upper_bound"])
        ta = test_aligned_metrics(oof_scored, studies) if test_aligned else None
        reasons = _test_aligned_reasons(ta) if test_aligned else pooled_reasons
        per_src_fa: dict[str, Any] = {}
        for src in per_source_fa_sources:
            src_c = canonical_source(src)
            norm_recs = [r for r, st in zip(oof_scored, studies)
                         if st["gt_is_normal"] and canonical_source(st["source"]) == src_c]
            rate = (sum(1 for r in norm_recs if r["false_alarm"]) / len(norm_recs)) if norm_recs else None
            per_src_fa[src_c] = {"normal_studies": len(norm_recs), "false_alarm_rate": rate}
            if (rate is None or rate > MAX_FALSE_ALARM_RATE) and not test_aligned:
                reasons.append(f"cross_fitted_false_alarm_rate[{src_c}] {rate} > {MAX_FALSE_ALARM_RATE:.2f}")
        grid_entries.append({
            "t": t_val,
            "cross_fitted_false_alarm_rate": fa,
            "false_alarm_count": int(clinical["false_alarm_count"]),
            "normal_studies": norm_n,
            "cross_fitted_false_alarm_boot_90_ub": boot["false_alarm_upper_bound"],
            "cross_fitted_normal_bias_rate": nb,
            "normal_bias_count": int(clinical["normal_bias_count"]),
            "abnormal_studies": abn_n,
            "cross_fitted_normal_bias_boot_90_ub": boot["normal_bias_upper_bound"],
            "cross_fitted_macro_sensitivity": float(clinical["macro_sensitivity"]),
            "cross_fitted_eight_group_macro_sensitivity": eight["macro_sensitivity"],
            "rulebook_compliance": float(clinical["rulebook_compliance"]),
            "per_source_false_alarm": per_src_fa,
            "test_aligned": ta,
            "pooled_amendment01_reasons": pooled_reasons if test_aligned else None,
            "feasible": not reasons,
            "infeasibility_reasons": reasons,
        })
        oof_by_t[t_val] = (oof_scored, clinical, eight)

    feasible = [e for e in grid_entries if e["feasible"]]
    if not feasible:
        return {**base, "status": "NO_FEASIBLE_OPERATING_POINT", "feasible": False,
                "reason": "No t on the grid meets the cross-fitted false-alarm / normal-bias limits.",
                "chosen_t": None, "chosen_thresholds": None, "chosen_entry": None, "grid": grid_entries,
                "oof_scored_records": None, "oof_clinical": None, "oof_eight_group": None}

    if test_aligned:
        best = max(feasible, key=lambda e: (e["test_aligned"]["macro_sensitivity_10"], e["t"]))
    else:
        best = max(feasible, key=lambda e: (e["cross_fitted_macro_sensitivity"], e["t"]))
    t_best = float(best["t"])
    final_thresholds = apply_suppression(compute_max_z_thresholds(probs_matrix[ref_mask], t_best), suppressed_classes)
    oof_scored, oof_clin, oof_eight = oof_by_t[t_best]
    return {**base, "status": "OK", "feasible": True, "reason": None, "chosen_t": t_best,
            "chosen_thresholds": final_thresholds, "chosen_entry": best, "grid": grid_entries,
            "oof_scored_records": oof_scored, "oof_clinical": oof_clin, "oof_eight_group": oof_eight}


def wilson_95_interval(k: int, n: int) -> dict[str, Any]:
    """Two-sided 95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return {"k": int(k), "n": int(n), "rate": None, "ci_low": None, "ci_high": None}
    if k < 0 or k > n:
        raise ValueError(f"Expected 0 <= k <= n, got k={k}, n={n}")
    z = statistics.NormalDist().inv_cdf(0.975)
    z2 = z * z
    n_f = float(n)
    p_hat = float(k) / n_f
    denom = 1.0 + z2 / n_f
    center = (p_hat + z2 / (2.0 * n_f)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n_f + z2 / (4.0 * n_f * n_f))) / denom
    return {
        "k": int(k),
        "n": int(n),
        "rate": p_hat,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
    }


def _compute_macro_sensitivity_bootstrap_ci(
    scored_records: Sequence[dict[str, Any]],
    patient_keys: Sequence[str],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Patient-clustered 95% percentile bootstrap CI for unweighted macro sensitivity."""
    by_pat: dict[str, list[dict[str, Any]]] = {}
    for rec, pkey in zip(scored_records, patient_keys):
        by_pat.setdefault(str(pkey), []).append(rec)
    pat_ids = sorted(by_pat)
    if not pat_ids:
        return {"ci_low": None, "ci_high": None, "n_resamples": int(n_resamples), "n_valid_resamples": 0, "seed": int(seed)}

    rng = np.random.default_rng(int(seed))
    n_pats = len(pat_ids)
    boot_vals: list[float] = []
    for _ in range(int(n_resamples)):
        drawn = rng.integers(0, n_pats, size=n_pats)
        tp_by_cls: Counter[str] = Counter()
        sup_by_cls: Counter[str] = Counter()
        for p_idx in drawn:
            for rec in by_pat[pat_ids[int(p_idx)]]:
                pred_set = set(rec["pred_findings"])
                for gt_cls in rec["gt_findings"]:
                    sup_by_cls[gt_cls] += 1
                    if gt_cls in pred_set:
                        tp_by_cls[gt_cls] += 1
        if not sup_by_cls:
            continue
        sens_list = [float(tp_by_cls[c]) / float(sup) for c, sup in sup_by_cls.items() if sup > 0]
        if sens_list:
            boot_vals.append(sum(sens_list) / float(len(sens_list)))

    if not boot_vals:
        return {"ci_low": None, "ci_high": None, "n_resamples": int(n_resamples), "n_valid_resamples": 0, "seed": int(seed)}
    arr = np.asarray(boot_vals, dtype=np.float64)
    return {
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "n_resamples": int(n_resamples),
        "n_valid_resamples": len(boot_vals),
        "seed": int(seed),
    }


def _build_per_class_report(
    studies: Sequence[dict[str, Any]],
    oof_scored: Sequence[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    gt_counts: Counter[str] = Counter()
    for study in studies:
        for cls in study["gt_findings"]:
            gt_counts[cls] += 1

    if oof_scored is None:
        out: dict[str, dict[str, Any]] = {}
        for cls in FINDING_CLASSES:
            pos = int(gt_counts[cls])
            is_low = pos < CLASS_LOW_COUNT_MIN_POSITIVES
            out[cls] = {
                "positive_count": pos,
                "tp": None,
                "fp": None,
                "fn": None,
                "tn": None,
                "sensitivity": None,
                "specificity": None,
                "f1": None,
                "wilson_95_ci": None,
                "low_count": is_low,
                "status": "LOW_COUNT" if is_low else "OK",
            }
        return out

    out = {}
    for cls in FINDING_CLASSES:
        tp = fp = fn = tn = 0
        for rec in oof_scored:
            gt_pos = cls in rec["gt_findings"]
            pred_pos = cls in rec["pred_findings"]
            if gt_pos and pred_pos:
                tp += 1
            elif (not gt_pos) and pred_pos:
                fp += 1
            elif gt_pos and (not pred_pos):
                fn += 1
            else:
                tn += 1
        support = tp + fn
        sens = (float(tp) / float(support)) if support > 0 else None
        spec = (float(tn) / float(tn + fp)) if (tn + fp) > 0 else None
        f1 = (float(2 * tp) / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
        is_low = support < CLASS_LOW_COUNT_MIN_POSITIVES
        out[cls] = {
            "positive_count": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "sensitivity": sens,
            "specificity": spec,
            "f1": f1,
            "wilson_95_ci": wilson_95_interval(tp, support) if support > 0 else None,
            "low_count": is_low,
            "status": "LOW_COUNT" if is_low else "OK",
        }
    return out


def _build_per_source_report(
    studies: Sequence[dict[str, Any]],
    oof_scored: Sequence[dict[str, Any]] | None,
) -> tuple[dict[str, int], dict[str, Any] | None]:
    src_counts = Counter(s["source"] for s in studies)
    source_study_counts = {src: int(src_counts[src]) for src in sorted(src_counts)}
    if oof_scored is None:
        return source_study_counts, None

    per_source: dict[str, Any] = {}
    for src in sorted(src_counts):
        recs = [r for r in oof_scored if canonical_source(r.get("source")) == src]
        clin = compute_clinical_metrics(recs)
        norm_n = int(clin["normal_studies"])
        abn_n = int(clin["abnormal_studies"])
        fa_cnt = int(clin["false_alarm_count"])
        nb_cnt = int(clin["normal_bias_count"])
        eight = None if src == "SIIM" else compute_eight_group_sensitivity(recs)

        per_cls: dict[str, dict[str, Any]] = {}
        for cls, info in clin["per_finding"].items():
            sup = int(info["support"])
            tp = int(info["tp"])
            is_low = sup < CLASS_LOW_COUNT_MIN_POSITIVES
            per_cls[cls] = {
                "positive_count": sup,
                "tp": tp,
                "sensitivity": float(tp) / float(sup) if sup > 0 else None,
                "low_count": is_low,
                "status": "LOW_COUNT" if is_low else "OK",
            }

        per_source[src] = {
            "studies": len(recs),
            "normal_studies": norm_n,
            "abnormal_studies": abn_n,
            "false_alarm_rate": (float(fa_cnt) / float(norm_n)) if norm_n > 0 else None,
            "normal_bias_rate": (float(nb_cnt) / float(abn_n)) if abn_n > 0 else None,
            "macro_sensitivity": float(clin["macro_sensitivity"]),
            "eight_group_macro_sensitivity": eight["macro_sensitivity"] if eight is not None else None,
            "per_class": per_cls,
        }
    return source_study_counts, per_source


def build_calibrated_go_no_go(
    val_select_auroc: float,
    val_calib_eval: dict[str, Any],
    cross_fit_res: dict[str, Any],
    full_opt_res: dict[str, Any],
    studies: Sequence[dict[str, Any]],
    hashes: dict[str, Any],
    seed: int = 42,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    gate_rule: str = "amendment01",
) -> dict[str, Any]:
    """
    Builds `go_no_go_calibrated.json` payload with honest gates and secondary diagnostics.
    Study 3 (`gate_rule="test_aligned_v1"`): PASS_VALIDATION iff a t meets the test-aligned gate; the AUROC and
    8-group sensitivity gates are computed and reported with `binding: false`.
    """
    val_calib_auroc = float(val_calib_eval["selection_score"])
    auroc_pass = (float(val_select_auroc) >= AUROC_GATE) and (val_calib_auroc >= AUROC_GATE)

    cf_available = bool(cross_fit_res["available"])
    if cf_available:
        cf_eight = cross_fit_res["oof_eight_group"]
        cf_sens_val = cf_eight["macro_sensitivity"]
        sens_pass = (cf_sens_val is not None) and (float(cf_sens_val) >= SENSITIVITY_GATE)
        sens_reason = None if sens_pass else (
            f"cross_fitted_8_group_macro_sensitivity {cf_sens_val} < {SENSITIVITY_GATE:.2f}"
        )
    else:
        cf_eight = None
        cf_sens_val = None
        sens_pass = False
        sens_reason = str(cross_fit_res["reason"])

    feasible_full = bool(full_opt_res["feasible"])
    test_aligned = gate_rule == "test_aligned_v1"
    overall_pass = feasible_full if test_aligned else (auroc_pass and sens_pass and feasible_full)

    oof_scored = cross_fit_res["oof_scored_records"]
    oof_clin = cross_fit_res["oof_clinical"]
    patient_keys = [s["patient_key"] for s in studies]

    if cf_available and oof_scored is not None and oof_clin is not None and cf_eight is not None:
        fa_cnt = int(oof_clin["false_alarm_count"])
        norm_n = int(oof_clin["normal_studies"])
        nb_cnt = int(oof_clin["normal_bias_count"])
        abn_n = int(oof_clin["abnormal_studies"])
        fa_exact = (float(fa_cnt) / float(norm_n)) if norm_n > 0 else None
        nb_exact = (float(nb_cnt) / float(abn_n)) if abn_n > 0 else None

        total_tp = sum(int(v["tp"]) for v in oof_clin["per_finding"].values())
        total_sup = sum(int(v["support"]) for v in oof_clin["per_finding"].values())

        non_siim_ptx_tp = 0
        non_siim_ptx_sup = 0
        for rec in oof_scored:
            if canonical_source(rec.get("source")) == "SIIM":
                continue
            if "Pneumothorax" in rec["gt_findings"]:
                non_siim_ptx_sup += 1
                if "Pneumothorax" in rec["pred_findings"]:
                    non_siim_ptx_tp += 1

        cross_fitted_metrics: dict[str, Any] = {
            "available": True,
            "false_alarm_rate": {
                "value": fa_exact,
                "wilson_95_ci": wilson_95_interval(fa_cnt, norm_n),
            },
            "normal_bias_rate": {
                "value": nb_exact,
                "wilson_95_ci": wilson_95_interval(nb_cnt, abn_n),
            },
            "code_macro_sensitivity": {
                "value": float(oof_clin["macro_sensitivity"]),
                "patient_bootstrap_95_ci": _compute_macro_sensitivity_bootstrap_ci(
                    oof_scored, patient_keys, n_resamples=n_resamples, seed=seed
                ),
                "micro_sensitivity_wilson_95_ci": wilson_95_interval(total_tp, total_sup),
                "note": (
                    "Macro sensitivity is an unweighted mean over per-class sensitivities; "
                    "uncertainty is reported as patient-bootstrap 95% CI alongside pooled micro-sensitivity "
                    "Wilson 95% CI and per-class Wilson 95% CIs."
                ),
            },
            "eight_group_macro_sensitivity": cf_eight["macro_sensitivity"],
            "pneumothorax_sensitivity_excl_siim": {
                "tp": non_siim_ptx_tp,
                "support": non_siim_ptx_sup,
                "sensitivity": (float(non_siim_ptx_tp) / float(non_siim_ptx_sup)) if non_siim_ptx_sup > 0 else None,
                "wilson_95_ci": wilson_95_interval(non_siim_ptx_tp, non_siim_ptx_sup) if non_siim_ptx_sup > 0 else None,
                "low_count": non_siim_ptx_sup < CLASS_LOW_COUNT_MIN_POSITIVES,
                "status": "LOW_COUNT" if non_siim_ptx_sup < CLASS_LOW_COUNT_MIN_POSITIVES else "OK",
            },
        }
        app_targets_preview: dict[str, Any] = {
            "preview_only": True,
            "available": True,
            "note": "Preview on cross-fitted val_calib only; does not replace the held-out test run.",
            "normal_bias": {
                "target": "< 0.15",
                "value": nb_exact,
                "met": (nb_exact is not None) and (nb_exact < APP_TARGET_NORMAL_BIAS_LT),
                "preview_only": True,
            },
            "macro_sensitivity": {
                "target": ">= 0.60",
                "value": float(oof_clin["macro_sensitivity"]),
                "met": float(oof_clin["macro_sensitivity"]) >= APP_TARGET_MACRO_SENS_GE,
                "preview_only": True,
            },
            "false_alarm": {
                "target": "< 0.25",
                "value": fa_exact,
                "met": (fa_exact is not None) and (fa_exact < APP_TARGET_FALSE_ALARM_LT),
                "preview_only": True,
            },
            "compliance": {
                "target": ">= 0.95",
                "value": float(oof_clin["rulebook_compliance"]),
                "met": float(oof_clin["rulebook_compliance"]) >= APP_TARGET_COMPLIANCE_GE,
                "note": "automatic for template reports",
                "status": "automatic for template reports",
                "preview_only": True,
            },
        }
    else:
        cross_fitted_metrics = {
            "available": False,
            "reason": str(cross_fit_res["reason"]),
        }
        app_targets_preview = {
            "preview_only": True,
            "available": False,
            "reason": str(cross_fit_res["reason"]),
            "compliance": {
                "target": ">= 0.95",
                "note": "automatic for template reports",
                "status": "automatic for template reports",
                "preview_only": True,
            },
        }

    source_study_counts, per_source = _build_per_source_report(studies, oof_scored)
    per_class = _build_per_class_report(studies, oof_scored)

    return {
        "overall": "PASS_VALIDATION" if overall_pass else "FAIL",
        "status": str(full_opt_res["status"]),
        "note": "Validation results do not replace the test run.",
        "gate_rule": gate_rule,
        "test_aligned_gate": ({
            "binding": True,
            "limits": {"false_alarm_test_mix_le": TA_MAX_FALSE_ALARM, "normal_bias_test_mix_le": TA_MAX_NORMAL_BIAS,
                       "macro_sensitivity_10_ge": TA_MIN_MACRO10, "min_finding_support": TA_MIN_FINDING_SUPPORT,
                       "min_normals": TA_MIN_NORMALS, "min_abnormals": TA_MIN_ABNORMALS},
            "test_normal_mix": TEST_NORMAL_MIX, "test_abnormal_mix": TEST_ABNORMAL_MIX,
            "deciding_findings": list(DECIDING_FINDINGS),
            "status": "PASS" if feasible_full else "FAIL",
            "chosen_entry": full_opt_res.get("chosen_entry"),
            "suppressed_classes": full_opt_res.get("suppressed_classes", []),
        } if test_aligned else None),
        "auroc_gate": {
            "binding": not test_aligned,
            "threshold": AUROC_GATE,
            "val_select": float(val_select_auroc),
            "val_calib": val_calib_auroc,
            "status": "PASS" if auroc_pass else "FAIL",
            "val_calib_groups": val_calib_eval["groups"],
            "val_calib_low_count": val_calib_eval["low_count"],
            "val_calib_low_count_flag": val_calib_eval["low_count_flag"],
            "val_calib_low_count_groups": val_calib_eval["low_count_groups"],
        },
        "sensitivity_gate": {
            "binding": not test_aligned,
            "threshold": SENSITIVITY_GATE,
            "metric": "cross_fitted_8_group_macro_sensitivity (Nodule/Mass = either; SIIM excluded)",
            "value": cf_sens_val,
            "status": "PASS" if sens_pass else "FAIL",
            "reason": sens_reason,
            "groups": cf_eight["groups"] if cf_eight is not None else None,
        },
        "operating_point": {
            "rule": full_opt_res.get("rule", "per_class_quantile_q_v0"),
            "feasible_q_exists": feasible_full,
            "chosen_q": full_opt_res.get("chosen_q"),
            "chosen_t": full_opt_res.get("chosen_t"),
            "optimistic_full_val_calib_note": OPTIMISTIC_FULL_VAL_CALIB_LABEL,
        },
        "cross_fitted_metrics": cross_fitted_metrics,
        "source_study_counts": source_study_counts,
        "per_source": per_source,
        "per_class": per_class,
        "app_targets_preview": app_targets_preview,
        "hashes": hashes,
        "limitations": [
            UNMASKED_SCORING_NOTE,
            "Validation results do not replace the test run.",
        ],
    }


def build_source_auroc_diagnostics(
    studies: Sequence[dict[str, Any]],
    probs_matrix: np.ndarray,
) -> dict[str, Any]:
    """
    Diagnostic only (never a gate): per source, the normal-vs-abnormal AUROC of the max class probability
    and the per-class AUROC of each class with both positives and negatives in that source. Chance-level
    values within a source mean its labels carry no image signal for this model.
    """
    probs = np.asarray(probs_matrix, dtype=np.float64)
    out: dict[str, Any] = {"diagnostic_only": True, "sources": {}}
    for src in sorted({canonical_source(s["source"]) for s in studies}):
        idx = [i for i, s in enumerate(studies) if canonical_source(s["source"]) == src]
        y_abn = [0 if studies[i]["gt_is_normal"] else 1 for i in idx]
        max_p = [float(np.max(probs[i])) for i in idx]
        n_abn = sum(y_abn)
        entry: dict[str, Any] = {
            "studies": len(idx),
            "normal_studies": len(idx) - n_abn,
            "normal_vs_abnormal_auroc_max_prob": (
                mann_whitney_auroc(y_abn, max_p) if 0 < n_abn < len(idx) else None
            ),
            "per_class_auroc": {},
        }
        for c_idx, cls in enumerate(FINDING_CLASSES):
            y = [1 if cls in studies[i]["gt_findings"] else 0 for i in idx]
            if 0 < sum(y) < len(y):
                entry["per_class_auroc"][cls] = {
                    "auroc": mann_whitney_auroc(y, [float(probs[i, c_idx]) for i in idx]),
                    "positives": int(sum(y)),
                }
        out["sources"][src] = entry
    return out


def _strip_grid_for_report(grid_entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            k: v
            for k, v in entry.items()
            if k != "thresholds"
        }
        for entry in grid_entries
    ]


def run_calibration(
    train_output_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    seed: int = 42,
    device: str | torch.device | None = "auto",
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    operating_sources: Sequence[str] = (),
    per_source_fa_sources: Sequence[str] = (),
    gate_rule: str = "amendment01",
    suppress_min_positives: int | None = None,
) -> dict[str, Any]:
    """
    `gate_rule` / `suppress_min_positives` (Study 3): see `select_operating_point_crossfit` and
    `choose_suppressed_classes` (None = no class suppressed).

    `operating_sources` (Study 2): the operating point, thresholds, false-alarm / normal-bias checks and the
    sensitivity gate use only val_calib studies from these sources (those present in the deciding test);
    AUROC gates and diagnostics still use all of val_calib. Default () = all sources (Amendment 01).

    Runs end-to-end Task 05 calibration and validation gating on `val_calib`.
    Returns result dict with exit_code (`0` on OK / gate FAIL with feasible q; `1` on
    NO_FEASIBLE_OPERATING_POINT).
    """
    validated = validate_calibration_inputs(train_output_dir, out_dir)
    out_p = validated["out_dir"]
    resolved_device = resolve_device(device)
    model, _ = load_vision_core(validated["ckpt_path"], device=resolved_device)

    val_calib_studies = validated["val_calib_studies"]
    val_calib_records = validated["val_calib_records"]

    raw_logits, probs_matrix, prob_jsonl_rows = collect_val_calib_probabilities(
        model, val_calib_studies, resolved_device
    )

    out_p.mkdir(parents=True, exist_ok=True)
    prob_jsonl_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prob_jsonl_rows)
    atomic_write_text(out_p / "val_calib_probabilities.jsonl", prob_jsonl_text)

    val_calib_eval = evaluate_val_select(
        val_calib_records, raw_logits, selection_metric=validated["selection_metric"]
    )
    all_studies, all_probs = val_calib_studies, probs_matrix
    op_set = {canonical_source(x) for x in operating_sources}
    if op_set:
        keep = [i for i, st in enumerate(val_calib_studies) if canonical_source(st["source"]) in op_set]
        if not keep:
            raise CalibrationInputError(f"No val_calib studies from operating sources {sorted(op_set)}")
        val_calib_studies = [val_calib_studies[i] for i in keep]
        probs_matrix = probs_matrix[keep]
    t_grid = build_t_grid()
    suppressed = (choose_suppressed_classes(val_calib_studies, suppress_min_positives)
                  if suppress_min_positives is not None else [])
    op_res = select_operating_point_crossfit(
        val_calib_studies,
        probs_matrix,
        seed=int(seed),
        t_grid=t_grid,
        n_resamples=int(n_resamples),
        per_source_fa_sources=tuple(per_source_fa_sources),
        gate_rule=gate_rule,
        suppressed_classes=suppressed,
    )
    cross_fit_res = {
        "available": bool(op_res["feasible"]),
        "reason": None if op_res["feasible"] else (
            "Cross-fitted estimates unavailable: " + str(op_res.get("reason") or "no feasible operating point")
        ),
        "fold_rule": op_res["fold_rule"],
        "fold_a_patients": op_res["fold_a_patients"],
        "fold_b_patients": op_res["fold_b_patients"],
        "oof_scored_records": op_res["oof_scored_records"],
        "oof_clinical": op_res["oof_clinical"],
        "oof_eight_group": op_res["oof_eight_group"],
    }
    full_opt_res = {
        "status": op_res["status"],
        "feasible": bool(op_res["feasible"]),
        "rule": OPERATING_RULE,
        "chosen_q": None,
        "chosen_t": op_res["chosen_t"],
        "chosen_thresholds": op_res["chosen_thresholds"],
        "grid": op_res["grid"],
        "chosen_entry": op_res.get("chosen_entry"),
        "suppressed_classes": suppressed,
    }

    thresholds_sha: str | None = None
    full_val_calib_metrics: dict[str, Any] | None = None

    if full_opt_res["feasible"]:
        chosen_thresholds = full_opt_res["chosen_thresholds"]
        thresholds_path = atomic_write_json(out_p / "thresholds.json", chosen_thresholds)
        thresholds_sha = sha256_file(thresholds_path).lower()

        full_scored, full_clin, full_eight = score_studies_with_thresholds(
            val_calib_studies, probs_matrix, chosen_thresholds
        )
        reports_text = "".join(
            json.dumps({"study_id": rec["study_id"], "report": rec["report"]}, ensure_ascii=False) + "\n"
            for rec in full_scored
        )
        atomic_write_text(out_p / "val_calib_reports.jsonl", reports_text)

        fa_cnt = int(full_clin["false_alarm_count"])
        norm_n = int(full_clin["normal_studies"])
        nb_cnt = int(full_clin["normal_bias_count"])
        abn_n = int(full_clin["abnormal_studies"])
        full_val_calib_metrics = {
            "label": OPTIMISTIC_FULL_VAL_CALIB_LABEL,
            "t": full_opt_res["chosen_t"],
            "false_alarm_rate": (float(fa_cnt) / float(norm_n)) if norm_n > 0 else None,
            "normal_bias_rate": (float(nb_cnt) / float(abn_n)) if abn_n > 0 else None,
            "macro_sensitivity": float(full_clin["macro_sensitivity"]),
            "eight_group_macro_sensitivity": full_eight["macro_sensitivity"],
            "clinical_summary": full_clin,
            "eight_group_details": full_eight,
        }

    hashes = {
        **validated["hashes"],
        "thresholds_json_sha256": thresholds_sha,
        "calibrate_vision_core_py_sha256": sha256_file(Path(__file__)).lower(),
    }

    go_no_go_calibrated = build_calibrated_go_no_go(
        val_select_auroc=validated["val_select_auroc"],
        val_calib_eval=val_calib_eval,
        cross_fit_res=cross_fit_res,
        full_opt_res=full_opt_res,
        studies=val_calib_studies,
        hashes=hashes,
        seed=int(seed),
        n_resamples=int(n_resamples),
        gate_rule=gate_rule,
    )
    go_no_go_calibrated["decision_classes"] = {
        "suppressed": suppressed,
        "rule": (f"non-deciding classes with < {suppress_min_positives} positive operating val_calib studies"
                 if suppress_min_positives is not None else "none suppressed"),
    }
    go_no_go_calibrated["auroc_gate"]["selection_metric"] = validated["selection_metric"]
    go_no_go_calibrated["source_auroc_diagnostics"] = build_source_auroc_diagnostics(all_studies, all_probs)
    go_no_go_calibrated["operating_sources"] = sorted(op_set) if op_set else "all"
    go_no_go_calibrated["per_source_fa_sources"] = sorted(canonical_source(x) for x in per_source_fa_sources)
    atomic_write_json(out_p / "go_no_go_calibrated.json", go_no_go_calibrated)

    calibration_report = {
        "status": full_opt_res["status"],
        "seed": int(seed),
        "device": str(resolved_device),
        "operating_rule": OPERATING_RULE,
        "gate_rule": gate_rule,
        "suppressed_classes": suppressed,
        "t_grid": [float(t) for t in t_grid],
        "cross_fitted_grid": full_opt_res["grid"],
        "chosen_q": None,
        "chosen_t": full_opt_res["chosen_t"],
        "chosen_thresholds": full_opt_res["chosen_thresholds"],
        "full_val_calib_metrics": full_val_calib_metrics,
        "cross_fitting": {
            "available": cross_fit_res["available"],
            "reason": cross_fit_res["reason"],
            "fold_rule": cross_fit_res["fold_rule"],
            "fold_a_patients": cross_fit_res["fold_a_patients"],
            "fold_b_patients": cross_fit_res["fold_b_patients"],
            "pooled_oof_clinical": cross_fit_res["oof_clinical"],
            "pooled_oof_eight_group": cross_fit_res["oof_eight_group"],
        },
        "source_auroc_diagnostics": go_no_go_calibrated["source_auroc_diagnostics"],
        "hashes": hashes,
        "limitations": [
            UNMASKED_SCORING_NOTE,
            "Operating point chosen on cross-fitted (out-of-fold) metrics; full-val_calib metrics are optimistic.",
        ],
    }
    atomic_write_json(out_p / "calibration_report.json", calibration_report)

    exit_code = 0 if full_opt_res["feasible"] else 1
    return {
        "exit_code": exit_code,
        "status": full_opt_res["status"],
        "out_dir": str(out_p),
        "chosen_q": full_opt_res["chosen_q"],
        "go_no_go_calibrated": go_no_go_calibrated,
        "calibration_report": calibration_report,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ChestXStudio-VLM offline threshold calibration and validation gates."
    )
    parser.add_argument("--train-output-dir", required=True, help="Trainer output directory")
    parser.add_argument("--out-dir", required=True, help="New or empty output directory")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed (default: 42)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Compute device")
    parser.add_argument("--operating-source", action="append", default=[],
                        help="Study 2: choose the operating point on these val_calib sources only (repeatable).")
    parser.add_argument("--per-source-fa", action="append", default=[],
                        help="Study 2: each of these sources must meet the false-alarm limit on its own (repeatable).")
    parser.add_argument("--gate-rule", default="amendment01", choices=list(GATE_RULES),
                        help="Study 3: test_aligned_v1 (see STUDY3_PREREG.md); default amendment01.")
    parser.add_argument("--suppress-classes-below", type=int, default=None,
                        help="Study 3: suppress non-deciding classes with fewer operating val_calib positives.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args(argv)
    try:
        res = run_calibration(
            train_output_dir=args.train_output_dir,
            out_dir=args.out_dir,
            seed=args.seed,
            device=args.device,
            operating_sources=tuple(args.operating_source),
            per_source_fa_sources=tuple(args.per_source_fa),
            gate_rule=args.gate_rule,
            suppress_min_positives=args.suppress_classes_below,
        )
        return int(res["exit_code"])
    except Exception as exc:
        LOGGER.error("Calibration failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
