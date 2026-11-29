"""
ChestXStudio-VLM: One-Time Locked Test Runner & Decision Rule Evaluator (Task 06)
Path: execution/run_backup_test.py

Note on single-run guard:
  The runner refuses to run into an existing `--out-dir` and refuses to overwrite
  `TEST_RUN_STARTED.json`, preventing a second run into the same output folder.
  That sentinel cannot stop someone from running again into a brand-new folder,
  which is why `preregistration.json` is written before any inference begins.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import execution.benchmark_baseline as benchmark_baseline
import execution.compare_runs as compare_runs
from execution.calibrate_vision_core import compute_eight_group_sensitivity, wilson_95_interval
from execution.train_vision_core import _inspect_git_state, resolve_device
from execution.verify_locked_testset import verify_locked_hashes
from execution.vision_core import load_vision_core
from execution.vision_data import atomic_write_json, atomic_write_text, canonical_source, sha256_file
from execution.vision_inference import FINDING_CLASSES, detect_findings, load_thresholds

LOGGER = logging.getLogger(__name__)

# Gate constants copied verbatim from directives/DECISION_RULE.md
GATE_NORMAL_BIAS_LT = 0.15
GATE_MACRO_SENSITIVITY_GE = 0.60
GATE_FALSE_ALARM_LT = 0.25
GATE_RULEBOOK_COMPLIANCE_GE = 0.95

PAIRED_BOOTSTRAP_RESAMPLES = 1000
PAIRED_BOOTSTRAP_SEED = 42

_REPO_ROOT = Path(__file__).resolve().parent.parent


class LockedTestInputError(ValueError):
    """Raised when pre-model locked test validation or alignment fails."""


def _read_json_dict(path: Path, name: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required {name}: {path}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LockedTestInputError(f"Invalid JSON in {name} ({path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise LockedTestInputError(f"Expected JSON object in {name} ({path}), got {type(parsed).__name__}")
    return parsed


def _write_exclusive_json(path: Path, payload: dict[str, Any]) -> Path:
    """Writes formatted JSON exclusively (`'x'` mode); refuses if file already exists."""
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing locked test file: {path}")
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def _validate_manifest_vs_v31(
    manifest_studies: list[dict[str, Any]],
    v31_payload: dict[str, Any],
    images_dir: Path,
) -> dict[str, Path]:
    if not manifest_studies:
        raise LockedTestInputError("Locked test manifest is empty.")

    manifest_by_id: dict[str, dict[str, Any]] = {}
    resolved_images: dict[str, Path] = {}
    for study in manifest_studies:
        sid = str(study["study_id"])
        if sid in manifest_by_id:
            raise LockedTestInputError(f"Duplicate study_id in manifest: {sid!r}")
        manifest_by_id[sid] = study

        basename = Path(str(study["image_path"])).name
        if not basename:
            raise LockedTestInputError(f"Manifest study {sid!r} has empty image basename")
        img_p = images_dir / basename
        if not img_p.is_file():
            raise FileNotFoundError(f"Missing test image for study {sid!r}: {img_p}")
        resolved_images[sid] = img_p

    raw_records = v31_payload.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise LockedTestInputError("--v31-results must contain a non-empty 'records' list")

    v31_by_id: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, dict):
            raise LockedTestInputError(f"--v31-results record {idx} is not a dict")
        sid = rec.get("study_id")
        if not isinstance(sid, str) or not sid.strip():
            raise LockedTestInputError(f"--v31-results record {idx} missing valid 'study_id'")
        sid = sid.strip()
        if sid in v31_by_id:
            raise LockedTestInputError(f"Duplicate study_id in --v31-results: {sid!r}")
        v31_by_id[sid] = rec

    missing_in_v31 = sorted(set(manifest_by_id) - set(v31_by_id))
    extra_in_v31 = sorted(set(v31_by_id) - set(manifest_by_id))
    if missing_in_v31 or extra_in_v31:
        raise LockedTestInputError(
            f"--v31-results study_ids mismatch manifest "
            f"(missing={missing_in_v31[:5]}, extra={extra_in_v31[:5]})"
        )

    for sid, m_study in manifest_by_id.items():
        v_rec = v31_by_id[sid]
        raw_gt = v_rec.get("gt_findings")
        if not isinstance(raw_gt, list):
            raise LockedTestInputError(f"--v31-results study {sid!r} missing list 'gt_findings'")
        norm_gt = benchmark_baseline.normalize_manifest_findings(raw_gt)
        if norm_gt != m_study["gt_findings"] or len({str(x) for x in raw_gt}) != len(m_study["gt_findings"]):
            raise LockedTestInputError(
                f"--v31-results study {sid!r} gt_findings {raw_gt!r} != manifest {m_study['gt_findings']!r}"
            )

        v_pid = str(v_rec.get("patient_id") or "")
        if v_pid != m_study["patient_id"]:
            raise LockedTestInputError(
                f"--v31-results study {sid!r} patient_id {v_pid!r} != manifest {m_study['patient_id']!r}"
            )

        v_src = str(v_rec.get("source") or "")
        if v_src != m_study["source"]:
            raise LockedTestInputError(
                f"--v31-results study {sid!r} source {v_src!r} != manifest {m_study['source']!r}"
            )

        v_base = Path(str(v_rec.get("image_path") or "")).name
        m_base = Path(str(m_study["image_path"])).name
        if not v_base or v_base != m_base:
            raise LockedTestInputError(
                f"--v31-results study {sid!r} image basename {v_base!r} != manifest {m_base!r}"
            )

    return resolved_images


def validate_locked_test_inputs(
    calib_dir: str | os.PathLike[str],
    train_output_dir: str | os.PathLike[str],
    reports_dir: str | os.PathLike[str],
    hash_file: str | os.PathLike[str],
    decision_rule: str | os.PathLike[str],
    v31_results: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """
    Runs all fail-closed Section 3 checks BEFORE creating `--out-dir` or loading any model.
    """
    calib_p = Path(calib_dir)
    train_p = Path(train_output_dir)
    reports_p = Path(reports_dir)
    hash_p = Path(hash_file)
    rule_p = Path(decision_rule)
    v31_p = Path(v31_results)
    out_p = Path(out_dir)

    if out_p.exists():
        raise FileExistsError(f"--out-dir must not already exist: {out_p}")
    sentinel_p = out_p / "TEST_RUN_STARTED.json"
    if sentinel_p.exists():
        raise FileExistsError(f"Refusing run: sentinel already exists: {sentinel_p}")

    for req_dir, label in ((calib_p, "--calib-dir"), (train_p, "--train-output-dir"), (reports_p, "--reports-dir")):
        if not req_dir.is_dir():
            raise FileNotFoundError(f"Missing {label} directory: {req_dir}")

    if not rule_p.is_file():
        raise FileNotFoundError(f"Missing --decision-rule file: {rule_p}")
    if not hash_p.is_file():
        raise FileNotFoundError(f"Missing --hash-file: {hash_p}")
    if not v31_p.is_file():
        raise FileNotFoundError(f"Missing --v31-results file: {v31_p}")

    manifest_p = reports_p / "test_manifest.jsonl"
    pids_p = reports_p / "heldout_patient_ids.json"
    images_dir = reports_p / "test_images"

    # Check 1: locked testset SHA-256 verification
    ok, errs, lock_details = verify_locked_hashes(
        manifest_path=manifest_p,
        patient_ids_path=pids_p,
        hash_file_path=hash_p,
        images_dir=images_dir,
    )
    if not ok:
        raise LockedTestInputError("Locked test set verification failed: " + "; ".join(errs))

    # Check 2: calibrated validation gate must be PASS_VALIDATION
    gng_cal_p = calib_p / "go_no_go_calibrated.json"
    cal_rep_p = calib_p / "calibration_report.json"
    thresh_p = calib_p / "thresholds.json"
    ckpt_p = train_p / "vision_core.pt"
    trainer_gng_p = train_p / "go_no_go.json"

    gng_cal = _read_json_dict(gng_cal_p, "go_no_go_calibrated.json")
    cal_rep = _read_json_dict(cal_rep_p, "calibration_report.json")
    trainer_gng = _read_json_dict(trainer_gng_p, "go_no_go.json")
    if not thresh_p.is_file():
        raise FileNotFoundError(f"Missing thresholds.json: {thresh_p}")
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Missing vision_core.pt: {ckpt_p}")

    overall_val = gng_cal.get("overall")
    if overall_val != "PASS_VALIDATION":
        auroc_st = (gng_cal.get("auroc_gate") or {}).get("status")
        sens_st = (gng_cal.get("sensitivity_gate") or {}).get("status")
        sens_reason = (gng_cal.get("sensitivity_gate") or {}).get("reason")
        raise LockedTestInputError(
            f"Refusing locked test run: calibration overall={overall_val!r} != 'PASS_VALIDATION' "
            f"(auroc_gate={auroc_st!r}, sensitivity_gate={sens_st!r}, reason={sens_reason!r})"
        )

    # Check 3: SHA-256 verification of thresholds.json and vision_core.pt
    actual_thresh_sha = sha256_file(thresh_p).lower()
    cal_rep_hashes = cal_rep.get("hashes") if isinstance(cal_rep.get("hashes"), dict) else {}
    gng_cal_hashes = gng_cal.get("hashes") if isinstance(gng_cal.get("hashes"), dict) else {}

    cal_rep_thresh_sha = str(cal_rep_hashes.get("thresholds_json_sha256") or "").strip().lower()
    gng_cal_thresh_sha = str(gng_cal_hashes.get("thresholds_json_sha256") or "").strip().lower()
    if actual_thresh_sha != cal_rep_thresh_sha or actual_thresh_sha != gng_cal_thresh_sha:
        raise LockedTestInputError(
            f"SHA-256 mismatch for thresholds.json (disk={actual_thresh_sha}, "
            f"calibration_report={cal_rep_thresh_sha}, go_no_go_calibrated={gng_cal_thresh_sha})"
        )

    actual_ckpt_sha = sha256_file(ckpt_p).lower()
    trainer_ckpt_sha = str(trainer_gng.get("vision_core_sha256") or "").strip().lower()
    cal_rep_ckpt_sha = str(cal_rep_hashes.get("vision_core_pt_sha256") or "").strip().lower()
    gng_cal_ckpt_sha = str(gng_cal_hashes.get("vision_core_pt_sha256") or "").strip().lower()
    if (
        actual_ckpt_sha != trainer_ckpt_sha
        or actual_ckpt_sha != cal_rep_ckpt_sha
        or actual_ckpt_sha != gng_cal_ckpt_sha
    ):
        raise LockedTestInputError(
            f"SHA-256 mismatch for vision_core.pt (disk={actual_ckpt_sha}, trainer={trainer_ckpt_sha}, "
            f"calibration_report={cal_rep_ckpt_sha}, go_no_go_calibrated={gng_cal_ckpt_sha})"
        )

    # Check 4: v31_results alignment against manifest
    manifest_studies = benchmark_baseline.load_manifest(manifest_p)
    v31_payload = _read_json_dict(v31_p, "--v31-results")
    resolved_images = _validate_manifest_vs_v31(manifest_studies, v31_payload, images_dir)

    code_paths = {
        "report_writer_py": _REPO_ROOT / "execution" / "report_writer.py",
        "report_parser_py": _REPO_ROOT / "execution" / "report_parser.py",
        "benchmark_baseline_py": _REPO_ROOT / "execution" / "benchmark_baseline.py",
        "vision_inference_py": _REPO_ROOT / "execution" / "vision_inference.py",
        "run_backup_test_py": Path(__file__).resolve(),
    }
    for cname, cpath in code_paths.items():
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing required execution module {cname}: {cpath}")

    hashes = {
        "decision_rule_md_sha256": sha256_file(rule_p).lower(),
        "thresholds_json_sha256": actual_thresh_sha,
        "vision_core_pt_sha256": actual_ckpt_sha,
        "test_manifest_jsonl_sha256": lock_details["manifest_sha256"].lower(),
        "test_manifest_path_independent_sha256": lock_details["manifest_path_independent_sha256"].lower(),
        "heldout_patient_ids_json_sha256": lock_details["patient_ids_sha256"].lower(),
        "locked_hash_file_json_sha256": sha256_file(hash_p).lower(),
        "v31_results_json_sha256": sha256_file(v31_p).lower(),
        "go_no_go_calibrated_json_sha256": sha256_file(gng_cal_p).lower(),
        "calibration_report_json_sha256": sha256_file(cal_rep_p).lower(),
        "trainer_go_no_go_json_sha256": sha256_file(trainer_gng_p).lower(),
        "report_writer_py_sha256": sha256_file(code_paths["report_writer_py"]).lower(),
        "report_parser_py_sha256": sha256_file(code_paths["report_parser_py"]).lower(),
        "benchmark_baseline_py_sha256": sha256_file(code_paths["benchmark_baseline_py"]).lower(),
        "vision_inference_py_sha256": sha256_file(code_paths["vision_inference_py"]).lower(),
        "run_backup_test_py_sha256": sha256_file(code_paths["run_backup_test_py"]).lower(),
    }

    return {
        "calib_dir": calib_p,
        "train_output_dir": train_p,
        "reports_dir": reports_p,
        "hash_file": hash_p,
        "decision_rule": rule_p,
        "v31_results": v31_p,
        "out_dir": out_p,
        "manifest_path": manifest_p,
        "patient_ids_path": pids_p,
        "images_dir": images_dir,
        "ckpt_path": ckpt_p,
        "thresholds_path": thresh_p,
        "manifest_studies": manifest_studies,
        "resolved_images": resolved_images,
        "checked_images": int(lock_details.get("checked_images", len(resolved_images))),
        "hashes": hashes,
    }


def build_preregistration_record(hashes: dict[str, str], study_count: int) -> dict[str, Any]:
    """Builds the pre-registration record written before model loading and inference."""
    return {
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "study_count": int(study_count),
        "git": _inspect_git_state(_REPO_ROOT),
        "gates": {
            "normal_bias_rate_lt": GATE_NORMAL_BIAS_LT,
            "macro_sensitivity_ge": GATE_MACRO_SENSITIVITY_GE,
            "false_alarm_rate_lt": GATE_FALSE_ALARM_LT,
            "rulebook_compliance_ge": GATE_RULEBOOK_COMPLIANCE_GE,
        },
        "hashes": dict(hashes),
    }


def _exact_macro_sensitivity(summary: dict[str, Any]) -> float:
    per_finding = summary.get("per_finding")
    if isinstance(per_finding, dict) and per_finding:
        sens_vals: list[float] = []
        for cls_stats in per_finding.values():
            if not isinstance(cls_stats, dict):
                continue
            sup = int(cls_stats.get("support", 0))
            if sup > 0:
                sens_vals.append(float(cls_stats["tp"]) / float(sup))
        if sens_vals:
            return sum(sens_vals) / float(len(sens_vals))
    return float(summary["macro_sensitivity"])


def _exact_rate(summary: dict[str, Any], count_key: str, total_key: str, rate_key: str) -> float:
    if count_key in summary and total_key in summary and int(summary[total_key]) > 0:
        return float(summary[count_key]) / float(summary[total_key])
    return float(summary[rate_key])


def evaluate_decision_gates(summary: dict[str, Any], is_backup: bool = False) -> dict[str, Any]:
    """
    Evaluates the four DECISION_RULE.md gates using exact count ratios for
    normal_bias_rate, false_alarm_rate, and rulebook_compliance, plus unrounded macro_sensitivity.
    """
    nb_rate = _exact_rate(summary, "normal_bias_count", "abnormal_studies", "normal_bias_rate")
    fa_rate = _exact_rate(summary, "false_alarm_count", "normal_studies", "false_alarm_rate")
    comp_rate = _exact_rate(summary, "rulebook_compliant_count", "total_studies", "rulebook_compliance")
    macro_sens = _exact_macro_sensitivity(summary)

    nb_pass = nb_rate < GATE_NORMAL_BIAS_LT
    sens_pass = macro_sens >= GATE_MACRO_SENSITIVITY_GE
    fa_pass = fa_rate < GATE_FALSE_ALARM_LT
    comp_pass = comp_rate >= GATE_RULEBOOK_COMPLIANCE_GE

    comp_gate: dict[str, Any] = {
        "rule": f">= {GATE_RULEBOOK_COMPLIANCE_GE}",
        "value": comp_rate,
        "count": summary.get("rulebook_compliant_count"),
        "total": summary.get("total_studies"),
        "pass": bool(comp_pass),
    }
    if is_backup:
        comp_gate["note"] = "automatic for template reports"

    return {
        "normal_bias": {
            "rule": f"< {GATE_NORMAL_BIAS_LT}",
            "value": nb_rate,
            "count": summary.get("normal_bias_count"),
            "total": summary.get("abnormal_studies"),
            "pass": bool(nb_pass),
        },
        "macro_sensitivity": {
            "rule": f">= {GATE_MACRO_SENSITIVITY_GE}",
            "value": macro_sens,
            "pass": bool(sens_pass),
        },
        "false_alarm": {
            "rule": f"< {GATE_FALSE_ALARM_LT}",
            "value": fa_rate,
            "count": summary.get("false_alarm_count"),
            "total": summary.get("normal_studies"),
            "pass": bool(fa_pass),
        },
        "rulebook_compliance": comp_gate,
        "all_passed": bool(nb_pass and sens_pass and fa_pass and comp_pass),
    }


def decide_shipment(v31_gates: dict[str, Any], backup_gates: dict[str, Any]) -> str:
    """Applies DECISION_RULE.md: SHIP_V31 -> SHIP_BACKUP -> SHIP_NEITHER."""
    if v31_gates["all_passed"]:
        return "SHIP_V31"
    if backup_gates["all_passed"]:
        return "SHIP_BACKUP"
    return "SHIP_NEITHER"


def compute_exact_mcnemar(v31_flags: Sequence[bool], backup_flags: Sequence[bool]) -> dict[str, Any]:
    """
    Exact two-sided binomial McNemar test on discordant paired binary outcomes.
    `v31_only` = count(v31=True, backup=False); `backup_only` = count(v31=False, backup=True).
    """
    if len(v31_flags) != len(backup_flags):
        raise ValueError(f"Mismatched paired flag lengths: {len(v31_flags)} vs {len(backup_flags)}")
    both_true = both_false = v31_only = backup_only = 0
    for a, b in zip(v31_flags, backup_flags):
        fa = bool(a)
        fb = bool(b)
        if fa and fb:
            both_true += 1
        elif (not fa) and (not fb):
            both_false += 1
        elif fa and (not fb):
            v31_only += 1
        else:
            backup_only += 1

    n_disc = v31_only + backup_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(v31_only, backup_only)
        tail_int = sum(math.comb(n_disc, j) for j in range(k + 1))
        p_val = min(1.0, math.ldexp(float(tail_int), -(n_disc - 1)))

    return {
        "n_total": len(v31_flags),
        "both_true": both_true,
        "both_false": both_false,
        "v31_only": v31_only,
        "backup_only": backup_only,
        "discordant_total": n_disc,
        "p_value_two_sided": float(p_val),
    }


def compute_paired_macro_sensitivity_bootstrap(
    v31_records: Sequence[dict[str, Any]],
    backup_records: Sequence[dict[str, Any]],
    n_resamples: int = PAIRED_BOOTSTRAP_RESAMPLES,
    seed: int = PAIRED_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """
    Paired study-level bootstrap (1000 resamples, seed=42) 95% confidence interval for
    `macro_sensitivity(backup) - macro_sensitivity(v31)`.
    """
    v31_by_id = {str(r["study_id"]): r for r in v31_records}
    bak_by_id = {str(r["study_id"]): r for r in backup_records}
    if set(v31_by_id) != set(bak_by_id):
        raise ValueError("v31_records and backup_records study_ids do not match")

    study_ids = [str(r["study_id"]) for r in backup_records]
    n_studies = len(study_ids)
    n_cls = len(FINDING_CLASSES)
    cls_to_idx = {cls: i for i, cls in enumerate(FINDING_CLASSES)}

    gt_mat = np.zeros((n_studies, n_cls), dtype=np.int64)
    bak_tp_mat = np.zeros((n_studies, n_cls), dtype=np.int64)
    v31_tp_mat = np.zeros((n_studies, n_cls), dtype=np.int64)

    for s_idx, sid in enumerate(study_ids):
        br = bak_by_id[sid]
        vr = v31_by_id[sid]
        b_pred = set(br.get("pred_findings", []))
        v_pred = set(vr.get("pred_findings", []))
        for gt_cls in br.get("gt_findings", []):
            c_idx = cls_to_idx.get(gt_cls)
            if c_idx is None:
                continue
            gt_mat[s_idx, c_idx] = 1
            if gt_cls in b_pred:
                bak_tp_mat[s_idx, c_idx] = 1
            if gt_cls in v_pred:
                v31_tp_mat[s_idx, c_idx] = 1

    sup_full = gt_mat.sum(axis=0)
    present_full = sup_full > 0
    if np.any(present_full):
        bak_point = float((bak_tp_mat.sum(axis=0)[present_full] / sup_full[present_full]).mean())
        v31_point = float((v31_tp_mat.sum(axis=0)[present_full] / sup_full[present_full]).mean())
    else:
        bak_point = 0.0
        v31_point = 0.0
    point_diff = bak_point - v31_point

    rng = np.random.default_rng(int(seed))
    diffs: list[float] = []
    for _ in range(int(n_resamples)):
        draw = rng.integers(0, n_studies, size=n_studies)
        sup = gt_mat[draw].sum(axis=0)
        present = sup > 0
        if not np.any(present):
            continue
        b_m = float((bak_tp_mat[draw].sum(axis=0)[present] / sup[present]).mean())
        v_m = float((v31_tp_mat[draw].sum(axis=0)[present] / sup[present]).mean())
        diffs.append(b_m - v_m)

    if not diffs:
        return {
            "definition": "backup_minus_v31",
            "point_difference": point_diff,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "n_resamples": int(n_resamples),
            "n_valid_resamples": 0,
            "seed": int(seed),
        }

    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "definition": "backup_minus_v31",
        "point_difference": point_diff,
        "backup_macro_sensitivity": bak_point,
        "v31_macro_sensitivity": v31_point,
        "mean": float(np.mean(arr)),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "n_resamples": int(n_resamples),
        "n_valid_resamples": len(diffs),
        "seed": int(seed),
    }


def compute_system_diagnostics(rescored_payload: dict[str, Any], is_backup: bool = False) -> dict[str, Any]:
    """Computes gates plus non-deciding Wilson CIs, 8-group sensitivity, per-class, and per-source metrics."""
    summary = rescored_payload["summary"]
    records = rescored_payload["records"]

    gates = evaluate_decision_gates(summary, is_backup=is_backup)

    nb_cnt = int(summary["normal_bias_count"])
    abn_n = int(summary["abnormal_studies"])
    fa_cnt = int(summary["false_alarm_count"])
    norm_n = int(summary["normal_studies"])

    eight_group = compute_eight_group_sensitivity(records)

    per_class: dict[str, Any] = {}
    for cls in FINDING_CLASSES:
        tp = fp = fn = tn = 0
        for rec in records:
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
        per_class[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "positive_count": support,
            "sensitivity": (float(tp) / float(support)) if support > 0 else None,
            "specificity": (float(tn) / float(tn + fp)) if (tn + fp) > 0 else None,
            "wilson_95_ci": wilson_95_interval(tp, support) if support > 0 else None,
        }

    src_counts = Counter(canonical_source(r.get("source")) for r in records)
    per_source: dict[str, Any] = {}
    for src in sorted(src_counts):
        src_recs = [r for r in records if canonical_source(r.get("source")) == src]
        src_sum = benchmark_baseline.compute_summary(src_recs)
        src_abn = int(src_sum["abnormal_studies"])
        src_norm = int(src_sum["normal_studies"])
        src_nb = int(src_sum["normal_bias_count"])
        src_fa = int(src_sum["false_alarm_count"])
        src_eight = None if src == "SIIM" else compute_eight_group_sensitivity(src_recs)
        per_source[src] = {
            "studies": len(src_recs),
            "abnormal_studies": src_abn,
            "normal_studies": src_norm,
            "normal_bias_rate": (float(src_nb) / float(src_abn)) if src_abn > 0 else None,
            "false_alarm_rate": (float(src_fa) / float(src_norm)) if src_norm > 0 else None,
            "macro_sensitivity": _exact_macro_sensitivity(src_sum),
            "eight_group_macro_sensitivity": src_eight["macro_sensitivity"] if src_eight is not None else None,
            "per_class": {
                cls: {
                    "positive_count": int(info["support"]),
                    "tp": int(info["tp"]),
                    "sensitivity": float(info["tp"]) / float(info["support"]) if int(info["support"]) > 0 else None,
                }
                for cls, info in src_sum["per_finding"].items()
            },
        }

    return {
        "gates": gates,
        "wilson_95_ci": {
            "normal_bias_rate": wilson_95_interval(nb_cnt, abn_n),
            "false_alarm_rate": wilson_95_interval(fa_cnt, norm_n),
        },
        "eight_group_macro_sensitivity": eight_group,
        "per_class": per_class,
        "per_source": per_source,
    }


SECONDARY_EXCLUDED_SOURCE = "ChestX-Det"


def compute_secondary_non_chestxdet(
    v31_payload: dict[str, Any],
    backup_payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Amendment 01, pre-registered before any backup test: NON-DECIDING secondary analysis of both systems on
    the locked-test studies that are not from ChestX-Det (whose Hugging Face label masks were shown not to
    belong to their images). Same scoring, same gates. A FAIL on the 300-study primary analysis stays FAIL
    whatever this shows; a pass here can only motivate a new study on fresh test data.
    """
    out: dict[str, Any] = {
        "deciding": False,
        "excluded_source": SECONDARY_EXCLUDED_SOURCE,
        "interpretation": (
            "Non-deciding. The 300-study primary analysis alone decides. A pass here with a fail on the "
            "primary analysis is still FAIL and only justifies a new pre-registered study on fresh test data."
        ),
    }
    for name, payload in (("v31", v31_payload), ("backup", backup_payload)):
        subset = [r for r in payload["records"] if canonical_source(r.get("source")) != SECONDARY_EXCLUDED_SOURCE]
        summary = benchmark_baseline.compute_summary(subset)
        out[name] = {
            "studies": len(subset),
            "normal_studies": int(summary["normal_studies"]),
            "abnormal_studies": int(summary["abnormal_studies"]),
            "gates": evaluate_decision_gates(summary, is_backup=(name == "backup")),
        }
    return out


def _safe_secondary(v31_payload: dict[str, Any], backup_payload: dict[str, Any]) -> dict[str, Any]:
    """The non-deciding secondary analysis must never be able to abort the one-time test run."""
    try:
        return compute_secondary_non_chestxdet(v31_payload, backup_payload)
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        return {"deciding": False, "error": f"{type(exc).__name__}: {exc}"}


def evaluate_decision(
    v31_payload: dict[str, Any],
    backup_payload: dict[str, Any],
    hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluates DECISION_RULE.md gates, shipment decision, and paired statistical comparisons."""
    v31_diag = compute_system_diagnostics(v31_payload, is_backup=False)
    bak_diag = compute_system_diagnostics(backup_payload, is_backup=True)

    decision = decide_shipment(v31_diag["gates"], bak_diag["gates"])

    v31_by_id = {str(r["study_id"]): r for r in v31_payload["records"]}
    bak_records = backup_payload["records"]

    abn_v31_nb: list[bool] = []
    abn_bak_nb: list[bool] = []
    norm_v31_fa: list[bool] = []
    norm_bak_fa: list[bool] = []
    for b_rec in bak_records:
        sid = str(b_rec["study_id"])
        v_rec = v31_by_id[sid]
        if b_rec["gt_is_normal"]:
            norm_v31_fa.append(bool(v_rec["false_alarm"]))
            norm_bak_fa.append(bool(b_rec["false_alarm"]))
        else:
            abn_v31_nb.append(bool(v_rec["normal_bias"]))
            abn_bak_nb.append(bool(b_rec["normal_bias"]))

    paired_comparison = {
        "mcnemar_normal_bias_on_abnormal": compute_exact_mcnemar(abn_v31_nb, abn_bak_nb),
        "mcnemar_false_alarm_on_normal": compute_exact_mcnemar(norm_v31_fa, norm_bak_fa),
        "paired_bootstrap_macro_sensitivity_diff": compute_paired_macro_sensitivity_bootstrap(
            v31_payload["records"], bak_records
        ),
    }

    return {
        "decision": decision,
        "decision_rule": "DECISION_RULE.md",
        "v31": v31_diag,
        "backup": bak_diag,
        "paired_comparison": paired_comparison,
        "secondary_non_chestxdet": _safe_secondary(v31_payload, backup_payload),
        "hashes": dict(hashes or {}),
    }


def format_backup_vs_v31_markdown(
    v31_payload: dict[str, Any],
    backup_payload: dict[str, Any],
    decision_payload: dict[str, Any],
) -> str:
    """
    Formats side-by-side comparison markdown reusing `compare_runs.format_comparison_markdown`
    columns plus the decision outcome, gates, Wilson CIs, and paired statistics.
    """
    runs = [
        {
            "name": "v31_rescored",
            "path": "v31_rescored.json",
            "metadata": v31_payload.get("metadata", {}),
            "summary": v31_payload["summary"],
        },
        {
            "name": "backup_test",
            "path": "backup_test.json",
            "metadata": backup_payload.get("metadata", {}),
            "summary": backup_payload["summary"],
        },
    ]
    base_md = compare_runs.format_comparison_markdown(runs)

    v_g = decision_payload["v31"]["gates"]
    b_g = decision_payload["backup"]["gates"]
    v_w = decision_payload["v31"]["wilson_95_ci"]
    b_w = decision_payload["backup"]["wilson_95_ci"]
    pc = decision_payload["paired_comparison"]
    mc_nb = pc["mcnemar_normal_bias_on_abnormal"]
    mc_fa = pc["mcnemar_false_alarm_on_normal"]
    pb = pc["paired_bootstrap_macro_sensitivity_diff"]

    def _fmt_ci(ci: dict[str, Any]) -> str:
        if ci["rate"] is None:
            return "N/A"
        return f"{ci['rate']:.1%} [{ci['ci_low']:.1%}, {ci['ci_high']:.1%}]"

    def _fmt_pass(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    def _fmt_pct(val: float | None) -> str:
        return f"{val:.2%}" if val is not None else "N/A"

    def _fmt_signed(val: float | None) -> str:
        return f"{val:+.4f}" if val is not None else "N/A"

    lines = [
        f"## Locked Test Decision: `{decision_payload['decision']}`",
        "",
        "| Gate | Target | `v31_rescored` | `backup_test` |",
        "|---|---|---:|---:|",
        f"| Normal-Bias Rate | `< 15.0%` | {v_g['normal_bias']['value']:.2%} ({_fmt_pass(v_g['normal_bias']['pass'])}) | {b_g['normal_bias']['value']:.2%} ({_fmt_pass(b_g['normal_bias']['pass'])}) |",
        f"| Macro Sensitivity | `>= 60.0%` | {v_g['macro_sensitivity']['value']:.2%} ({_fmt_pass(v_g['macro_sensitivity']['pass'])}) | {b_g['macro_sensitivity']['value']:.2%} ({_fmt_pass(b_g['macro_sensitivity']['pass'])}) |",
        f"| False-Alarm Rate | `< 25.0%` | {v_g['false_alarm']['value']:.2%} ({_fmt_pass(v_g['false_alarm']['pass'])}) | {b_g['false_alarm']['value']:.2%} ({_fmt_pass(b_g['false_alarm']['pass'])}) |",
        f"| Rulebook Compliance | `>= 95.0%` | {v_g['rulebook_compliance']['value']:.2%} ({_fmt_pass(v_g['rulebook_compliance']['pass'])}) | {b_g['rulebook_compliance']['value']:.2%} ({_fmt_pass(b_g['rulebook_compliance']['pass'])}; automatic for template reports) |",
        "",
        "## Reported Diagnostics (Not Deciding)",
        "",
        f"- **v3.1 Wilson 95% CIs**: Normal-Bias {_fmt_ci(v_w['normal_bias_rate'])}, False-Alarm {_fmt_ci(v_w['false_alarm_rate'])}",
        f"- **Backup Wilson 95% CIs**: Normal-Bias {_fmt_ci(b_w['normal_bias_rate'])}, False-Alarm {_fmt_ci(b_w['false_alarm_rate'])}",
        f"- **8-Group Macro Sensitivity (SIIM excluded)**: v3.1 `{_fmt_pct(decision_payload['v31']['eight_group_macro_sensitivity']['macro_sensitivity'])}` vs Backup `{_fmt_pct(decision_payload['backup']['eight_group_macro_sensitivity']['macro_sensitivity'])}`",
        f"- **McNemar Normal-Bias (abnormal, n={mc_nb['n_total']})**: v31_only={mc_nb['v31_only']}, backup_only={mc_nb['backup_only']}, exact two-sided p={mc_nb['p_value_two_sided']:.6f}",
        f"- **McNemar False-Alarm (normal, n={mc_fa['n_total']})**: v31_only={mc_fa['v31_only']}, backup_only={mc_fa['backup_only']}, exact two-sided p={mc_fa['p_value_two_sided']:.6f}",
        f"- **Paired Bootstrap Macro-Sens Diff (backup - v3.1, 1000 resamples, seed=42)**: {_fmt_signed(pb['point_difference'])} (95% CI [{_fmt_signed(pb['ci_low'])}, {_fmt_signed(pb['ci_high'])}])",
        "",
    ]
    sec = decision_payload.get("secondary_non_chestxdet")
    if sec and "error" not in sec:
        sv, sb = sec["v31"]["gates"], sec["backup"]["gates"]
        lines += [
            f"## Secondary analysis, NOT deciding: {sec['backup']['studies']} non-ChestX-Det studies (Amendment 01)",
            "",
            sec["interpretation"],
            "",
            "| Gate | Target | `v31_rescored` | `backup_test` |",
            "|---|---|---:|---:|",
            f"| Normal-Bias Rate | `< 15.0%` | {sv['normal_bias']['value']:.2%} | {sb['normal_bias']['value']:.2%} |",
            f"| Macro Sensitivity | `>= 60.0%` | {sv['macro_sensitivity']['value']:.2%} | {sb['macro_sensitivity']['value']:.2%} |",
            f"| False-Alarm Rate | `< 25.0%` | {sv['false_alarm']['value']:.2%} | {sb['false_alarm']['value']:.2%} |",
            "",
        ]

    return base_md + "\n" + "\n".join(lines)


def run_backup_test(
    calib_dir: str | os.PathLike[str],
    train_output_dir: str | os.PathLike[str],
    reports_dir: str | os.PathLike[str],
    hash_file: str | os.PathLike[str],
    decision_rule: str | os.PathLike[str],
    v31_results: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    device: str | None = "auto",
) -> dict[str, Any]:
    """
    Runs the one-time locked test evaluation of the calibrated Vision Core backup and compares
    it against `--v31-results` under `directives/DECISION_RULE.md`.
    """
    validated = validate_locked_test_inputs(
        calib_dir=calib_dir,
        train_output_dir=train_output_dir,
        reports_dir=reports_dir,
        hash_file=hash_file,
        decision_rule=decision_rule,
        v31_results=v31_results,
        out_dir=out_dir,
    )

    out_p = validated["out_dir"]
    out_p.mkdir(parents=True, exist_ok=False)

    sentinel_payload = {
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checked_images": validated["checked_images"],
        "hashes": validated["hashes"],
    }
    _write_exclusive_json(out_p / "TEST_RUN_STARTED.json", sentinel_payload)

    manifest_studies = validated["manifest_studies"]
    prereg_payload = build_preregistration_record(validated["hashes"], study_count=len(manifest_studies))
    _write_exclusive_json(out_p / "preregistration.json", prereg_payload)

    resolved_device = resolve_device(device)
    model, _ = load_vision_core(validated["ckpt_path"], device=resolved_device)
    thresholds = load_thresholds(validated["thresholds_path"])

    report_rows: list[dict[str, str]] = []
    benchmark_records: list[dict[str, Any]] = []
    resolved_images = validated["resolved_images"]

    for study in manifest_studies:
        sid = study["study_id"]
        img_p = resolved_images[sid]
        res = detect_findings(model, img_p, thresholds, device=resolved_device)
        report_text = res["report"]
        report_rows.append({"study_id": sid, "report": report_text})
        benchmark_records.append({
            "study_id": sid,
            "patient_id": study["patient_id"],
            "source": study["source"],
            "image_path": str(img_p),
            "gt_findings": list(study["gt_findings"]),
            "report": report_text,
            "latency_seconds": 0.0,
        })

    atomic_write_text(
        out_p / "backup_reports.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report_rows),
    )

    raw_backup_payload = {
        "metadata": {
            "manifest": str(validated["manifest_path"]),
            "adapter": "vision_core_backup",
            "mode": "backup_vision_core",
            "llm_device": str(resolved_device),
            "llm_dtype": "torch.float32",
            "vision_core_checkpoint": str(validated["ckpt_path"]),
            "thresholds": str(validated["thresholds_path"]),
            "total_target_studies": len(manifest_studies),
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "records": benchmark_records,
    }
    raw_tmp_p = out_p / ".backup_raw_input.tmp.json"
    atomic_write_json(raw_tmp_p, raw_backup_payload)
    try:
        backup_payload = benchmark_baseline.rescore_report_file(raw_tmp_p, out_p / "backup_test.json")
    finally:
        raw_tmp_p.unlink(missing_ok=True)

    v31_payload = benchmark_baseline.rescore_report_file(validated["v31_results"], out_p / "v31_rescored.json")

    decision_payload = evaluate_decision(v31_payload, backup_payload, hashes=validated["hashes"])
    atomic_write_json(out_p / "decision.json", decision_payload)

    md_text = format_backup_vs_v31_markdown(v31_payload, backup_payload, decision_payload)
    atomic_write_text(out_p / "backup_vs_v31.md", md_text + "\n")

    return {
        "out_dir": str(out_p),
        "decision": decision_payload["decision"],
        "decision_payload": decision_payload,
        "backup_test": backup_payload,
        "v31_rescored": v31_payload,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-time locked test runner and decision-rule comparison for ChestXStudio-VLM backup."
    )
    parser.add_argument("--calib-dir", required=True, help="Task 05 calibration output directory")
    parser.add_argument("--train-output-dir", required=True, help="Task 03 trainer output directory")
    parser.add_argument("--reports-dir", required=True, help="Directory with test_manifest.jsonl, heldout_patient_ids.json, test_images/")
    parser.add_argument("--hash-file", required=True, help="Path to directives/locked_testset_sha256.json")
    parser.add_argument("--decision-rule", required=True, help="Path to directives/DECISION_RULE.md")
    parser.add_argument("--v31-results", required=True, help="Path to v3.1 v3_test.json (read-only)")
    parser.add_argument("--out-dir", required=True, help="New output directory (must not exist)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Compute device")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args(argv)
    try:
        res = run_backup_test(
            calib_dir=args.calib_dir,
            train_output_dir=args.train_output_dir,
            reports_dir=args.reports_dir,
            hash_file=args.hash_file,
            decision_rule=args.decision_rule,
            v31_results=args.v31_results,
            out_dir=args.out_dir,
            device=args.device,
        )
        LOGGER.info("Locked test run completed: decision=%s out_dir=%s", res["decision"], res["out_dir"])
        return 0
    except Exception as exc:
        LOGGER.error("Locked test run refused/failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
