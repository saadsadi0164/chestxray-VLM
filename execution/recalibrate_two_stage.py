"""
Study 3 Amendment A (directives/STUDY3_AMENDMENT_A.md): re-calibrates a finished calibration run with the
two-stage report rule `two_stage_f1_v1`, using the val_calib probabilities that calibration already saved
(no model re-run, no new data). Writes a NEW folder that `run_backup_test.py --calib-dir` accepts:
`thresholds.json` (two-stage format), `calibration_report.json`, `go_no_go_calibrated.json`.

Integrity: the trainer folder is re-validated (checkpoint and split hashes), the original calibration must
belong to that checkpoint, and the saved probabilities must cover exactly the val_calib studies.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.calibrate_vision_core import (  # noqa: E402
    DECIDING_FINDINGS,
    FINDING_CLASSES,
    SUPPRESS_MIN_POSITIVES_DEFAULT,
    TA_MAX_FALSE_ALARM,
    TA_MAX_NORMAL_BIAS,
    TA_MIN_MACRO10,
    TEST_ABNORMAL_MIX,
    TEST_NORMAL_MIX,
    canonical_source,
    choose_suppressed_classes,
    validate_calibration_inputs,
)
from execution.two_stage import TWO_STAGE_RULE, TWO_STAGE_RULES, select_two_stage_crossfit  # noqa: E402
from execution.vision_data import atomic_write_json, sha256_file  # noqa: E402


class RecalibrationError(RuntimeError):
    pass


def _read_json(p: Path) -> dict[str, Any]:
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise RecalibrationError(f"{p} is not a JSON object")
    return obj


def run_recalibration(train_output_dir, calib_dir, out_dir, operating_sources=(), suppress_min_positives=None,
                      t_grid=None, report_rule: str = TWO_STAGE_RULE, exclude_uncertain: bool = False,
                      decision_rule: str | None = None) -> dict[str, Any]:
    if report_rule not in TWO_STAGE_RULES:
        raise RecalibrationError(f"Unknown report rule {report_rule!r}")
    # Images are not needed (saved probabilities only) and the Kaggle cleanup stage deletes them; the split file
    # itself is still hash-checked against the trainer's manifest.
    validated = validate_calibration_inputs(train_output_dir, out_dir, require_images=False)
    calib_p, out_p = Path(calib_dir), Path(out_dir)
    gng0 = _read_json(calib_p / "go_no_go_calibrated.json")
    ckpt_sha = sha256_file(validated["ckpt_path"]).lower()
    if str((gng0.get("hashes") or {}).get("vision_core_pt_sha256", "")).lower() != ckpt_sha:
        raise RecalibrationError("The original calibration does not belong to this vision_core.pt")
    prob_p = calib_p / "val_calib_probabilities.jsonl"
    rows = [json.loads(x) for x in prob_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    by_id = {}
    for r in rows:
        sid = str(r["study_id"])
        if sid in by_id:
            raise RecalibrationError(f"Duplicate study_id in probabilities: {sid}")
        by_id[sid] = r
    studies = validated["val_calib_studies"]
    if set(by_id) != {str(s["study_id"]) for s in studies}:
        raise RecalibrationError("Saved probabilities do not cover exactly the val_calib studies")
    probs = np.array([[float(by_id[str(s["study_id"])]["probabilities"][c]) for c in FINDING_CLASSES]
                      for s in studies], dtype=np.float64)
    if not np.all(np.isfinite(probs)) or probs.min() < 0 or probs.max() > 1:
        raise RecalibrationError("Saved probabilities are not finite values in [0, 1]")
    op_set = {canonical_source(x) for x in operating_sources}
    if op_set:
        keep = [i for i, s in enumerate(studies) if canonical_source(s["source"]) in op_set]
        studies = [studies[i] for i in keep]
        probs = probs[keep]
    suppressed = choose_suppressed_classes(studies, suppress_min_positives) if suppress_min_positives else []
    res = select_two_stage_crossfit(studies, probs, suppressed=suppressed, t_grid=t_grid, report_rule=report_rule,
                                    exclude_uncertain=exclude_uncertain)

    out_p.mkdir(parents=True, exist_ok=True)
    hashes = {"vision_core_pt_sha256": ckpt_sha,
              "val_calib_probabilities_jsonl_sha256": sha256_file(prob_p).lower(),
              "original_go_no_go_calibrated_json_sha256": sha256_file(calib_p / "go_no_go_calibrated.json").lower()}
    if res["feasible"]:
        thr_payload = {"rule": report_rule, "gate": res["gate_thresholds"], "finding": res["finding_thresholds"]}
        atomic_write_json(out_p / "thresholds.json", thr_payload)
        hashes["thresholds_json_sha256"] = sha256_file(out_p / "thresholds.json").lower()
    else:
        hashes["thresholds_json_sha256"] = None
    ce = res.get("chosen_entry") or {}
    gng = {
        "overall": "PASS_VALIDATION" if res["feasible"] else "FAIL",
        "status": res.get("status"),
        "note": "Validation results do not replace the test run.",
        "amendment": decision_rule or ("STUDY3_AMENDMENT_A.md" if report_rule == TWO_STAGE_RULE else "STUDY4_PREREG.md"),
        "report_rule": report_rule,
        "exclude_uncertain": bool(exclude_uncertain),
        "gate_rule": "test_aligned_v1",
        "test_aligned_gate": {
            "binding": True,
            "limits": {"false_alarm_test_mix_le": TA_MAX_FALSE_ALARM, "normal_bias_test_mix_le": TA_MAX_NORMAL_BIAS,
                       "macro_sensitivity_10_ge": TA_MIN_MACRO10},
            "test_normal_mix": TEST_NORMAL_MIX, "test_abnormal_mix": TEST_ABNORMAL_MIX,
            "deciding_findings": list(DECIDING_FINDINGS),
            "status": "PASS" if res["feasible"] else "FAIL",
            "chosen_t": res.get("chosen_t"),
            "chosen_test_aligned": ce.get("test_aligned"),
            "chosen_listing": ce.get("listing"),
        },
        "decision_classes": {"suppressed": suppressed,
                             "rule": f"non-deciding classes with < {suppress_min_positives} positive operating "
                                     f"val_calib studies" if suppress_min_positives else "none suppressed"},
        "operating_sources": sorted(op_set),
        "hashes": hashes,
    }
    report = {"report_rule": report_rule, "amendment": gng["amendment"], "hashes": hashes,
              "chosen_t": res.get("chosen_t"), "gate_thresholds": res.get("gate_thresholds"),
              "finding_thresholds": res.get("finding_thresholds"), "grid": res["grid"],
              "suppressed_classes": suppressed, "n_studies": len(studies)}
    atomic_write_json(out_p / "calibration_report.json", report)
    atomic_write_json(out_p / "go_no_go_calibrated.json", gng)
    return {"exit_code": 0 if res["feasible"] else 1, "go_no_go_calibrated": gng, "report": report}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Study 3 Amendment A: two-stage re-calibration from saved probabilities.")
    ap.add_argument("--train-output-dir", required=True)
    ap.add_argument("--calib-dir", required=True, help="The finished calibration folder (vision_calib)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--operating-source", action="append", default=[])
    ap.add_argument("--suppress-classes-below", type=int, default=SUPPRESS_MIN_POSITIVES_DEFAULT)
    ap.add_argument("--report-rule", choices=TWO_STAGE_RULES, default=TWO_STAGE_RULE,
                    help="two_stage_f1_v1 (Study 3 Amendment A) or two_stage_f1_parent_v1 (Study 4 Rule 1)")
    ap.add_argument("--exclude-uncertain", action="store_true",
                    help="Study 5: uncertain (class, study) pairs are left out of listing-threshold fits and precision")
    ap.add_argument("--decision-rule", default=None, help="Pre-registration file recorded as 'amendment'")
    args = ap.parse_args(argv)
    res = run_recalibration(args.train_output_dir, args.calib_dir, args.out_dir, tuple(args.operating_source),
                            args.suppress_classes_below, report_rule=args.report_rule,
                            exclude_uncertain=args.exclude_uncertain,
                            decision_rule=(args.decision_rule.split("/")[-1] if args.decision_rule else None))
    g = res["go_no_go_calibrated"]["test_aligned_gate"]
    ta = g.get("chosen_test_aligned") or {}
    print(f"[Two-stage] overall={res['go_no_go_calibrated']['overall']} t={g.get('chosen_t')} "
          f"FA_mix={ta.get('false_alarm_test_mix')} NB_mix={ta.get('normal_bias_test_mix')} "
          f"macro10={ta.get('macro_sensitivity_10')} listing={g.get('chosen_listing')}", flush=True)
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
