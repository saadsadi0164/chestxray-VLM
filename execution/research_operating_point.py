"""
Research operating point for a model that FAILED validation (Study 4 outcome, 2026-12-10).

The app needs thresholds to run, but a failed recalibration writes none. This script writes them for research
use only, without relaxing anything:
  - t is chosen by a fixed rule, not by hand: the smallest t on the standard grid whose cross-fitted
    test-mix false alarm AND normal bias both meet the validation limits (<= 0.18 and <= 0.10), i.e. the two
    safety limits hold and only sensitivity is short;
  - thresholds are refitted on all val_calib studies exactly as a passing run would be (`select_two_stage_crossfit`);
  - go_no_go_calibrated.json says overall FAIL and RESEARCH_OPERATING_POINT, so the app shows "NOT VALIDATED"
    and the locked test runner refuses it (it needs PASS_VALIDATION).
Inputs: saved val_calib probabilities only (no images, no checkpoint needed).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from execution.calibrate_vision_core import (
    FINDING_CLASSES,
    TA_MAX_FALSE_ALARM,
    TA_MAX_NORMAL_BIAS,
    apply_suppression,
    choose_suppressed_classes,
    compute_max_z_thresholds,
)
from execution.report_parents import TWO_STAGE_PARENT_RULE, TWO_STAGE_RULES
from execution.two_stage import fit_finding_thresholds, select_two_stage_crossfit

from execution.vision_data import sha256_file


def load_studies(prob_path: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    studies, probs, seen = [], [], set()
    for line in prob_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r["study_id"]) in seen:
            raise ValueError(f"duplicate study_id {r['study_id']!r} in {prob_path}")
        seen.add(str(r["study_id"]))
        gt = [x for x in r["labels"] if x != "Normal"]
        studies.append({"study_id": r["study_id"], "patient_key": r["patient_key"], "patient_id": r["patient_key"],
                        "source": r["source"], "gt_findings": gt, "gt_is_normal": not gt, "gt_zones": [], "image_path": "saved-probabilities"})
        probs.append([float(r["probabilities"][c]) for c in FINDING_CLASSES])
    p = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError("probabilities must be finite and in [0, 1]")
    return studies, p


def research_operating_point(studies, probs, report_rule=TWO_STAGE_PARENT_RULE, suppress_min_positives=10):
    suppressed = choose_suppressed_classes(studies, suppress_min_positives) if suppress_min_positives else []
    res = select_two_stage_crossfit(studies, probs, suppressed=suppressed, report_rule=report_rule)
    safe = [e for e in res["grid"]
            if e["test_aligned"]["false_alarm_test_mix"] is not None
            and e["test_aligned"]["normal_bias_test_mix"] is not None
            and e["test_aligned"]["false_alarm_test_mix"] <= TA_MAX_FALSE_ALARM
            and e["test_aligned"]["normal_bias_test_mix"] <= TA_MAX_NORMAL_BIAS
            and not e["test_aligned"]["data_problems"]]
    if not safe:
        raise ValueError("No t meets both safety limits; no research operating point can be written.")
    entry = min(safe, key=lambda e: e["t"])
    normal = np.array([s["gt_is_normal"] for s in studies])
    ref_all = probs[normal]
    gate = apply_suppression(compute_max_z_thresholds(ref_all, entry["t"]), suppressed)
    finding = fit_finding_thresholds(list(studies), probs, ref_all, gate)
    return {"validation_feasible": res["feasible"], "entry": entry, "suppressed": suppressed,
            "gate": gate, "finding": finding}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--probabilities", required=True, help="val_calib_probabilities.jsonl of the failed run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report-rule", choices=TWO_STAGE_RULES, default=TWO_STAGE_PARENT_RULE)
    ap.add_argument("--vision-core-sha256", required=True,
                    help="sha256 of the matching vision_core.pt; the app refuses any other weights")
    ap.add_argument("--original-go-no-go", default=None,
                    help="the failed run's go_no_go_calibrated.json; its vision_core sha256 must match")
    a = ap.parse_args(argv)
    sha = a.vision_core_sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise SystemExit("--vision-core-sha256 must be 64 hex characters")
    if a.original_go_no_go:
        orig = json.loads(Path(a.original_go_no_go).read_text(encoding="utf-8"))
        if str((orig.get("hashes") or {}).get("vision_core_pt_sha256", "")).lower() != sha:
            raise SystemExit("--vision-core-sha256 does not match the failed run's go/no-go")
    prob_p, out = Path(a.probabilities), Path(a.out_dir)
    studies, probs = load_studies(prob_p)
    r = research_operating_point(studies, probs, a.report_rule)
    if r["validation_feasible"]:
        raise SystemExit("This run passes validation: use recalibrate_two_stage.py, not a research point.")
    out.mkdir(parents=True, exist_ok=True)
    thr = {"rule": a.report_rule, "gate": r["gate"], "finding": r["finding"]}
    (out / "thresholds.json").write_text(json.dumps(thr, indent=1, sort_keys=True), encoding="utf-8")
    ta = r["entry"]["test_aligned"]
    gng = {"overall": "FAIL", "status": "RESEARCH_OPERATING_POINT",
           "note": ("Validation FAILED (sensitivity short). Research use only; not for the locked test or any "
                    "clinical use. t = smallest grid t meeting both safety limits."),
           "report_rule": a.report_rule, "t": r["entry"]["t"],
           "cross_fitted": {"false_alarm_test_mix": ta["false_alarm_test_mix"],
                            "normal_bias_test_mix": ta["normal_bias_test_mix"],
                            "macro_sensitivity_10": ta["macro_sensitivity_10"],
                            "per_finding": ta["per_finding"]},
           "suppressed_classes": r["suppressed"], "n_studies": len(studies),
           "hashes": {"val_calib_probabilities_jsonl_sha256": sha256_file(prob_p).lower(),
                      "vision_core_pt_sha256": sha,
                      "thresholds_json_sha256": sha256_file(out / "thresholds.json").lower()}}
    (out / "go_no_go_calibrated.json").write_text(json.dumps(gng, indent=1), encoding="utf-8")
    print(json.dumps({k: gng[k] for k in ("status", "t", "cross_fitted")}, indent=1)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
