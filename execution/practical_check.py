"""
Practical check of a calibrated two-stage operating point, from saved val_calib probabilities.

Every study is scored with thresholds fitted on the OTHER patient fold (`calib-fold-v1`), exactly as in
calibration, so no study judges thresholds it helped set. Reports per finding: how often it is caught
(sensitivity), how often a listed finding is really there (precision, at val_calib prevalence), and how often it
is listed on a normal X-ray; plus per-source normal/abnormal rates. Report-only: it changes no decision.

    python -m execution.practical_check --probabilities val_calib_probabilities.jsonl --t 2.5 --out reliability.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from execution.calibrate_vision_core import (
    DECIDING_FINDINGS,
    FINDING_CLASSES,
    apply_suppression,
    assign_calib_fold,
    choose_suppressed_classes,
    compute_max_z_thresholds,
)
from execution.report_parents import TWO_STAGE_PARENT_RULE, TWO_STAGE_RULES
from execution.research_operating_point import load_studies
from execution.two_stage import fit_finding_thresholds, two_stage_labels


def out_of_fold_labels(studies, probs, t, report_rule=TWO_STAGE_PARENT_RULE, suppressed=()):
    parents = report_rule == TWO_STAGE_PARENT_RULE
    folds = np.array([assign_calib_fold(str(s["patient_key"])) for s in studies])
    normal = np.array([s["gt_is_normal"] for s in studies])
    out: list[list[str] | None] = [None] * len(studies)
    for fit_f, eval_f in (("A", "B"), ("B", "A")):
        fi, ei = np.where(folds == fit_f)[0], np.where(folds == eval_f)[0]
        ref = probs[fi][normal[fi]]
        gate = apply_suppression(compute_max_z_thresholds(ref, t), suppressed)
        finding = fit_finding_thresholds([studies[i] for i in fi], probs[fi], ref, gate)
        for i in ei:
            out[i] = two_stage_labels(probs[i], gate, finding, parents)
    return out


def _rate(k: int, n: int) -> float | None:
    return round(k / n, 3) if n else None


def practical_check(studies, labels) -> dict[str, Any]:
    per: dict[str, dict[str, Any]] = {}
    normals = [i for i, s in enumerate(studies) if s["gt_is_normal"]]
    for c in DECIDING_FINDINGS:
        pos = [i for i, s in enumerate(studies) if c in s["gt_findings"]]
        listed = [i for i in range(len(studies)) if c in labels[i]]
        tp = sum(1 for i in listed if c in studies[i]["gt_findings"])
        per[c] = {"positives": len(pos), "caught": sum(1 for i in pos if c in labels[i]),
                  "sensitivity": _rate(sum(1 for i in pos if c in labels[i]), len(pos)),
                  "listed": len(listed), "precision": _rate(tp, len(listed)),
                  "listed_on_normal_xrays": _rate(sum(1 for i in normals if c in labels[i]), len(normals))}
    by_src: dict[str, dict[str, int]] = defaultdict(lambda: {"normal": 0, "normal_flagged": 0,
                                                             "abnormal": 0, "abnormal_missed": 0})
    for s, lab in zip(studies, labels):
        d = by_src[s["source"]]
        if s["gt_is_normal"]:
            d["normal"] += 1
            d["normal_flagged"] += bool(lab)
        else:
            d["abnormal"] += 1
            d["abnormal_missed"] += not lab
    sources = {k: {**v, "false_alarm": _rate(v["normal_flagged"], v["normal"]),
                   "missed_abnormal": _rate(v["abnormal_missed"], v["abnormal"])} for k, v in sorted(by_src.items())}
    return {"n_studies": len(studies), "per_finding": per, "per_source": sources}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Out-of-fold practical check (report-only)")
    ap.add_argument("--probabilities", required=True)
    ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--report-rule", choices=TWO_STAGE_RULES, default=TWO_STAGE_PARENT_RULE)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    studies, probs = load_studies(Path(a.probabilities))
    labels = out_of_fold_labels(studies, probs, a.t, a.report_rule, choose_suppressed_classes(studies, 10))
    res = {"t": a.t, "report_rule": a.report_rule, "method": "patient 2-fold out-of-fold (calib-fold-v1)",
           "note": "val_calib prevalence (mostly abnormal CheXpert); precision would be lower where disease is rarer",
           **practical_check(studies, labels)}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
