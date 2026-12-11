"""
Study 3 Amendment A: two-stage reporting (rule `two_stage_f1_v1`).

Stage 1 (is the study abnormal?): unchanged `study_max_z_crossfit_v1` gate thresholds
`gate[c] = sigmoid(mu_c + t * sd_c)` from normal reference studies; a study is abnormal iff any class
probability reaches its gate threshold.
Stage 2 (which findings?): only for abnormal studies, each class c is listed iff p_c >= `finding[c]`, where
`finding[c]` is the threshold that maximises that class's F1 among the abnormal-flagged fitting studies
(z grid -2.0..4.0 step 0.25 on the same normal reference; ties -> the higher threshold). Classes with fewer than
MIN_FINDING_POSITIVES positives among flagged fitting studies keep finding[c] = gate[c]. If a flagged study
lists nothing, the classes that crossed their gate thresholds are listed. Suppressed classes are null in both.

This is how per-finding thresholds are normally set in chest X-ray systems (one balanced operating point per
finding) rather than a single cut-off shared by all findings. It is not "list everything": the F1 criterion
keeps listed-finding precision at the single-threshold level (Study 2 replay: 0.54 vs 0.54).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from execution import benchmark_baseline
from execution.calibrate_vision_core import (
    FINDING_CLASSES,
    DECIDING_FINDINGS,
    _test_aligned_reasons,
    apply_suppression,
    assign_calib_fold,
    build_t_grid,
    compute_max_z_thresholds,
    test_aligned_metrics,
)
from execution.report_writer import write_report

from execution.report_parents import (  # noqa: E402  (Study 4 Rule 1, shared with inference)
    TWO_STAGE_PARENT_RULE,
    TWO_STAGE_RULE,
    TWO_STAGE_RULES,
    add_report_parents,
)
Z_GRID = tuple(round(-2.0 + 0.25 * i, 2) for i in range(25))  # -2.0 .. 4.0
MIN_FINDING_POSITIVES = 5


def two_stage_labels(probs_row: Sequence[float], gate: dict[str, float | None],
                     finding: dict[str, float | None], parents: bool = False) -> list[str]:
    """Labels a two-stage report lists for one study (empty list = normal study)."""
    p = {cls: float(probs_row[i]) for i, cls in enumerate(FINDING_CLASSES)}
    crossed = [c for c in FINDING_CLASSES if gate[c] is not None and p[c] >= gate[c]]
    if not crossed:
        return []
    listed = [c for c in FINDING_CLASSES if finding[c] is not None and p[c] >= finding[c]] or crossed
    return add_report_parents(listed, gate) if parents else listed


def score_two_stage(studies: Sequence[dict[str, Any]], probs: np.ndarray, gate: dict[str, float | None],
                    finding: dict[str, float | None], parents: bool = False) -> list[dict[str, Any]]:
    """Template reports (write_report, zone=None) scored with the locked-test scorer, as in calibration."""
    out = []
    for i, st in enumerate(studies):
        findings = [{"label": c, "zone": None} for c in two_stage_labels(probs[i], gate, finding, parents)]
        out.append(benchmark_baseline._score_record(st, write_report(findings), 0.0))
    return out


def _scored(st: dict[str, Any], c: str, exclude_uncertain: bool) -> bool:
    """Study 5 scoring fix: with `exclude_uncertain`, a study whose label for `c` is uncertain (CheXpert "1",
    incl. U-One classes in validation) is left out of that class's precision/threshold counts instead of
    counting as a certain negative. Positives are never uncertain, so sensitivity is unaffected."""
    return not (exclude_uncertain and c in st.get("gt_uncertain", ()))


def fit_finding_thresholds(studies: Sequence[dict[str, Any]], probs: np.ndarray, ref_probs: np.ndarray,
                           gate: dict[str, float | None], exclude_uncertain: bool = False) -> dict[str, float | None]:
    """Per-class F1-optimal listing thresholds among gate-flagged studies (see module docstring)."""
    gate_arr = np.array([np.inf if gate[c] is None else gate[c] for c in FINDING_CLASSES])
    flagged = (probs >= gate_arr[None, :]).any(axis=1)
    fp_probs = probs[flagged]
    fl_studies = [st for st, f in zip(studies, flagged) if f]
    z_thr = {g: compute_max_z_thresholds(ref_probs, g) for g in Z_GRID}
    out: dict[str, float | None] = {}
    for j, c in enumerate(FINDING_CLASSES):
        if gate[c] is None:
            out[c] = None
            continue
        y = np.array([c in st["gt_findings"] for st in fl_studies], dtype=bool)
        keep = np.array([_scored(st, c, exclude_uncertain) for st in fl_studies], dtype=bool)
        y = y[keep]
        if int(y.sum()) < MIN_FINDING_POSITIVES:
            out[c] = gate[c]
            continue
        best = (-1.0, -np.inf, gate[c])
        for g in Z_GRID:
            thr = z_thr[g][c]
            pred = fp_probs[keep, j] >= thr
            tp = int((pred & y).sum())
            fp = int((pred & ~y).sum())
            fn = int((~pred & y).sum())
            f1 = (2 * tp / (2 * tp + fp + fn)) if tp else 0.0
            if (f1, thr) > best[:2]:
                best = (f1, thr, thr)
        out[c] = float(best[2])
    return out


def _listing_stats(scored: Sequence[dict[str, Any]], studies: Sequence[dict[str, Any]],
                   exclude_uncertain: bool = False) -> dict[str, Any]:
    """Report-only: how often a listed finding is really there (in abnormal studies), overall and per finding."""
    listed, tp, n = 0, 0, []
    per: dict[str, list[int]] = {c: [0, 0] for c in DECIDING_FINDINGS}
    for rec, st in zip(scored, studies):
        if st["gt_is_normal"] or not rec["pred_findings"]:
            continue
        n.append(len(rec["pred_findings"]))
        for c in set(rec["pred_findings"]) & set(DECIDING_FINDINGS):
            if not _scored(st, c, exclude_uncertain):
                continue
            hit = int(c in st["gt_findings"])
            listed += 1
            tp += hit
            per[c][0] += hit
            per[c][1] += 1
    return {"precision_listed_deciding_findings": (tp / listed) if listed else None,
            "precision_per_finding": {c: (round(h / k, 4) if k else None) for c, (h, k) in per.items()},
            "mean_findings_listed_per_flagged_abnormal_study": (float(np.mean(n)) if n else None)}


def select_two_stage_crossfit(studies: Sequence[dict[str, Any]], probs: np.ndarray,
                              suppressed: Sequence[str] = (), t_grid: Sequence[float] | None = None,
                              report_rule: str = TWO_STAGE_RULE, exclude_uncertain: bool = False) -> dict[str, Any]:
    """
    Patient 2-fold cross-fitting (`calib-fold-v1`): for each t, gate and listing thresholds are fitted on one
    fold (listing thresholds nested inside the fold) and the other fold is scored; the out-of-fold reports are
    judged with the Study 3 test-aligned gate. Chosen t = feasible t with the highest 10-finding macro
    (ties -> larger t); final thresholds refitted on all studies.
    """
    if report_rule not in TWO_STAGE_RULES:
        raise ValueError(f"Unknown report rule {report_rule!r}")
    parents = report_rule == TWO_STAGE_PARENT_RULE
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape != (len(studies), len(FINDING_CLASSES)):
        raise ValueError(f"probs shape {probs.shape} != ({len(studies)}, {len(FINDING_CLASSES)})")
    folds = np.array([assign_calib_fold(str(st["patient_key"])) for st in studies])
    normal = np.array([bool(st["gt_is_normal"]) for st in studies])
    grid = [float(t) for t in (build_t_grid() if t_grid is None else t_grid)]
    entries = []
    for t in grid:
        oof: list[dict[str, Any] | None] = [None] * len(studies)
        for fit_f, eval_f in (("A", "B"), ("B", "A")):
            fit_idx = np.where(folds == fit_f)[0]
            ev_idx = np.where(folds == eval_f)[0]
            ref = probs[fit_idx][normal[fit_idx]]
            if len(ref) < 2 or len(ev_idx) == 0:
                raise ValueError(f"Fold {fit_f} has too few normal studies or fold {eval_f} is empty")
            gate = apply_suppression(compute_max_z_thresholds(ref, t), suppressed)
            finding = fit_finding_thresholds([studies[i] for i in fit_idx], probs[fit_idx], ref, gate,
                                             exclude_uncertain=exclude_uncertain)
            for i, rec in zip(ev_idx, score_two_stage([studies[i] for i in ev_idx], probs[ev_idx], gate, finding, parents)):
                oof[i] = rec
        ta = test_aligned_metrics(oof, studies)
        reasons = _test_aligned_reasons(ta)
        entries.append({"t": t, "test_aligned": ta, "listing": _listing_stats(oof, studies, exclude_uncertain),
                        "feasible": not reasons, "infeasibility_reasons": reasons})
    feasible = [e for e in entries if e["feasible"]]
    res: dict[str, Any] = {"report_rule": report_rule, "gate_rule": "test_aligned_v1",
                           "exclude_uncertain": bool(exclude_uncertain),
                           "suppressed_classes": sorted(suppressed), "grid": entries,
                           "feasible": bool(feasible)}
    if not feasible:
        res.update({"status": "NO_FEASIBLE_OPERATING_POINT", "chosen_t": None, "chosen_entry": None,
                    "gate_thresholds": None, "finding_thresholds": None})
        return res
    best = max(feasible, key=lambda e: (e["test_aligned"]["macro_sensitivity_10"], e["t"]))
    ref_all = probs[normal]
    gate = apply_suppression(compute_max_z_thresholds(ref_all, best["t"]), suppressed)
    finding = fit_finding_thresholds(list(studies), probs, ref_all, gate, exclude_uncertain=exclude_uncertain)
    res.update({"status": "OK", "chosen_t": best["t"], "chosen_entry": best,
                "gate_thresholds": gate, "finding_thresholds": finding})
    return res
