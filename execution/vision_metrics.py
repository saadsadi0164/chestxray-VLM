"""
ChestXStudio-VLM: Vision Core Selection Metrics, Source Stratification, and Go/No-Go Reporting
Path: execution/vision_metrics.py
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import torch

from execution.build_rulebook_dataset import _record_patient_key
from execution.train_rulebook_vlm import (
    AUX_CLASS_TO_IDX,
    _labels_to_multihot,
    _sample_to_aux_mask,
)
from execution.vision_data import canonical_source, vision_aux_mask

PRIORITY_GROUPS: list[str] = [
    "Pneumothorax",
    "Effusion",
    "Consolidation",
    "Cardiomegaly",
    "Edema",
    "Nodule/Mass",
    "Atelectasis",
    "Fracture",
]
AUROC_GATE = 0.85
SENSITIVITY_GATE = 0.72
LOW_COUNT_MIN_PATIENTS = 20

_NODULE_IDX = AUX_CLASS_TO_IDX["Nodule"]
_MASS_IDX = AUX_CLASS_TO_IDX["Mass"]


class InsufficientDataError(ValueError):
    """Raised when a required priority group has zero positives or zero negatives."""


def _mann_whitney_pair_totals(
    y_true: Sequence[int | float],
    y_score: Sequence[float],
) -> tuple[int, int, int, int]:
    """
    Returns `(twice_U, total_pairs_2x, n_pos, n_neg)` using average ranks for ties.
    Twice-rank integer arithmetic keeps tie handling exact prior to final division.
    """
    if len(y_true) != len(y_score):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_score)={len(y_score)}")
    if not y_true:
        raise InsufficientDataError("INSUFFICIENT_DATA: empty input for AUROC")

    paired: list[tuple[float, int]] = []
    n_pos = 0
    n_neg = 0
    for yt, ys in zip(y_true, y_score):
        score_f = float(ys)
        if not math.isfinite(score_f):
            raise ValueError(f"Non-finite prediction score {ys!r} in AUROC computation")
        y_f = float(yt)
        if not math.isfinite(y_f):
            raise ValueError(f"Non-finite label {yt!r} in AUROC computation")
        label = 1 if y_f >= 0.5 else 0
        if label == 1:
            n_pos += 1
        else:
            n_neg += 1
        paired.append((score_f, label))

    if n_pos == 0 or n_neg == 0:
        raise InsufficientDataError(
            f"INSUFFICIENT_DATA: AUROC undefined with n_pos={n_pos}, n_neg={n_neg}"
        )

    paired.sort(key=lambda item: item[0])
    n = len(paired)
    sum_pos_double_ranks = 0
    i = 0
    while i < n:
        j = i + 1
        val = paired[i][0]
        while j < n and paired[j][0] == val:
            j += 1
        # 1-based positions are (i + 1) .. j; twice average rank is exact integer (i + 1 + j).
        double_avg_rank = (i + 1) + j
        pos_in_tie = sum(paired[k][1] for k in range(i, j))
        sum_pos_double_ranks += pos_in_tie * double_avg_rank
        i = j

    twice_u = sum_pos_double_ranks - n_pos * (n_pos + 1)
    twice_total = 2 * n_pos * n_neg
    return twice_u, twice_total, n_pos, n_neg


def mann_whitney_auroc(
    y_true: Sequence[int | float],
    y_score: Sequence[float],
) -> float:
    """Exact Mann-Whitney AUROC with average ranks for ties."""
    twice_u, twice_total, _, _ = _mann_whitney_pair_totals(y_true, y_score)
    return float(twice_u) / float(twice_total)


def _extract_group_observations(
    records: list[dict[str, Any]],
    probs: torch.Tensor | np.ndarray | None,
    group_name: str,
    include_siim: bool = False,
) -> tuple[list[int], list[float], list[str], list[str]]:
    """
    Applies Section 7 row filtering and `Nodule/Mass` rule for one group.
    If `probs` is None, scores are emitted as `0.0` (used for pre-model count checks).
    """
    probs_np: np.ndarray | None = None
    if probs is not None:
        probs_t = probs.detach().float().cpu() if isinstance(probs, torch.Tensor) else np.asarray(probs, dtype=np.float32)
        probs_np = probs_t.numpy() if isinstance(probs_t, torch.Tensor) else probs_t
        if probs_np.shape[0] != len(records):
            raise ValueError(f"probs rows ({probs_np.shape[0]}) != len(records) ({len(records)})")

    is_composite = group_name == "Nodule/Mass"
    single_idx = -1 if is_composite else AUX_CLASS_TO_IDX[group_name]

    y_list: list[int] = []
    score_list: list[float] = []
    pkey_list: list[str] = []
    source_list: list[str] = []

    for idx, rec in enumerate(records):
        src = canonical_source(rec.get("source"))
        if not include_siim and src == "SIIM":
            continue

        labels = list(rec.get("labels", []))
        targets = _labels_to_multihot(labels)
        mask = vision_aux_mask(rec)
        pkey = _record_patient_key(rec, idx)

        if is_composite:
            m_n = mask[_NODULE_IDX].item() > 0.5
            m_m = mask[_MASS_IDX].item() > 0.5
            t_n = targets[_NODULE_IDX].item() > 0.5
            t_m = targets[_MASS_IDX].item() > 0.5

            if (m_n and t_n) or (m_m and t_m):
                label = 1
            elif m_n and m_m and (not t_n) and (not t_m):
                label = 0
            else:
                continue

            score = float(max(probs_np[idx, _NODULE_IDX], probs_np[idx, _MASS_IDX])) if probs_np is not None else 0.0
        else:
            if mask[single_idx].item() <= 0.5:
                continue
            label = 1 if targets[single_idx].item() > 0.5 else 0
            score = float(probs_np[idx, single_idx]) if probs_np is not None else 0.0

        y_list.append(label)
        score_list.append(score)
        pkey_list.append(pkey)
        source_list.append(src)

    return y_list, score_list, pkey_list, source_list


def _count_pos_neg_patients(
    y_list: Sequence[int],
    pkey_list: Sequence[str],
) -> tuple[int, int, int, int]:
    pos_rows = 0
    neg_rows = 0
    pos_pats: set[str] = set()
    neg_pats: set[str] = set()
    for y, pkey in zip(y_list, pkey_list):
        if y == 1:
            pos_rows += 1
            pos_pats.add(pkey)
        else:
            neg_rows += 1
            neg_pats.add(pkey)
    return pos_rows, neg_rows, len(pos_pats), len(neg_pats)


def check_val_group_counts(
    val_select_records: list[dict[str, Any]],
    val_calib_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Pre-model count check on non-SIIM `val_select` AND `val_calib`.
    Aborts with `InsufficientDataError` (`INSUFFICIENT_DATA`) if any priority group
    has zero positives or zero negatives in either half. Marks any group with fewer
    than `LOW_COUNT_MIN_PATIENTS` (20) positive or negative patients in either half
    as `LOW_COUNT`.
    """
    groups_summary: dict[str, Any] = {}
    low_count_groups: list[str] = []

    for group_name in PRIORITY_GROUPS:
        sel_y, _, sel_p, _ = _extract_group_observations(
            val_select_records, None, group_name, include_siim=False
        )
        cal_y, _, cal_p, _ = _extract_group_observations(
            val_calib_records, None, group_name, include_siim=False
        )
        sel_pr, sel_nr, sel_pp, sel_np = _count_pos_neg_patients(sel_y, sel_p)
        cal_pr, cal_nr, cal_pp, cal_np = _count_pos_neg_patients(cal_y, cal_p)

        if sel_pr == 0 or sel_nr == 0 or cal_pr == 0 or cal_nr == 0:
            raise InsufficientDataError(
                f"INSUFFICIENT_DATA: priority group {group_name!r} has missing positives or negatives "
                f"(val_select pos={sel_pr}/neg={sel_nr}, val_calib pos={cal_pr}/neg={cal_nr})"
            )

        is_low = (
            sel_pp < LOW_COUNT_MIN_PATIENTS
            or sel_np < LOW_COUNT_MIN_PATIENTS
            or cal_pp < LOW_COUNT_MIN_PATIENTS
            or cal_np < LOW_COUNT_MIN_PATIENTS
        )
        if is_low:
            low_count_groups.append(group_name)

        groups_summary[group_name] = {
            "low_count": bool(is_low),
            "status": "LOW_COUNT" if is_low else "OK",
            "val_select": {
                "pos_rows": sel_pr,
                "neg_rows": sel_nr,
                "pos_patients": sel_pp,
                "neg_patients": sel_np,
            },
            "val_calib": {
                "pos_rows": cal_pr,
                "neg_rows": cal_nr,
                "pos_patients": cal_pp,
                "neg_patients": cal_np,
            },
        }

    return {
        "any_low_count": bool(low_count_groups),
        "low_count_flag": "LOW_COUNT" if low_count_groups else "OK",
        "low_count_groups": low_count_groups,
        "groups": groups_summary,
    }


def _safe_group_auroc(
    y_list: Sequence[int],
    score_list: Sequence[float],
    required: bool,
    context: str,
) -> float | None:
    if not y_list or sum(y_list) == 0 or sum(y_list) == len(y_list):
        if required:
            raise InsufficientDataError(f"INSUFFICIENT_DATA ({context}): pos={sum(y_list)}, total={len(y_list)}")
        return None
    return mann_whitney_auroc(y_list, score_list)


def _compute_source_stratified_group_auroc(
    y_list: Sequence[int],
    score_list: Sequence[float],
    source_list: Sequence[str],
) -> float | None:
    """Pairs only within each source, then pools concordant and total pairs over sources."""
    by_src_y: dict[str, list[int]] = defaultdict(list)
    by_src_s: dict[str, list[float]] = defaultdict(list)
    for y, s, src in zip(y_list, score_list, source_list):
        by_src_y[src].append(y)
        by_src_s[src].append(s)

    total_twice_u = 0
    total_pairs_2x = 0
    for src in sorted(by_src_y):
        ys = by_src_y[src]
        ss = by_src_s[src]
        n_pos = sum(ys)
        n_neg = len(ys) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        twice_u, twice_tot, _, _ = _mann_whitney_pair_totals(ys, ss)
        total_twice_u += twice_u
        total_pairs_2x += twice_tot

    if total_pairs_2x == 0:
        return None
    return float(total_twice_u) / float(total_pairs_2x)


def evaluate_val_select(
    val_select_records: list[dict[str, Any]],
    raw_logits: torch.Tensor,
    group_counts: dict[str, Any] | None = None,
    allow_incomplete_slice: bool = False,
    selection_metric: str = "pooled",
) -> dict[str, Any]:
    """
    `selection_metric`: "pooled" (default; mean of pooled group AUROCs) or "source_stratified" (mean of
    group AUROCs that pair positives and negatives only within the same source, so a model cannot score
    by telling sources apart). The pooled per-group AUROCs are always computed and reported.

    Computes Section 7 selection metrics (raw fused sigmoid, excluding SIIM) and
    diagnostic metrics (`auroc_with_siim`, `per_source`, `source_stratified_auroc`,
    `member_aurocs` for Nodule and Mass). Aborts with ValueError if logits are non-finite.
    """
    if not isinstance(raw_logits, torch.Tensor):
        raw_logits = torch.as_tensor(raw_logits, dtype=torch.float32)
    logits_f = raw_logits.detach().float().cpu()
    if logits_f.ndim != 2 or logits_f.shape[0] != len(val_select_records):
        raise ValueError(
            f"Expected logits shape [{len(val_select_records)}, C], got {tuple(logits_f.shape)}"
        )
    if not bool(torch.isfinite(logits_f).all()):
        raise ValueError("NON_FINITE_VAL_LOGITS: validation logits contain NaN or Inf")

    probs = torch.sigmoid(logits_f)
    counts_groups = (group_counts or {}).get("groups", {})

    selection_groups: dict[str, Any] = {}
    sel_aurocs: list[float] = []
    strat_groups: dict[str, float | None] = {}
    strat_defined: list[float] = []
    low_count_groups: list[str] = []

    for group_name in PRIORITY_GROUPS:
        y_list, score_list, pkey_list, source_list = _extract_group_observations(
            val_select_records, probs, group_name, include_siim=False
        )
        pr, nr, pp, np_ = _count_pos_neg_patients(y_list, pkey_list)
        auroc_val = _safe_group_auroc(
            y_list,
            score_list,
            required=not allow_incomplete_slice,
            context=f"val_select group {group_name}",
        )
        if auroc_val is not None:
            sel_aurocs.append(auroc_val)

        if group_name in counts_groups:
            is_low = bool(counts_groups[group_name]["low_count"])
        else:
            is_low = pp < LOW_COUNT_MIN_PATIENTS or np_ < LOW_COUNT_MIN_PATIENTS
        if is_low:
            low_count_groups.append(group_name)

        selection_groups[group_name] = {
            "auroc": auroc_val,
            "pos_rows": pr,
            "neg_rows": nr,
            "pos_patients": pp,
            "neg_patients": np_,
            "low_count": is_low,
            "status": "LOW_COUNT" if is_low else "OK",
        }

        strat_val = _compute_source_stratified_group_auroc(y_list, score_list, source_list)
        strat_groups[group_name] = strat_val
        if strat_val is not None:
            strat_defined.append(strat_val)

    pooled_score = float(sum(sel_aurocs) / len(sel_aurocs)) if sel_aurocs else None
    stratified_score = float(sum(strat_defined) / len(strat_defined)) if strat_defined else None
    if selection_metric == "pooled":
        selection_score = pooled_score
    elif selection_metric == "source_stratified":
        selection_score = stratified_score
    else:
        raise ValueError(f"Unknown selection_metric {selection_metric!r}")

    # Diagnostic only: AUROC with SIIM included (never used for selection).
    siim_inc_groups: dict[str, Any] = {}
    siim_inc_vals: list[float] = []
    for group_name in PRIORITY_GROUPS:
        y_i, s_i, p_i, _ = _extract_group_observations(
            val_select_records, probs, group_name, include_siim=True
        )
        pr_i, nr_i, pp_i, np_i = _count_pos_neg_patients(y_i, p_i)
        auc_i = _safe_group_auroc(y_i, s_i, required=False, context=f"with_siim {group_name}")
        if auc_i is not None:
            siim_inc_vals.append(auc_i)
        siim_inc_groups[group_name] = {
            "auroc": auc_i,
            "pos_rows": pr_i,
            "neg_rows": nr_i,
            "pos_patients": pp_i,
            "neg_patients": np_i,
        }

    # Diagnostic only: per-source group AUROCs.
    present_sources = sorted({canonical_source(r.get("source")) for r in val_select_records})
    per_source: dict[str, Any] = {}
    probs_np = probs.numpy()
    for src in present_sources:
        src_indices = [i for i, r in enumerate(val_select_records) if canonical_source(r.get("source")) == src]
        src_recs = [val_select_records[i] for i in src_indices]
        src_probs = probs_np[src_indices]
        src_groups_out: dict[str, Any] = {}
        src_vals: list[float] = []
        for group_name in PRIORITY_GROUPS:
            y_s, sc_s, p_s, _ = _extract_group_observations(
                src_recs, src_probs, group_name, include_siim=True
            )
            pr_s, nr_s, pp_s, np_s = _count_pos_neg_patients(y_s, p_s)
            auc_s = _safe_group_auroc(y_s, sc_s, required=False, context=f"per_source {src} {group_name}")
            if auc_s is not None:
                src_vals.append(auc_s)
            src_groups_out[group_name] = {
                "auroc": auc_s,
                "pos_rows": pr_s,
                "neg_rows": nr_s,
                "pos_patients": pp_s,
                "neg_patients": np_s,
            }
        per_source[src] = {
            "rows": len(src_recs),
            "mean_auroc": float(sum(src_vals) / len(src_vals)) if src_vals else None,
            "groups": src_groups_out,
        }

    # Diagnostic only: individual member AUROCs for Nodule and Mass (excluding SIIM).
    member_aurocs: dict[str, Any] = {}
    for cls_name in ("Nodule", "Mass"):
        y_m, sc_m, p_m, _ = _extract_group_observations(
            val_select_records, probs, cls_name, include_siim=False
        )
        pr_m, nr_m, pp_m, np_m = _count_pos_neg_patients(y_m, p_m)
        member_aurocs[cls_name] = {
            "auroc": _safe_group_auroc(y_m, sc_m, required=False, context=f"member {cls_name}"),
            "pos_rows": pr_m,
            "neg_rows": nr_m,
            "pos_patients": pp_m,
            "neg_patients": np_m,
        }

    return {
        "selection_score": selection_score,
        "selection_metric": selection_metric,
        "pooled_mean_auroc": pooled_score,
        "selection_groups_used": len(strat_defined) if selection_metric == "source_stratified" else len(sel_aurocs),
        "low_count": bool(low_count_groups),
        "low_count_flag": "LOW_COUNT" if low_count_groups else "OK",
        "low_count_groups": low_count_groups,
        "groups": selection_groups,
        "auroc_with_siim": {
            "mean_auroc": float(sum(siim_inc_vals) / len(siim_inc_vals)) if siim_inc_vals else None,
            "groups": siim_inc_groups,
            "diagnostic_only": True,
        },
        "per_source": per_source,
        "source_stratified_auroc": {
            "mean_auroc": float(sum(strat_defined) / len(strat_defined)) if strat_defined else None,
            "groups": strat_groups,
            "diagnostic_only": True,
        },
        "member_aurocs": member_aurocs,
    }


def compute_patient_bootstrap_ci(
    y_true: Sequence[int],
    y_score: Sequence[float],
    patient_keys: Sequence[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Patient-clustered bootstrap 95% confidence interval (`n_resamples=1000`, fixed seed).
    Replicates with zero positives or zero negatives are skipped gracefully.
    """
    if not (len(y_true) == len(y_score) == len(patient_keys)):
        raise ValueError("Mismatched lengths for bootstrap inputs")

    by_patient: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for y, s, p in zip(y_true, y_score, patient_keys):
        by_patient[str(p)].append((1 if int(y) >= 1 else 0, float(s)))

    pat_ids = sorted(by_patient)
    if not pat_ids:
        return {
            "ci_low": None,
            "ci_high": None,
            "mean": None,
            "n_resamples": int(n_resamples),
            "n_valid_resamples": 0,
            "seed": int(seed),
            "counts_selection_optimism": False,
            "note": "Patient bootstrap on val_select; does not account for epoch-selection optimism.",
        }

    rng = np.random.default_rng(int(seed))
    n_pats = len(pat_ids)
    boot_vals: list[float] = []
    for _ in range(int(n_resamples)):
        sampled_indices = rng.integers(0, n_pats, size=n_pats)
        ys: list[int] = []
        ss: list[float] = []
        for idx in sampled_indices:
            for y_i, s_i in by_patient[pat_ids[int(idx)]]:
                ys.append(y_i)
                ss.append(s_i)
        n_pos = sum(ys)
        if n_pos == 0 or n_pos == len(ys):
            continue
        boot_vals.append(mann_whitney_auroc(ys, ss))

    if not boot_vals:
        return {
            "ci_low": None,
            "ci_high": None,
            "mean": None,
            "n_resamples": int(n_resamples),
            "n_valid_resamples": 0,
            "seed": int(seed),
            "counts_selection_optimism": False,
            "note": "Patient bootstrap on val_select; does not account for epoch-selection optimism.",
        }

    arr = np.asarray(boot_vals, dtype=np.float64)
    return {
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "mean": float(np.mean(arr)),
        "n_resamples": int(n_resamples),
        "n_valid_resamples": len(boot_vals),
        "seed": int(seed),
        "counts_selection_optimism": False,
        "note": "Patient bootstrap on val_select; does not account for epoch-selection optimism.",
    }


def build_go_no_go_report(
    val_select_records: list[dict[str, Any]],
    best_raw_logits: torch.Tensor,
    best_eval: dict[str, Any],
    epoch_scores: list[dict[str, Any]],
    selected_epoch: int,
    vision_core_sha256: str,
    input_hashes: dict[str, Any],
    split_hashes: dict[str, Any],
    bootstrap_seed: int = 42,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """
    Produces `go_no_go.json` payload. Never emits PASS; AUROC gate is either FAIL
    (< 0.85) or PROVISIONAL_SELECTION_SPLIT, sensitivity gate is PENDING_TASK4,
    and overall is FAIL or PENDING.
    """
    best_score = float(best_eval["selection_score"])
    any_low_count = bool(best_eval["low_count"])
    low_count_groups = list(best_eval["low_count_groups"])
    auroc_failed = best_score < AUROC_GATE

    probs = torch.sigmoid(best_raw_logits.detach().float().cpu())
    groups_report: dict[str, Any] = {}
    for g_idx, group_name in enumerate(PRIORITY_GROUPS):
        g_stats = best_eval["groups"][group_name]
        y_g, s_g, p_g, _ = _extract_group_observations(
            val_select_records, probs, group_name, include_siim=False
        )
        ci = compute_patient_bootstrap_ci(
            y_g,
            s_g,
            p_g,
            n_resamples=n_bootstrap,
            seed=int(bootstrap_seed) + g_idx,
        )
        groups_report[group_name] = {
            "auroc": g_stats["auroc"],
            "pos_patients": g_stats["pos_patients"],
            "neg_patients": g_stats["neg_patients"],
            "pos_rows": g_stats["pos_rows"],
            "neg_rows": g_stats["neg_rows"],
            "low_count": g_stats["low_count"],
            "status": g_stats["status"],
            "patient_bootstrap_95_ci": ci,
        }

    return {
        "low_count": any_low_count,
        "low_count_flag": "LOW_COUNT" if any_low_count else "OK",
        "low_count_groups": low_count_groups,
        "auroc_gate": {
            "threshold": AUROC_GATE,
            "value": best_score,
            "split": "val_select",
            "status": "FAIL" if auroc_failed else "PROVISIONAL_SELECTION_SPLIT",
            "low_count": any_low_count,
            "low_count_flag": "LOW_COUNT" if any_low_count else "OK",
            "low_count_groups": low_count_groups,
            "note": (
                "Optimistic because val_select chose the best epoch; "
                "PROVISIONAL_SELECTION_SPLIT is not a passing gate."
            ),
        },
        "sensitivity_gate": {
            "threshold": SENSITIVITY_GATE,
            "value": None,
            "status": "PENDING_TASK4",
            "note": "Requires operating thresholds calibrated in Task 4 on val_calib.",
        },
        "overall": "FAIL" if auroc_failed else "PENDING",
        "groups": groups_report,
        "epoch_scores": epoch_scores,
        "selected_epoch": int(selected_epoch),
        "vision_core_sha256": vision_core_sha256,
        "input_hashes": input_hashes,
        "split_hashes": split_hashes,
        "task4_validation_requirement": (
            "Task 4 must re-score the frozen vision_core.pt checkpoint once on val_calib; "
            "the overall gate can only pass if both val_select and val_calib meet threshold 0.85."
        ),
    }
