"""
ChestXStudio-VLM: Head-to-Head Adapter Comparison
Path: execution/compare_adapters.py

Runs two LoRA adapters (image-only / pure-VLM mode) on the SAME unseen validation studies and
scores both with the SAME negation-aware keyword matcher, so free-text (v1) and rulebook (v2/v3)
outputs are judged identically.

Scoring per study (labels come from the dataset, never from either model):
  - TP / FN: ground-truth findings mentioned / missed (negated mentions do not count).
  - Hallucination (FP): a finding asserted for a class the source VERIFIES as absent
    (`label_scope`); classes the source never labelled are not counted either way, and
    findings related to a true finding (e.g. opacity vs consolidation) are not penalized.

The candidate "wins" only if its F1 is higher AND its hallucinated-study rate is not higher.

    python execution/compare_adapters.py --baseline ./chestxray_smolvlm_lora \
        --candidate ./chestxray_smolvlm_lora_v3_cpu --val-jsonl .tmp/rulebook_dataset_v3/val.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.analyze_xray import ChestXRayPipeline, _related_labels  # noqa: E402
from execution.benchmark_etiologies import matches_etiology  # noqa: E402
from execution.build_rulebook_dataset import (  # noqa: E402
    PATHOLOGY_ONTOLOGY,
    canonicalize_label,
    validate_rulebook_compliance,
    verified_absent_from_target,
    verified_negatives,
)


def mentioned_labels(report: str, candidates: set[str]) -> set[str]:
    """Canonical labels the report asserts (negation-aware keyword match, identical for every model)."""
    return {c for c in candidates if matches_etiology(report, c.lower())}


def score_study(report: str, row: dict[str, Any]) -> dict[str, Any]:
    gt = {c for c in (canonicalize_label(lbl) for lbl in row.get("labels") or []) if c}
    if row.get("label_scope") is not None:
        absent = verified_negatives({"findings": [{"label": c} for c in gt], "label_scope": row["label_scope"]})
    else:  # older JSONL: recover the verified absences from the supervised negatives of the target
        target = row["messages"][-1]["content"][0]["text"]
        absent = verified_absent_from_target(target, row.get("target_mask_spans")) - gt
    related_to_gt = set().union(*(_related_labels(c) for c in gt)) if gt else set()
    absent -= related_to_gt
    found = mentioned_labels(report, gt | absent)
    return {
        "tp": len(gt & found),
        "fn": len(gt - found),
        "fp": len(absent & found),
        "gt": sorted(gt),
        "hallucinated": sorted(absent & found),
        "missed": sorted(gt - found),
        "rulebook_ok": validate_rulebook_compliance(report)[0],
    }


def summarize(scores: list[dict[str, Any]]) -> dict[str, float]:
    tp = sum(s["tp"] for s in scores)
    fn = sum(s["fn"] for s in scores)
    fp = sum(s["fp"] for s in scores)
    n = max(1, len(scores))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    abn = [s for s in scores if s["gt"]]
    return {
        "studies": float(len(scores)),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0,
        "hallucinations_per_study": fp / n,
        "studies_with_hallucination": sum(1 for s in scores if s["fp"]) / n,
        "abnormal_studies_with_any_hit": (sum(1 for s in abn if s["tp"]) / len(abn)) if abn else 0.0,
        "rulebook_format_compliance": sum(s["rulebook_ok"] for s in scores) / n,
    }


def _load_rows(val_jsonl: str, max_studies: int) -> list[dict[str, Any]]:
    with open(val_jsonl, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r.get("mode") == "pure" and not r.get("non_diagnostic")]
    return rows[:max_studies] if max_studies > 0 else rows


def run_adapter(adapter: str, rows: list[dict[str, Any]], base_model: str) -> tuple[list[dict[str, Any]], list[str]]:
    pipe = ChestXRayPipeline(base_model_id=base_model, adapter_path=adapter, load_cad=False, load_vlm=True)
    if not pipe.use_lora:
        raise SystemExit(f"Adapter not found: {adapter}")
    scores, reports = [], []
    t0 = time.perf_counter()
    for i, row in enumerate(rows, start=1):
        report = pipe.analyze(row["image_path"], mode="pure_vlm")["vlm_raw_text"]
        reports.append(report)
        scores.append(score_study(report, row))
        if i % 10 == 0 or i == len(rows):
            print(f"  [{Path(adapter).name}] {i}/{len(rows)} studies ({time.perf_counter() - t0:.0f}s)", flush=True)
    del pipe
    gc.collect()
    return scores, reports


def candidate_wins(base: dict[str, float], cand: dict[str, float]) -> bool:
    return cand["f1"] > base["f1"] and cand["studies_with_hallucination"] <= base["studies_with_hallucination"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two adapters on the same unseen studies.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--val-jsonl", required=True)
    parser.add_argument("--base-model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--max-studies", type=int, default=80)
    parser.add_argument("--out", default="./.tmp/adapter_comparison.json")
    args = parser.parse_args()

    rows = _load_rows(args.val_jsonl, args.max_studies)
    if not rows:
        raise SystemExit("No pure-mode validation studies found.")
    print(f"[Compare] {len(rows)} unseen studies ({sum(1 for r in rows if r.get('labels'))} abnormal)", flush=True)

    results: dict[str, Any] = {"studies": [r["image_path"] for r in rows]}
    for role, adapter in (("baseline", args.baseline), ("candidate", args.candidate)):
        print(f"[Compare] Running {role}: {adapter}", flush=True)
        scores, reports = run_adapter(adapter, rows, args.base_model)
        results[role] = {"adapter": adapter, "summary": summarize(scores), "scores": scores, "reports": reports}

    base, cand = results["baseline"]["summary"], results["candidate"]["summary"]
    results["candidate_wins"] = candidate_wins(base, cand)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 72)
    print(f"{'metric':<32}{'baseline':>18}{'candidate':>18}")
    for key in base:
        print(f"{key:<32}{base[key]:>18.3f}{cand[key]:>18.3f}")
    print("=" * 72)
    print(f"CANDIDATE_WINS={results['candidate_wins']}  (needs higher F1 and no more hallucinating studies)")
    print(f"Full results: {args.out}")


if __name__ == "__main__":
    main()
