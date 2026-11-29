"""
Removes training/validation rows whose image was flagged as a duplicate candidate of a locked
test image (exact or perceptual match in `verify_locked_testset.py --check-duplicates` output).

The locked test set is never touched. Only `train.jsonl` and `val.jsonl` in the dataset folder
are rewritten; the originals are kept as `*.pre_dedup` and a record is written to
`dedup_removed.json`. Refuses to run twice, and fails if any flagged image is not found in the
dataset rows (which would mean the report and the dataset do not belong together).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

SPLIT_FILES = ("train.jsonl", "val.jsonl")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        rows.append(obj)
    return rows


def flagged_compare_paths(report: dict[str, Any]) -> set[str]:
    """All compare-side image paths from exact and perceptual duplicate candidates."""
    paths: set[str] = set()
    for key in ("exact_matches", "perceptual_matches"):
        entries = report.get(key)
        if entries is None:
            raise ValueError(f"Duplicate report is missing '{key}'")
        for pair in entries:
            p = pair.get("compare_image_path")
            if not isinstance(p, str) or not p:
                raise ValueError(f"Duplicate report entry without compare_image_path: {pair!r}")
            paths.add(p)
    return paths


def remove_flagged_rows(
    report_path: str | Path,
    data_dir: str | Path,
    expand_patient_sources: tuple[str, ...] = (),
) -> dict[str, Any]:
    """
    `expand_patient_sources` (Study 2, e.g. ("nih",)): for a flagged image from a source with real patient IDs,
    every row of that patient is removed too (other radiographs of a test patient are leakage as well).
    """
    report_p = Path(report_path)
    data_p = Path(data_dir)
    report = json.loads(report_p.read_text(encoding="utf-8"))
    flagged = flagged_compare_paths(report)

    for name in SPLIT_FILES:
        if (data_p / f"{name}.pre_dedup").exists():
            raise FileExistsError(f"{data_p / (name + '.pre_dedup')} exists; duplicates were already removed")
        if not (data_p / name).is_file():
            raise FileNotFoundError(f"Missing {data_p / name}")

    found: set[str] = set()
    all_rows = {name: _read_jsonl(data_p / name) for name in SPLIT_FILES}
    expand = tuple(x.lower() for x in expand_patient_sources)
    drop_patients: set[str] = set()
    for rows in all_rows.values():
        for r in rows:
            src = str(r.get("source", "")).lower()
            if str(r.get("image_path")) in flagged and any(k in src for k in expand) and r.get("patient_id"):
                drop_patients.add(str(r["patient_id"]))
    plan: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for name in SPLIT_FILES:
        rows = all_rows[name]
        keep = []
        for r in rows:
            img = str(r.get("image_path"))
            if img in flagged:
                found.add(img)
            elif str(r.get("patient_id")) in drop_patients:
                continue
            else:
                keep.append(r)
        plan[name] = (rows, keep)

    missing = sorted(flagged - found)
    if missing:
        raise ValueError(
            f"{len(missing)} flagged image(s) not found in train/val rows (report and dataset do not match), "
            f"e.g. {missing[:3]}"
        )

    summary: dict[str, Any] = {
        "report": str(report_p),
        "flagged_unique_images": len(flagged),
        "exact_match_count": int(report.get("exact_match_count", 0)),
        "perceptual_match_count": int(report.get("perceptual_match_count", 0)),
        "splits": {},
        "removed_image_paths": sorted(flagged),
        "removed_whole_patients": sorted(drop_patients),
    }
    for name in SPLIT_FILES:
        rows, keep = plan[name]
        src = data_p / name
        shutil.copy2(src, data_p / f"{name}.pre_dedup")
        tmp = data_p / f".{name}.dedup_tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
        tmp.replace(src)
        summary["splits"][name] = {"rows_before": len(rows), "rows_after": len(keep), "rows_removed": len(rows) - len(keep)}
    (data_p / "dedup_removed.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--report", required=True, help="test_duplicate_check.json from verify_locked_testset.py")
    ap.add_argument("--data-dir", required=True, help="Folder holding train.jsonl and val.jsonl")
    ap.add_argument("--expand-patient-source", action="append", default=[],
                    help="Also remove every row of a flagged patient for this source family (e.g. nih).")
    args = ap.parse_args(argv)
    summary = remove_flagged_rows(args.report, args.data_dir, tuple(args.expand_patient_source))
    print(f"[Dedup] Flagged unique images: {summary['flagged_unique_images']} (all found and removed); "
          f"whole patients removed: {len(summary['removed_whole_patients'])}")
    for name, st in summary["splits"].items():
        print(f"[Dedup] {name}: {st['rows_before']} -> {st['rows_after']} (removed {st['rows_removed']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
