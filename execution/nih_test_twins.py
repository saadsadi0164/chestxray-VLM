"""
Study 2: finds NIH ChestX-ray14 patients with an image (near-)identical to any locked-test image, BEFORE the
training set is built, and writes an extended patient exclusion list.

Why: SIIM and ChestX-Det images are NIH ChestX-ray14 radiographs. The later duplicate check catches a locked-test
image's twin only if that very image was sampled for training; other radiographs of the same patient would slip
through. Excluding the whole NIH patient up front removes both, and the sampler then fills its quotas from others.

Uses the same normalized perceptual hash and the same threshold (Hamming distance <= 6) as the duplicate check in
`verify_locked_testset.py`. Only official train_val_list images are scanned: NIH's official split is patient-wise
and test_list images are never used for training. Never modifies the locked test set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.build_rulebook_dataset import find_nih_release, load_excluded_patient_ids  # noqa: E402
from execution.verify_locked_testset import (  # noqa: E402
    _hamming_distance,
    _load_jsonl_rows,
    _resolve_manifest_images,
    compute_normalized_image_hashes,
)

MAX_UNREADABLE_FRACTION = 0.01


def _family(source: str) -> str:
    from execution.build_rulebook_dataset import _source_family

    return _source_family(source)


def parse_source_thresholds(items: list[str] | None) -> dict[str, int | None]:
    """
    "chestx-det=2", "siim=6", "chexpert=none" -> {family: threshold or None (= never a twin source)}.
    Thresholds must be even: the 64-bit pHash always has exactly 32 bits set, so distances are even.
    """
    out: dict[str, int | None] = {}
    for item in items or []:
        fam, sep, val = item.partition("=")
        if not sep or not fam.strip():
            raise ValueError(f"Bad --source-threshold {item!r}; use FAMILY=N or FAMILY=none")
        fam = _family(fam.strip())
        if fam == "other":
            raise ValueError(f"Unknown source family in {item!r}")
        v = val.strip().lower()
        if v == "none":
            out[fam] = None
        else:
            n = int(v)
            if n < 0 or n % 2:
                raise ValueError(f"pHash thresholds must be even and >= 0, got {n} in {item!r}")
            out[fam] = n
    return out


def _hash_one(path: str) -> tuple[str, int | None, str | None]:
    try:
        h = compute_normalized_image_hashes(path)
        return path, int(h["phash"]), str(h["exact_sha256"])
    except Exception:  # noqa: BLE001 - unreadable files are counted, and too many fail the stage
        return path, None, None


def _locked_test_hashes(manifest: str | Path, images_dir: str | Path) -> list[dict[str, Any]]:
    rows = _load_jsonl_rows(Path(manifest), "test manifest")
    test_map = _resolve_manifest_images(rows, Path(images_dir))
    out = []
    for row in rows:
        name = Path(str(row["image_path"])).name
        h = compute_normalized_image_hashes(test_map[name])
        src = str(row.get("source") or "")
        out.append({"study_id": str(row.get("study_id")), "image": name, "phash": int(h["phash"]),
                    "exact": str(h["exact_sha256"]), "source": src, "family": _family(src)})
    return out


def find_nih_test_twins(
    nih_root: str | Path,
    manifest: str | Path,
    images_dir: str | Path,
    phash_threshold: int = 6,
    workers: int | None = None,
    source_thresholds: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    """
    Every match within `phash_threshold` is reported. A matched NIH patient is EXCLUDED only if the distance is
    within the threshold for that test image's source family (`source_thresholds`; families not listed use
    `phash_threshold`; None = that test source cannot share radiographs with NIH, e.g. CheXpert/PadChest).
    """
    if phash_threshold % 2:
        raise ValueError(f"phash_threshold must be even (pHash distances are even), got {phash_threshold}")
    source_thresholds = dict(source_thresholds or {})
    for fam, t in source_thresholds.items():
        if t is not None and t > phash_threshold:
            raise ValueError(f"source threshold {fam}={t} exceeds the scan threshold {phash_threshold}")
    rel = find_nih_release(nih_root)
    with open(rel["csv"], newline="", encoding="utf-8") as fh:
        pid_of = {str(r["Image Index"]).strip(): str(r["Patient ID"]).strip() for r in csv.DictReader(fh)}
    train_val = {ln.strip() for ln in Path(rel["train_val_list"]).read_text(encoding="utf-8").splitlines()
                 if ln.strip()}
    names = sorted(n for n in rel["images"] if n in train_val)
    if not names:
        raise ValueError("No NIH train_val_list image was found on disk")
    tests = _locked_test_hashes(manifest, images_dir)
    paths = [str(rel["images"][n]) for n in names]

    workers = max(1, int(workers or os.cpu_count() or 1))
    matches: list[dict[str, Any]] = []
    unreadable: list[str] = []
    unmapped: list[str] = []
    done = 0
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        results = pool.map(_hash_one, paths, chunksize=64) if pool else map(_hash_one, paths)
        for path, ph, ex in results:
            done += 1
            if done % 10000 == 0:
                print(f"  [NIH twins] hashed {done}/{len(paths)}", flush=True)
            if ph is None:
                unreadable.append(path)
                continue
            for t in tests:
                d = _hamming_distance(ph, t["phash"])
                exact = ex == t["exact"]
                if d <= phash_threshold or exact:
                    name = Path(path).name
                    pid = pid_of.get(name)
                    if not pid:
                        unmapped.append(name)
                        continue
                    limit = source_thresholds.get(t["family"], phash_threshold)
                    excluding = exact or (limit is not None and d <= limit)
                    matches.append({"nih_image": name, "nih_patient": f"nih_{pid}", "test_study_id": t["study_id"],
                                    "test_source": t["source"], "test_image": t["image"], "distance": d,
                                    "exact": exact, "excluding": bool(excluding)})
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    if unmapped:
        raise ValueError(f"{len(unmapped)} matched NIH image(s) have no Patient ID in the CSV, e.g. {unmapped[:3]}")
    excl = [m for m in matches if m["excluding"]]
    return {
        "phash_threshold": int(phash_threshold),
        "source_thresholds": {k: v for k, v in sorted(source_thresholds.items())},
        "nih_train_val_images_scanned": len(paths),
        "workers": workers,
        "unreadable": unreadable,
        "matches": matches,
        "matched_test_studies": sorted({m["test_study_id"] for m in matches}),
        "matched_test_studies_by_source": dict(sorted(Counter(
            t["source"] for t in tests if t["study_id"] in {m["test_study_id"] for m in matches}).items())),
        "excluding_test_studies_by_source": dict(sorted(Counter(
            t["source"] for t in tests if t["study_id"] in {m["test_study_id"] for m in excl}).items())),
        "matched_nih_patients": sorted({m["nih_patient"] for m in matches}),
        "test_studies_by_source": dict(sorted(Counter(t["source"] for t in tests).items())),
        "excluded_nih_patients": sorted({m["nih_patient"] for m in excl}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exclude NIH patients with a twin of a locked-test image.")
    ap.add_argument("--nih-root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--heldout-patient-ids", required=True, help="Locked held-out patient IDs JSON (merged in).")
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-exclusions", required=True, help="Merged exclusion list for build_rulebook_dataset.py")
    ap.add_argument("--phash-threshold", type=int, default=6)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--source-threshold", action="append", default=[],
                    help="Per test-source exclusion threshold, e.g. chestx-det=2, siim=6, chexpert=none")
    args = ap.parse_args(argv)
    src_thr = parse_source_thresholds(args.source_threshold)
    for p in (args.out_report, args.out_exclusions):
        if Path(p).exists():
            raise FileExistsError(f"Refusing to overwrite {p}")
    base = load_excluded_patient_ids(args.heldout_patient_ids)
    if not base:
        raise ValueError(f"Held-out patient list {args.heldout_patient_ids} is empty")
    rep = find_nih_test_twins(args.nih_root, args.manifest, args.images_dir, args.phash_threshold, args.workers,
                              source_thresholds=src_thr)
    merged = sorted(set(base) | set(rep["excluded_nih_patients"]))
    rep["heldout_patient_count"] = len(base)
    rep["merged_exclusion_count"] = len(merged)
    Path(args.out_report).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    Path(args.out_exclusions).write_text(json.dumps({"patient_ids": merged}, indent=2) + "\n", encoding="utf-8")
    n = rep["nih_train_val_images_scanned"]
    print(f"[NIH twins] scanned {n} NIH train_val images with {rep['workers']} workers "
          f"({len(rep['unreadable'])} unreadable); {len(rep['matches'])} match(es) to "
          f"{len(rep['matched_test_studies'])} locked-test studies at distance <= {rep['phash_threshold']}; "
          f"{len(rep['matched_nih_patients'])} NIH patients matched; excluding {len(rep['excluded_nih_patients'])} "
          f"(per-source thresholds {rep['source_thresholds'] or 'none'}). Exclusion list: {len(base)} held-out + "
          f"{len(merged) - len(base)} NIH = {len(merged)}.", flush=True)
    print(f"[NIH twins] excluding matches by test source: {rep['excluding_test_studies_by_source']}", flush=True)
    print(f"[NIH twins] matched locked-test studies by source: {rep['matched_test_studies_by_source']} "
          f"(of {rep['test_studies_by_source']}). NIH-derived test images whose NIH original is in the official "
          f"test_list are never used for training and cannot match.", flush=True)
    if len(rep["unreadable"]) > MAX_UNREADABLE_FRACTION * max(1, n):
        print(f"ERROR: more than {MAX_UNREADABLE_FRACTION:.0%} of NIH images are unreadable", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
