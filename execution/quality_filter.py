"""
Study 4 data-quality filter (STUDY4_PREREG.md, rule 5). Runs after the dataset build and the twin checks, before
training. Removes images that would teach the model garbage:

  Q1 unreadable images                                  (train and validation)
  Q2 blank / washed-out images: grey-level std < 8, or 1st-99th percentile range < 20, or more than 60% of
     pixels at the extremes (<= 5 or >= 250)            (train and validation)
  Q3 the same image twice in training (identical normalised pixels) with labels that contradict each other on a
     class both copies supervise -> every copy dropped; identical copies that agree -> one kept
  Q4 a training image identical to a validation image -> the training copy dropped (validation never changes
     for leakage reasons, only for Q1/Q2)

Rows of one image repeated by the class balancing (same `image_path`) are one image, not duplicates.
Writes `quality_filter.json`; keeps the originals as `*.pre_quality`; refuses to run twice.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.nih_test_twins import _hash_one  # noqa: E402
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX  # noqa: E402
from execution.vision_data import vision_aux_mask  # noqa: E402

MIN_STD = 8.0
MIN_RANGE = 20.0
MAX_EXTREME_FRACTION = 0.60
MAX_DROP_FRACTION = 0.10  # more than this many images dropped means something upstream is broken


def image_quality(path: str) -> tuple[str, str | None]:
    """Returns (path, None) for a usable image, else (path, reason)."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            if im.mode in ("I;16", "I;16B", "I", "F"):  # 16-bit (e.g. PadChest): rescale, never clip to 8 bits
                arr = np.asarray(im, dtype=np.float32)
                lo, hi = float(arr.min()), float(arr.max())
                arr = 255.0 * (arr - lo) / max(hi - lo, 1e-6)
            else:
                arr = np.asarray(im.convert("L"), dtype=np.float32)
    except Exception:  # noqa: BLE001
        return path, "unreadable"
    if arr.size == 0:
        return path, "unreadable"
    if float(arr.std()) < MIN_STD:
        return path, "blank_low_std"
    p1, p99 = np.percentile(arr, [1, 99])
    if float(p99 - p1) < MIN_RANGE:
        return path, "blank_low_range"
    if float(((arr <= 5) | (arr >= 250)).mean()) > MAX_EXTREME_FRACTION:
        return path, "blank_saturated"
    return path, None


def _pmap(fn, items: list[str], workers: int) -> list[Any]:
    if workers > 1 and len(items) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items, chunksize=64))
    return [fn(x) for x in items]


def _targets(rec: dict[str, Any]) -> dict[str, int]:
    """Supervised classes of a row -> 0/1 target (classes the row's source cannot say anything about are absent)."""
    mask = vision_aux_mask(rec)
    labels = set(rec.get("labels") or [])
    return {c: int(c in labels) for c, i in AUX_CLASS_TO_IDX.items() if c != "Normal" and float(mask[i]) > 0}


def _conflict(a: dict[str, int], b: dict[str, int]) -> bool:
    return any(a[c] != b[c] for c in set(a) & set(b))


def _read(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write(p: Path, rows: list[dict[str, Any]]) -> None:
    tmp = p.with_name(f".{p.name}.quality_tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(p)


def quality_filter(data_dir: str | Path, workers: int | None = None) -> dict[str, Any]:
    d = Path(data_dir)
    tr_p, va_p = d / "train.jsonl", d / "val.jsonl"
    for p in (tr_p, va_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}")
        if p.with_name(p.name + ".pre_quality").exists():
            raise FileExistsError(f"{p.name}.pre_quality exists; the quality filter already ran")
    train, val = _read(tr_p), _read(va_p)
    workers = max(1, int(workers or os.cpu_count() or 1))
    tr_paths = sorted({str(r["image_path"]) for r in train})
    va_paths = sorted({str(r["image_path"]) for r in val})
    bad = {p: why for p, why in _pmap(image_quality, sorted(set(tr_paths) | set(va_paths)), workers) if why}

    # Q3/Q4 on readable, non-blank images: identical normalised pixels (exact hash).
    good_tr = [p for p in tr_paths if p not in bad]
    good_va = [p for p in va_paths if p not in bad]
    exact = {p: ex for p, _, ex in _pmap(_hash_one, good_tr + good_va, workers)}
    first_row = {}
    for r in train:
        first_row.setdefault(str(r["image_path"]), r)
    groups: dict[str, list[str]] = defaultdict(list)
    for p in good_tr:
        if exact.get(p):
            groups[exact[p]].append(p)
    drop_tr: dict[str, str] = {}
    for paths in groups.values():
        if len(paths) < 2:
            continue
        t = [_targets(first_row[p]) for p in paths]
        if any(_conflict(t[i], t[j]) for i in range(len(t)) for j in range(i + 1, len(t))):
            for p in paths:
                drop_tr[p] = "duplicate_conflicting_labels"
        else:
            for p in sorted(paths)[1:]:
                drop_tr[p] = "duplicate_same_labels"
    va_hashes = {exact[p] for p in good_va if exact.get(p)}
    for p in good_tr:
        if exact.get(p) in va_hashes and p not in drop_tr:
            drop_tr[p] = "identical_to_validation_image"

    drop_tr.update({p: bad[p] for p in tr_paths if p in bad})
    new_train = [r for r in train if str(r["image_path"]) not in drop_tr]
    new_val = [r for r in val if str(r["image_path"]) not in bad]
    n_img = len(tr_paths) + len(va_paths)
    n_drop = len(drop_tr) + sum(1 for p in va_paths if p in bad)
    reasons: dict[str, int] = defaultdict(int)
    for why in drop_tr.values():
        reasons[f"train:{why}"] += 1
    for p in va_paths:
        if p in bad:
            reasons[f"val:{bad[p]}"] += 1
    rep = {"thresholds": {"min_std": MIN_STD, "min_range": MIN_RANGE, "max_extreme_fraction": MAX_EXTREME_FRACTION},
           "train_images": len(tr_paths), "val_images": len(va_paths),
           "train_rows_before": len(train), "train_rows_after": len(new_train),
           "val_rows_before": len(val), "val_rows_after": len(new_val),
           "dropped_images": n_drop, "dropped_fraction": n_drop / max(1, n_img), "reasons": dict(sorted(reasons.items())),
           "dropped_train_images": dict(sorted(drop_tr.items())),
           "dropped_val_images": {p: bad[p] for p in va_paths if p in bad}}
    # The report-only supplementary pneumonia set gets the Q1/Q2 checks too, so the after-test check never stops
    # on a broken image.
    sp_p = d / "supplementary_pneumonia.jsonl"
    if sp_p.is_file():
        supp = _read(sp_p)
        sp_bad = {p: why for p, why in _pmap(image_quality, sorted({str(r["image_path"]) for r in supp}), workers)
                  if why}
        rep["supplementary_rows_before"] = len(supp)
        rep["dropped_supplementary_images"] = dict(sorted(sp_bad.items()))
        sp_p.with_name(sp_p.name + ".pre_quality").write_text(sp_p.read_text(encoding="utf-8"), encoding="utf-8")
        _write(sp_p, [r for r in supp if str(r["image_path"]) not in sp_bad])
    for p in (tr_p, va_p):
        p.with_name(p.name + ".pre_quality").write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    _write(tr_p, new_train)
    _write(va_p, new_val)
    (d / "quality_filter.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def prune_images(data_dir: str | Path, img_dir: str | Path) -> dict[str, Any]:
    """Deletes cached images under `img_dir` that no split file references (frees Kaggle disk)."""
    d, root = Path(data_dir), Path(img_dir).resolve()
    keep: set[str] = set()
    for name in ("train.jsonl", "val.jsonl", "supplementary_pneumonia.jsonl"):
        p = d / name
        if p.is_file():
            keep |= {str(Path(r["image_path"]).resolve()) for r in _read(p)}
    if not keep:
        raise RuntimeError("No referenced images found; refusing to prune")
    gone, freed = 0, 0
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES and str(f.resolve()) not in keep:
            freed += f.stat().st_size
            f.unlink()
            gone += 1
    return {"referenced_images": len(keep), "deleted_unreferenced_images": gone, "freed_bytes": freed}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Study 4 data-quality filter (unreadable/blank images, label conflicts).")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--prune-images", default=None,
                    help="Only delete cached images under this folder that no split references, then exit.")
    args = ap.parse_args(argv)
    if args.prune_images:
        res = prune_images(args.data_dir, args.prune_images)
        print(f"[Prune] {res['deleted_unreferenced_images']} unreferenced cached images deleted "
              f"({res['freed_bytes'] / 1e9:.2f} GB freed; {res['referenced_images']} referenced)", flush=True)
        return 0
    rep = quality_filter(args.data_dir, args.workers)
    print(f"[Quality] dropped {rep['dropped_images']} of {rep['train_images'] + rep['val_images']} images "
          f"({100 * rep['dropped_fraction']:.2f}%): {rep['reasons']}", flush=True)
    if rep["dropped_fraction"] > MAX_DROP_FRACTION:
        print(f"ERROR: more than {100 * MAX_DROP_FRACTION:.0f}% of images failed the quality filter; "
              "check the image cache before training", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
