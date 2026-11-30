"""
Study 2: removes from TRAINING every NIH ChestX-ray14 patient with an image that is a (near-)twin of a
validation image from an NIH-derived source (SIIM), so validation never scores radiographs seen in training.

SIIM images are NIH radiographs but carry no NIH Patient ID, so the patient-level split cannot keep them apart.
Same normalized perceptual hash and threshold (Hamming distance <= 6) as the locked-test duplicate check.
Only `train.jsonl` changes (original kept as `train.jsonl.pre_valtwin`); validation and the locked test set are
never touched. Refuses to run twice.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.nih_test_twins import MAX_UNREADABLE_FRACTION, _hash_one  # noqa: E402
from execution.verify_locked_testset import _hamming_distance  # noqa: E402
from execution.vision_data import canonical_source  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _hash_paths(paths: list[str], workers: int) -> dict[str, tuple[int | None, str | None]]:
    out: dict[str, tuple[int | None, str | None]] = {}
    if workers > 1 and len(paths) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for p, ph, ex in pool.map(_hash_one, paths, chunksize=64):
                out[p] = (ph, ex)
    else:
        for p in paths:
            _, ph, ex = _hash_one(p)
            out[p] = (ph, ex)
    return out


def remove_val_twins(
    data_dir: str | Path,
    val_sources: tuple[str, ...] = ("SIIM",),
    train_source: str | tuple[str, ...] = "NIH-CXR14",
    phash_threshold: int = 6,
    workers: int | None = None,
) -> dict[str, Any]:
    data_p = Path(data_dir)
    train_p, val_p = data_p / "train.jsonl", data_p / "val.jsonl"
    backup_p = data_p / "train.jsonl.pre_valtwin"
    if backup_p.exists():
        raise FileExistsError(f"{backup_p} exists; validation twins were already removed")
    for p in (train_p, val_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}")
    train, val = _read_jsonl(train_p), _read_jsonl(val_p)
    vs = {canonical_source(s) for s in val_sources}
    srcs = (train_source,) if isinstance(train_source, str) else tuple(train_source)
    ts_set = {canonical_source(s) for s in srcs}
    ts = canonical_source(srcs[0]) if len(srcs) == 1 else sorted(ts_set)
    val_imgs = sorted({str(r["image_path"]) for r in val if canonical_source(r.get("source")) in vs})
    tr_imgs = sorted({str(r["image_path"]) for r in train if canonical_source(r.get("source")) in ts_set})
    workers = max(1, int(workers or os.cpu_count() or 1))
    vh = _hash_paths(val_imgs, workers)
    th = _hash_paths(tr_imgs, workers)
    unreadable = sorted(p for p, (ph, _) in {**vh, **th}.items() if ph is None)
    vref = [(p, ph, ex) for p, (ph, ex) in vh.items() if ph is not None]
    img_to_pid = {str(r["image_path"]): str(r["patient_id"]) for r in train if canonical_source(r.get("source")) in ts_set}
    matches: list[dict[str, Any]] = []
    for tp, (ph, ex) in th.items():
        if ph is None:
            continue
        for vp, vph, vex in vref:
            d = _hamming_distance(ph, vph)
            if d <= phash_threshold or ex == vex:
                matches.append({"train_image": tp, "train_patient": img_to_pid[tp], "val_image": vp, "distance": d,
                                "exact": ex == vex})
    drop = sorted({m["train_patient"] for m in matches})
    drop_set = set(drop)
    keep = [r for r in train if not (canonical_source(r.get("source")) in ts_set and str(r["patient_id"]) in drop_set)]
    backup_p.write_text(train_p.read_text(encoding="utf-8"), encoding="utf-8")
    tmp = data_p / ".train.jsonl.valtwin_tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    tmp.replace(train_p)
    rep = {
        "val_sources": sorted(vs), "train_source": ts, "phash_threshold": int(phash_threshold),
        "val_images_hashed": len(val_imgs), "train_images_hashed": len(tr_imgs), "unreadable": unreadable,
        "matches": matches, "removed_train_patients": drop,
        "train_rows_before": len(train), "train_rows_after": len(keep),
    }
    (data_p / "val_twin_removed.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Remove NIH training patients that twin NIH-derived validation images.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--val-source", action="append", default=[], help="Validation source(s) to protect (default SIIM)")
    ap.add_argument("--train-source", action="append", default=[],
                    help="Training source(s) whose twin patients are removed (default NIH-CXR14; repeatable)")
    ap.add_argument("--phash-threshold", type=int, default=6)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    train_sources = tuple(args.train_source) or ("NIH-CXR14",)
    rep = remove_val_twins(args.data_dir, tuple(args.val_source) or ("SIIM",),
                           train_sources[0] if len(train_sources) == 1 else train_sources,
                           args.phash_threshold, args.workers)
    print(f"[Val twins] {rep['val_images_hashed']} {'/'.join(rep['val_sources'])} validation images vs "
          f"{rep['train_images_hashed']} {rep['train_source']} training images: {len(rep['matches'])} match(es); "
          f"removed {len(rep['removed_train_patients'])} training patients "
          f"({rep['train_rows_before']} -> {rep['train_rows_after']} train rows).", flush=True)
    n = rep["val_images_hashed"] + rep["train_images_hashed"]
    if len(rep["unreadable"]) > MAX_UNREADABLE_FRACTION * max(1, n):
        print("ERROR: too many unreadable images in the validation-twin check", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
