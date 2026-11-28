"""
ChestXStudio-VLM: Portable Locked-Set Integrity & Cross-Split Duplicate Check
Path: execution/verify_locked_testset.py

Research and education only: not a medical device, not a diagnosis.

1. Locked-set SHA-256 verification (A6):
   - Writes and verifies SHA-256 checksums for `test_manifest.jsonl`,
     `heldout_patient_ids.json`, and every image under `--images-dir`
     (default: `manifest_path.parent / "test_images"`).
   - Stores both raw `manifest_sha256` and `manifest_path_independent_sha256`
     (computed in memory by stripping folder prefixes on `image_path` to basenames
     without rewriting the manifest) so copied folders and Mac/Kaggle copies
     can be verified portably.
   - Never rebuilds datasets, never rewrites manifests, deletes nothing, and
     refuses to overwrite an existing hash file.

2. Cross-split duplicate check (B3):
   - Compares locked test images against train/val JSONL images after identical
     canonical preprocessing (`normalize_cxr_to_rgb(..., image_size=norm_size)`),
     using exact pixel SHA-256 and a configurable 64-bit DCT-II perceptual hash
     (`--phash-threshold`, default 6).
   - Fails closed if any input JSONL is missing/empty or any listed image is
     missing or unreadable.
   - Caveats:
     * `--phash-threshold` (default 6) is UNVALIDATED on real chest X-rays; no
       claim is made that it limits false matches between real chest X-rays.
     * Near-duplicate image detection is NOT proof of patient separation
       (different radiographs of the same patient will not match by image hash).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.preprocess import normalize_cxr_to_rgb

UNVALIDATED_PHASH_NOTICE = (
    "UNVALIDATED THRESHOLD NOTICE: --phash-threshold (default 6) is unvalidated on real chest X-rays; "
    "no claim is made that it limits false matches between real chest X-rays."
)
PATIENT_SEPARATION_NOTICE = (
    "PATIENT SEPARATION NOTICE: Near-duplicate image detection is not proof of patient separation; "
    "different radiographs from the same patient will not match by image hash."
)


def _dct2_matrix(n: int = 32) -> np.ndarray:
    """Builds an orthonormal 1D DCT-II transform matrix of size `n x n`."""
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


_DCT_32 = _dct2_matrix(32)


def _sha256_file(path: Path) -> str:
    """Computes streaming SHA-256 hex digest of a file."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl_rows(path: Path, label: str) -> list[dict[str, Any]]:
    """Loads a non-empty JSONL file strictly, failing on missing or empty files."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {label} line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in {label} line {line_no}")
            rows.append(obj)
    if not rows:
        raise ValueError(f"Empty {label}: {path}")
    return rows


def _compute_manifest_hashes(manifest_path: Path) -> tuple[str, str, list[dict[str, Any]]]:
    """Computes raw byte SHA-256 and path-independent SHA-256 of the manifest in memory."""
    raw_sha256 = _sha256_file(manifest_path)
    rows = _load_jsonl_rows(manifest_path, "test manifest")
    norm_lines: list[str] = []
    for idx, row in enumerate(rows):
        raw_img = row.get("image_path")
        if not raw_img or not Path(str(raw_img)).name:
            raise ValueError(f"Manifest row {idx} missing valid image_path")
        norm_row = dict(row)
        norm_row["image_path"] = Path(str(raw_img)).name
        norm_lines.append(json.dumps(norm_row, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    path_indep_sha256 = hashlib.sha256("\n".join(norm_lines).encode("utf-8")).hexdigest()
    return raw_sha256, path_indep_sha256, rows


def _resolve_manifest_images(rows: list[dict[str, Any]], images_dir: Path) -> dict[str, Path]:
    """Resolves manifest rows strictly by unique basename inside `images_dir`."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing test images directory: {images_dir}")
    resolved: dict[str, Path] = {}
    for idx, row in enumerate(rows):
        raw_img = row.get("image_path")
        if not raw_img:
            raise ValueError(f"Manifest row {idx} missing image_path")
        fname = Path(str(raw_img)).name
        if not fname:
            raise ValueError(f"Manifest row {idx} has empty image filename: {raw_img!r}")
        if fname in resolved:
            raise ValueError(f"Duplicate image filename across manifest rows: {fname}")
        img_p = images_dir / fname
        if not img_p.is_file():
            raise FileNotFoundError(f"Missing locked test image: {img_p}")
        resolved[fname] = img_p
    return resolved


def _find_unexpected_entries(images_dir: Path, expected_names: set[str]) -> list[str]:
    """Returns sorted unexpected entries in `images_dir`, ignoring only regular `.DS_Store` files."""
    unexpected: list[str] = []
    for entry in images_dir.iterdir():
        if entry.name in expected_names:
            continue
        if entry.name == ".DS_Store" and entry.is_file() and not entry.is_symlink():
            continue
        unexpected.append(entry.name)
    return sorted(unexpected)


def write_locked_hashes(
    manifest_path: str | os.PathLike[str],
    patient_ids_path: str | os.PathLike[str],
    hash_file_path: str | os.PathLike[str],
    images_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """
    Writes locked-set SHA-256 hashes without modifying the manifest or rebuilding anything.
    Refuses to overwrite an existing hash file.
    """
    manifest_p = Path(manifest_path)
    pids_p = Path(patient_ids_path)
    hash_p = Path(hash_file_path)
    img_dir = Path(images_dir) if images_dir is not None else (manifest_p.parent / "test_images")

    if hash_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing hash file: {hash_p}")

    manifest_sha256, manifest_path_indep_sha256, rows = _compute_manifest_hashes(manifest_p)
    patient_ids_sha256 = _sha256_file(pids_p)
    image_map = _resolve_manifest_images(rows, img_dir)

    extra_entries = _find_unexpected_entries(img_dir, set(image_map.keys()))
    if extra_entries:
        raise ValueError(f"Unexpected extra file(s) in {img_dir}: {extra_entries}")

    image_hashes = {fname: _sha256_file(img_p) for fname, img_p in sorted(image_map.items())}
    record = {
        "format": "locked_testset_sha256_v1",
        "manifest_filename": manifest_p.name,
        "patient_ids_filename": pids_p.name,
        "manifest_sha256": manifest_sha256,
        "manifest_path_independent_sha256": manifest_path_indep_sha256,
        "patient_ids_sha256": patient_ids_sha256,
        "image_count": len(image_hashes),
        "images": image_hashes,
    }

    hash_p.parent.mkdir(parents=True, exist_ok=True)
    with open(hash_p, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return record


def verify_locked_hashes(
    manifest_path: str | os.PathLike[str],
    patient_ids_path: str | os.PathLike[str],
    hash_file_path: str | os.PathLike[str],
    images_dir: str | os.PathLike[str] | None = None,
) -> tuple[bool, list[str], dict[str, str]]:
    """
    Verifies manifest, patient-ID file, and filename-keyed images against `hash_file_path`.
    Detects missing files, changed bytes, duplicate manifest filenames, and extra files in `images_dir`.
    """
    manifest_p = Path(manifest_path)
    pids_p = Path(patient_ids_path)
    hash_p = Path(hash_file_path)
    img_dir = Path(images_dir) if images_dir is not None else (manifest_p.parent / "test_images")

    errors: list[str] = []
    details: dict[str, str] = {}

    if not hash_p.is_file():
        return False, [f"Missing hash file: {hash_p}"], details

    try:
        recorded = json.loads(hash_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid hash file {hash_p}: {exc}"], details

    if not isinstance(recorded, dict) or not isinstance(recorded.get("images"), dict):
        return False, [f"Malformed hash record in {hash_p}: missing 'images' dict"], details

    expected_images: dict[str, str] = {str(k): str(v) for k, v in recorded["images"].items()}

    manifest_names: set[str] = set()
    try:
        actual_manifest_sha, actual_indep_sha, rows = _compute_manifest_hashes(manifest_p)
        details["manifest_sha256"] = actual_manifest_sha
        details["manifest_path_independent_sha256"] = actual_indep_sha
        if actual_manifest_sha != recorded.get("manifest_sha256"):
            errors.append(
                f"Manifest SHA-256 mismatch: expected {recorded.get('manifest_sha256')}, got {actual_manifest_sha}"
            )
        if actual_indep_sha != recorded.get("manifest_path_independent_sha256"):
            errors.append(
                "Manifest path-independent SHA-256 mismatch: "
                f"expected {recorded.get('manifest_path_independent_sha256')}, got {actual_indep_sha}"
            )
        for idx, row in enumerate(rows):
            fname = Path(str(row["image_path"])).name
            if fname in manifest_names:
                errors.append(f"Duplicate image filename in manifest row {idx}: {fname}")
            manifest_names.add(fname)
        if manifest_names != set(expected_images.keys()):
            missing_in_hash = sorted(manifest_names - set(expected_images.keys()))
            missing_in_manifest = sorted(set(expected_images.keys()) - manifest_names)
            errors.append(
                f"Manifest/hash filename mismatch (missing_in_hash={missing_in_hash}, "
                f"missing_in_manifest={missing_in_manifest})"
            )
    except Exception as exc:
        errors.append(str(exc))

    try:
        actual_pids_sha = _sha256_file(pids_p)
        details["patient_ids_sha256"] = actual_pids_sha
        if actual_pids_sha != recorded.get("patient_ids_sha256"):
            errors.append(
                f"Patient IDs SHA-256 mismatch: expected {recorded.get('patient_ids_sha256')}, got {actual_pids_sha}"
            )
    except Exception as exc:
        errors.append(str(exc))

    if not img_dir.is_dir():
        errors.append(f"Missing test images directory: {img_dir}")
    else:
        checked = 0
        for fname, expected_sha in sorted(expected_images.items()):
            img_p = img_dir / fname
            if not img_p.is_file():
                errors.append(f"Missing locked test image: {img_p}")
                continue
            actual_sha = _sha256_file(img_p)
            checked += 1
            if actual_sha != expected_sha:
                errors.append(
                    f"Image SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
                )
        details["checked_images"] = str(checked)
        extra_entries = _find_unexpected_entries(img_dir, set(expected_images.keys()))
        if extra_entries:
            errors.append(f"Unexpected extra file(s) in {img_dir}: {extra_entries}")

    return len(errors) == 0, errors, details


def compute_normalized_image_hashes(
    image_path: str | os.PathLike[str],
    norm_size: int = 512,
) -> dict[str, Any]:
    """
    Normalizes `image_path` via canonical `normalize_cxr_to_rgb(path, image_size=norm_size)`
    and returns:
      - `exact_sha256`: SHA-256 of the normalized `[norm_size, norm_size]` uint8 grayscale bytes
      - `phash`: 64-bit DCT-II perceptual hash (`32x32` float32 -> top-left `8x8` vs median of 63 AC coeffs)
      - `phash_hex`: 16-char hex representation of `phash`
    """
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing image file: {p}")

    rgb = normalize_cxr_to_rgb(p, image_size=norm_size)
    norm_u8 = np.asarray(rgb, dtype=np.uint8)[..., 0]
    exact_sha256 = hashlib.sha256(norm_u8.tobytes()).hexdigest()

    resample = getattr(Image, "Resampling", Image).BILINEAR
    small = Image.fromarray(norm_u8, mode="L").resize((32, 32), resample)
    arr32 = np.asarray(small, dtype=np.float32)

    dct = (_DCT_32 @ arr32.astype(np.float64)) @ _DCT_32.T
    dct_low = dct[:8, :8].ravel()
    ac_median = float(np.median(dct_low[1:]))

    phash = 0
    for bit_idx, coeff in enumerate(dct_low):
        if float(coeff) > ac_median:
            phash |= 1 << bit_idx

    return {
        "exact_sha256": exact_sha256,
        "phash": phash,
        "phash_hex": f"{phash:016x}",
    }


def _hamming_distance(h1: int, h2: int) -> int:
    return int((int(h1) ^ int(h2)).bit_count())


def find_cross_split_duplicates(
    manifest_path: str | os.PathLike[str],
    compare_jsonl_paths: list[str | os.PathLike[str]],
    images_dir: str | os.PathLike[str] | None = None,
    norm_size: int = 512,
    phash_threshold: int = 6,
) -> dict[str, Any]:
    """
    Compares locked test images against images in `compare_jsonl_paths` (train/val JSONL).
    Fails closed if any manifest/JSONL is missing/empty or any listed image is missing/unreadable.
    Never deletes any files. Labels all matches as `"candidates for manual review"`.
    """
    if phash_threshold < 0:
        raise ValueError(f"phash_threshold must be >= 0, got {phash_threshold}")
    if not compare_jsonl_paths:
        raise ValueError("At least one --compare-jsonl file is required for duplicate checking")

    manifest_p = Path(manifest_path)
    img_dir = Path(images_dir) if images_dir is not None else (manifest_p.parent / "test_images")
    manifest_rows = _load_jsonl_rows(manifest_p, "test manifest")
    test_img_map = _resolve_manifest_images(manifest_rows, img_dir)

    test_entries: list[dict[str, Any]] = []
    for row in manifest_rows:
        fname = Path(str(row["image_path"])).name
        hashes = compute_normalized_image_hashes(test_img_map[fname], norm_size=norm_size)
        test_entries.append({
            "study_id": str(row.get("study_id") or fname),
            "patient_id": str(row.get("patient_id") or ""),
            "source": str(row.get("source") or ""),
            "image_name": fname,
            "image_path": str(test_img_map[fname]),
            **hashes,
        })

    unique_cmp: dict[tuple[str, str], dict[str, Any]] = {}
    total_cmp_rows = 0
    for raw_jsonl in compare_jsonl_paths:
        jsonl_p = Path(raw_jsonl)
        rows = _load_jsonl_rows(jsonl_p, f"compare JSONL ({jsonl_p})")
        total_cmp_rows += len(rows)
        for idx, row in enumerate(rows):
            raw_img = row.get("image_path")
            if not raw_img:
                raise ValueError(f"Row {idx} in {jsonl_p} missing image_path")
            img_p = Path(str(raw_img))
            key = (str(jsonl_p), str(img_p))
            if key not in unique_cmp:
                hashes = compute_normalized_image_hashes(img_p, norm_size=norm_size)
                unique_cmp[key] = {
                    "compare_jsonl": str(jsonl_p),
                    "compare_image_path": str(img_p),
                    "compare_patient_ids": [],
                    "compare_sources": [],
                    **hashes,
                }
            pid = str(row.get("patient_id") or row.get("group_id") or "")
            src = str(row.get("source") or "")
            if pid and pid not in unique_cmp[key]["compare_patient_ids"]:
                unique_cmp[key]["compare_patient_ids"].append(pid)
            if src and src not in unique_cmp[key]["compare_sources"]:
                unique_cmp[key]["compare_sources"].append(src)

    exact_matches: list[dict[str, Any]] = []
    perceptual_matches: list[dict[str, Any]] = []
    cmp_entries = list(unique_cmp.values())

    for t in test_entries:
        for c in cmp_entries:
            dist = _hamming_distance(t["phash"], c["phash"])
            is_exact = t["exact_sha256"] == c["exact_sha256"]
            is_perceptual = dist <= phash_threshold
            if is_exact or is_perceptual:
                pair = {
                    "label": "candidates for manual review",
                    "distance": dist,
                    "exact_match": is_exact,
                    "test_study_id": t["study_id"],
                    "test_patient_id": t["patient_id"],
                    "test_source": t["source"],
                    "test_image_name": t["image_name"],
                    "compare_jsonl": c["compare_jsonl"],
                    "compare_image_path": c["compare_image_path"],
                    "compare_patient_ids": c["compare_patient_ids"],
                    "compare_sources": c["compare_sources"],
                    "test_phash_hex": t["phash_hex"],
                    "compare_phash_hex": c["phash_hex"],
                }
                if is_exact:
                    exact_matches.append(pair)
                if is_perceptual:
                    perceptual_matches.append(pair)

    return {
        "status": "ok",
        "deleted_files": 0,
        "norm_size": norm_size,
        "phash_threshold": phash_threshold,
        "candidates_label": "candidates for manual review",
        "threshold_notice": UNVALIDATED_PHASH_NOTICE,
        "patient_separation_notice": PATIENT_SEPARATION_NOTICE,
        "test_image_count": len(test_entries),
        "compare_row_count": total_cmp_rows,
        "compare_unique_image_count": len(cmp_entries),
        "exact_match_count": len(exact_matches),
        "perceptual_match_count": len(perceptual_matches),
        "exact_matches": exact_matches,
        "perceptual_matches": perceptual_matches,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify locked held-out test set SHA-256 hashes and check cross-split duplicates (read-only on manifests/images)."
    )
    parser.add_argument("--manifest", default="./.tmp/reports/test_manifest.jsonl")
    parser.add_argument("--patient-ids", default="./.tmp/reports/heldout_patient_ids.json")
    parser.add_argument("--images-dir", default=None, help="Defaults to <manifest_dir>/test_images")
    parser.add_argument("--hash-file", default="./.tmp/reports/locked_testset_sha256.json")
    parser.add_argument("--write", action="store_true", help="Write hash file (refuses overwrite if file exists).")
    parser.add_argument("--verify", action="store_true", help="Verify locked test set against hash file.")
    parser.add_argument("--check-duplicates", action="store_true", help="Check normalized exact + pHash duplicates.")
    parser.add_argument("--compare-jsonl", nargs="+", default=[], help="Train/val JSONL paths to compare against.")
    parser.add_argument("--norm-size", type=int, default=512, help="Canonical normalization resolution for duplicate hashing.")
    parser.add_argument("--phash-threshold", type=int, default=6, help="Hamming distance threshold (unvalidated on real CXRs).")
    parser.add_argument("--dup-report-json", default=None, help="Optional output path for duplicate check JSON report.")
    args = parser.parse_args(argv)

    if not (args.write or args.verify or args.check_duplicates):
        print("Error: specify at least one of --write, --verify, or --check-duplicates.", file=sys.stderr)
        return 2

    if args.write:
        try:
            rec = write_locked_hashes(
                manifest_path=args.manifest,
                patient_ids_path=args.patient_ids,
                hash_file_path=args.hash_file,
                images_dir=args.images_dir,
            )
            print(
                f"[Locked Set] Wrote SHA-256 hashes for {rec['image_count']} images -> {args.hash_file} "
                f"(manifest_sha256={rec['manifest_sha256'][:12]}..., "
                f"path_independent={rec['manifest_path_independent_sha256'][:12]}...)"
            )
        except Exception as exc:
            print(f"[Locked Set] WRITE FAILED: {exc}", file=sys.stderr)
            return 1

    if args.verify:
        ok, errs, details = verify_locked_hashes(
            manifest_path=args.manifest,
            patient_ids_path=args.patient_ids,
            hash_file_path=args.hash_file,
            images_dir=args.images_dir,
        )
        if not ok:
            print("[Locked Set] VERIFICATION FAILED:", file=sys.stderr)
            for err in errs:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(
            f"[Locked Set] VERIFIED OK ({details.get('checked_images', '0')} images, "
            f"manifest_sha256={details.get('manifest_sha256', '')[:12]}...)"
        )

    if args.check_duplicates:
        try:
            report = find_cross_split_duplicates(
                manifest_path=args.manifest,
                compare_jsonl_paths=args.compare_jsonl,
                images_dir=args.images_dir,
                norm_size=args.norm_size,
                phash_threshold=args.phash_threshold,
            )
        except Exception as exc:
            print(f"[Duplicate Check] FAILED: {exc}", file=sys.stderr)
            return 1

        print(f"[Duplicate Check] {UNVALIDATED_PHASH_NOTICE}")
        print(f"[Duplicate Check] {PATIENT_SEPARATION_NOTICE}")
        print(
            f"[Duplicate Check] Checked {report['test_image_count']} test images vs "
            f"{report['compare_unique_image_count']} unique compare images ({report['compare_row_count']} rows). "
            f"Deleted files: {report['deleted_files']}."
        )
        print(
            f"[Duplicate Check] Candidates for manual review — "
            f"exact matches: {report['exact_match_count']}, "
            f"perceptual matches (distance <= {args.phash_threshold}): {report['perceptual_match_count']}."
        )
        for pair in report["perceptual_matches"]:
            print(
                f"  - [candidate for manual review] test={pair['test_image_name']} "
                f"vs compare={pair['compare_image_path']} (distance={pair['distance']}, exact={pair['exact_match']})"
            )
        if args.dup_report_json:
            out_p = Path(args.dup_report_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
