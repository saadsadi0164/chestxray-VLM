"""
ChestXStudio-VLM: Fail-Closed Data Validation, Patient Val Split, and Dataset for Vision Core
Path: execution/vision_data.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from execution.build_rulebook_dataset import _record_patient_key
from execution.train_rulebook_vlm import (
    AUX_CLASSES,
    AUX_CLASS_TO_IDX,
    _augment_cxr_nonflip,
    _labels_to_multihot,
    _sample_to_aux_mask,
)
from execution.vision_core import (
    RAD_DINO_IMAGE_SIZE,
    preprocess_to_rgb_image,
    rgb_image_to_tensor,
)

LOGGER = logging.getLogger(__name__)

VAL_SPLIT_SALT = "vision-val-v1:"
ALLOWED_CANONICAL_SOURCES = ("ChestX-Det", "CheXpert", "PadChest-GR", "SIIM", "NIH-CXR14", "RSNA", "FISABIO")
ALLOWED_IMAGE_MODES = frozenset({"L", "I", "I;16", "RGB", "RGBA"})
# RGBA is accepted only when the alpha channel is fully opaque: preprocessing ignores alpha, so an
# opaque RGBA image gives exactly the same model input as its RGB version. Any transparency fails.
REQUIRED_LONG_SIDE = 512

_CHESTXDET_FALLBACK_RE = re.compile(r"^chestxdet_(train|test)_\d{6}$")
_CHEXPERT_FALLBACK_RE = re.compile(r"^chexpert_\d{6}$")
_NIH_PATIENT_RE = re.compile(r"^nih_\d+$")
_MANIFEST_FORBIDDEN_KEYS = frozenset({"image_path", "study_id", "messages", "gt_findings", "findings"})
# ChestX-Det mask-fallback rows must carry these as `unannotated_labels` (see
# build_rulebook_dataset._apply_chestx_det_mask_fallback_guards); otherwise fallback IDs are refused.
CHESTXDET_FALLBACK_REQUIRED_UNANNOTATED = frozenset({"Nodule", "Pneumothorax"})


# Amendment 01: a verified Normal study (empty labels, not SIIM) means every pathology is absent, so it
# supervises all pathology classes as negative even where its source does not annotate them. Support
# Devices is not a pathology and keeps its source mask; uncertain labels stay masked.
IMPLIED_NORMAL_NEGATIVES = True
_IMPLIED_NEGATIVE_EXCLUDED = frozenset({"Normal", "Support Devices"})
# Only sources whose "normal" means no pathology at all. NIH "No Finding" only means none of its 14 labels,
# and SIIM negatives only mean "no pneumothorax", so neither implies anything beyond its annotated classes.
# RSNA (Study 4): "Normal" is a radiologist-read normal radiograph.
_IMPLIED_NEGATIVE_SOURCES = frozenset({"CheXpert", "PadChest-GR", "RSNA"})


def vision_aux_mask(rec: dict[str, Any]) -> torch.Tensor:
    """
    Vision-core supervision mask for one record: the source/uncertain mask from
    `_sample_to_aux_mask`; for a Normal non-SIIM study, all pathology classes are additionally supervised
    (implied negatives); finally every class in `unannotated_labels` is zeroed regardless of whether it
    is listed as positive (that source cannot say anything about it).
    """
    labels = rec.get("labels")
    mask = _sample_to_aux_mask(
        rec.get("source"),
        rec.get("uncertain_labels"),
        positive_labels=labels,
    )
    if IMPLIED_NORMAL_NEGATIVES and not labels and canonical_source(rec.get("source")) in _IMPLIED_NEGATIVE_SOURCES:
        uncertain = set(rec.get("uncertain_labels") or [])
        for cls, idx in AUX_CLASS_TO_IDX.items():
            if cls not in _IMPLIED_NEGATIVE_EXCLUDED and cls not in uncertain:
                mask[idx] = 1.0
    for lbl in rec.get("unannotated_labels") or []:
        idx = AUX_CLASS_TO_IDX.get(lbl)
        if idx is not None:
            mask[idx] = 0.0
    return mask


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> Path:
    """Writes bytes to a temp file in the same directory, fsyncs, and atomically renames."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> Path:
    """Atomically writes UTF-8 text via temp file + os.replace."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: str | os.PathLike[str], payload: Any) -> Path:
    """Atomically serializes `payload` as formatted JSON via temp file + os.replace."""
    return atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Computes streaming SHA-256 hex digest of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def canonical_source(source: Any) -> str:
    """
    Maps a source string to one of ChestX-Det, CheXpert, PadChest-GR, or SIIM.
    Fails closed on any unknown or missing source so partial-label masking never
    silently supervises all 26 classes.
    """
    if not isinstance(source, str):
        raise ValueError(f"Unsupported or non-string source {source!r}")
    s = source.strip().lower()
    if not s:
        raise ValueError("Missing/empty source; expected ChestX-Det, CheXpert, PadChest-GR, or SIIM")
    if s == "chestx-det" or s.startswith("chestx-det-") or s == "chestx_det" or s.startswith("chestx_det_"):
        return "ChestX-Det"
    if s == "chexpert" or s.startswith("chexpert-"):
        return "CheXpert"
    if s == "padchest-gr" or s.startswith("padchest-gr-") or s == "padchest_gr" or s.startswith("padchest_gr_"):
        return "PadChest-GR"
    if s == "siim" or s.startswith("siim-") or s.startswith("siim_"):
        return "SIIM"
    if s == "nih-cxr14" or s.startswith("nih-cxr14-") or s.startswith("nih_cxr14"):
        return "NIH-CXR14"
    if s == "rsna" or s.startswith("rsna-") or s.startswith("rsna_"):
        return "RSNA"
    if s == "fisabio" or s.startswith("fisabio-") or s.startswith("fisabio_"):
        return "FISABIO"
    raise ValueError(
        f"Unsupported source {source!r}; expected ChestX-Det, CheXpert, PadChest-GR, SIIM, NIH-CXR14, RSNA or FISABIO"
    )


def load_strict_excluded_patient_ids(path: str | os.PathLike[str]) -> frozenset[str]:
    """
    Strictly parses the held-out excluded-patient JSON file.
    Accepts ONLY a non-empty JSON list of non-empty strings or `{"patient_ids": [...]}`.
    Explicitly rejects JSONL files (including test manifests) and non-conforming schemas.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Excluded patient IDs file not found: {p}")
    if p.name == "test_manifest.jsonl" or p.suffix.lower() == ".jsonl":
        raise ValueError(f"Refusing to use test manifest / JSONL file as excluded patient IDs: {p}")

    raw_text = p.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Excluded patient IDs file must be valid JSON (not JSONL): {p}: {exc}") from exc

    raw_list: Any
    if isinstance(parsed, list):
        raw_list = parsed
    elif isinstance(parsed, dict):
        bad_keys = _MANIFEST_FORBIDDEN_KEYS.intersection(parsed.keys())
        if bad_keys:
            raise ValueError(
                f"Refusing manifest-like JSON object as excluded patient IDs ({sorted(bad_keys)}): {p}"
            )
        if "patient_ids" not in parsed:
            raise ValueError(f"Excluded patient IDs JSON dict must contain 'patient_ids': {p}")
        raw_list = parsed["patient_ids"]
    else:
        raise ValueError(
            f"Excluded patient IDs must be a non-empty JSON list of strings or {{'patient_ids': [...]}}: {p}"
        )

    if not isinstance(raw_list, list) or len(raw_list) == 0:
        raise ValueError(f"Excluded patient IDs list must be non-empty: {p}")

    out: list[str] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Excluded patient ID at index {idx} in {p} must be a non-empty string, got {item!r}"
            )
        out.append(item.strip())

    return frozenset(out)


def load_jsonl_records(path: str | os.PathLike[str], name: str = "dataset") -> list[dict[str, Any]]:
    """Loads a non-empty JSONL file where every non-empty line must be a JSON object."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing {name} JSONL file: {p}")
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {name} ({p}:{line_no}): {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Row {line_no} in {name} ({p}) is not a JSON object")
            records.append(obj)
    if not records:
        raise ValueError(f"{name} JSONL file is empty: {p}")
    return records


def patient_split_bucket(patient_key: str) -> str:
    """
    Deterministic row-order-independent split rule:
    `sha256("vision-val-v1:" + patient_key)[0] % 2 == 0` -> `"val_select"`, else `"val_calib"`.
    """
    digest = hashlib.sha256(f"{VAL_SPLIT_SALT}{patient_key}".encode("utf-8")).digest()
    return "val_select" if (digest[0] % 2) == 0 else "val_calib"


def split_val_by_patient(
    val_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Splits validation records by patient key into `(val_select, val_calib)`. A record with an explicit
    `val_role` ("select" / "calib", Study 3: fresh CheXpert patients -> calib) keeps that role; every record of
    one patient must then carry the same role.
    """
    val_select: list[dict[str, Any]] = []
    val_calib: list[dict[str, Any]] = []
    roles: dict[str, str] = {}
    for idx, rec in enumerate(val_records):
        pkey = _record_patient_key(rec, idx)
        role = rec.get("val_role")
        if role is not None:
            if role not in ("select", "calib"):
                raise ValueError(f"val record {idx}: val_role must be 'select' or 'calib', got {role!r}")
            if roles.setdefault(pkey, role) != role:
                raise ValueError(f"Patient {pkey} has validation records with different val_role values")
            (val_select if role == "select" else val_calib).append(rec)
            continue
        if patient_split_bucket(pkey) == "val_select":
            val_select.append(rec)
        else:
            val_calib.append(rec)
    return val_select, val_calib


def _validate_record_metadata(
    rec: dict[str, Any],
    idx: int,
    split_name: str,
    excluded_ids: frozenset[str],
    unknown_uncertain_by_label: Counter[str],
) -> tuple[str, str, int]:
    """Validates one JSONL record's IDs, exclusions, source, labels, and uncertain_labels."""
    raw_pid = rec.get("patient_id")
    if not isinstance(raw_pid, str) or not raw_pid.strip():
        raise ValueError(f"{split_name} row {idx}: missing or non-string/empty 'patient_id': {raw_pid!r}")
    pid = raw_pid.strip()
    if pid in excluded_ids:
        raise ValueError(f"{split_name} row {idx}: excluded patient_id {pid!r} leaked into dataset")

    raw_gid = rec.get("group_id")
    gid = ""
    if raw_gid is not None:
        if not isinstance(raw_gid, str):
            raise ValueError(f"{split_name} row {idx}: non-string 'group_id': {raw_gid!r}")
        gid = raw_gid.strip()
        if gid and gid in excluded_ids:
            raise ValueError(f"{split_name} row {idx}: excluded group_id {gid!r} leaked into dataset")

    pkey = _record_patient_key(rec, idx)
    if pkey.strip() in excluded_ids:
        raise ValueError(f"{split_name} row {idx}: excluded patient key {pkey!r} leaked into dataset")

    src_canon = canonical_source(rec.get("source"))

    candidate_ids = [pid, pkey.strip()]
    if gid:
        candidate_ids.append(gid)
    raw_sid = rec.get("study_id")
    if isinstance(raw_sid, str) and raw_sid.strip():
        candidate_ids.append(raw_sid.strip())

    unannotated = rec.get("unannotated_labels")
    if unannotated is not None:
        if not isinstance(unannotated, list):
            raise ValueError(f"{split_name} row {idx}: 'unannotated_labels' must be a list")
        for ulbl in unannotated:
            if not isinstance(ulbl, str) or ulbl not in AUX_CLASS_TO_IDX or ulbl == "Normal":
                raise ValueError(f"{split_name} row {idx}: invalid 'unannotated_labels' entry {ulbl!r}")

    if src_canon in ("NIH-CXR14", "RSNA"):
        pid = str(rec.get("patient_id") or "")
        if not _NIH_PATIENT_RE.match(pid):
            raise ValueError(f"{split_name} row {idx}: {src_canon} row without a real NIH Patient ID ({pid!r})")

    if src_canon == "ChestX-Det":
        guarded = CHESTXDET_FALLBACK_REQUIRED_UNANNOTATED.issubset(set(unannotated or []))
        for cid in candidate_ids:
            if _CHESTXDET_FALLBACK_RE.match(cid) and not guarded:
                raise ValueError(
                    f"{split_name} row {idx}: ChestX-Det fallback ID {cid!r} detected without the mask-fallback "
                    "guards (unannotated_labels must include Nodule and Pneumothorax); rebuild the dataset "
                    "with the current build_rulebook_dataset.py"
                )
    elif src_canon == "CheXpert":
        for cid in candidate_ids:
            if _CHEXPERT_FALLBACK_RE.match(cid):
                raise ValueError(
                    f"{split_name} row {idx}: CheXpert fallback ID {cid!r} detected (no real patient_id)"
                )

    if "labels" not in rec or not isinstance(rec["labels"], list):
        raise ValueError(f"{split_name} row {idx}: 'labels' must be a list")
    for lbl in rec["labels"]:
        if not isinstance(lbl, str) or lbl not in AUX_CLASS_TO_IDX:
            raise ValueError(f"{split_name} row {idx}: unknown label {lbl!r} not in AUX_CLASSES")

    if src_canon == "CheXpert":
        if "uncertain_labels" not in rec:
            raise ValueError(
                f"{split_name} row {idx}: CheXpert record missing 'uncertain_labels' key "
                "(dataset built before Task 01)"
            )

    ignored_here = 0
    if "uncertain_labels" in rec:
        unc = rec["uncertain_labels"]
        if not isinstance(unc, list):
            raise ValueError(f"{split_name} row {idx}: 'uncertain_labels' must be a list, got {type(unc).__name__}")
        for ulbl in unc:
            if not isinstance(ulbl, str):
                raise ValueError(
                    f"{split_name} row {idx}: 'uncertain_labels' entry must be str, got {ulbl!r}"
                )
            if ulbl not in AUX_CLASS_TO_IDX:
                unknown_uncertain_by_label[ulbl] += 1
                ignored_here += 1

    if split_name == "val" and src_canon == "SIIM":
        if "Pneumothorax" not in rec["labels"]:
            raise ValueError(
                f"{split_name} row {idx}: negative SIIM row in val (SIIM is positives-only); labels={rec['labels']!r}"
            )

    raw_img = rec.get("image_path")
    if not isinstance(raw_img, str) or not raw_img.strip():
        raise ValueError(f"{split_name} row {idx}: missing or empty 'image_path'")

    return pkey, src_canon, ignored_here


def _verify_and_hash_image(image_path: Path, cache: dict[str, str]) -> str:
    """
    Verifies image existence, full decode (`im.load()`), mode in {L, I, I;16, RGB, opaque RGBA},
    and long side == 512 (`--vision-cache`). Returns SHA-256 of decoded pixel bytes.

    Note: these checks cannot prove an image was never contrast-normalized.
    Note: decoded-pixel hashing misses resized or re-encoded copies across patients.
    """
    cache_key = str(image_path.resolve()) if image_path.exists() else str(image_path)
    if cache_key in cache:
        return cache[cache_key]

    if not image_path.is_file():
        raise FileNotFoundError(f"Missing image file: {image_path}")

    try:
        with Image.open(image_path) as im:
            mode = im.mode
            if mode not in ALLOWED_IMAGE_MODES:
                raise ValueError(
                    f"Unsupported image mode {mode!r} for {image_path}; expected one of "
                    f"{sorted(ALLOWED_IMAGE_MODES)} (dataset must be built with --vision-cache)"
                )
            im.load()
            if mode == "RGBA":
                alpha_lo, _ = im.getchannel("A").getextrema()
                if alpha_lo != 255:
                    raise ValueError(
                        f"RGBA image {image_path} has transparent pixels (min alpha {alpha_lo}); "
                        "only fully opaque RGBA is accepted"
                    )
            w, h = im.size
            if min(w, h) <= 0 or max(w, h) != REQUIRED_LONG_SIDE:
                raise ValueError(
                    f"Image {image_path} has size {(w, h)} (long side {max(w, h)} != {REQUIRED_LONG_SIDE}); "
                    "dataset built with --vision-cache is required"
                )
            pixel_bytes = im.tobytes()
            header = f"{mode}:{w}x{h}:".encode("ascii")
            digest = hashlib.sha256(header + pixel_bytes).hexdigest()
    except ValueError:
        raise
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode image {image_path}: {exc}") from exc

    cache[cache_key] = digest
    return digest


def _compute_split_counts(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes row, unique patient, per-source, and per-class statistics for a split."""
    patients: set[str] = set()
    by_source_rows: Counter[str] = Counter()
    by_source_patients: dict[str, set[str]] = defaultdict(set)

    pos_rows = [0] * len(AUX_CLASSES)
    neg_rows = [0] * len(AUX_CLASSES)
    masked_rows = [0] * len(AUX_CLASSES)
    pos_patients: list[set[str]] = [set() for _ in AUX_CLASSES]
    neg_patients: list[set[str]] = [set() for _ in AUX_CLASSES]
    ann_patients: list[set[str]] = [set() for _ in AUX_CLASSES]

    for idx, rec in enumerate(records):
        pkey = _record_patient_key(rec, idx)
        src = canonical_source(rec.get("source"))
        patients.add(pkey)
        by_source_rows[src] += 1
        by_source_patients[src].add(pkey)

        targets = _labels_to_multihot(rec.get("labels", []))
        mask = vision_aux_mask(rec)
        for c_idx in range(len(AUX_CLASSES)):
            if mask[c_idx].item() > 0.5:
                ann_patients[c_idx].add(pkey)
                if targets[c_idx].item() > 0.5:
                    pos_rows[c_idx] += 1
                    pos_patients[c_idx].add(pkey)
                else:
                    neg_rows[c_idx] += 1
                    neg_patients[c_idx].add(pkey)
            else:
                masked_rows[c_idx] += 1

    return {
        "rows": len(records),
        "unique_patients": len(patients),
        "by_source": {
            src: {
                "rows": int(by_source_rows[src]),
                "unique_patients": len(by_source_patients[src]),
            }
            for src in sorted(by_source_rows)
        },
        "by_class": {
            cls: {
                "positives": int(pos_rows[c_idx]),
                "negatives": int(neg_rows[c_idx]),
                "masked_out": int(masked_rows[c_idx]),
                "unique_patients": len(ann_patients[c_idx]),
                "unique_positive_patients": len(pos_patients[c_idx]),
                "unique_negative_patients": len(neg_patients[c_idx]),
            }
            for c_idx, cls in enumerate(AUX_CLASSES)
        },
    }


def _records_to_jsonl_text(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)


def validate_and_split_inputs(
    train_jsonl: str | os.PathLike[str],
    val_jsonl: str | os.PathLike[str],
    exclude_patients_json: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """
    Runs all fail-closed Task 03 Section 1 checks on train/val inputs, splits val by
    patient into val_select and val_calib, verifies 512px decoded images across all
    three splits, and writes `val_select.jsonl`, `val_calib.jsonl`, and
    `data_split_manifest.json` atomically before any model is loaded.

    Limitations explicitly documented:
    - Image checks require valid mode ({L, I, I;16, RGB}), full decode, and 512px
      long side (--vision-cache), but these checks cannot prove an image was never
      contrast-normalized.
    - Cross-patient image duplicate check hashes exact decoded pixels; this misses
      resized or re-encoded copies across patients.
    """
    train_p = Path(train_jsonl)
    val_p = Path(val_jsonl)
    excl_p = Path(exclude_patients_json)

    excluded_ids = load_strict_excluded_patient_ids(excl_p)
    train_records = load_jsonl_records(train_p, name="train")
    val_records = load_jsonl_records(val_p, name="val")

    unknown_uncertain_by_label: Counter[str] = Counter()
    unknown_uncertain_affected_records = 0

    train_pkeys: set[str] = set()
    train_pkeys_stripped: set[str] = set()
    for idx, rec in enumerate(train_records):
        pkey, _, ignored_cnt = _validate_record_metadata(
            rec, idx, "train", excluded_ids, unknown_uncertain_by_label
        )
        if ignored_cnt > 0:
            unknown_uncertain_affected_records += 1
        train_pkeys.add(pkey)
        train_pkeys_stripped.add(pkey.strip())

    val_pkeys: set[str] = set()
    val_pkeys_stripped: set[str] = set()
    for idx, rec in enumerate(val_records):
        pkey, _, ignored_cnt = _validate_record_metadata(
            rec, idx, "val", excluded_ids, unknown_uncertain_by_label
        )
        if ignored_cnt > 0:
            unknown_uncertain_affected_records += 1
        val_pkeys.add(pkey)
        val_pkeys_stripped.add(pkey.strip())

    overlap = train_pkeys.intersection(val_pkeys) | train_pkeys_stripped.intersection(val_pkeys_stripped)
    if overlap:
        raise ValueError(
            f"Train and val share patient key(s): {sorted(overlap)[:10]}"
        )

    if unknown_uncertain_by_label:
        LOGGER.warning(
            "Ignored %d unknown uncertain_labels entries across %d record(s): %s",
            sum(unknown_uncertain_by_label.values()),
            unknown_uncertain_affected_records,
            dict(sorted(unknown_uncertain_by_label.items())),
        )

    val_select_records, val_calib_records = split_val_by_patient(val_records)
    if not val_select_records or not val_calib_records:
        raise ValueError(
            f"Validation patient split produced an empty half: "
            f"val_select={len(val_select_records)}, val_calib={len(val_calib_records)}"
        )

    img_hash_cache: dict[str, str] = {}
    pixel_hash_patients: dict[str, set[str]] = defaultdict(set)
    pixel_hash_locations: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    for split_label, recs in (
        ("train", train_records),
        ("val_select", val_select_records),
        ("val_calib", val_calib_records),
    ):
        for idx, rec in enumerate(recs):
            pkey = _record_patient_key(rec, idx).strip()
            img_p = Path(str(rec["image_path"]))
            digest = _verify_and_hash_image(img_p, img_hash_cache)
            pixel_hash_patients[digest].add(pkey)
            pixel_hash_locations[digest].append((split_label, pkey, str(img_p)))

    dup_cross_patient = {h: sorted(pkeys) for h, pkeys in pixel_hash_patients.items() if len(pkeys) > 1}
    if dup_cross_patient:
        sample_h = next(iter(sorted(dup_cross_patient)))
        sample_locs = pixel_hash_locations[sample_h][:4]
        raise ValueError(
            f"Identical decoded image pixels shared across different patients "
            f"(patients={dup_cross_patient[sample_h]}, examples={sample_locs})"
        )

    input_hashes = {
        "train_jsonl": {"path": str(train_p), "sha256": sha256_file(train_p), "rows": len(train_records)},
        "val_jsonl": {"path": str(val_p), "sha256": sha256_file(val_p), "rows": len(val_records)},
        "exclude_patients_json": {
            "path": str(excl_p),
            "sha256": sha256_file(excl_p),
            "count": len(excluded_ids),
        },
    }

    val_select_text = _records_to_jsonl_text(val_select_records)
    val_calib_text = _records_to_jsonl_text(val_calib_records)
    val_select_sha = hashlib.sha256(val_select_text.encode("utf-8")).hexdigest()
    val_calib_sha = hashlib.sha256(val_calib_text.encode("utf-8")).hexdigest()

    split_hashes = {
        "val_select_jsonl": {"sha256": val_select_sha, "rows": len(val_select_records)},
        "val_calib_jsonl": {"sha256": val_calib_sha, "rows": len(val_calib_records)},
    }

    counts = {
        "train": _compute_split_counts(train_records),
        "val_select": _compute_split_counts(val_select_records),
        "val_calib": _compute_split_counts(val_calib_records),
    }

    manifest: dict[str, Any] = {
        "split_rule": f'records with val_role keep it; otherwise sha256("{VAL_SPLIT_SALT}" + patient_key)[0] % 2 == 0 -> val_select else val_calib',
        "split_salt": VAL_SPLIT_SALT,
        "inputs": input_hashes,
        "splits": split_hashes,
        "counts": counts,
        "unknown_uncertain_labels_warnings": {
            "total_ignored": int(sum(unknown_uncertain_by_label.values())),
            "affected_records": int(unknown_uncertain_affected_records),
            "by_label": {k: int(v) for k, v in sorted(unknown_uncertain_by_label.items())},
        },
        "verification_notes": [
            "512px/mode/full-decode checks cannot prove an image was never contrast-normalized.",
            "Exact decoded pixel hashing across patients misses resized or re-encoded copies.",
        ],
    }

    val_select_path: Path | None = None
    val_calib_path: Path | None = None
    manifest_path: Path | None = None
    if write_outputs and output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        val_select_path = atomic_write_text(out_p / "val_select.jsonl", val_select_text)
        val_calib_path = atomic_write_text(out_p / "val_calib.jsonl", val_calib_text)
        manifest["splits"]["val_select_jsonl"]["path"] = str(val_select_path)
        manifest["splits"]["val_calib_jsonl"]["path"] = str(val_calib_path)
        manifest_path = atomic_write_json(out_p / "data_split_manifest.json", manifest)

    return {
        "train_records": train_records,
        "val_select_records": val_select_records,
        "val_calib_records": val_calib_records,
        "input_hashes": input_hashes,
        "split_hashes": split_hashes,
        "manifest": manifest,
        "val_select_path": str(val_select_path) if val_select_path is not None else None,
        "val_calib_path": str(val_calib_path) if val_calib_path is not None else None,
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
    }


TRAIN_AUGMENTATIONS = ("v31", "mild")


def _augment_cxr_mild(image: Image.Image, image_size: int, aug_variant: int = 0) -> Image.Image:
    """
    Study 3 training augmentation (non-flip). Compared with v3.1's `_augment_cxr_nonflip` it drops the
    224-384 px downscale-and-back (p=0.5), which erased small findings (pneumothorax rims, nodules, fractures):
      - small affine: rotation +-5 deg, scale 0.90-1.10, translation +-3% (p=0.7; black fill like the letterbox)
      - light JPEG re-compression quality 85-95 (p=0.2)
      - brightness & contrast jitter 0.90-1.10 (p=0.7; oversampled copies always jittered)
    NEVER flips, so left/right laterality stays exact. Output size is always (image_size, image_size).
    """
    import io
    import random

    from PIL import ImageEnhance

    resample = getattr(Image, "Resampling", Image).BILINEAR
    if aug_variant > 0 or random.random() < 0.70:
        angle = random.uniform(-5.0, 5.0)
        scale = random.uniform(0.90, 1.10)
        tx = random.uniform(-0.03, 0.03) * image_size
        ty = random.uniform(-0.03, 0.03) * image_size
        import math as _m

        cx = cy = image_size / 2.0
        a = _m.radians(angle)
        cos_a, sin_a = _m.cos(a) / scale, _m.sin(a) / scale
        # inverse affine (output -> input) around the centre
        coeffs = (cos_a, sin_a, cx - cos_a * (cx + tx) - sin_a * (cy + ty),
                  -sin_a, cos_a, cy + sin_a * (cx + tx) - cos_a * (cy + ty))
        image = image.transform((image_size, image_size), Image.AFFINE, coeffs, resample=resample, fillcolor=(0, 0, 0))
    if random.random() < 0.20:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=random.randint(85, 95))
        buf.seek(0)
        with Image.open(buf) as jpeg_img:
            image = jpeg_img.convert("RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), resample)
    if aug_variant > 0 or random.random() < 0.70:
        variant_shift = (((aug_variant % 5) - 2) * 0.015) if aug_variant > 0 else 0.0
        b_factor = max(0.90, min(1.10, random.uniform(0.90, 1.10) + variant_shift))
        c_factor = max(0.90, min(1.10, random.uniform(0.90, 1.10) - variant_shift))
        image = ImageEnhance.Brightness(image).enhance(b_factor)
        image = ImageEnhance.Contrast(image).enhance(c_factor)
    return image


class VisionCoreDataset(Dataset):
    """
    Loads preprocessed 512px images via `preprocess_to_rgb_image`, applies non-flip
    augmentation ONLY when `is_train=True`, and returns tensors and masks cleanly.
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        image_size: int = RAD_DINO_IMAGE_SIZE,
        is_train: bool = False,
        augmentation: str = "v31",
    ) -> None:
        if augmentation not in TRAIN_AUGMENTATIONS:
            raise ValueError(f"augmentation must be one of {TRAIN_AUGMENTATIONS}, got {augmentation!r}")
        self.records = list(records)
        self.image_size = int(image_size)
        self.is_train = bool(is_train)
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        image = preprocess_to_rgb_image(rec["image_path"], self.image_size)
        if self.is_train:
            aug_variant = int(rec.get("aug_variant", 0))
            aug_fn = _augment_cxr_mild if self.augmentation == "mild" else _augment_cxr_nonflip
            image = aug_fn(image, self.image_size, aug_variant=aug_variant)
            assert image.size == (self.image_size, self.image_size), (
                f"Expected augmented image size {(self.image_size, self.image_size)}, got {image.size}"
            )
        pixel_values = rgb_image_to_tensor(image)
        labels = list(rec.get("labels", []))
        targets = _labels_to_multihot(labels)
        mask = vision_aux_mask(rec)
        return {
            "pixel_values": pixel_values,
            "targets": targets,
            "mask": mask,
            "source": canonical_source(rec.get("source")),
            "patient_key": _record_patient_key(rec, idx),
        }


def _worker_init_fn(_worker_id: int) -> None:
    """Seeds Python random and NumPy from PyTorch's per-worker, per-epoch initial seed."""
    import random

    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def _make_worker_init_fn(_base_seed: int | None = None):
    """Returns picklable worker_init_fn (compatible with macOS spawn multiprocessing)."""
    return _worker_init_fn


def build_dataloaders(
    train_records: list[dict[str, Any]],
    val_select_records: list[dict[str, Any]],
    image_size: int = RAD_DINO_IMAGE_SIZE,
    batch_size: int = 16,
    num_workers: int = 2,
    seed: int = 42,
    generator: torch.Generator | None = None,
    augmentation: str = "v31",
) -> tuple[DataLoader, DataLoader, torch.Generator]:
    """
    Constructs train and val_select DataLoaders (`val_calib` is NEVER opened here).
    """
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    train_ds = VisionCoreDataset(train_records, image_size=image_size, is_train=True, augmentation=augmentation)
    val_ds = VisionCoreDataset(val_select_records, image_size=image_size, is_train=False)

    pin = torch.cuda.is_available()
    nw = max(0, int(num_workers))
    worker_fn = _make_worker_init_fn(int(seed)) if nw > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=False,
        generator=generator,
        worker_init_fn=worker_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=False,
        worker_init_fn=worker_fn,
    )
    return train_loader, val_loader, generator
