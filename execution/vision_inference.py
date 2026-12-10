"""
ChestXStudio-VLM: Offline Vision Core Inference & Backup Report Runner (Task 04)
Path: execution/vision_inference.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from execution.report_writer import URGENCY, write_report
from execution.train_rulebook_vlm import AUX_CLASSES, AUX_CLASS_TO_IDX
from execution.vision_core import (
    RAD_DINO_IMAGE_SIZE,
    RadDinoVisionCore,
    get_letterbox_meta,
    localize_spatial_map,
    preprocess_for_vision_core,
)

FINDING_CLASSES: tuple[str, ...] = tuple(cls for cls in AUX_CLASSES if cls != "Normal")
_EXPECTED_FINDING_SET: frozenset[str] = frozenset(FINDING_CLASSES)


def _validate_thresholds(raw: Any) -> dict[str, float | None]:
    if not isinstance(raw, dict):
        raise ValueError(f"Thresholds must be a JSON object/dict, got {type(raw).__name__}")

    for k in raw:
        if not isinstance(k, str):
            raise ValueError(f"Threshold key must be str, got {type(k).__name__}")

    if "Normal" in raw:
        raise ValueError('Thresholds must not contain "Normal".')

    actual_keys = set(raw.keys())
    missing = sorted(_EXPECTED_FINDING_SET - actual_keys)
    extra = sorted(actual_keys - _EXPECTED_FINDING_SET)
    if missing:
        raise ValueError(f"Thresholds missing required class(es): {missing}")
    if extra:
        raise ValueError(f"Thresholds contain unknown class(es): {extra}")

    cleaned: dict[str, float | None] = {}
    for cls in FINDING_CLASSES:
        val = raw[cls]
        if val is None:
            cleaned[cls] = None
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Threshold for {cls!r} must be a number in (0, 1) or null, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0 or fval >= 1.0:
            raise ValueError(f"Threshold for {cls!r} must be strictly in (0, 1), got {fval!r}")
        cleaned[cls] = fval
    return cleaned


from execution.report_parents import TWO_STAGE_PARENT_RULE, TWO_STAGE_RULES, add_report_parents  # noqa: E402


def _validate_any_thresholds(raw: Any) -> dict[str, Any]:
    """
    Flat per-class thresholds (single-threshold rule), or the Study 3 Amendment A two-stage format
    {"rule": "two_stage_f1_v1", "gate": {...}, "finding": {...}} where both maps follow the flat rules and a
    class is null in "finding" exactly when it is null in "gate" (suppressed).
    """
    if isinstance(raw, dict) and "rule" in raw:
        if set(raw) != {"rule", "gate", "finding"} or raw["rule"] not in TWO_STAGE_RULES:
            raise ValueError(f"Two-stage thresholds must be exactly rule/gate/finding with rule in {TWO_STAGE_RULES}")
        gate = _validate_thresholds(raw["gate"])
        finding = _validate_thresholds(raw["finding"])
        mismatch = [c for c in FINDING_CLASSES if (gate[c] is None) != (finding[c] is None)]
        if mismatch:
            raise ValueError(f"Two-stage thresholds: null in only one of gate/finding for {mismatch}")
        return {"rule": raw["rule"], "gate": gate, "finding": finding}
    return _validate_thresholds(raw)


def select_reported_classes(probabilities: dict[str, float], thresholds: dict[str, Any]) -> list[str]:
    """
    Classes a report lists. Flat thresholds: p >= tau. Two-stage: the study is abnormal iff some class reaches
    its gate threshold; then classes reaching their finding threshold are listed (if none, the classes that
    reached their gate threshold). Rule two_stage_f1_parent_v1 also lists parents of listed children.
    """
    if "rule" in thresholds:
        gate, finding = thresholds["gate"], thresholds["finding"]
        crossed = [c for c in FINDING_CLASSES if gate[c] is not None and probabilities[c] >= gate[c]]
        if not crossed:
            return []
        listed = [c for c in FINDING_CLASSES if finding[c] is not None and probabilities[c] >= finding[c]] or crossed
        if thresholds["rule"] == TWO_STAGE_PARENT_RULE:
            return add_report_parents(listed, gate)
        return listed
    return [c for c in FINDING_CLASSES if thresholds[c] is not None and probabilities[c] >= thresholds[c]]


def load_thresholds(path: str | os.PathLike[str]) -> dict[str, Any]:
    """
    Loads and strictly validates operating thresholds from a JSON file: either per-class thresholds for all 25
    finding classes (no "Normal", no missing/extra classes; values strictly in (0, 1) or null = disabled), or
    the two-stage format (see `_validate_any_thresholds`).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Thresholds file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return _validate_any_thresholds(raw)


def _resolve_model_device(model: RadDinoVisionCore, device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    first_param = next(model.parameters(), None)
    if first_param is not None:
        return first_param.device
    return torch.device("cpu")


def detect_findings(
    model: RadDinoVisionCore,
    image_or_path: Image.Image | str | os.PathLike[str],
    thresholds: dict[str, float | None],
    device: str | torch.device | None = None,
    return_maps: bool = False,
) -> dict[str, Any]:
    """
    `return_maps=True` adds "spatial_maps" ({class: 2-D logit grid, numpy}) for display; the rest is unchanged.
    Runs one offline Vision Core forward pass in eval/no_grad mode, thresholds fused
    sigmoid probabilities (ignoring "Normal"), localizes positive classes via
    `localize_spatial_map`, and renders the backup v3 report.
    """
    clean_thresholds = _validate_any_thresholds(thresholds)

    model_classes = list(getattr(model, "classes", []))
    if model_classes != list(AUX_CLASSES):
        raise ValueError(
            f"Model classes mismatch: expected {len(AUX_CLASSES)} AUX_CLASSES, got {len(model_classes)}"
        )

    img_size = int(getattr(model, "image_size", RAD_DINO_IMAGE_SIZE))
    pixel_values = preprocess_for_vision_core(image_or_path, image_size=img_size).unsqueeze(0)
    letterbox_meta = get_letterbox_meta(image_or_path)

    target_device = _resolve_model_device(model, device)
    if device is not None:
        first_param = next(model.parameters(), None)
        if first_param is None or first_param.device != target_device:
            model = model.to(device=target_device)

    pixel_values = pixel_values.to(device=target_device, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        logits, spatial_maps = model(pixel_values)

    if logits.ndim != 2 or logits.shape != (1, len(AUX_CLASSES)):
        raise ValueError(f"Expected logits shape (1, {len(AUX_CLASSES)}), got {tuple(logits.shape)}")
    if spatial_maps.ndim != 4 or spatial_maps.shape[:2] != (1, len(AUX_CLASSES)):
        raise ValueError(f"Expected spatial_maps shape (1, {len(AUX_CLASSES)}, H, W), got {tuple(spatial_maps.shape)}")
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(spatial_maps).all()):
        raise ValueError("Model returned non-finite logits or spatial maps.")

    probs_1d = torch.sigmoid(logits[0].float()).detach().cpu()
    probabilities: dict[str, float] = {
        cls: float(probs_1d[AUX_CLASS_TO_IDX[cls]].item()) for cls in FINDING_CLASSES
    }

    findings: list[dict[str, str]] = []
    for cls in select_reported_classes(probabilities, clean_thresholds):
        cls_idx = AUX_CLASS_TO_IDX[cls]
        zone = localize_spatial_map(
            spatial_maps[0, cls_idx],
            cls,
            letterbox_meta=letterbox_meta,
            image_size=img_size,
        )
        findings.append({"label": cls, "zone": zone})

    findings.sort(key=lambda item: (URGENCY[item["label"]], item["label"]))
    report = write_report(findings)

    out = {
        "findings": findings,
        "probabilities": probabilities,
        "report": report,
    }
    if return_maps:
        maps_np = spatial_maps[0].detach().float().cpu().numpy()
        out["spatial_maps"] = {cls: maps_np[AUX_CLASS_TO_IDX[cls]] for cls in FINDING_CLASSES}
    return out


def _load_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Manifest file is empty.")

    if manifest_path.suffix.lower() != ".jsonl" and text.startswith("["):
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise ValueError("JSON manifest must be a list of objects.")
    else:
        rows = []
        for line_no, raw in enumerate(text.splitlines(), start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Manifest row {line_no} is not a JSON object.")
            rows.append(obj)

    if not rows:
        raise ValueError("Manifest contains no rows.")

    parsed_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {idx} must be a JSON object.")
        study_id = row.get("study_id") or row.get("id")
        if not isinstance(study_id, str) or not study_id.strip():
            raise ValueError(f"Manifest row {idx} missing valid 'study_id'.")
        img_path = row.get("image_path") or row.get("path")
        if not isinstance(img_path, str) or not img_path.strip():
            raise ValueError(f"Manifest row {idx} missing valid 'image_path'.")
        parsed_rows.append({"study_id": study_id.strip(), "image_path": img_path})
    return parsed_rows


def run_backup_on_manifest(
    model: RadDinoVisionCore,
    thresholds: dict[str, float | None],
    manifest_path: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    device: str | torch.device | None = None,
) -> Path:
    """
    Runs `detect_findings` on every study in `manifest_path` and writes JSONL rows
    with `{"study_id", "report"}` ONLY. Refuses to overwrite an existing `out_path`.
    """
    out_p = Path(out_path)
    if out_p.exists():
        raise FileExistsError("Refusing to overwrite existing output file.")

    clean_thresholds = _validate_any_thresholds(thresholds)
    rows = _load_manifest_rows(Path(manifest_path))

    out_lines: list[str] = []
    for row in rows:
        res = detect_findings(model, row["image_path"], clean_thresholds, device=device)
        payload = {
            "study_id": row["study_id"],
            "report": res["report"],
        }
        out_lines.append(json.dumps(payload, ensure_ascii=False) + "\n")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        raise FileExistsError("Refusing to overwrite existing output file.")
    with open(out_p, "x", encoding="utf-8") as handle:
        handle.write("".join(out_lines))
    return out_p
