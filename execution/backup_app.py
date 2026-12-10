"""
Backup report path for the app (app.py): the RAD-DINO Vision Core + calibrated thresholds + template report,
i.e. exactly what the locked test scores (`detect_findings` -> `select_reported_classes` -> `write_report`).

Folder layout (BACKUP_MODEL_DIR): vision_core.pt and a calibration folder's thresholds.json
(flat, two_stage_f1_v1 or two_stage_f1_parent_v1). If go_no_go_calibrated.json is present it must say
PASS_VALIDATION, otherwise the app labels the output "not validated".
Research use only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from execution.vision_inference import detect_findings, load_thresholds

STATUS_WORDS = {"high": "above strict threshold", "moderate": "above listing threshold",
                "implied": "implied by a related finding"}
# Display rule (report-only, fixed 2026-12-10): a listed finding whose out-of-fold precision in reliability.json is
# below this is shown as a low-reliability suggestion. The scored report text is unchanged.
LOW_RELIABILITY_PRECISION = 0.30
# localize_from_cam_grid returns fixed, label-based zones for these (see localize_spatial_map), and a device's zone
# is not a position; the UI says so instead of implying the model located them.
FIXED_ZONE_CLASSES = {"Cardiomegaly", "Enlarged Cardiomediastinum", "Hernia", "Edema", "Emphysema"}


def display_zone(cls: str, zone: str | None) -> str:
    if cls == "Support Devices":
        return "device position not assessed"
    if not zone:
        return "location not localised"
    return f"{zone} (typical location, not localised)" if cls in FIXED_ZONE_CLASSES else zone
_CMAP_STOPS = np.array([0.0, 0.35, 0.6, 0.8, 1.0])
_CMAP_RGB = np.array([[40, 60, 200], [0, 190, 230], [120, 230, 90], [255, 210, 0], [235, 40, 30]], dtype=np.float32)


def heatmap_overlay(model_rgb: Image.Image, map_logits: np.ndarray, letterbox_wh: tuple[int, int],
                    alpha_max: float = 0.55) -> Image.Image:
    """
    Overlays one class's spatial logit grid on the image the model saw, cropped to the unpadded anatomy.
    Evidence = sigmoid(map) above its median (the same evidence `localize_spatial_map` uses), scaled to 0..1;
    weak evidence stays transparent. Shows where the model's evidence is strongest, not validated localization.
    """
    from execution.vision_core import letterbox_crop_box

    size = model_rgb.size[0]
    prob = 1.0 / (1.0 + np.exp(-np.asarray(map_logits, dtype=np.float32)))
    heat = np.asarray(Image.fromarray(prob).resize((size, size), Image.BILINEAR), dtype=np.float32)
    w, h = letterbox_wh
    top, bottom, left, right = letterbox_crop_box(w, h, size) if w != h else (0, size, 0, size)
    heat = heat[top:bottom, left:right]
    base = np.asarray(model_rgb.convert("RGB"), dtype=np.float32)[top:bottom, left:right]
    ev = np.maximum(heat - float(np.median(heat)), 0.0)
    ev = ev / float(ev.max()) if ev.max() > 0 else ev
    rgb = np.stack([np.interp(ev, _CMAP_STOPS, _CMAP_RGB[:, k]) for k in range(3)], axis=-1)
    a = (alpha_max * np.clip((ev - 0.15) / 0.85, 0.0, 1.0))[..., None]
    out = base * (1 - a) + rgb * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def confidence_tier(probability: float, gate: float | None, finding: float | None) -> str:
    """
    How strongly a reported finding is supported:
      high      - the score reaches the class's own abnormality-gate threshold (strict, set from normal X-rays);
      moderate  - reported because the study is abnormal and the score reaches the listing threshold only;
      implied   - reported only as the parent of a reported child (e.g. enlarged cardiomediastinum with cardiomegaly).
    """
    if gate is not None and probability >= gate:
        return "high"
    if finding is not None and probability >= finding:
        return "moderate"
    return "implied"


def _status(probabilities: dict[str, float], thresholds: dict[str, Any], cls: str, listed: set[str]) -> list[str]:
    if "rule" in thresholds:
        gate, finding = thresholds["gate"].get(cls), thresholds["finding"].get(cls)
    else:
        gate = finding = thresholds.get(cls)
    fmt = lambda v: "off" if v is None else f"{v:.3f}"  # noqa: E731
    status = f"Reported: {STATUS_WORDS[confidence_tier(probabilities[cls], gate, finding)]}" if cls in listed else "-"
    return [cls, f"{probabilities[cls]:.3f}", fmt(gate), fmt(finding), status]


def non_diagnostic_reason(image) -> str | None:
    """Same quality rules as the training filter (STUDY4_PREREG.md rule 5); None = usable image."""
    if isinstance(image, (str, Path)):
        from execution.quality_filter import image_quality

        return image_quality(str(image))[1]
    return None  # in-memory images are checked by the caller's loader


# Display-only safety framing adapted from the MedGemma CXR knowledge-transfer review (C11, C15, C16, V7).
# It is added around the template report in the app; write_report's text (what the locked test scores) is unchanged.
PRELIMINARY_NOTE = ("Preliminary AI-generated read for research use only. It is not a diagnosis and must be "
                    "reviewed by a qualified clinician.")
CRITICAL_FINDINGS = {"Pneumothorax": "possible pneumothorax", "Mediastinal Shift": "possible mediastinal shift"}
# "high" only means the score passed the strict gate set from normal X-rays; precision was not validated.
CERTAINTY_WORDS = {"high": "possible, above the strict threshold", "moderate": "possible, above the listing threshold",
                   "implied": "possible, implied by a related finding"}
SCOPE_NOTE = ("Limitations: single frontal view only; lateral views are not supported. Device type and position, "
              "nodule size and comparison with earlier studies are not assessed.")


def safety_sections(listed: list[str], tiers: dict[str, str], not_assessed: list[str]) -> tuple[list[str], list[str]]:
    """Returns (lines above the report, lines below it) for the app display."""
    top = [f"CRITICAL: {CRITICAL_FINDINGS[c]} - needs immediate clinician review."
           for c in listed if c in CRITICAL_FINDINGS]
    bottom = []
    if listed:
        bottom.append("Certainty: " + "; ".join(f"{c}: {CERTAINTY_WORDS[tiers[c]]}" for c in listed) + ".")
    else:
        # Normal-study guard (V7): "normal" only within the stated limits of what was evaluated.
        bottom.append("No abnormality was identified among the evaluated findings, within the limitations below. "
                      "This does not exclude disease.")
    if not_assessed:
        bottom.append("Not assessed by this model (too few validation examples): " + ", ".join(sorted(not_assessed)) + ".")
    if not top:
        bottom.append("No critical flag was raised; this does not rule out pneumothorax.")
    bottom += [SCOPE_NOTE, PRELIMINARY_NOTE]
    return top, bottom


def _thresholds_of(thresholds: dict[str, Any], cls: str) -> tuple[float | None, float | None]:
    if "rule" in thresholds:
        return thresholds["gate"].get(cls), thresholds["finding"].get(cls)
    v = thresholds.get(cls)
    return v, v


class BackupVisionReporter:
    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        from execution.vision_core import load_vision_core  # heavy import only when the backup is used

        d = Path(model_dir)
        gng = d / "go_no_go_calibrated.json"
        self.validated = False
        self.research_point = False
        self.research_macro = None
        if gng.is_file():
            g = json.loads(gng.read_text(encoding="utf-8"))
            self.validated = g.get("overall") == "PASS_VALIDATION"
            self.research_point = g.get("status") == "RESEARCH_OPERATING_POINT"
            self.research_macro = (g.get("cross_fitted") or {}).get("macro_sensitivity_10")
            want = str((g.get("hashes") or {}).get("vision_core_pt_sha256") or "").lower()
            if self.research_point and not want:
                raise ValueError("research operating point without a recorded vision_core.pt sha256")
            if want:
                from execution.vision_data import sha256_file

                if sha256_file(d / "vision_core.pt").lower() != want:
                    raise ValueError("vision_core.pt does not match the model the thresholds were set for")
        self.model, _ = load_vision_core(d / "vision_core.pt", device=device)
        self.thresholds = load_thresholds(d / "thresholds.json")
        self.device = device
        rel = d / "reliability.json"  # optional: execution/practical_check.py output for this operating point
        self.reliability = json.loads(rel.read_text(encoding="utf-8")) if rel.is_file() else {}

    def analyze(self, image) -> tuple[str, list[list[str]]]:
        """`image`: a file path (keeps 12/16-bit X-rays intact) or a PIL image."""
        full = self.analyze_full(image, maps=False)
        return full["text"], full["rows"]

    def analyze_full(self, image, maps: bool = True) -> dict[str, Any]:
        """Text + table (as `analyze`) plus structured parts for the UI: header, critical lines, findings with
        certainty and out-of-fold reliability, and heatmap overlays for each listed finding."""
        reason = non_diagnostic_reason(image)
        if reason:
            msg = (f"NON-DIAGNOSTIC IMAGE ({reason}): the image is unreadable, blank or washed out, so no findings "
                   "are reported. Please upload the original frontal chest X-ray.")
            return {"text": msg, "rows": [], "non_diagnostic": msg, "header": "", "critical": [], "findings": [],
                    "low_reliability": [], "notes": [], "report": "", "overlays": [], "maps": {}}
        res = detect_findings(self.model, image, self.thresholds, device=self.device, return_maps=maps)
        listed = {f["label"] for f in res["findings"]}
        rows = [_status(res["probabilities"], self.thresholds, c, listed)
                for c in sorted(res["probabilities"], key=lambda c: -res["probabilities"][c])]
        if self.validated:
            header = ""
        elif self.research_point:
            got = f" ({self.research_macro:.2f} vs 0.67 over 10 findings)" if self.research_macro is not None else ""
            header = ("[NOT VALIDATED: research operating point; this model missed its validation sensitivity "
                      f"target{got}, so findings can be missed]\n")
        else:
            header = "[NOT VALIDATED: no PASS_VALIDATION go/no-go in the model folder]\n"
        listed_order = [f["label"] for f in res["findings"]]
        tiers = {c: confidence_tier(res["probabilities"][c], *_thresholds_of(self.thresholds, c)) for c in listed_order}
        not_assessed = [c for c in res["probabilities"]
                        if c not in tiers and _thresholds_of(self.thresholds, c) == (None, None)]
        top, bottom = safety_sections(listed_order, tiers, not_assessed)
        text = header + "\n".join([*top, res["report"], "", *bottom])
        items = []
        for f in res["findings"]:
            c = f["label"]
            rel = (self.reliability.get("per_finding") or {}).get(c) or {}
            items.append({"label": c, "zone": display_zone(c, f.get("zone")), "score": res["probabilities"][c],
                          "certainty": CERTAINTY_WORDS[tiers[c]], "sensitivity": rel.get("sensitivity"),
                          "precision": rel.get("precision"),
                          "low_reliability": rel.get("precision") is not None
                          and rel["precision"] < LOW_RELIABILITY_PRECISION})
        overlays, maps_out = [], res.get("spatial_maps") or {}
        if maps_out:
            from execution.vision_core import get_letterbox_meta, preprocess_to_rgb_image

            model_rgb = preprocess_to_rgb_image(image, image_size=int(getattr(self.model, "image_size", 518)))
            meta = get_letterbox_meta(image)
            self._last = (model_rgb, (meta["width"], meta["height"]), maps_out)
            for it in sorted(items, key=lambda i: i["low_reliability"]):  # same order as the UI cards
                overlays.append((heatmap_overlay(model_rgb, maps_out[it["label"]], (meta["width"], meta["height"])),
                                 it["label"]))
        return {"text": text, "rows": rows, "non_diagnostic": None, "header": header.strip(), "critical": top,
                "findings": [i for i in items if not i["low_reliability"]],
                "low_reliability": [i for i in items if i["low_reliability"]], "notes": bottom[1:] if listed_order
                else bottom, "report": res["report"], "overlays": overlays, "maps": maps_out}

    def overlay_for(self, cls: str) -> Image.Image | None:
        """Heatmap for any finding class on the last analysed image (for 'show any finding' in the UI)."""
        last = getattr(self, "_last", None)
        if not last or cls not in last[2]:
            return None
        return heatmap_overlay(last[0], last[2][cls], last[1])
