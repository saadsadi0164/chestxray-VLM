"""
ChestXStudio-VLM: Multi-Dataset Ingestion & 5-Rule CoT Training Data Synthesizer
Path: execution/build_rulebook_dataset.py

Converts multi-institutional chest X-ray datasets (ChestX-Det, PadChest-GR,
CheXpert, SIIM-Pneumothorax, VinDr-CXR, or custom JSONL) into strictly formatted
5-Rule Clinical Rulebook training samples for SmolVLM-500M-Instruct.

Upgrades in v2 audited synthesizer:
1. Disk-safe HuggingFace streaming (`streaming=True`) + on-the-fly 512x512 RGB JPEG
   caching into `--img-cache-dir` (safe for Kaggle's 20 GB /kaggle/working cap).
2. Patient/image-level train/val splitting BEFORE oversampling or mode expansion
   (zero data leakage between train.jsonl and val.jsonl).
3. Word-boundary canonical label matching (fixes "ild" matching inside "mild" and
   blocks negated raw labels).
4. 3-Mode "Rulebook + Authenticator" training mix:
   - 40% Pure-Image CoT
   - 35% CAD-Aligned Verification
   - 25% CAD-Authenticator Hard Negatives / Rejection (Normal FP, Abnormal Distractor,
     and Laterality Flip subtypes) using identical CAD prompt phrasing so the VLM
     must inspect pixels rather than memorize prompt cues.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from execution.imaging import image_size_from_header, load_xray_image, normalize_cxr_to_rgb  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# =====================================================================
# 0. PROMPTS (single source of truth for training AND inference)
# =====================================================================
# WARNING: any change to these strings invalidates already-trained v2 adapters.
SYSTEM_RULEBOOK = (
    "You are an expert diagnostic chest X-ray AI radiologist following the 5-Rule Clinical Rulebook:\n"
    "1. Systematic Search: Evaluate airways, lungs/pleura, mediastinum, heart, and bones.\n"
    "2. Observation Before Etiology: Describe physical visual findings FIRST before stating the diagnosis.\n"
    "3. Spatial Grounding: Include the exact anatomical location for every positive finding.\n"
    "4. Explicit Negatives: State the absence of unmentioned critical acute pathologies "
    "(pneumothorax, pleural effusion, focal consolidation, pulmonary edema).\n"
    "5. Uncertainty Calibration: Use calibrated diagnostic phrasing when findings are mild or overlapping.\n\n"
    "Format the report in these exact 3 sections:\n"
    "1. Systematic Visual Findings\n"
    "2. Spatial Localization\n"
    "3. Clinical Impression"
)
# v3 rulebook (evidence-only). Selected automatically for adapters whose rulebook_v2.json says version 3.
SYSTEM_RULEBOOK_V3 = (
    "You are a chest X-ray reading assistant following the 5-Rule Clinical Rulebook:\n"
    "1. Systematic Search: review lines and devices, lungs, pleura, heart and mediastinum, and bones, in that order.\n"
    "2. Observation Before Etiology: describe what is visible before naming a diagnosis.\n"
    "3. Spatial Grounding: give the side and lung zone of every positive finding.\n"
    "4. Explicit Negatives: state when pneumothorax, pleural effusion, consolidation, pulmonary edema, "
    "or fracture is not seen.\n"
    "5. Evidence Only: report only what is visible on this image. Never mention prior studies, comparisons, "
    "measurements, or clinical history, and never repeat a CAD alert that the image does not show. "
    "If the image is not a diagnostic chest radiograph, say that it is non-diagnostic.\n\n"
    "Format the report in these exact 3 sections:\n"
    "1. Systematic Visual Findings\n"
    "2. Spatial Localization\n"
    "3. Clinical Impression"
)
LATEST_RULEBOOK_VERSION = 3
PURE_USER_PROMPT = "Analyze this chest X-ray step-by-step according to the 5-Rule Clinical Rulebook."


def system_prompt_for(rulebook_version: int) -> str:
    """System prompt an adapter was trained with (v2 and v3 differ; user prompts are shared)."""
    return SYSTEM_RULEBOOK_V3 if int(rulebook_version) >= 3 else SYSTEM_RULEBOOK
NO_CAD_FINDINGS_SUMMARY = "No acute cardiopulmonary pathology detected above Dual-Gate threshold"
MAX_CAD_PROMPT_FINDINGS = 4

# =====================================================================
# 1. UNIFIED THORACIC PATHOLOGY & OBSERVATION ONTOLOGY (25 ETIOLOGIES)
# =====================================================================
PATHOLOGY_ONTOLOGY: dict[str, dict[str, Any]] = {
    "Pneumothorax": {
        "aliases": ["pneumothorax", "ptx"],
        "observation": "a fine visceral pleural line with peripheral radiolucency and absence of distal pulmonary vascular markings",
        "neg_visual": "intact peripheral pulmonary vascular markings extending to the chest wall without a visible visceral pleural line",
        "clinical_name": "pneumothorax",
        "urgency": 1,
        "default_zone": "apical/lateral pleural space",
    },
    "Effusion": {
        "aliases": ["effusion", "pleural effusion"],
        "observation": "homogeneous dependent opacity blunting the costophrenic angle with a concave meniscus contour",
        "neg_visual": "sharp, clear costophrenic angles without dependent meniscus blunting",
        "clinical_name": "pleural effusion",
        "urgency": 2,
        "default_zone": "lower pleural space and costophrenic recess",
    },
    "Consolidation": {
        "aliases": ["consolidation", "airspace consolidation"],
        "observation": "confluent homogeneous parenchymal airspace opacification obscuring underlying pulmonary vessels",
        "neg_visual": "clear, well-aerated lung parenchyma without confluent airspace opacification",
        "clinical_name": "focal consolidation",
        "urgency": 3,
        "default_zone": "pulmonary parenchymal zone",
    },
    "Pneumonia": {
        "aliases": ["pneumonia"],
        "observation": "patchy-to-confluent alveolar airspace opacity with ill-defined borders",
        "neg_visual": "no focal alveolar airspace opacity to suggest infectious consolidation",
        "clinical_name": "pneumonia / infectious airspace process",
        "urgency": 3,
        "default_zone": "pulmonary parenchyma",
    },
    "Edema": {
        "aliases": ["edema", "pulmonary edema", "vascular congestion"],
        "observation": "perihilar haziness, indistinct pulmonary vascular margins, and cephalization of upper-lobe vessels",
        "neg_visual": "crisp pulmonary vascular margins without perihilar haziness or Kerley lines",
        "clinical_name": "pulmonary edema / vascular congestion",
        "urgency": 3,
        "default_zone": "bilateral perihilar and basilar lung fields",
    },
    "Atelectasis": {
        "aliases": ["atelectasis", "linear atelectasis", "subsegmental atelectasis"],
        "observation": "linear or wedge-shaped parenchymal density accompanied by subtle regional volume loss",
        "neg_visual": "preserved lung volumes without linear or wedge-shaped parenchymal collapse",
        "clinical_name": "atelectasis",
        "urgency": 5,
        "default_zone": "mid-to-lower lung zone",
    },
    "Cardiomegaly": {
        "aliases": ["cardiomegaly"],
        "observation": "transverse enlargement of the cardiac silhouette with cardiothoracic ratio exceeding 0.50",
        "neg_visual": "a normal cardiac silhouette with cardiothoracic ratio within normal limits",
        "clinical_name": "cardiomegaly",
        "urgency": 4,
        "default_zone": "central mediastinum and cardiac silhouette",
    },
    "Enlarged Cardiomediastinum": {
        "aliases": ["enlarged cardiomediastinum", "mediastinal widening", "widened mediastinum"],
        "observation": "widened superior and central cardiomediastinal contour",
        "neg_visual": "a normal superior and central cardiomediastinal contour without widening",
        "clinical_name": "enlarged cardiomediastinal silhouette",
        "urgency": 4,
        "default_zone": "central mediastinum",
    },
    "Aortic Enlargement": {
        "aliases": ["aortic enlargement", "aortic tortuosity", "aortic unfolding", "aortic elongation", "prominent aorta"],
        "observation": "prominence and tortuous unfolding of the thoracic aortic knob contour",
        "neg_visual": "an unremarkable thoracic aortic knob contour without abnormal unfolding",
        "clinical_name": "aortic enlargement / tortuosity",
        "urgency": 6,
        "default_zone": "superior mediastinum / aortic arch",
    },
    "Mediastinal Shift": {
        "aliases": ["mediastinal shift", "tracheal deviation"],
        "observation": "lateral displacement of the trachea and central mediastinal structures",
        "neg_visual": "a midline trachea and normally positioned central mediastinal structures",
        "clinical_name": "mediastinal shift",
        "urgency": 1,
        "default_zone": "central mediastinum",
    },
    "Lung Opacity": {
        "aliases": ["lung opacity", "airspace opacity", "pulmonary opacity"],
        "observation": "focal or patchy parenchymal opacity partially obscuring vascular markings",
        "neg_visual": "uniformly aerated lung fields without focal parenchymal opacity",
        "clinical_name": "pulmonary airspace opacity",
        "urgency": 5,
        "default_zone": "lung parenchyma",
    },
    "Infiltration": {
        "aliases": ["infiltration", "infiltrate"],
        "observation": "ill-defined patchy interstitial and alveolar parenchymal opacification",
        "neg_visual": "clear lung fields without patchy alveolar or interstitial infiltrate",
        "clinical_name": "pulmonary infiltrate",
        "urgency": 5,
        "default_zone": "lung parenchyma",
    },
    "ILD": {
        "aliases": ["ild", "interstitial lung disease", "reticular opacity", "interstitial pattern"],
        "observation": "diffuse reticular and reticulonodular interstitial markings throughout the parenchyma",
        "neg_visual": "normal bronchovascular markings without diffuse reticular interstitial thickening",
        "clinical_name": "interstitial lung abnormality",
        "urgency": 5,
        "default_zone": "bilateral lung fields",
    },
    "Mass": {
        "aliases": ["mass", "pulmonary mass", "lung mass"],
        "observation": "discrete rounded or lobulated focal opacity measuring greater than 3 cm",
        "neg_visual": "no discrete rounded or lobulated pulmonary mass lesion",
        "clinical_name": "pulmonary mass",
        "urgency": 2,
        "default_zone": "pulmonary parenchyma",
    },
    "Nodule": {
        "aliases": ["nodule", "nodule/mass", "diffuse nodule", "pulmonary nodule"],
        "observation": "circumscribed focal nodular radio-opacity with distinct parenchymal borders",
        "neg_visual": "no discrete focal pulmonary nodule identified",
        "clinical_name": "pulmonary nodule",
        "urgency": 3,
        "default_zone": "pulmonary parenchyma",
    },
    "Lung Cavity": {
        "aliases": ["lung cavity", "cavitation", "cavitary lesion"],
        "observation": "thick-walled parenchymal opacity containing a central radiolucent air-filled cavity",
        "neg_visual": "no thick-walled cavitary parenchymal lesion",
        "clinical_name": "cavitary pulmonary lesion",
        "urgency": 2,
        "default_zone": "upper-to-mid lung zone",
    },
    "Lung Cyst": {
        "aliases": ["lung cyst", "bulla", "bleb"],
        "observation": "thin-walled circumscribed radiolucent air space within the parenchyma",
        "neg_visual": "no circumscribed thin-walled pulmonary cyst or bulla",
        "clinical_name": "pulmonary cyst / bulla",
        "urgency": 6,
        "default_zone": "lung parenchyma",
    },
    "Lung Lesion": {
        "aliases": ["lung lesion", "other lesion", "lesion"],
        "observation": "focal parenchymal lesion distorting local pulmonary architecture",
        "neg_visual": "no discrete focal parenchymal lesion",
        "clinical_name": "focal pulmonary lesion",
        "urgency": 4,
        "default_zone": "lung parenchyma",
    },
    "Emphysema": {
        "aliases": ["emphysema", "hyperinflation", "copd"],
        "observation": "hyperinflated bilateral lung fields with increased radiolucency and flattened hemidiaphragms",
        "neg_visual": "normal lung volumes and smoothly domed hemidiaphragms without hyperinflation",
        "clinical_name": "pulmonary emphysema / hyperinflation",
        "urgency": 5,
        "default_zone": "bilateral lung fields",
    },
    "Fibrosis": {
        "aliases": ["fibrosis", "pulmonary fibrosis"],
        "observation": "coarse linear reticular bands with parenchymal architectural distortion and traction",
        "neg_visual": "no coarse fibrotic reticular scarring or architectural distortion",
        "clinical_name": "pulmonary fibrosis",
        "urgency": 5,
        "default_zone": "lung parenchyma",
    },
    "Pleural Thickening": {
        "aliases": ["pleural thickening", "pleural_thickening", "apical cap", "apical pleural thickening"],
        "observation": "focal linear thickening along the peripheral or apical pleural margin",
        "neg_visual": "smooth peripheral and apical pleural margins without focal thickening",
        "clinical_name": "pleural thickening",
        "urgency": 6,
        "default_zone": "peripheral pleural margin",
    },
    "Calcification": {
        "aliases": ["calcification", "calcified granuloma", "aortic calcification", "granuloma"],
        "observation": "well-defined high-attenuation punctate or curvilinear calcific density",
        "neg_visual": "no suspicious focal parenchymal calcification",
        "clinical_name": "thoracic calcification / calcified granuloma",
        "urgency": 7,
        "default_zone": "lung parenchyma or aortic arch",
    },
    "Fracture": {
        "aliases": ["fracture", "rib fracture", "clavicle fracture"],
        "observation": "focal cortical step-off and lucency disrupting the osseous contour",
        "neg_visual": "intact cortical margins across the visualized ribs and clavicles without acute fracture",
        "clinical_name": "rib or clavicular fracture",
        "urgency": 3,
        "default_zone": "osseous thoracic cage",
    },
    "Hernia": {
        "aliases": ["hernia", "hiatal hernia"],
        "observation": "retrocardiac soft-tissue/gas-containing density projecting above the diaphragm",
        "neg_visual": "an unremarkable retrocardiac region without hiatal herniation",
        "clinical_name": "hiatal hernia",
        "urgency": 6,
        "default_zone": "retrocardiac lower mediastinum",
    },
    "Support Devices": {
        "aliases": [
            "support devices", "pacemaker", "endotracheal tube", "central line",
            "chest tube", "catheter", "sternotomy", "prosthesis",
        ],
        "observation": "radiopaque medical hardware / support device projecting over the thorax",
        "neg_visual": "no radiopaque intrathoracic tubes, lines, or implanted hardware",
        "clinical_name": "thoracic support device",
        "urgency": 7,
        "default_zone": "mediastinum / thoracic wall",
    },
}

# Labels whose location is anatomically fixed, so the zone text is never a guess.
_MIDLINE_LABELS = {"Cardiomegaly", "Enlarged Cardiomediastinum", "Mediastinal Shift", "Aortic Enlargement", "Hernia"}

# v3 observations: no measurements or thresholds the model cannot read off a radiograph.
_V3_OBSERVATION_OVERRIDES = {
    "Cardiomegaly": "transverse enlargement of the cardiac silhouette relative to the thoracic width",
    "Mass": "a discrete rounded or lobulated focal opacity, larger than a nodule",
}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canon, _meta in PATHOLOGY_ONTOLOGY.items():
    _ALIAS_TO_CANONICAL[_canon.lower()] = _canon
    for _alias in _meta["aliases"]:
        _ALIAS_TO_CANONICAL[_alias.lower()] = _canon

# Longest aliases first + strict word boundaries so "ild" never matches inside "mild"
_SORTED_ALIAS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)"), canon)
    for alias, canon in sorted(_ALIAS_TO_CANONICAL.items(), key=lambda kv: len(kv[0]), reverse=True)
]

_NEGATED_RAW_PREFIXES = ("no ", "without ", "negative for ", "normal ", "unchanged normal")

# High-value distractors used for Mode 3 false-positive CAD alerts
_DISTRACTOR_POOL: list[str] = [
    "Pneumothorax",
    "Effusion",
    "Consolidation",
    "Edema",
    "Cardiomegaly",
    "Mass",
    "Nodule",
    "Atelectasis",
    "Fracture",
    "Emphysema",
    "Fibrosis",
    "Pleural Thickening",
]

_DISTRACTOR_ZONES_BASE: dict[str, list[str]] = {
    "Pneumothorax": ["right apical pleural space", "right apicolateral pleural space"],
    "Effusion": ["right costophrenic angle and lower pleural space"],
    "Consolidation": ["right lower lung zone / lung base", "right mid lung zone"],
    "Edema": ["bilateral perihilar and basilar lung fields"],
    "Cardiomegaly": ["central mediastinum and cardiac silhouette"],
    "Mass": ["right upper lung zone (apical)", "right mid lung zone"],
    "Nodule": ["right mid lung zone", "right upper lung zone (apical)"],
    "Atelectasis": ["right lower lung zone / lung base"],
    "Fracture": ["right osseous thoracic cage"],
    "Emphysema": ["bilateral lung fields"],
    "Fibrosis": ["bilateral lung fields"],
    "Pleural Thickening": ["right apical pleural margin"],
}


def _with_mirrored_sides(zones: list[str]) -> list[str]:
    """Adds the left/right mirror of every lateral zone so fake CAD alerts are laterality-balanced."""
    out: list[str] = []
    for z in zones:
        for cand in (z, _flip_laterality(z)):
            if cand and cand not in out:
                out.append(cand)
    return out




def canonicalize_label(raw_label: str) -> str | None:
    """Maps raw dataset label names into the unified 25-pathology ontology safely."""
    cleaned = raw_label.strip().lower().replace("_", " ")
    if not cleaned or cleaned in ("no finding", "normal", "none", "unchanged", "suboptimal study"):
        return None
    if cleaned.startswith(_NEGATED_RAW_PREFIXES):
        return None
    if cleaned in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[cleaned]
    for pattern, canon in _SORTED_ALIAS_PATTERNS:
        if pattern.search(cleaned):
            return canon
    return None


# =====================================================================
# 2. BOUNDING-BOX -> ANATOMICAL ZONE GROUNDING (RULE 3)
# =====================================================================
def bbox_to_anatomical_zone(
    bbox: list[float] | tuple[float, float, float, float] | None,
    canonical_label: str,
    img_w: int = 1,
    img_h: int = 1,
) -> str:
    """
    Converts pixel or normalized [x1, y1, x2, y2] bounding boxes into
    radiographically accurate anatomical zones.
    Note: Image-left (cx < 0.5) is Patient's RIGHT; Image-right (cx >= 0.5) is Patient's LEFT.
    """
    if canonical_label in ("Cardiomegaly", "Enlarged Cardiomediastinum", "Mediastinal Shift"):
        return "central mediastinum and cardiac silhouette"
    if canonical_label == "Aortic Enlargement":
        return "superior mediastinum / left aortic arch"
    if canonical_label == "Hernia":
        return "retrocardiac lower mediastinal space"

    if not bbox or len(bbox) != 4:
        return PATHOLOGY_ONTOLOGY[canonical_label]["default_zone"]

    x1, y1, x2, y2 = [float(v) for v in bbox]
    if max(x1, y1, x2, y2) > 1.5:
        x1 /= max(img_w, 1)
        x2 /= max(img_w, 1)
        y1 /= max(img_h, 1)
        y2 /= max(img_h, 1)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    span_x = abs(x2 - x1)

    if span_x > 0.60 or (0.43 <= cx <= 0.57 and canonical_label in ("Edema", "Emphysema", "ILD")):
        side = "bilateral"
    elif cx < 0.45:
        side = "right"
    elif cx > 0.55:
        side = "left"
    else:
        side = "central/parahilar"

    if canonical_label == "Pneumothorax":
        if cy < 0.35:
            return f"{side} apical pleural space"
        if cy < 0.65:
            return f"{side} apicolateral pleural space"
        return f"{side} lateral and basilar pleural space"

    if canonical_label == "Effusion":
        if cy >= 0.50:
            return f"{side} costophrenic angle and lower pleural space"
        return f"{side} pleural space"

    if cy < 0.34:
        zone = "upper lung zone (apical)"
    elif cy < 0.66:
        zone = "mid lung zone"
    else:
        zone = "lower lung zone / lung base"

    if side == "central/parahilar":
        return f"central perihilar {zone}"
    return f"{side} {zone}"


def _flip_laterality(zone: str) -> str | None:
    """Flips right <-> left in an anatomical zone string for Mode 3c laterality hard negatives."""
    has_right = bool(re.search(r"\bright\b", zone, flags=re.IGNORECASE))
    has_left = bool(re.search(r"\bleft\b", zone, flags=re.IGNORECASE))
    if has_right == has_left:
        return None
    tmp = re.sub(r"\bright\b", "__SIDE_SWAP__", zone, flags=re.IGNORECASE)
    tmp = re.sub(r"\bleft\b", "right", tmp, flags=re.IGNORECASE)
    return tmp.replace("__SIDE_SWAP__", "left")


# Fake CAD alert zones: every lateral zone appears on BOTH sides (an unbalanced table taught the
# model that right-sided alerts are more often false).
_DISTRACTOR_ZONES: dict[str, list[str]] = {c: _with_mirrored_sides(z) for c, z in _DISTRACTOR_ZONES_BASE.items()}


# =====================================================================
# 3. STRICT 5-RULE REPORT SYNTHESIZER & VALIDATOR
# =====================================================================
def build_rulebook_target(
    findings: list[dict[str, Any]],
    raw_report_note: str | None = None,
    rejected_cad_notes: list[str] | None = None,
) -> str:
    """
    Synthesizes a strictly rule-compliant 3-section radiological report from
    grounded dataset annotations (`findings`: [{label, zone}]).
    Optional `rejected_cad_notes` adds visual refutation sentences in Section 1
    for Mode 3 (CAD-Authenticator Rejection) without contaminating Sections 2-3.
    """
    deduped: dict[str, dict[str, Any]] = {}
    for item in findings:
        canon = canonicalize_label(item["label"])
        if not canon:
            continue
        zone = item.get("zone") or PATHOLOGY_ONTOLOGY[canon]["default_zone"]
        if canon not in deduped:
            deduped[canon] = {
                "canon": canon,
                "zones": [zone],
                "urgency": PATHOLOGY_ONTOLOGY[canon]["urgency"],
            }
        elif zone not in deduped[canon]["zones"]:
            deduped[canon]["zones"].append(zone)

    ordered = sorted(deduped.values(), key=lambda x: x["urgency"])
    present_canons = {x["canon"] for x in ordered}

    # Rule 4: Explicit Negatives for acute emergencies not present
    acute_neg_checks = [
        ({"Pneumothorax"}, "pneumothorax"),
        ({"Effusion"}, "pleural effusion"),
        ({"Consolidation", "Pneumonia", "Lung Opacity"}, "focal lobar consolidation"),
        ({"Edema"}, "pulmonary edema"),
        ({"Fracture"}, "acute osseous fracture"),
    ]
    explicit_negatives = [
        name for keys, name in acute_neg_checks
        if not (keys & present_canons)
    ]
    if explicit_negatives:
        neg_sentence = f"No radiographic evidence of {', '.join(explicit_negatives)}."
    else:
        neg_sentence = "No radiographic evidence of free subdiaphragmatic air."

    refutation_block = " ".join(note.strip() for note in (rejected_cad_notes or []) if note.strip())

    if not ordered:
        sec1_parts = [
            "The trachea and central airways are midline and patent.",
            "Bilateral lung fields are well-aerated and clear without focal airspace opacity or pleural abnormality.",
            "The cardiomediastinal silhouette is normal in size and contour, and the thoracic skeleton is intact.",
        ]
        if refutation_block:
            sec1_parts.append(refutation_block)
        sec1_parts.append(neg_sentence)
        sec1 = " ".join(sec1_parts)
        sec2 = "Bilateral lung fields, costophrenic angles, central mediastinum, and osseous structures (unremarkable)."
        sec3 = "No acute cardiopulmonary abnormality identified on this frontal chest radiograph."
    else:
        obs_sentences: list[str] = ["The trachea and central airways are midline and patent."]
        loc_entries: list[str] = []
        imp_entries: list[str] = []

        for idx, entry in enumerate(ordered, start=1):
            canon = entry["canon"]
            meta = PATHOLOGY_ONTOLOGY[canon]
            zone_str = " and ".join(entry["zones"][:2])
            obs_sentences.append(
                f"Visual inspection shows {meta['observation']} within the {zone_str}."
            )
            loc_entries.append(f"{meta['clinical_name'].capitalize()}: {zone_str}")
            imp_entries.append(
                f"{idx}. Radiographic findings are consistent with {meta['clinical_name']} "
                f"involving the {zone_str}."
            )

        if not ({"Cardiomegaly", "Enlarged Cardiomediastinum", "Aortic Enlargement"} & present_canons):
            obs_sentences.append("The cardiomediastinal silhouette is within normal limits.")
        if raw_report_note:
            clean_note = raw_report_note.strip().rstrip(".")
            if 10 < len(clean_note) < 160:
                obs_sentences.append(f"{clean_note}.")
        if refutation_block:
            obs_sentences.append(refutation_block)
        obs_sentences.append(neg_sentence)

        sec1 = " ".join(obs_sentences)
        sec2 = "; ".join(loc_entries) + "."
        sec3 = "\n".join(imp_entries) + "\nClinical correlation is recommended."

    return (
        f"1. Systematic Visual Findings:\n{sec1}\n\n"
        f"2. Spatial Localization:\n{sec2}\n\n"
        f"3. Clinical Impression:\n{sec3}"
    )


NON_DIAGNOSTIC_REPORT = (
    "1. Systematic Visual Findings:\n"
    "The image is non-diagnostic: no interpretable chest anatomy is visible, so no structure can be assessed.\n\n"
    "2. Spatial Localization:\n"
    "Not assessable.\n\n"
    "3. Clinical Impression:\n"
    "Non-diagnostic image. No radiographic findings can be reported; repeat imaging is required."
)
_EXPLICIT_NEGATIVE_RE = re.compile(
    r"\bno (?:radiographic evidence of|acute|pneumothorax|pleural effusion|focal consolidation|"
    r"pulmonary edema|pulmonary nodule|support devices)\b|\bnormal cardiac size\b",
    flags=re.IGNORECASE,
)


def is_non_diagnostic_report(report: str) -> bool:
    return "non-diagnostic" in (report or "").lower()


def validate_rulebook_compliance(report: str, require_negative: bool = True) -> tuple[bool, list[str]]:
    """Programmatically audits a generated/target report against the 5-rule protocol."""
    errors: list[str] = []
    required_headers = [
        "1. Systematic Visual Findings:",
        "2. Spatial Localization:",
        "3. Clinical Impression:",
    ]
    positions = [report.find(h) for h in required_headers]
    for h, pos in zip(required_headers, positions):
        if pos == -1:
            errors.append(f"Missing section header: {h}")
    if all(p != -1 for p in positions) and not (positions[0] < positions[1] < positions[2]):
        errors.append("Sections out of order (Observation must precede Impression).")

    if require_negative and not is_non_diagnostic_report(report) and not _EXPLICIT_NEGATIVE_RE.search(report):
        errors.append("Missing explicit negative statement (Rule 4).")

    return (len(errors) == 0), errors


_SECTION_HEADERS = {
    "findings": "1. Systematic Visual Findings:",
    "localization": "2. Spatial Localization:",
    "impression": "3. Clinical Impression:",
}
_CAD_REFUTATION_RE = re.compile(r"cad (?:additionally )?flagged suspected [^.]*\.?", flags=re.IGNORECASE)
_RULE4_NEGATIVE_RE = re.compile(r"no radiographic evidence of [^.]*\.?", flags=re.IGNORECASE)

# Clinical names sorted longest-first so a longer name is consumed before any shorter overlap.
_CLINICAL_NAME_TO_CANON: list[tuple[str, str]] = sorted(
    ((meta["clinical_name"].lower(), canon) for canon, meta in PATHOLOGY_ONTOLOGY.items()),
    key=lambda kv: len(kv[0]),
    reverse=True,
)


def split_report_sections(report: str) -> dict[str, str]:
    """Splits a 3-section rulebook report into {'findings', 'localization', 'impression'} (missing -> '')."""
    out = {key: "" for key in _SECTION_HEADERS}
    positions = sorted(
        (report.find(header), key, header) for key, header in _SECTION_HEADERS.items() if report.find(header) != -1
    )
    for i, (pos, key, header) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(report)
        out[key] = report[pos + len(header):end].strip()
    return out


def clinical_names_to_labels(text: str) -> list[str]:
    """Returns canonical labels whose exact ontology clinical_name appears in `text` (in order of appearance)."""
    low = text.lower()
    hits: list[tuple[int, str]] = []
    for name, canon in _CLINICAL_NAME_TO_CANON:
        idx = low.find(name)
        if idx != -1:
            hits.append((idx, canon))
            low = low.replace(name, " " * len(name))
    return [canon for _, canon in sorted(hits)]


def parse_report_findings(report: str) -> dict[str, str | None]:
    """
    Extracts the findings a rulebook report ASSERTS, as {canonical_label: zone_or_None}.

    Only Section 2 (Localization) and Section 3 (Impression) are read, because Section 1 also
    contains Rule-4 negatives and CAD refutations ("CAD flagged suspected X ...; however ...").
    If the sections are missing (malformed generation), the whole text is used with those
    negative/refutation phrases stripped first.
    """
    sections = split_report_sections(report)
    loc_text, imp_text = sections["localization"], sections["impression"]
    if not loc_text and not imp_text:
        cleaned = _RULE4_NEGATIVE_RE.sub(" ", _CAD_REFUTATION_RE.sub(" ", report))
        return {canon: None for canon in clinical_names_to_labels(cleaned)}

    found: dict[str, str | None] = {}
    for entry in re.split(r";|\n", loc_text):
        name, sep, zone = entry.partition(":")
        if not sep:
            continue
        for canon in clinical_names_to_labels(name):
            found.setdefault(canon, zone.strip().rstrip(".") or None)
    for canon in clinical_names_to_labels(imp_text):
        found.setdefault(canon, None)
    return found


def check_report_consistency(report: str) -> list[str]:
    """
    Internal-consistency check for a generated report (no image needed): every finding in the
    Impression must be localized in Section 2 and vice versa, and Section 2/3 must not assert
    a finding that Section 1 explicitly negates.
    """
    if is_non_diagnostic_report(report):
        return []
    sections = split_report_sections(report)
    loc = set(clinical_names_to_labels(sections["localization"]))
    imp = set(clinical_names_to_labels(sections["impression"]))
    problems: list[str] = []
    if imp - loc:
        problems.append("Impression names finding(s) missing from Spatial Localization: " + ", ".join(sorted(imp - loc)))
    if loc - imp:
        problems.append("Spatial Localization lists finding(s) missing from the Impression: " + ", ".join(sorted(loc - imp)))
    negated_text = " ".join(
        m.group(0) for m in re.finditer(r"(?:^|(?<=[.:]\s))No [^.\n]*", sections["findings"], flags=re.MULTILINE)
    )
    negated = {c for c in clinical_names_to_labels(negated_text)}
    if (loc | imp) & negated:
        problems.append("Finding(s) both asserted and negated: " + ", ".join(sorted((loc | imp) & negated)))
    return problems


def extract_cad_prompt_labels(user_text: str) -> list[str]:
    """Recovers the canonical labels named in a 'Candidate Ensemble CAD findings: ...' prompt."""
    match = re.search(r"Candidate Ensemble CAD findings:\s*(.+?)\.\n", user_text, flags=re.DOTALL)
    if not match:
        return []
    return clinical_names_to_labels(match.group(1))


# =====================================================================
# 3b. v3 EVIDENCE-ONLY TARGETS (statement-level supervision)
# =====================================================================
# Region-by-region Section 1 (short, fixed order) — long narrative context measurably reduces
# image reliance, so each region gets one short line. Each negative phrase lists the label sets
# that verify it (any alternative fully verified-absent) and the positives that suppress it.
_V3_REGIONS: list[tuple[str, set[str], list[tuple[str, list[set[str]], set[str]]]]] = [
    ("Lines and devices", {"Support Devices"}, [
        ("No support devices are visible.", [{"Support Devices"}], {"Support Devices"}),
    ]),
    ("Lungs", {
        "Consolidation", "Pneumonia", "Lung Opacity", "Infiltration", "Edema", "Atelectasis", "Mass", "Nodule",
        "Lung Lesion", "Lung Cavity", "Lung Cyst", "Emphysema", "Fibrosis", "ILD", "Calcification",
    }, [
        ("No focal consolidation.", [{"Consolidation", "Lung Opacity"}, {"Consolidation", "Pneumonia"}],
         {"Consolidation", "Pneumonia", "Lung Opacity", "Infiltration"}),
        ("No pulmonary nodule or mass.", [{"Nodule", "Mass"}, {"Lung Lesion"}], {"Nodule", "Mass", "Lung Lesion"}),
        ("No pulmonary edema.", [{"Edema"}], {"Edema"}),
    ]),
    ("Pleura", {"Pneumothorax", "Effusion", "Pleural Thickening"}, [
        ("No pneumothorax.", [{"Pneumothorax"}], {"Pneumothorax"}),
        ("No pleural effusion.", [{"Effusion"}], {"Effusion"}),
    ]),
    ("Heart and mediastinum", {
        "Cardiomegaly", "Enlarged Cardiomediastinum", "Aortic Enlargement", "Mediastinal Shift", "Hernia",
    }, [
        ("Normal cardiac size.", [{"Cardiomegaly"}], {"Cardiomegaly"}),
    ]),
    ("Bones", {"Fracture"}, [
        ("No acute fracture is visible.", [{"Fracture"}], {"Fracture"}),
    ]),
]
V3_REGION_NAMES = [r[0] for r in _V3_REGIONS] + ["CAD check"]


class _TargetWriter:
    """Accumulates target text and records character spans that must NOT be supervised."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.length = 0
        self.unsupervised: list[list[int]] = []

    def add(self, text: str, supervised: bool = True) -> None:
        if not text:
            return
        if not supervised:
            if self.unsupervised and self.unsupervised[-1][1] == self.length:
                self.unsupervised[-1][1] += len(text)  # merge adjacent spans
            else:
                self.unsupervised.append([self.length, self.length + len(text)])
        self.parts.append(text)
        self.length += len(text)

    @property
    def text(self) -> str:
        return "".join(self.parts)


def resolve_label_scope(record: dict[str, Any]) -> set[str]:
    """Classes the record's source verifies (positive or absent). Missing scope -> positives only."""
    scope = record.get("label_scope")
    positives = {f["label"] for f in record.get("findings") or []}
    if scope == "all":
        return set(PATHOLOGY_ONTOLOGY)
    if not scope or scope == "positives_only":
        return positives
    return {c for c in (canonicalize_label(str(x)) or str(x) for x in scope) if c in PATHOLOGY_ONTOLOGY} | positives


def verified_negatives(record: dict[str, Any]) -> set[str]:
    positives = {f["label"] for f in record.get("findings") or []}
    return resolve_label_scope(record) - positives


def _dedup_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[str, dict[str, Any]] = {}
    for item in findings:
        canon = canonicalize_label(item["label"])
        if not canon:
            continue
        zone = item.get("zone") or PATHOLOGY_ONTOLOGY[canon]["default_zone"]
        grounded = bool(item.get("grounded", True)) and bool(item.get("zone"))
        entry = deduped.setdefault(canon, {"canon": canon, "zones": [], "grounded": False,
                                           "urgency": PATHOLOGY_ONTOLOGY[canon]["urgency"]})
        if zone not in entry["zones"]:
            entry["zones"].append(zone)
        entry["grounded"] = entry["grounded"] or grounded
    return sorted(deduped.values(), key=lambda x: x["urgency"])


_V3_NEGATIVE_CLASSES: dict[str, set[str]] = {
    "No support devices are visible.": {"Support Devices"},
    "No focal consolidation.": {"Consolidation"},
    "No pulmonary nodule or mass.": {"Nodule", "Mass"},
    "No pulmonary edema.": {"Edema"},
    "No pneumothorax.": {"Pneumothorax"},
    "No pleural effusion.": {"Effusion"},
    "Normal cardiac size.": {"Cardiomegaly"},
    "No acute fracture is visible.": {"Fracture"},
}


def verified_absent_from_target(text: str, unsupervised_spans: list[list[int]] | None) -> set[str]:
    """Recovers the label-verified absent classes of a v3 sample from its supervised negative phrases."""
    spans = unsupervised_spans or []
    absent: set[str] = set()
    for phrase, classes in _V3_NEGATIVE_CLASSES.items():
        start = text.find(phrase)
        while start != -1:
            end = start + len(phrase)
            if not any(a < end and b > start for a, b in spans):
                absent |= classes
            start = text.find(phrase, end)
    return absent


def build_rulebook_target_v3(
    record: dict[str, Any],
    rejected_cad: list[tuple[str, str]] | None = None,
    missed_cad: list[str] | None = None,
) -> tuple[str, list[list[int]]]:
    """
    Evidence-only v3 target. Returns (report_text, unsupervised_char_spans).

    Every statement is supervised only if the dataset label supports it:
      - positives: always (zones only when grounded by a box/mask/side annotation),
      - negatives: only for classes the source verifies as absent (`label_scope`),
      - "normal" summary lines: only when every region negative is verified.
    No measurements, priors or airway claims are ever emitted.
    `rejected_cad`: [(canon, zone)] false CAD alerts (must be verified-absent classes).
    `missed_cad`: canons that were present but omitted from the CAD prompt.
    """
    findings = _dedup_findings(record.get("findings") or [])
    present = {f["canon"] for f in findings}
    negatives = verified_negatives(record)
    w = _TargetWriter()

    def zone_text(entry: dict[str, Any]) -> tuple[str, bool]:
        return " and ".join(entry["zones"][:2]), entry["grounded"]

    w.add("1. Systematic Visual Findings:\n")
    all_region_negatives_verified = True
    any_negative_emitted = False
    for region, region_classes, neg_items in _V3_REGIONS:
        w.add(f"{region}: ")
        first = True
        for entry in findings:
            if entry["canon"] not in region_classes:
                continue
            meta = PATHOLOGY_ONTOLOGY[entry["canon"]]
            obs = _V3_OBSERVATION_OVERRIDES.get(entry["canon"], meta["observation"])
            zt, grounded = zone_text(entry)
            w.add(("" if first else " ") + f"Visual inspection shows {obs} within the ")
            w.add(zt, supervised=grounded)
            w.add(f" ({meta['clinical_name']}).")
            first = False
        for phrase, verify_alts, suppressed_by in neg_items:
            if present & suppressed_by:
                continue
            verified = any(alt <= negatives for alt in verify_alts)
            all_region_negatives_verified &= verified
            any_negative_emitted = True
            w.add(("" if first else " ") + phrase, supervised=verified)
            first = False
        if first:
            w.add("No abnormality identified.", supervised=False)
        w.add("\n")

    for canon, zone in rejected_cad or []:
        meta = PATHOLOGY_ONTOLOGY[canon]
        w.add(
            f"CAD check: CAD flagged suspected {meta['clinical_name']} at the {zone}; however, direct visual "
            f"evaluation does not substantiate this alert, showing {meta['neg_visual']}.\n"
        )
    for canon in missed_cad or []:
        entry = next(e for e in findings if e["canon"] == canon)
        zt, grounded = zone_text(entry)
        w.add(f"CAD check: CAD did not flag the {PATHOLOGY_ONTOLOGY[canon]['clinical_name']} within the ")
        w.add(zt, supervised=grounded)
        w.add(", which is visible on direct inspection.\n")

    w.add("\n2. Spatial Localization:\n")
    if not findings:
        w.add("No focal abnormality to localize.", supervised=all_region_negatives_verified)
        w.add("\n\n3. Clinical Impression:\n")
        w.add("No acute cardiopulmonary abnormality identified on this frontal chest radiograph.",
              supervised=all_region_negatives_verified)
    else:
        for i, entry in enumerate(findings):
            zt, grounded = zone_text(entry)
            w.add(("; " if i else "") + f"{PATHOLOGY_ONTOLOGY[entry['canon']]['clinical_name'].capitalize()}: ")
            w.add(zt, supervised=grounded)
        w.add(".\n\n3. Clinical Impression:\n")
        for i, entry in enumerate(findings, start=1):
            zt, grounded = zone_text(entry)
            w.add(f"{i}. Radiographic findings are consistent with {PATHOLOGY_ONTOLOGY[entry['canon']]['clinical_name']} involving the ")
            w.add(zt, supervised=grounded)
            w.add(".\n")
        w.add("Clinical correlation is recommended.")

    text = w.text
    ok, errs = validate_rulebook_compliance(text, require_negative=any_negative_emitted)
    if not ok:
        raise ValueError(f"v3 target failed rulebook validation: {errs}")
    return text, w.unsupervised


# =====================================================================
# 4. DISK-SAFE STREAMING DATASET LOADERS
# =====================================================================
# Verified 0-indexed pixel IDs for natealberti/ChestX-Det masks (10=Nodule missing & merged into 12 upstream;
# ID 12 is intentionally excluded from mask fallback so Nodules are NEVER mislabeled as Pneumothorax).
# Classes ChestX-Det annotates exhaustively (absence of a box == verified absent).
CHESTX_DET_SCOPE: set[str] = {
    "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Nodule", "Effusion",
    "Emphysema", "Fibrosis", "Fracture", "Mass", "Pleural Thickening", "Pneumothorax",
}

CHESTX_DET_ID2LABEL: dict[int, str] = {
    0: "Atelectasis",
    1: "Calcification",
    2: "Cardiomegaly",
    3: "Consolidation",
    4: "Diffuse Nodule",
    5: "Effusion",
    6: "Emphysema",
    7: "Fibrosis",
    8: "Fracture",
    9: "Mass",
    11: "Pleural Thickening",
}


def _save_resized_image(pil_img: Any, out_path: Path, image_size: int = 512) -> str:
    """Saves a uniformly normalized 512x512 RGB JPEG (~40 KB). Atomic, so a killed run never leaves a truncated file."""
    if not out_path.exists():
        rgb = normalize_cxr_to_rgb(pil_img, image_size=image_size)
        tmp_path = out_path.with_name(out_path.name + ".part")
        rgb.save(tmp_path, format="JPEG", quality=95)
        os.replace(tmp_path, out_path)
    return str(out_path)


def _fast_image_fingerprint(pil_img: Any) -> str:
    """Computes a fast 10-char hash to group multi-sentence PadChest-GR rows belonging to one radiograph."""
    import hashlib
    import numpy as np

    arr = np.asarray(pil_img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape[:2]
    thumb = arr[:: max(1, h // 32), :: max(1, w // 32)]
    return hashlib.md5(thumb.tobytes()).hexdigest()[:10]


def _extract_mask_boxes(binary_mask: Any, min_pixels: int = 16) -> list[list[float]]:
    """Extracts per-instance connected-component bounding boxes so multi-focal lesions stay spatially accurate."""
    import numpy as np

    labeled = None
    n_comp = 0
    try:
        from scipy.ndimage import label as cc_label
        labeled, n_comp = cc_label(binary_mask)
    except Exception:
        try:
            from skimage.measure import label as sk_label
            labeled = sk_label(binary_mask, connectivity=2)
            n_comp = int(labeled.max())
        except Exception:
            labeled = None

    boxes: list[list[float]] = []
    if labeled is not None and n_comp > 0:
        for comp_id in range(1, n_comp + 1):
            ys, xs = np.where(labeled == comp_id)
            if len(xs) < min_pixels:
                continue
            boxes.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])

    if not boxes:
        ys, xs = np.where(binary_mask)
        if len(xs) > 0:
            boxes.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
    return boxes


def _merge_component_zones(zones: list[str], canon: str) -> list[str]:
    """Deduplicates per-component zones and cleanly collapses matched left+right pairs into bilateral."""
    uniq = list(dict.fromkeys(zones))
    if len(uniq) <= 1:
        return uniq

    has_right = any(z.startswith("right ") for z in uniq)
    has_left = any(z.startswith("left ") for z in uniq)
    if has_right and has_left:
        suffixes = set()
        for z in uniq:
            if z.startswith("right "):
                suffixes.add(z[len("right "):])
            elif z.startswith("left "):
                suffixes.add(z[len("left "):])
        if len(suffixes) == 1:
            return [f"bilateral {next(iter(suffixes))}"]
        default_z = PATHOLOGY_ONTOLOGY[canon]["default_zone"]
        return [default_z if "bilateral" in default_z else "bilateral lung fields"]
    return uniq[:2]


def _parse_padchest_locations(locs: Any) -> str:
    """Safely parses PadChest-GR locations whether stored as a list or stringified list."""
    import ast

    if isinstance(locs, str):
        s_loc = locs.strip()
        if s_loc.startswith("["):
            try:
                locs = ast.literal_eval(s_loc)
            except Exception:
                locs = []
        else:
            locs = [s_loc] if s_loc else []
    elif not isinstance(locs, list):
        locs = []

    flat: list[str] = []
    for x in locs:
        if isinstance(x, (list, tuple)):
            flat.extend(str(y).strip() for y in x if str(y).strip())
        elif str(x).strip():
            flat.append(str(x).strip())
    return ", ".join(dict.fromkeys(flat))


def _normalize_padchest_zone(loc_str: str, canon: str) -> str:
    """Maps PadChest-GR free-text location tokens into our exact canonical anatomical zone grammar."""
    default_z = PATHOLOGY_ONTOLOGY[canon]["default_zone"]
    if canon in ("Cardiomegaly", "Enlarged Cardiomediastinum", "Aortic Enlargement", "Hernia", "Support Devices"):
        return default_z

    s = (loc_str or "").lower()
    if not s:
        return default_z

    has_r = bool(re.search(r"\bright\b", s))
    has_l = bool(re.search(r"\bleft\b", s))
    if "bilateral" in s or (has_r and has_l):
        side = "bilateral"
    elif has_r:
        side = "right"
    elif has_l:
        side = "left"
    else:
        side = ""

    if canon == "Effusion":
        return f"{side} costophrenic angle and lower pleural space" if side else default_z
    if canon == "Pneumothorax":
        return f"{side} apical pleural space" if side else default_z
    if canon == "Pleural Thickening":
        return f"{side} pleural space" if side else default_z
    if canon == "Fracture":
        return f"{side} osseous thoracic cage" if side else default_z

    if any(k in s for k in ("apical", "apex", "upper", "superior")):
        level = "upper lung zone (apical)"
    elif any(k in s for k in ("basal", "base", "lower", "inferior", "costophrenic")):
        level = "lower lung zone / lung base"
    elif any(k in s for k in ("mid", "middle", "hilar", "perihilar")):
        level = "mid lung zone"
    else:
        level = ""

    if side and level:
        return f"{side} {level}"
    if side:
        return f"{side} lung fields" if side == "bilateral" else f"{side} lung field"
    return default_z


def _fetch_official_chestx_det_json(split: str) -> list[dict[str, Any]] | None:
    """Fetches official Deepwise ChestX-Det multi-label box annotations to recover uncorrupted Nodule/Pneumothorax/Consolidation."""
    import urllib.request

    fname = "ChestX_Det_train.json" if split == "train" else "ChestX_Det_test.json"
    for branch in ("main", "master"):
        url = f"https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/{branch}/{fname}"
        try:
            raw = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
            data = json.loads(raw)
            if isinstance(data, list) and data:
                return data
        except Exception:
            continue
    return None


def _findings_from_deepwise_item(item: dict[str, Any], img_w: int, img_h: int) -> list[dict[str, Any]]:
    """Converts one official Deepwise ChestX-Det JSON record (syms + boxes) into canonical grounded findings."""
    syms = item.get("syms") or []
    boxes = item.get("boxes") or []
    by_canon: dict[str, list[str]] = defaultdict(list)

    for i, sym in enumerate(syms):
        canon = canonicalize_label(str(sym))
        if not canon:
            continue
        box = boxes[i] if i < len(boxes) and isinstance(boxes[i], (list, tuple)) and len(boxes[i]) == 4 else None
        if box is not None:
            eff_w = max(float(img_w), float(box[2]), 1.0)
            eff_h = max(float(img_h), float(box[3]), 1.0)
            by_canon[canon].append(bbox_to_anatomical_zone(box, canon, img_w=eff_w, img_h=eff_h))
        else:
            by_canon.setdefault(canon, [])

    findings: list[dict[str, Any]] = []
    for canon, zones in by_canon.items():
        if not zones:
            findings.append({"label": canon, "zone": PATHOLOGY_ONTOLOGY[canon]["default_zone"], "grounded": False})
            continue
        for z in _merge_component_zones(zones, canon):
            findings.append({"label": canon, "zone": z, "grounded": True})
    return findings


def load_chestx_det_hf(
    max_samples: int | None = None,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    split: str = "train",
    streaming: bool = True,
) -> list[dict[str, Any]]:
    """
    Streams natealberti/ChestX-Det with uniform normalization and mathematically verified
    1-to-1 official Deepwise JSON recovery (recovers uncorrupted Nodule, Pneumothorax,
    and occluded Consolidations; falls back safely to verified 0-indexed mask IDs 0..9, 11).
    """
    import numpy as np
    from datasets import load_dataset

    print(f"[Loader] Streaming ChestX-Det ({split}, uniform norm + verified 0-indexed labels)...", flush=True)
    ds = load_dataset("natealberti/ChestX-Det", split=split, streaming=streaming)
    records: list[dict[str, Any]] = []
    mask_sigs: list[tuple[bool, bool, bool, int, int]] = []
    out_img_dir = Path(img_cache_dir) / f"chestx_det_{split}"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(ds):
        if max_samples and len(records) >= max_samples:
            break
        pil_img = row.get("image")
        lbl_img = row.get("label")
        if pil_img is None:
            continue
        img_w, img_h = pil_img.size
        img_file = _save_resized_image(pil_img, out_img_dir / f"chestx_det_{split}_{idx:06d}.jpg", image_size)

        findings: list[dict[str, Any]] = []
        uniq_set: set[int] = set()
        if lbl_img is not None:
            lbl_arr = np.asarray(lbl_img)
            if lbl_arr.ndim == 3:
                lbl_arr = lbl_arr[..., 0]
            for uid in np.unique(lbl_arr):
                uid_int = int(uid)
                if uid_int == 255:
                    continue
                uniq_set.add(uid_int)
                if uid_int not in CHESTX_DET_ID2LABEL:
                    continue
                canon = canonicalize_label(CHESTX_DET_ID2LABEL[uid_int])
                if not canon:
                    continue
                comp_boxes = _extract_mask_boxes(lbl_arr == uid_int, min_pixels=16)
                comp_zones = [bbox_to_anatomical_zone(b, canon, img_w=img_w, img_h=img_h) for b in comp_boxes]
                for z in _merge_component_zones(comp_zones, canon):
                    findings.append({"label": canon, "zone": z, "grounded": True})

        mask_sigs.append((len(uniq_set) == 0, 2 in uniq_set, 5 in uniq_set, img_w, img_h))
        records.append({
            "source": f"ChestX-Det-{split}",
            "group_id": f"chestx_det_{split}_{idx:06d}",
            "image_path": img_file,
            "findings": findings,
            # Mask fallback cannot see Nodule (merged upstream) or Pneumothorax (corrupted ID 12).
            "label_scope": sorted(CHESTX_DET_SCOPE - {"Nodule", "Pneumothorax"}),
        })
        if len(records) % 250 == 0:
            print(f"  [ChestX-Det-{split}] {len(records)} cached...", flush=True)

    # Attempt mathematically verified 1-to-1 upgrade to official Deepwise multi-label boxes
    official = _fetch_official_chestx_det_json(split)
    if official and len(records) <= len(official):
        candidates = [
            ("native", official[: len(records)]),
            ("filename_sorted", sorted(official, key=lambda x: str(x.get("file_name", "")))[: len(records)]),
        ]
        n = max(1, len(records))
        for order_name, cand in candidates:
            empty_ok = sum(sig[0] == (len(it.get("syms") or []) == 0) for sig, it in zip(mask_sigs, cand)) / n
            cardio_ok = sum(sig[1] == ("Cardiomegaly" in (it.get("syms") or [])) for sig, it in zip(mask_sigs, cand)) / n
            eff_ok = sum(sig[2] == ("Effusion" in (it.get("syms") or [])) for sig, it in zip(mask_sigs, cand)) / n
            if empty_ok >= 0.99 and cardio_ok >= 0.98 and eff_ok >= 0.95:
                for rec, sig, it in zip(records, mask_sigs, cand):
                    rec["findings"] = _findings_from_deepwise_item(it, sig[3], sig[4])
                    rec["label_scope"] = sorted(CHESTX_DET_SCOPE)
                print(
                    f"[Loader] ChestX-Det ({split}): VERIFIED 1-to-1 official Deepwise JSON ({order_name}: "
                    f"empty={empty_ok:.1%}, cardio={cardio_ok:.1%}, eff={eff_ok:.1%}) -> uncorrupted 13-class boxes active!",
                    flush=True,
                )
                break
        else:
            print(
                f"[Loader] ChestX-Det ({split}): official JSON order differed; using verified 0-indexed mask fallback "
                "(IDs 0..9, 11; corrupted ID 12 skipped).",
                flush=True,
            )

    print(f"[Loader] ChestX-Det ({split}): loaded {len(records)} studies", flush=True)
    return records


def load_chexpert_hf(
    max_samples: int | None = None,
    frontal_only: bool = True,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    streaming: bool = True,
) -> list[dict[str, Any]]:
    """
    Streams danjacobellis/chexpert with verified HuggingFace ClassLabel mapping:
      0 = unlabeled, 1 = uncertain, 2 = absent, 3 = present (Frontal/Lateral: 0 = Frontal).
    """
    from datasets import load_dataset

    print("[Loader] Streaming CheXpert (train, frontal only, verified 1=uncertain/2=absent/3=present)...", flush=True)
    ds = load_dataset("danjacobellis/chexpert", split="train", streaming=streaming)
    chex_cols = [
        "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
        "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
        "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
    ]
    out_img_dir = Path(img_cache_dir) / "chexpert"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(ds):
        if max_samples and len(records) >= max_samples:
            break
        fl_val = str(row.get("Frontal/Lateral", "")).strip().lower()
        if frontal_only and fl_val not in ("0", "frontal"):
            continue
        pil_img = row.get("image")
        if pil_img is None:
            continue

        findings = []
        has_uncertain = False
        scope: set[str] = set()
        uncertain: set[str] = set()
        no_finding = row.get("No Finding") == 3 or str(row.get("No Finding")).strip() == "3"
        for col in chex_cols:
            val = str(row.get(col)).strip()
            canon = canonicalize_label(col)
            if val == "3":
                if canon:
                    # CheXpert has no localization: the default zone is NOT grounded (never supervised).
                    findings.append({
                        "label": canon,
                        "zone": PATHOLOGY_ONTOLOGY[canon]["default_zone"],
                        "grounded": canon in _MIDLINE_LABELS,
                    })
                    scope.add(canon)
            elif val == "1":
                has_uncertain = True
                if canon:
                    uncertain.add(canon)
            elif canon and (val == "2" or (no_finding and val in ("0", "None", ""))):
                scope.add(canon)  # explicitly negative in the report (or study labeled "No Finding")

        if not findings and (not no_finding or has_uncertain):
            continue
        scope -= uncertain

        img_file = _save_resized_image(pil_img, out_img_dir / f"chexpert_{idx:06d}.jpg", image_size)
        raw_path = str(row.get("Path") or row.get("path") or "")
        pat_match = re.search(r"patient\d+", raw_path, flags=re.IGNORECASE)
        group_id = f"chexpert_{pat_match.group(0).lower()}" if pat_match else f"chexpert_{idx:06d}"

        demographics: dict[str, Any] = {}
        sex = str(row.get("Sex") or "").strip()
        if sex in ("Male", "Female"):
            demographics["sex"] = sex
        try:
            demographics["age"] = int(float(row.get("Age")))
        except (TypeError, ValueError):
            pass
        records.append({
            "source": "CheXpert",
            "group_id": group_id,
            "image_path": img_file,
            "findings": findings,
            "label_scope": sorted(scope),
            "demographics": demographics,
        })
        if len(records) % 500 == 0:
            print(f"  [CheXpert] {len(records)} cached...", flush=True)
    print(f"[Loader] CheXpert (train): loaded {len(records)} frontal studies", flush=True)
    return records


def load_padchest_gr_hf(
    max_samples: int | None = None,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    split: str = "train",
    streaming: bool = True,
) -> list[dict[str, Any]]:
    """
    Streams JasonZZ0601/PadChest-GR-Xray with:
      1. Study-level grouping across multi-sentence rows for the same radiograph.
      2. Strict Normal validation (unmapped abnormalities are NEVER labeled Normal).
      3. Uniform contrast normalization + standardized zone vocabulary (zero dataset fingerprints).
    """
    from datasets import load_dataset

    print(f"[Loader] Streaming PadChest-GR ({split}, grouped studies + uniform norm)...", flush=True)
    ds = load_dataset("JasonZZ0601/PadChest-GR-Xray", split=split, streaming=streaming)
    out_img_dir = Path(img_cache_dir) / f"padchest_gr_{split}"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    studies: dict[str, dict[str, Any]] = {}
    scanned_rows = 0
    max_scan_rows = (max_samples * 4) if max_samples else None

    for idx, row in enumerate(ds):
        scanned_rows += 1
        pil_img = row.get("image")
        if pil_img is None:
            continue

        group_raw = str(row.get("PatientID") or row.get("patient_id") or row.get("ImageID") or f"{idx:06d}")
        img_fp = _fast_image_fingerprint(pil_img)
        study_key = f"{group_raw}_{img_fp}"

        if max_samples and study_key not in studies and len(studies) >= max_samples:
            break
        if max_scan_rows and scanned_rows > max_scan_rows and study_key not in studies:
            break

        if study_key not in studies:
            img_file = _save_resized_image(
                pil_img,
                out_img_dir / f"padchest_{split}_{len(studies):06d}_{img_fp}.jpg",
                image_size,
            )
            studies[study_key] = {
                "source": f"PadChest-GR-{split}",
                "group_id": f"padchest_{split}_{group_raw}",
                "image_path": img_file,
                "findings": [],
                "_seen_pairs": set(),
                "_explicit_normal": False,
                "_has_unmapped_abn": False,
            }
            if len(studies) % 100 == 0:
                print(f"  [PadChest-GR-{split}] {len(studies)} unique studies ({scanned_rows} rows)...", flush=True)

        entry = studies[study_key]
        img_w, img_h = pil_img.size

        raw_lbl = row.get("label") if row.get("label") is not None else row.get("labels", "")
        parts = [str(x).strip() for x in raw_lbl] if isinstance(raw_lbl, list) else [p.strip() for p in str(raw_lbl).split(",")]
        parts = [p for p in parts if p]
        loc_str = _parse_padchest_locations(row.get("locations"))
        raw_note = str(row.get("sentence_en") or "").strip()
        has_note = bool(raw_note and raw_note.lower() != "none")

        boxes = row.get("boxes") or row.get("bbox") or None
        first_box = None
        if isinstance(boxes, list) and boxes:
            if isinstance(boxes[0], (list, tuple)) and len(boxes[0]) == 4:
                first_box = boxes[0]
            elif len(boxes) == 4 and all(isinstance(v, (int, float)) for v in boxes):
                first_box = boxes

        if parts and all(p.lower() in ("normal", "no finding", "no findings") for p in parts):
            if has_note:
                entry["_has_unmapped_abn"] = True
            else:
                entry["_explicit_normal"] = True
            continue

        mapped_any = False
        for part in parts:
            if part.lower() in ("normal", "no finding", "no findings"):
                continue
            canon = canonicalize_label(part)
            if canon:
                mapped_any = True
                if first_box is not None:
                    zone = bbox_to_anatomical_zone(first_box, canon, img_w=img_w, img_h=img_h)
                    grounded = True
                else:
                    zone = _normalize_padchest_zone(loc_str, canon)
                    grounded = zone != PATHOLOGY_ONTOLOGY[canon]["default_zone"] or canon in _MIDLINE_LABELS
                pair = (canon, zone)
                if pair not in entry["_seen_pairs"]:
                    entry["_seen_pairs"].add(pair)
                    entry["findings"].append({"label": canon, "zone": zone, "grounded": grounded})
            else:
                entry["_has_unmapped_abn"] = True

        if not mapped_any and (parts or has_note):
            entry["_has_unmapped_abn"] = True

    records: list[dict[str, Any]] = []
    skipped_unmapped = 0
    for entry in studies.values():
        if entry["findings"]:
            records.append({
                "source": entry["source"],
                "group_id": entry["group_id"],
                "image_path": entry["image_path"],
                "findings": entry["findings"],
                "note": None,
                # Unmapped abnormal sentences exist -> only the mapped positives are verified.
                "label_scope": "positives_only" if entry["_has_unmapped_abn"] else "all",
            })
        elif entry["_explicit_normal"] and not entry["_has_unmapped_abn"]:
            records.append({
                "source": entry["source"],
                "group_id": entry["group_id"],
                "image_path": entry["image_path"],
                "findings": [],
                "note": None,
                "label_scope": "all",
            })
        else:
            skipped_unmapped += 1

    print(
        f"[Loader] PadChest-GR ({split}): kept {len(records)} clean studies "
        f"from {scanned_rows} rows (dropped {skipped_unmapped} unmapped-only studies)",
        flush=True,
    )
    return records


def load_siim_pneumo_hf(
    max_samples: int | None = None,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    split: str = "train",
    streaming: bool = True,
) -> list[dict[str, Any]]:
    """Streams nwirandx/siim-pneumothorax-256-2400 with uniform contrast normalization & CC boxes."""
    import numpy as np
    from datasets import load_dataset

    print(f"[Loader] Streaming SIIM-Pneumothorax ({split}, uniform norm)...", flush=True)
    ds = load_dataset("nwirandx/siim-pneumothorax-256-2400", split=split, streaming=streaming)
    out_img_dir = Path(img_cache_dir) / f"siim_pneumo_{split}"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(ds):
        if max_samples and len(records) >= max_samples:
            break
        pil_img = row.get("image")
        if pil_img is None:
            continue
        img_w, img_h = pil_img.size
        img_file = _save_resized_image(pil_img, out_img_dir / f"siim_pneumo_{split}_{idx:06d}.jpg", image_size)

        has_pneumo = int(row.get("has_pneumo", 0) or 0) == 1
        findings: list[dict[str, Any]] = []
        if has_pneumo:
            mask_img = row.get("mask")
            comp_boxes: list[list[float]] = []
            if mask_img is not None:
                m_arr = np.asarray(mask_img)
                if m_arr.ndim == 3:
                    m_arr = m_arr[..., 0]
                comp_boxes = _extract_mask_boxes(m_arr > 0, min_pixels=8)
            if comp_boxes:
                zones = [bbox_to_anatomical_zone(b, "Pneumothorax", img_w=img_w, img_h=img_h) for b in comp_boxes]
                for z in _merge_component_zones(zones, "Pneumothorax"):
                    findings.append({"label": "Pneumothorax", "zone": z, "grounded": True})
            else:
                findings.append({
                    "label": "Pneumothorax",
                    "zone": PATHOLOGY_ONTOLOGY["Pneumothorax"]["default_zone"],
                    "grounded": False,
                })

        records.append({
            "source": f"SIIM-Pneumothorax-{split}",
            "group_id": f"siim_pneumo_{split}_{idx:06d}",
            "image_path": img_file,
            "findings": findings,
            # A SIIM "negative" only means "no pneumothorax"; it is NOT a normal chest.
            "label_scope": ["Pneumothorax"],
        })
        if len(records) % 500 == 0:
            print(f"  [SIIM-Pneumothorax-{split}] {len(records)} cached...", flush=True)
    print(f"[Loader] SIIM-Pneumothorax ({split}): loaded {len(records)} studies", flush=True)
    return records


def _zone_for_box(bbox: Any, canon: str, img_size: tuple[int, int] | None) -> str:
    """
    Grounds a box that may be normalized ([0,1]) or in pixels. Pixel boxes need the real image
    size; if it is unknown or the box does not fit inside it (e.g. boxes in original DICOM
    coordinates but a resized PNG on disk), fall back to the class default zone instead of
    guessing a wrong side.
    """
    if not bbox or len(bbox) != 4:
        return PATHOLOGY_ONTOLOGY[canon]["default_zone"]
    coords = [float(v) for v in bbox]
    if max(coords) <= 1.5:
        return bbox_to_anatomical_zone(coords, canon)
    if not img_size:
        return PATHOLOGY_ONTOLOGY[canon]["default_zone"]
    w, h = img_size
    if coords[2] > w * 1.02 or coords[3] > h * 1.02:
        return PATHOLOGY_ONTOLOGY[canon]["default_zone"]
    return bbox_to_anatomical_zone(coords, canon, img_w=w, img_h=h)


def _cache_local_image(
    src_path: str | Path,
    img_cache_dir: str | None,
    subdir: str,
    image_size: int,
) -> str | None:
    """Normalizes a local image into the shared cache (same pipeline as streamed datasets)."""
    if not img_cache_dir:
        return str(src_path)
    out_dir = Path(img_cache_dir) / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(src_path).stem}.jpg"
    if out_path.exists():
        return str(out_path)
    try:
        return _save_resized_image(load_xray_image(src_path), out_path, image_size)
    except Exception as exc:
        print(f"  [Warning] Skipping unreadable image {src_path}: {exc}", flush=True)
        return None


def load_vindr_csv(
    csv_path: str,
    image_dir: str,
    max_samples: int | None = None,
    img_cache_dir: str | None = "./.tmp/training_images",
    image_size: int = 512,
) -> list[dict[str, Any]]:
    """
    Loads VinDr-CXR train.csv annotations (aggregated by image_id; one row per radiologist box).
    Pixel boxes are grounded with the real image size and images are normalized like every other source.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_id = row["image_id"]
            canon = canonicalize_label(row.get("class_name", ""))
            if canon and row.get("x_min"):
                box = [float(row["x_min"]), float(row["y_min"]), float(row["x_max"]), float(row["y_max"])]
                grouped[img_id].append({"label": canon, "bbox": box})
            elif canon:
                grouped[img_id].append({"label": canon, "bbox": None})
            else:
                grouped.setdefault(img_id, [])

    records: list[dict[str, Any]] = []
    for img_id, raw_items in grouped.items():
        if max_samples and len(records) >= max_samples:
            break
        img_path = next(
            (Path(image_dir) / f"{img_id}{ext}" for ext in (".png", ".jpg", ".jpeg")
             if (Path(image_dir) / f"{img_id}{ext}").exists()),
            None,
        )
        if img_path is None:
            continue
        img_size = image_size_from_header(img_path)
        findings = []
        for it in raw_items:
            zone = _zone_for_box(it["bbox"], it["label"], img_size)
            grounded = zone != PATHOLOGY_ONTOLOGY[it["label"]]["default_zone"] or it["label"] in _MIDLINE_LABELS
            findings.append({"label": it["label"], "zone": zone, "grounded": grounded})
        cached = _cache_local_image(img_path, img_cache_dir, "vindr", image_size)
        if cached is None:
            continue
        records.append({
            "source": "VinDr-CXR",
            "group_id": f"vindr_{img_id}",
            "image_path": cached,
            "findings": findings,
            "label_scope": sorted(set(PATHOLOGY_ONTOLOGY) - {"Support Devices"}),
        })
        if len(records) % 500 == 0:
            print(f"  [VinDr-CXR] {len(records)} cached...", flush=True)
    print(f"[Loader] VinDr-CXR: loaded {len(records)} studies", flush=True)
    return records


def load_generic_jsonl(
    jsonl_path: str,
    img_cache_dir: str | None = "./.tmp/training_images",
    image_size: int = 512,
) -> list[dict[str, Any]]:
    """Loads custom JSONL annotations: {image_path, findings: [{label, bbox?, zone?}], group_id?, note?}."""
    base_dir = Path(jsonl_path).resolve().parent
    records: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            img_path = Path(item["image_path"])
            if not img_path.is_absolute() and not img_path.exists():
                img_path = base_dir / img_path
            if not img_path.exists():
                print(f"  [Warning] custom JSONL line {idx + 1}: image not found ({item['image_path']})", flush=True)
                continue
            img_size = None
            norm_findings = []
            for f_item in item.get("findings", []):
                canon = canonicalize_label(str(f_item.get("label", "")))
                if not canon:
                    continue
                zone = f_item.get("zone")
                grounded = bool(zone)
                if not zone:
                    if img_size is None:
                        img_size = image_size_from_header(img_path)
                    zone = _zone_for_box(f_item.get("bbox"), canon, img_size)
                    grounded = zone != PATHOLOGY_ONTOLOGY[canon]["default_zone"] or canon in _MIDLINE_LABELS
                norm_findings.append({"label": canon, "zone": zone, "grounded": grounded})
            cached = _cache_local_image(img_path, img_cache_dir, "custom", image_size)
            if cached is None:
                continue
            records.append({
                "source": item.get("source", "custom"),
                "group_id": item.get("group_id") or f"custom_{idx:06d}",
                "image_path": cached,
                "findings": norm_findings,
                "note": item.get("note"),
                # "all" only if the manifest says its labels are exhaustive; otherwise never assert negatives.
                "label_scope": item.get("label_scope") or ("all" if item.get("exhaustive") else "positives_only"),
            })
    print(f"[Loader] Custom JSONL: loaded {len(records)} studies", flush=True)
    return records


# =====================================================================
# 5. LEAK-FREE SPLITTING, REBALANCING & 3-MODE AUTHENTICATOR FORMATTING
# =====================================================================
def split_records_by_group(
    records: list[dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Splits studies by patient/image group_id BEFORE oversampling so zero images leak into val."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        gid = rec.get("group_id") or rec.get("image_path") or f"rec_{idx}"
        grouped[gid].append(rec)

    group_ids = list(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    if len(group_ids) <= 1:
        return list(records), list(records)

    val_n_groups = max(1, int(round(len(group_ids) * val_ratio)))
    val_gids = set(group_ids[:val_n_groups])

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    for gid, recs in grouped.items():
        if gid in val_gids:
            val_recs.extend(recs)
        else:
            train_recs.extend(recs)
    return train_recs, val_recs


def balance_records_against_normal_bias(
    records: list[dict[str, Any]],
    max_normal_ratio: float = 0.35,
    min_class_count: int = 300,
    seed: int = 42,
    max_oversample: int = 3,
) -> list[dict[str, Any]]:
    """
    Rebalances training dataset to eradicate "Normal-biased" hallucination:
    - Caps Normal-only studies to at most `max_normal_ratio` of final training set.
    - Oversamples underrepresented etiologies up to `min_class_count` occurrences.
    """
    rng = random.Random(seed)
    normal_recs = [r for r in records if not r["findings"]]
    abnormal_recs = [r for r in records if r["findings"]]

    if not abnormal_recs:
        return records

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in abnormal_recs:
        seen_in_rec = set()
        for f_item in rec["findings"]:
            lbl = f_item["label"]
            if lbl not in seen_in_rec:
                by_class[lbl].append(rec)
                seen_in_rec.add(lbl)

    balanced = list(abnormal_recs)
    for canon, class_recs in by_class.items():
        if 0 < len(class_recs) < min_class_count:
            # Never repeat one image more than `max_oversample` times: a handful of rare-class images
            # duplicated 50x get memorized (the model then "sees" that finding in look-alike images).
            needed = min(min_class_count, len(class_recs) * max(1, max_oversample)) - len(class_recs)
            if needed > 0:
                balanced.extend(rng.choices(class_recs, k=needed))

    max_normals = max(1, int(len(balanced) * (max_normal_ratio / max(1e-5, 1.0 - max_normal_ratio))))
    if len(normal_recs) > max_normals:
        normal_recs = rng.sample(normal_recs, max_normals)

    combined = balanced + normal_recs
    rng.shuffle(combined)
    return combined


def build_cad_prompt(cad_summary: str) -> str:
    """Shared CAD prompt template used identically in Mode 2 (confirm), Mode 3 (reject) and live inference."""
    return (
        f"Candidate Ensemble CAD findings: {cad_summary}.\n"
        "Authenticate these CAD alerts against the radiograph and analyze this chest X-ray "
        "step-by-step according to the 5-Rule Clinical Rulebook."
    )


_build_cad_prompt = build_cad_prompt  # backward-compatible alias


def format_cad_summary(findings: list[dict[str, Any]]) -> str:
    """
    Formats [{label, zone}] exactly the way training prompts do:
    '<ontology clinical_name> at <lower-case zone>; ...' (max 4 items).
    """
    items: list[str] = []
    for f in findings:
        canon = canonicalize_label(str(f.get("label", "")))
        if not canon:
            continue
        zone = str(f.get("zone") or PATHOLOGY_ONTOLOGY[canon]["default_zone"])
        zone = zone[:1].lower() + zone[1:]
        items.append(f"{PATHOLOGY_ONTOLOGY[canon]['clinical_name']} at {zone}")
        if len(items) >= MAX_CAD_PROMPT_FINDINGS:
            break
    return "; ".join(items) if items else NO_CAD_FINDINGS_SUMMARY


def _sample_weighted_distractors(
    absent_pool: list[str],
    rng: random.Random,
    k: int = 1,
    class_weights: dict[str, float] | None = None,
) -> list[str]:
    """Samples fake CAD alerts frequency-matched to real positive classes so the VLM cannot exploit class priors."""
    if not absent_pool:
        return ["Pneumothorax"]
    k = min(k, len(absent_pool))
    if not class_weights:
        return rng.sample(absent_pool, k=k)

    pool = list(absent_pool)
    chosen: list[str] = []
    for _ in range(k):
        wts = [max(0.25, float(class_weights.get(c, 1.0))) for c in pool]
        pick = rng.choices(pool, weights=wts, k=1)[0]
        chosen.append(pick)
        pool.remove(pick)
    return chosen


def _build_mode3_rejection_payload(
    record: dict[str, Any],
    rng: random.Random,
    class_weights: dict[str, float] | None = None,
) -> tuple[str, list[str], str]:
    """
    Constructs a frequency-matched false CAD alert + visual counter-evidence refutation notes (v2.2):
      - normal_fp: Normal study + 1-2 fake CAD flags -> reject & conclude Normal.
      - abnormal_full_fp: Abnormal study + ONLY 1 fake CAD flag -> reject fake AND preserve true visual findings.
      - abnormal_distractor: Abnormal study + true flag(s) + 1 fake CAD flag -> confirm true, reject fake.
    """
    true_findings = record["findings"]
    present_labels = {f["label"] for f in true_findings}
    absent_pool = [c for c in _DISTRACTOR_POOL if c not in present_labels] or ["Pneumothorax"]

    if not true_findings:
        k = 2 if (len(absent_pool) >= 2 and rng.random() < 0.25) else 1
        fake_classes = _sample_weighted_distractors(absent_pool, rng, k=k, class_weights=class_weights)
        cad_items: list[str] = []
        ref_notes: list[str] = []
        for fc in fake_classes:
            meta = PATHOLOGY_ONTOLOGY[fc]
            fake_zone = rng.choice(_DISTRACTOR_ZONES.get(fc, [meta["default_zone"]]))
            cad_items.append(f"{meta['clinical_name']} at {fake_zone}")
            ref_notes.append(
                f"CAD flagged suspected {meta['clinical_name']} at the {fake_zone}; "
                f"however, direct visual evaluation of the radiograph does not substantiate this alert, "
                f"demonstrating {meta['neg_visual']}."
            )
        return "; ".join(cad_items), ref_notes, "normal_fp"

    fake_cls = _sample_weighted_distractors(absent_pool, rng, k=1, class_weights=class_weights)[0]
    fake_meta = PATHOLOGY_ONTOLOGY[fake_cls]
    fake_zone = rng.choice(_DISTRACTOR_ZONES.get(fake_cls, [fake_meta["default_zone"]]))

    if rng.random() < 0.50:
        cad_summary = f"{fake_meta['clinical_name']} at {fake_zone}"
        ref_note = (
            f"CAD flagged suspected {fake_meta['clinical_name']} at the {fake_zone}; "
            f"however, direct visual evaluation of the radiograph does not substantiate this alert, "
            f"demonstrating {fake_meta['neg_visual']}."
        )
        return cad_summary, [ref_note], "abnormal_full_fp"

    cad_items = [
        f"{PATHOLOGY_ONTOLOGY[f['label']]['clinical_name']} at {f['zone']}"
        for f in true_findings[:3]
    ]
    cad_items.append(f"{fake_meta['clinical_name']} at {fake_zone}")
    rng.shuffle(cad_items)

    ref_note = (
        f"CAD additionally flagged suspected {fake_meta['clinical_name']} at the {fake_zone}; "
        f"however, direct visual evaluation rejects this false alert, showing {fake_meta['neg_visual']}."
    )
    return "; ".join(cad_items), [ref_note], "abnormal_distractor"


def format_vlm_chat_sample(
    record: dict[str, Any],
    include_cad_context: bool = False,
    mode: str | None = None,
    rng: random.Random | None = None,
    class_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Formats a record into SmolVLM chat messages + validates 5-Rule compliance."""
    effective_mode = mode or ("cad_aligned" if include_cad_context else "pure")
    local_rng = rng or random.Random(42)

    rejected_notes: list[str] | None = None
    rejection_subtype: str | None = None

    if effective_mode == "pure":
        user_text = PURE_USER_PROMPT
    elif effective_mode == "cad_aligned":
        if not record["findings"]:
            cad_summary = NO_CAD_FINDINGS_SUMMARY
        else:
            cad_summary = "; ".join(
                f"{PATHOLOGY_ONTOLOGY[f['label']]['clinical_name']} at {f['zone']}"
                for f in record["findings"][:MAX_CAD_PROMPT_FINDINGS]
            )
        user_text = build_cad_prompt(cad_summary)
    elif effective_mode == "cad_reject":
        cad_summary, rejected_notes, rejection_subtype = _build_mode3_rejection_payload(
            record, local_rng, class_weights=class_weights
        )
        user_text = build_cad_prompt(cad_summary)
    else:
        raise ValueError(f"Unsupported mode: {effective_mode}")

    target_report = build_rulebook_target(
        record["findings"],
        raw_report_note=record.get("note"),
        rejected_cad_notes=rejected_notes,
    )
    ok, errs = validate_rulebook_compliance(target_report)
    if not ok:
        raise ValueError(f"Generated target failed rulebook validation: {errs}")

    return {
        "source": record.get("source", "unknown"),
        "group_id": record.get("group_id", ""),
        "image_path": record["image_path"],
        "labels": [f["label"] for f in record["findings"]],
        "mode": effective_mode,
        "rejection_subtype": rejection_subtype,
        "cad_conditioned": effective_mode != "pure",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_RULEBOOK}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": target_report}]},
        ],
    }


def _emit_three_mode_samples(
    records: list[dict[str, Any]],
    seed: int = 42,
    pure_ratio: float = 0.50,
    cad_aligned_ratio: float = 0.20,
) -> list[dict[str, Any]]:
    """
    Balanced 3-Mode v2.2 mixture with frequency-matched CAD distractors:
      - Abnormal studies: 50% Pure-Image, 20% CAD-Aligned, 30% CAD-Reject (half full-FP, half distractor)
      - Normal studies:   40% Pure-Image, 10% CAD-Aligned, 50% CAD-Reject (normal_fp)
    """
    rng = random.Random(seed)
    pos_counts: Counter[str] = Counter()
    for rec in records:
        for f in rec.get("findings") or []:
            pos_counts[f["label"]] += 1
    avg_c = (sum(pos_counts.values()) / max(1, len(pos_counts))) if pos_counts else 1.0
    class_weights = {
        c: max(0.35, float(pos_counts.get(c, 0)) / max(1.0, avg_c))
        for c in _DISTRACTOR_POOL
    }

    samples: list[dict[str, Any]] = []
    for rec in records:
        r = rng.random()
        if not rec["findings"]:
            if r < 0.40:
                mode = "pure"
            elif r < 0.50:
                mode = "cad_aligned"
            else:
                mode = "cad_reject"
        else:
            if r < pure_ratio:
                mode = "pure"
            elif r < pure_ratio + cad_aligned_ratio:
                mode = "cad_aligned"
            else:
                mode = "cad_reject"
        samples.append(format_vlm_chat_sample(rec, mode=mode, rng=rng, class_weights=class_weights))
    rng.shuffle(samples)
    return samples


# ---------------------------------------------------------------------
# v3 sample formatting: evidence-verified CAD distractors, CAD misses, non-diagnostic images
# ---------------------------------------------------------------------
def _fake_alert(canon: str, rng: random.Random) -> tuple[str, str]:
    meta = PATHOLOGY_ONTOLOGY[canon]
    return canon, rng.choice(_DISTRACTOR_ZONES.get(canon, [meta["default_zone"]]))


def _summary_from(items: list[tuple[str, str]]) -> str:
    return "; ".join(f"{PATHOLOGY_ONTOLOGY[c]['clinical_name']} at {z}" for c, z in items) or NO_CAD_FINDINGS_SUMMARY


def format_vlm_chat_sample_v3(
    record: dict[str, Any],
    mode: str = "pure",
    rng: random.Random | None = None,
    class_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    v3 evidence-only sample. Modes:
      pure            image only
      cad_aligned     CAD prompt lists the true findings
      cad_reject      CAD prompt adds false alert(s), drawn ONLY from classes the source verifies absent
      cad_incomplete  CAD prompt omits >= 1 true finding; the target still reports it (CAD misses happen)
    Non-diagnostic records always get NON_DIAGNOSTIC_REPORT, even when CAD alerts are supplied.
    Falls back to 'pure' when a mode cannot be built honestly (e.g. no verified-absent distractor).
    """
    rng = rng or random.Random(42)
    findings = record.get("findings") or []
    true_items = [(f["label"], f.get("zone") or PATHOLOGY_ONTOLOGY[f["label"]]["default_zone"]) for f in findings]
    subtype: str | None = None
    rejected: list[tuple[str, str]] = []
    missed: list[str] = []

    if record.get("non_diagnostic"):
        if mode == "pure":
            user_text = PURE_USER_PROMPT
        else:
            mode = "cad_reject"
            k = 2 if rng.random() < 0.3 else 1
            user_text = build_cad_prompt(_summary_from([_fake_alert(c, rng) for c in rng.sample(_DISTRACTOR_POOL, k)]))
            subtype = "non_diagnostic"
        target, spans = NON_DIAGNOSTIC_REPORT, []
    else:
        if mode == "cad_reject":
            pool = [c for c in _DISTRACTOR_POOL if c in verified_negatives(record)]
            if not pool:
                mode = "pure"
            else:
                k = 2 if (not findings and len(pool) >= 2 and rng.random() < 0.25) else 1
                rejected = [_fake_alert(c, rng) for c in _sample_weighted_distractors(pool, rng, k=k, class_weights=class_weights)]
                if not findings:
                    subtype, cad_items = "normal_fp", list(rejected)
                elif rng.random() < 0.5:
                    subtype, cad_items = "abnormal_full_fp", list(rejected)
                else:
                    subtype, cad_items = "abnormal_distractor", true_items[:3] + rejected
                    rng.shuffle(cad_items)
                user_text = build_cad_prompt(_summary_from(cad_items))
        if mode == "cad_incomplete":
            canons = list(dict.fromkeys(c for c, _ in true_items))
            if not canons:
                mode = "pure"
            else:
                n_missed = rng.randint(1, len(canons))
                missed = rng.sample(canons, n_missed)
                kept = [(c, z) for c, z in true_items if c not in missed][:MAX_CAD_PROMPT_FINDINGS]
                subtype = "all_missed" if not kept else "partial_missed"
                user_text = build_cad_prompt(_summary_from(kept))
        if mode == "cad_aligned":
            user_text = build_cad_prompt(_summary_from(true_items[:MAX_CAD_PROMPT_FINDINGS]))
        if mode == "pure":
            user_text = PURE_USER_PROMPT
        elif mode not in ("cad_aligned", "cad_reject", "cad_incomplete"):
            raise ValueError(f"Unsupported mode: {mode}")
        target, spans = build_rulebook_target_v3(record, rejected_cad=rejected, missed_cad=missed)

    return {
        "source": record.get("source", "unknown"),
        "group_id": record.get("group_id", ""),
        "image_path": record["image_path"],
        "labels": [f["label"] for f in findings],
        "findings": [{"label": f["label"], "zone": f.get("zone"), "grounded": bool(f.get("grounded", True))} for f in findings],
        "non_diagnostic": bool(record.get("non_diagnostic")),
        "demographics": record.get("demographics") or {},
        "label_scope": record.get("label_scope"),
        "mode": mode,
        "rejection_subtype": subtype,
        "cad_conditioned": mode != "pure",
        "rulebook_version": 3,
        "target_mask_spans": spans,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_RULEBOOK_V3}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ],
    }


def _emit_mode_mix_v3(records: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """
    v3 mix. Abnormal: 45% pure / 15% CAD-aligned / 25% CAD-reject / 15% CAD-incomplete.
    Normal: 45% pure / 10% aligned / 45% reject. Non-diagnostic: 50% pure / 50% fake CAD alerts.
    Pure-image samples stay the plurality so the model cannot learn to read the CAD prompt instead of the image.
    """
    rng = random.Random(seed)
    pos_counts: Counter[str] = Counter(f["label"] for r in records for f in r.get("findings") or [])
    avg_c = (sum(pos_counts.values()) / max(1, len(pos_counts))) if pos_counts else 1.0
    class_weights = {c: max(0.35, float(pos_counts.get(c, 0)) / max(1.0, avg_c)) for c in _DISTRACTOR_POOL}

    samples: list[dict[str, Any]] = []
    for rec in records:
        r = rng.random()
        if rec.get("non_diagnostic"):
            mode = "pure" if r < 0.5 else "cad_reject"
        elif not rec.get("findings"):
            mode = "pure" if r < 0.45 else ("cad_aligned" if r < 0.55 else "cad_reject")
        else:
            mode = ("pure" if r < 0.45 else "cad_aligned" if r < 0.60
                    else "cad_reject" if r < 0.85 else "cad_incomplete")
        samples.append(format_vlm_chat_sample_v3(rec, mode=mode, rng=rng, class_weights=class_weights))
    rng.shuffle(samples)
    return samples


def make_non_diagnostic_records(
    records: list[dict[str, Any]],
    ratio: float,
    img_cache_dir: str,
    split_name: str,
    seed: int = 42,
    image_size: int = 512,
) -> list[dict[str, Any]]:
    """
    Hard-negative images that contain no interpretable chest anatomy (patch-shuffled radiograph,
    uniform field, pure noise). Teaching the model to answer "non-diagnostic" for these is a
    direct visual-reliance signal: a model that ignores pixels cannot get them right.
    """
    import numpy as np
    from PIL import Image

    n = int(round(len(records) * ratio))
    if n <= 0 or not records:
        return []
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out_dir = Path(img_cache_dir) / f"non_diagnostic_{split_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    kinds = ("patch_shuffle", "uniform", "noise")
    made: list[dict[str, Any]] = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        out_path = out_dir / f"{split_name}_{kind}_{i:05d}.jpg"
        if not out_path.exists():
            if kind == "patch_shuffle":
                src = rng.choice(records)["image_path"]
                try:
                    with Image.open(src) as im:
                        arr = np.asarray(im.convert("L").resize((image_size, image_size)))
                except OSError:
                    continue
                g = 8
                ps = image_size // g
                tiles = [arr[r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] for r in range(g) for c in range(g)]
                order = np_rng.permutation(len(tiles))
                rows = [np.concatenate([tiles[order[r * g + c]] for c in range(g)], axis=1) for r in range(g)]
                arr = np.concatenate(rows, axis=0)
            elif kind == "uniform":
                arr = np.full((image_size, image_size), int(np_rng.integers(0, 256)), dtype=np.uint8)
            else:
                arr = np_rng.integers(0, 256, (image_size, image_size), dtype=np.uint8)
            Image.fromarray(arr.astype(np.uint8)).convert("RGB").save(out_path, format="JPEG", quality=95)
        made.append({
            "source": f"synthetic-non-diagnostic-{kind}",
            "group_id": f"nondiag_{split_name}_{i:05d}",
            "image_path": str(out_path),
            "findings": [],
            "label_scope": [],
            "non_diagnostic": True,
        })
    return made


def export_holdout_benchmarks(
    holdout_dir: str,
    img_cache_dir: str,
    image_size: int = 512,
    max_padchest: int = 150,
    max_siim: int = 120,
) -> None:
    """Exports unseen ChestX-Det (test), PadChest-GR (test), and SIIM-Pneumothorax (test) for Gate 1-4 validation."""
    out = Path(holdout_dir)
    out.mkdir(parents=True, exist_ok=True)
    holdout_records: list[dict[str, Any]] = []
    holdout_records.extend(
        load_chestx_det_hf(split="test", img_cache_dir=img_cache_dir, image_size=image_size, streaming=True)
    )
    try:
        holdout_records.extend(
            load_padchest_gr_hf(
                max_samples=max_padchest,
                split="test",
                img_cache_dir=img_cache_dir,
                image_size=image_size,
                streaming=True,
            )
        )
    except Exception as exc:
        print(f"[Holdout] Skipping PadChest-GR test split ({exc})")
    try:
        holdout_records.extend(
            load_siim_pneumo_hf(
                max_samples=max_siim,
                split="test",
                img_cache_dir=img_cache_dir,
                image_size=image_size,
                streaming=True,
            )
        )
    except Exception as exc:
        print(f"[Holdout] Skipping SIIM-Pneumothorax test split ({exc})")

    manifest_path = out / "holdout_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(holdout_records, mf, indent=2)
    print(f"[Holdout] Exported {len(holdout_records)} unseen test studies -> {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced 3-Mode 5-Rule CoT training JSONL for SmolVLM.")
    parser.add_argument("--chestx-det", action="store_true", help="Include HuggingFace natealberti/ChestX-Det.")
    parser.add_argument("--chexpert-hf", action="store_true", help="Include HuggingFace danjacobellis/chexpert.")
    parser.add_argument("--padchest-gr", action="store_true", help="Include HuggingFace JasonZZ0601/PadChest-GR-Xray.")
    parser.add_argument("--siim-pneumo", action="store_true", help="Include HuggingFace nwirandx/siim-pneumothorax-256-2400.")
    parser.add_argument("--max-per-source", type=int, default=None, help="Cap samples per dataset source.")
    parser.add_argument("--max-padchest", type=int, default=None, help="Optional separate cap for heavy 16-bit PadChest-GR.")
    parser.add_argument("--vindr-csv", type=str, default=None, help="Path to VinDr-CXR train.csv.")
    parser.add_argument("--vindr-images", type=str, default=None, help="Path to VinDr-CXR images folder.")
    parser.add_argument("--custom-jsonl", type=str, default=None, help="Path to custom JSONL manifest.")
    parser.add_argument("--max-normal-ratio", type=float, default=0.35,
                        help="Max fraction of Normal studies (0.35: too few normals teaches the model to over-call findings).")
    parser.add_argument("--max-oversample", type=int, default=3, help="Max times one image may be repeated when oversampling rare classes.")
    parser.add_argument("--min-class-count", type=int, default=300, help="Oversample target per etiology.")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation split fraction (leak-free).")
    parser.add_argument("--image-size", type=int, default=512, help="Cached RGB JPEG size.")
    parser.add_argument("--img-cache-dir", type=str, default="./.tmp/training_images", help="Image cache folder (use /kaggle/tmp on Kaggle).")
    parser.add_argument("--out-dir", type=str, default="./.tmp/rulebook_dataset", help="Output JSONL directory.")
    parser.add_argument("--export-holdout-dir", type=str, default=None, help="Optionally export unseen ChestX-Det/PadChest-GR test holdout.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-sample", action="store_true", help="Generate a tiny demo dataset from local image.")
    parser.add_argument("--rulebook-version", type=int, choices=[2, 3], default=LATEST_RULEBOOK_VERSION,
                        help="3 = evidence-only targets (default). 2 = legacy format of already-trained v2 adapters.")
    parser.add_argument("--non-diagnostic-ratio", type=float, default=0.03,
                        help="v3 only: fraction of extra synthetic non-diagnostic images (visual-reliance hard negatives).")
    args = parser.parse_args()

    if args.export_holdout_dir:
        export_holdout_benchmarks(
            holdout_dir=args.export_holdout_dir,
            img_cache_dir=args.img_cache_dir,
            image_size=args.image_size,
        )

    records: list[dict[str, Any]] = []
    if args.smoke_sample:
        sample_img = str(REPO_ROOT / "1002_IM-0004-1001.dcm.png")
        if not os.path.exists(sample_img):
            raise FileNotFoundError(f"Smoke test image missing: {sample_img}")
        records = [
            {"source": "smoke_normal", "group_id": "smoke_1", "image_path": sample_img, "findings": [],
             "label_scope": "all"},
            {"source": "smoke_aortic", "group_id": "smoke_2", "image_path": sample_img, "findings": [
                {"label": "Aortic Enlargement", "zone": "superior mediastinum / left aortic arch", "grounded": True}
            ], "label_scope": "all"},
            {"source": "smoke_ptx", "group_id": "smoke_3", "image_path": sample_img, "findings": [
                {"label": "Pneumothorax", "zone": "right apical pleural space", "grounded": True}
            ], "label_scope": "all"},
        ]
    else:
        if args.chestx_det:
            records.extend(load_chestx_det_hf(
                max_samples=args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
            ))
        if args.chexpert_hf:
            records.extend(load_chexpert_hf(
                max_samples=args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
            ))
        if args.padchest_gr:
            records.extend(load_padchest_gr_hf(
                max_samples=args.max_padchest or args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
            ))
        if args.siim_pneumo:
            records.extend(load_siim_pneumo_hf(
                max_samples=args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
            ))
        if args.vindr_csv and args.vindr_images:
            records.extend(load_vindr_csv(
                args.vindr_csv,
                args.vindr_images,
                max_samples=args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
            ))
        elif args.vindr_csv or args.vindr_images:
            parser.error("--vindr-csv and --vindr-images must be passed together.")
        if args.custom_jsonl:
            records.extend(load_generic_jsonl(
                args.custom_jsonl, img_cache_dir=args.img_cache_dir, image_size=args.image_size
            ))

    if not records:
        print("No dataset inputs provided. Pass --chestx-det, --padchest-gr, --chexpert-hf, --siim-pneumo, or --smoke-sample.")
        return

    # 1. Leak-free group split BEFORE oversampling
    if args.smoke_sample:
        train_recs = records
        val_recs = records[:2]
    else:
        train_recs, val_recs = split_records_by_group(records, val_ratio=args.val_ratio, seed=args.seed)
        train_recs = balance_records_against_normal_bias(
            train_recs,
            max_normal_ratio=args.max_normal_ratio,
            min_class_count=args.min_class_count,
            seed=args.seed,
            max_oversample=args.max_oversample,
        )

    # 2. Emit the training mix
    if args.rulebook_version >= 3:
        if args.non_diagnostic_ratio > 0:
            train_recs = train_recs + make_non_diagnostic_records(
                train_recs, args.non_diagnostic_ratio if not args.smoke_sample else 0.34,
                args.img_cache_dir, "train", seed=args.seed, image_size=args.image_size)
            val_recs = val_recs + make_non_diagnostic_records(
                val_recs, max(args.non_diagnostic_ratio, 0.05) if not args.smoke_sample else 0.5,
                args.img_cache_dir, "val", seed=args.seed + 1, image_size=args.image_size)
        if args.smoke_sample:
            rng = random.Random(args.seed)
            modes = ["pure", "cad_aligned", "cad_reject", "cad_incomplete"]
            train_samples = [format_vlm_chat_sample_v3(r, mode=modes[i % 4], rng=rng) for i, r in enumerate(train_recs)]
            val_samples = [format_vlm_chat_sample_v3(r, mode="pure", rng=rng) for r in val_recs]
            val_samples.append(format_vlm_chat_sample_v3(val_recs[0], mode="cad_reject", rng=rng))
        else:
            train_samples = _emit_mode_mix_v3(train_recs, seed=args.seed)
            val_samples = _emit_mode_mix_v3(val_recs, seed=args.seed + 1)
    elif args.smoke_sample:
        rng = random.Random(args.seed)
        train_samples = [
            format_vlm_chat_sample(train_recs[0], mode="pure", rng=rng),
            format_vlm_chat_sample(train_recs[1], mode="cad_aligned", rng=rng),
            format_vlm_chat_sample(train_recs[0], mode="cad_reject", rng=rng),
            format_vlm_chat_sample(train_recs[2], mode="cad_reject", rng=rng),
        ]
        val_samples = [
            format_vlm_chat_sample(val_recs[0], mode="pure", rng=rng),
            format_vlm_chat_sample(val_recs[1], mode="cad_reject", rng=rng),
        ]
    else:
        train_samples = _emit_three_mode_samples(train_recs, seed=args.seed, pure_ratio=0.50, cad_aligned_ratio=0.20)
        val_samples = _emit_three_mode_samples(val_recs, seed=args.seed + 1, pure_ratio=0.50, cad_aligned_ratio=0.20)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, subset in (("train.jsonl", train_samples), ("val.jsonl", val_samples)):
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            for sample in subset:
                f.write(json.dumps(sample) + "\n")

    class_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    rej_counts: Counter[str] = Counter()
    for s in train_samples:
        mode_counts[s["mode"]] += 1
        if s.get("rejection_subtype"):
            rej_counts[s["rejection_subtype"]] += 1
        if s.get("non_diagnostic"):
            class_counts["Non-diagnostic"] += 1
        elif not s["labels"]:
            class_counts["Normal"] += 1
        else:
            for lbl in s["labels"]:
                class_counts[lbl] += 1

    side_counts: Counter[str] = Counter()
    for s_ in train_samples:
        for f in s_.get("findings") or []:
            if f.get("grounded") and f.get("zone"):
                z = f["zone"].lower()
                side_counts["bilateral" if "bilateral" in z else "right" if "right" in z else "left" if "left" in z else "midline"] += 1
    if side_counts:
        rl = side_counts["right"] + side_counts["left"]
        print(f"[Dataset Builder] Grounded finding sides: {dict(side_counts)}")
        if rl and max(side_counts["right"], side_counts["left"]) / rl > 0.62:
            print("[Dataset Builder] WARNING: right/left findings are imbalanced (>62/38); expect a laterality bias.")

    total_train = max(1, len(train_samples))
    normal_pct = 100.0 * class_counts["Normal"] / total_train
    print(f"[Dataset Builder] Wrote {len(train_samples)} train and {len(val_samples)} unseen val samples -> {out_dir}")
    print(f"[Dataset Builder] Mode split: {dict(mode_counts)} | Rejection subtypes: {dict(rej_counts)}")
    print(f"[Dataset Builder] Normal-only share: {normal_pct:.1f}% | Top classes: {dict(class_counts.most_common(15))}")


if __name__ == "__main__":
    main()