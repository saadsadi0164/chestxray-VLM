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
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from execution.analyze_xray import SYSTEM_RULEBOOK, SYSTEM_RULEBOOK_V3
from execution.preprocess import normalize_cxr_to_rgb, save_lossless_aspect_image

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

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canon, _meta in PATHOLOGY_ONTOLOGY.items():
    _ALIAS_TO_CANONICAL[_canon.lower()] = _canon
    _ALIAS_TO_CANONICAL[_meta["clinical_name"].lower()] = _canon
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

_DISTRACTOR_ZONES: dict[str, list[str]] = {
    "Pneumothorax": ["right apical pleural space", "left apical pleural space", "right apicolateral pleural space"],
    "Effusion": ["right costophrenic angle and lower pleural space", "left costophrenic angle and lower pleural space"],
    "Consolidation": ["right lower lung zone / lung base", "left lower lung zone / lung base", "right mid lung zone"],
    "Edema": ["bilateral perihilar and basilar lung fields"],
    "Cardiomegaly": ["central mediastinum and cardiac silhouette"],
    "Mass": ["right upper lung zone (apical)", "left mid lung zone"],
    "Nodule": ["right mid lung zone", "left upper lung zone (apical)"],
    "Atelectasis": ["left lower lung zone / lung base", "right lower lung zone / lung base"],
    "Fracture": ["right osseous thoracic cage", "left osseous thoracic cage"],
    "Emphysema": ["bilateral lung fields"],
    "Fibrosis": ["bilateral lung fields"],
    "Pleural Thickening": ["right apical pleural margin", "left apical pleural margin"],
}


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


# =====================================================================
# 3. STRICT 5-RULE REPORT SYNTHESIZER & VALIDATOR
# =====================================================================
def _dedupe_and_order_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Canonicalizes, deduplicates by pathology, merges zones, and sorts by urgency."""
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
    return sorted(deduped.values(), key=lambda x: x["urgency"])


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
    ordered = _dedupe_and_order_findings(findings)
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


def build_v3_target(
    findings: list[dict[str, Any]],
    rejected_cad_notes: list[str] | None = None,
) -> tuple[str, tuple[int, int]]:
    """
    Synthesizes the concise v3 target format without long Rule-4 chant boilerplate:
      FINDINGS: <semicolon-separated "Clinical Name (zone)" list, or NONE>
      IMPRESSION: <1-2 concise clinical sentences>
    Returns (report_text, (findings_start, findings_end)) character offsets.
    """
    ordered = _dedupe_and_order_findings(findings)
    has_rejected = bool([n for n in (rejected_cad_notes or []) if n and n.strip()])

    if not ordered:
        findings_line = "FINDINGS: NONE"
        if has_rejected:
            imp_text = (
                "No acute cardiopulmonary abnormality identified on this frontal chest radiograph; "
                "candidate CAD alerts are not substantiated on visual inspection."
            )
        else:
            imp_text = "No acute cardiopulmonary abnormality identified on this frontal chest radiograph."
    else:
        finding_items: list[str] = []
        plain_clauses: list[str] = []
        for entry in ordered:
            meta = PATHOLOGY_ONTOLOGY[entry["canon"]]
            zone_str = " and ".join(entry["zones"][:2])
            disp_name = meta["clinical_name"][0].upper() + meta["clinical_name"][1:]
            finding_items.append(f"{disp_name} ({zone_str})")
            plain_clauses.append(f"{meta['clinical_name']} involving the {zone_str}")
        findings_line = "FINDINGS: " + "; ".join(finding_items)
        summary_str = "; ".join(plain_clauses[:3])
        if len(ordered) > 3:
            summary_str += f", with {len(ordered) - 3} additional finding(s)"
        if has_rejected:
            imp_text = (
                f"Radiographic findings indicate {summary_str}. "
                "Unverified candidate CAD alerts are excluded visually."
            )
        else:
            imp_text = f"Radiographic findings indicate {summary_str}. Clinical correlation is recommended."

    report = f"{findings_line}\nIMPRESSION: {imp_text}"
    return report, (0, len(findings_line))


def validate_v3_compliance(report: str) -> tuple[bool, list[str]]:
    """Validates concise v3 report format (FINDINGS before IMPRESSION, no Rule-4 chant)."""
    errors: list[str] = []
    m_f = re.search(r"^\s*FINDINGS\s*:", report, flags=re.MULTILINE)
    m_i = re.search(r"^\s*IMPRESSION\s*:", report, flags=re.MULTILINE)
    if not m_f:
        errors.append("Missing FINDINGS: header.")
    if not m_i:
        errors.append("Missing IMPRESSION: header.")
    if m_f and m_i:
        if m_f.start() >= m_i.start():
            errors.append("FINDINGS: must precede IMPRESSION:.")
        else:
            f_body = report[m_f.end() : m_i.start()].strip()
            i_body = report[m_i.end() :].strip()
            if not f_body:
                errors.append("FINDINGS: body is empty (expected finding list or NONE).")
            if not i_body:
                errors.append("IMPRESSION: body is empty.")

    lower = report.lower()
    for banned in (
        "no radiographic evidence of",
        "1. systematic visual findings:",
        "2. spatial localization:",
        "3. clinical impression:",
    ):
        if banned in lower:
            errors.append(f"Disallowed v2/Rule-4 boilerplate found in v3 report: {banned}")
    return (len(errors) == 0), errors


def validate_rulebook_compliance(report: str, version: str = "auto") -> tuple[bool, list[str]]:
    """Programmatically audits a generated/target report for v2 (5-rule) or v3 format."""
    ver = version.lower()
    if ver == "v3" or (
        ver == "auto"
        and re.search(r"^\s*FINDINGS\s*:", report, flags=re.MULTILINE) is not None
        and "1. Systematic Visual Findings:" not in report
    ):
        return validate_v3_compliance(report)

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

    lower = report.lower()
    if "no radiographic evidence of" not in lower and "no acute" not in lower:
        errors.append("Missing explicit negative statement (Rule 4).")

    return (len(errors) == 0), errors


# =====================================================================
# 4. DISK-SAFE STREAMING DATASET LOADERS
# =====================================================================
# Verified 0-indexed pixel IDs for natealberti/ChestX-Det masks (10=Nodule missing & merged into 12 upstream;
# ID 12 is intentionally excluded from mask fallback so Nodules are NEVER mislabeled as Pneumothorax).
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
# Mask ID 12 mixes Nodule and Pneumothorax in the HF masks; ID 10 (Nodule) never appears.
CHESTX_DET_MERGED_NODULE_PTX_ID = 12
CHESTX_DET_FALLBACK_UNANNOTATED: frozenset[str] = frozenset({"Nodule", "Pneumothorax"})


# Canonical `normalize_cxr_to_rgb` imported from `execution.preprocess` above.


def _save_resized_image(
    pil_img: Any,
    out_path: Path,
    image_size: int = 512,
    vision_cache: bool = False,
    jpeg_cache: bool = False,
) -> str:
    """Saves either a 512x512 normalized RGB JPEG or a lossless aspect-kept max-512px PNG
    (`jpeg_cache`, Study 5: the same aspect-kept cache as a quality-95 JPEG for 8-bit images)."""
    if vision_cache and jpeg_cache:
        from execution.preprocess import save_aspect_jpeg_or_png
        return save_aspect_jpeg_or_png(pil_img, out_path, max_dim=512)[0]
    if vision_cache:
        png_path = Path(out_path).with_suffix(".png")
        saved_path, _, _ = save_lossless_aspect_image(pil_img, png_path, max_dim=512)
        return saved_path
    if not out_path.exists():
        rgb = normalize_cxr_to_rgb(pil_img, image_size=image_size)
        rgb.save(out_path, format="JPEG", quality=95)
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
            zone = bbox_to_anatomical_zone(box, canon, img_w=eff_w, img_h=eff_h)
        else:
            zone = PATHOLOGY_ONTOLOGY[canon]["default_zone"]
        by_canon[canon].append(zone)

    findings: list[dict[str, Any]] = []
    for canon, zones in by_canon.items():
        for z in _merge_component_zones(zones, canon):
            findings.append({"label": canon, "zone": z})
    return findings


def load_chestx_det_hf(
    max_samples: int | None = None,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    split: str = "train",
    streaming: bool = True,
    vision_cache: bool = False,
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
    merged_id_present: list[bool] = []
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
        img_file = _save_resized_image(
            pil_img,
            out_img_dir / f"chestx_det_{split}_{idx:06d}.jpg",
            image_size,
            vision_cache=vision_cache,
        )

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
                    findings.append({"label": canon, "zone": z})

        mask_sigs.append((len(uniq_set) == 0, 2 in uniq_set, 5 in uniq_set, img_w, img_h))
        merged_id_present.append(CHESTX_DET_MERGED_NODULE_PTX_ID in uniq_set)
        records.append({
            "source": f"ChestX-Det-{split}",
            "patient_id": f"chestxdet_{split}_{idx:06d}",
            "group_id": f"chestx_det_{split}_{idx:06d}",
            "image_path": img_file,
            "findings": findings,
        })
        if len(records) % 250 == 0:
            print(f"  [ChestX-Det-{split}] {len(records)} cached...", flush=True)

    # Attempt mathematically verified 1-to-1 upgrade to official Deepwise multi-label boxes
    official = _fetch_official_chestx_det_json(split)
    verified_official = False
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
                    if it.get("file_name"):
                        rec["patient_id"] = f"chestxdet_{Path(str(it['file_name'])).stem}"
                verified_official = True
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

    if not verified_official:
        records = _apply_chestx_det_mask_fallback_guards(records, merged_id_present, split)

    print(f"[Loader] ChestX-Det ({split}): loaded {len(records)} studies", flush=True)
    return records


def _apply_chestx_det_mask_fallback_guards(
    records: list[dict[str, Any]],
    merged_id_present: list[bool],
    split: str,
) -> list[dict[str, Any]]:
    """
    Makes mask-fallback ChestX-Det records safe for partial-label training.

    In the natealberti/ChestX-Det `label` masks, Nodule (official ID 10) never appears and ID 12
    mixes Nodule with Pneumothorax (image counts on the train split: ID 12 = 434 vs official
    Nodule 313 + Pneumothorax 154). So for every fallback record:
      - `unannotated_labels` = Nodule + Pneumothorax: neither is supervised in either direction.
      - records whose ONLY marking is ID 12 are dropped, because their empty findings list would
        otherwise be read as a Normal study.
    """
    if len(records) != len(merged_id_present):
        raise ValueError("ChestX-Det fallback guard: records and ID-12 flags are misaligned")
    kept: list[dict[str, Any]] = []
    dropped = 0
    for rec, has_merged in zip(records, merged_id_present):
        if has_merged and not rec["findings"]:
            dropped += 1
            continue
        rec["unannotated_labels"] = sorted(CHESTX_DET_FALLBACK_UNANNOTATED)
        kept.append(rec)
    print(
        f"[Loader] ChestX-Det ({split}): mask fallback guards -> Nodule/Pneumothorax unannotated on "
        f"{len(kept)} studies; dropped {dropped} studies marked only with merged ID 12 (not Normal).",
        flush=True,
    )
    return kept


CORRUPT_ROW_FAILURES = 3


def _resilient_stream(
    make_ds: Any,
    max_retries: int = 8,
    wait_seconds: float = 15.0,
    max_wait_seconds: float = 300.0,
    progress_reset_rows: int = 1000,
    sleep: Any = None,
):
    """
    Yields (index, row) from a streaming dataset, surviving transient failures over a multi-hour stream.

    On any error raised while READING the stream (network, HTTP, fsspec/aiohttp, Arrow decode; errors in the
    caller's own processing never reach this generator), it waits (exponential backoff, capped) and resumes after
    the last yielded row: with the dataset's `state_dict()`/`load_state_dict()` when available (resumes inside
    the right shard without re-reading earlier ones), otherwise with `.skip()`. If CORRUPT_ROW_FAILURES (3) consecutive read failures happen
    at the same row (failures to open the stream never count), that row is treated as corrupt and passed over
    with `.skip()` (which does not decode skipped rows), logged; one outage spanning a backoff does not drop a
    good row. The retry budget is reset once
    `progress_reset_rows` rows have streamed since the last failure. KeyboardInterrupt/SystemExit are not caught.
    """
    import time

    sleep = sleep or time.sleep
    next_idx = 0  # index of the next row to yield (counts skipped corrupt rows too)
    state: dict[str, Any] | None = None
    retries = 0
    last_fail_idx: int | None = None
    fails_at_row = 0
    rows_since_fail = 0
    use_state = True  # once a skip() path is taken, positions are tracked by index only
    while True:
        opening = True
        try:
            ds = make_ds()  # opening the stream fetches metadata over the network, so it is retried too
            resumed = False
            if use_state and state is not None and hasattr(ds, "load_state_dict"):
                try:
                    ds.load_state_dict(state)
                    resumed = True
                except Exception as exc:  # noqa: BLE001
                    print(f"[Loader] could not restore stream state ({type(exc).__name__}: {exc}); using skip()",
                          flush=True)
            if not resumed and next_idx:
                ds = ds.skip(next_idx)
                use_state = False
                state = None
            has_state = use_state and hasattr(ds, "state_dict")
            opening = False
            for row in ds:
                if has_state:
                    state = ds.state_dict()
                yield next_idx, row
                next_idx += 1
                rows_since_fail += 1
                if retries and rows_since_fail >= progress_reset_rows:
                    retries = 0
            return
        except Exception as exc:  # noqa: BLE001 - see docstring
            if opening:
                pass  # failures to open the stream never mark a row as corrupt
            else:
                if last_fail_idx == next_idx and rows_since_fail == 0:
                    fails_at_row += 1
                else:
                    last_fail_idx, fails_at_row = next_idx, 1
                if fails_at_row >= CORRUPT_ROW_FAILURES:
                    print(f"[Loader] row {next_idx} failed {fails_at_row} times in a row ({type(exc).__name__}: "
                          f"{exc}); skipping it as corrupt", flush=True)
                    next_idx += 1
                    state = None  # force the skip() path past the corrupt row
                    last_fail_idx, fails_at_row = None, 0
            rows_since_fail = 0
            retries += 1
            if retries > max_retries:
                raise
            wait = min(max_wait_seconds, wait_seconds * (2 ** (retries - 1)))
            print(f"[Loader] stream error at row {next_idx} ({type(exc).__name__}: {exc}); "
                  f"retry {retries}/{max_retries} in {wait:.0f}s", flush=True)
            sleep(wait)


def load_chexpert_hf(
    max_samples: int | None = None,
    frontal_only: bool = True,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    streaming: bool = True,
    vision_cache: bool = False,
    u_ones: tuple[str, ...] = (),
    defer_u_ones: bool = False,
    fresh_after_patient: int | None = None,
    jpeg_cache: bool = False,
) -> list[dict[str, Any]]:
    """
    Streams danjacobellis/chexpert with verified HuggingFace ClassLabel mapping:
      0 = unlabeled, 1 = uncertain, 2 = absent, 3 = present (Frontal/Lateral: 0 = Frontal).
    `u_ones` (Study 2): canonical labels whose "uncertain" is treated as present (the CheXpert paper's
    U-Ones policy, best for Atelectasis and Edema). Default () keeps the v3.1 behaviour.
    """
    from datasets import load_dataset

    print("[Loader] Streaming CheXpert (train, frontal only, verified 1=uncertain/2=absent/3=present)...", flush=True)
    u_ones_set = set(u_ones)
    if streaming:
        stream = _resilient_stream(lambda: load_dataset("danjacobellis/chexpert", split="train", streaming=True))
    else:
        stream = enumerate(load_dataset("danjacobellis/chexpert", split="train", streaming=False))
    chex_cols = [
        "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
        "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
        "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
    ]
    out_img_dir = Path(img_cache_dir) / "chexpert"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for idx, row in stream:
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
        uncertain_set: set[str] = set()
        u_one_labels: set[str] = set()
        for col in chex_cols:
            val = row.get(col)
            if val == 3 or str(val).strip() == "3":
                canon = canonicalize_label(col)
                if canon:
                    findings.append({
                        "label": canon,
                        "zone": PATHOLOGY_ONTOLOGY[canon]["default_zone"],
                    })
            elif val == 1 or str(val).strip() == "1":
                canon = canonicalize_label(col)
                if canon and canon in u_ones_set:
                    if defer_u_ones:
                        u_one_labels.add(canon)  # resolved after the split: positive in train, uncertain in val
                    else:
                        findings.append({"label": canon, "zone": PATHOLOGY_ONTOLOGY[canon]["default_zone"]})
                    continue
                has_uncertain = True
                if canon:
                    uncertain_set.add(canon)

        no_finding = row.get("No Finding") == 3 or str(row.get("No Finding")).strip() == "3"
        if not findings and not u_one_labels and (not no_finding or has_uncertain):
            continue

        pos_labels = {f["label"] for f in findings}
        u_one_labels -= pos_labels
        uncertain_labels = sorted(uncertain_set - pos_labels)

        img_file = _save_resized_image(
            pil_img,
            out_img_dir / f"chexpert_{idx:06d}.jpg",
            image_size,
            vision_cache=vision_cache,
            jpeg_cache=jpeg_cache,
        )
        raw_path = str(row.get("Path") or row.get("path") or "")
        pat_match = re.search(r"patient\d+", raw_path, flags=re.IGNORECASE)
        group_id = f"chexpert_{pat_match.group(0).lower()}" if pat_match else f"chexpert_{idx:06d}"

        rec_out: dict[str, Any] = {
            "source": "CheXpert",
            "patient_id": group_id,
            "group_id": group_id,
            "image_path": img_file,
            "findings": findings,
            "uncertain_labels": uncertain_labels,
        }
        if defer_u_ones:
            rec_out["u_one_labels"] = sorted(u_one_labels)
        if fresh_after_patient is not None:
            pnum = int(pat_match.group(0)[7:]) if pat_match else -1
            if pnum < 0:
                raise ValueError(f"CheXpert row {idx} has no patient number in its path: {raw_path!r}")
            rec_out["val_cohort"] = "fresh" if pnum > int(fresh_after_patient) else "prior"
        records.append(rec_out)
        if len(records) % 500 == 0:
            print(f"  [CheXpert] {len(records)} cached...", flush=True)
    print(f"[Loader] CheXpert (train): loaded {len(records)} frontal studies", flush=True)
    return records


# Study 5 (STUDY5_PREREG.md): PadChest labels the generic mapping misses. Aliases map them to a class;
# every other unmapped label marks the classes it could stand for as unannotated (no target-0 gradient,
# and left out of validation scoring with --exclude-uncertain) instead of training them as negatives.
PADCHEST_ALIASES = {
    "infiltrates": "Infiltration", "alveolar pattern": "Lung Opacity", "increased density": "Lung Opacity",
    "ground glass pattern": "Lung Opacity", "mediastinal enlargement": "Enlarged Cardiomediastinum",
    "nsg tube": "Support Devices", "electrical device": "Support Devices",
}
PADCHEST_UNMAPPED_RELATED = {
    "hilar enlargement": ("Enlarged Cardiomediastinum",),
    "heart insufficiency": ("Cardiomegaly", "Edema", "Effusion"),
    "costophrenic angle blunting": ("Effusion",),
    "vascular redistribution": ("Edema", "Lung Opacity"),
}
# Unmapped labels not listed above mask the lung-opacity family (they may describe an opacity) unless they
# are clearly about bone, spine or the aortic wall.
PADCHEST_OPACITY_FAMILY = ("Lung Opacity", "Pneumonia", "Consolidation", "Atelectasis", "Infiltration", "Edema")
PADCHEST_UNRELATED_WORDS = ("scoliosis", "kyphosis", "vertebra", "spond", "osteo", "aortic elongation",
                            "aortic atheromatosis", "aortic button", "sternotomy", "humeral", "clavic",
                            "rib", "dextrocardia", "suboptimal", "exclude", "chronic changes")


def padchest_unannotated_for(unmapped: Sequence[str], positives: set[str]) -> list[str]:
    out: set[str] = set()
    for part in unmapped:
        low = part.strip().lower()
        if low in PADCHEST_UNMAPPED_RELATED:
            out.update(PADCHEST_UNMAPPED_RELATED[low])
        elif not any(re.search(r"\b" + re.escape(w), low) for w in PADCHEST_UNRELATED_WORDS):  # word starts only
            out.update(PADCHEST_OPACITY_FAMILY)
    return sorted(out - positives)


def load_padchest_gr_hf(
    max_samples: int | None = None,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    split: str = "train",
    streaming: bool = True,
    vision_cache: bool = False,
    unmapped_fix: bool = False,
) -> list[dict[str, Any]]:
    """
    Streams JasonZZ0601/PadChest-GR-Xray with:
      1. Study-level grouping across multi-sentence rows for the same radiograph.
      2. Strict Normal validation (unmapped abnormalities are NEVER labeled Normal).
      3. Uniform contrast normalization + standardized zone vocabulary (zero dataset fingerprints).
    """
    from datasets import load_dataset

    print(f"[Loader] Streaming PadChest-GR ({split}, grouped studies + uniform norm)...", flush=True)
    if streaming:
        ds = _resilient_stream(lambda: load_dataset("JasonZZ0601/PadChest-GR-Xray", split=split, streaming=True))
    else:
        ds = enumerate(load_dataset("JasonZZ0601/PadChest-GR-Xray", split=split, streaming=False))
    out_img_dir = Path(img_cache_dir) / f"padchest_gr_{split}"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    studies: dict[str, dict[str, Any]] = {}
    scanned_rows = 0
    max_scan_rows = (max_samples * 4) if max_samples else None

    for idx, row in ds:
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
                vision_cache=vision_cache,
            )
            studies[study_key] = {
                "source": f"PadChest-GR-{split}",
                "patient_id": f"padchest_{group_raw}",
                "group_id": f"padchest_{split}_{group_raw}",
                "image_path": img_file,
                "findings": [],
                "_seen_pairs": set(),
                "_explicit_normal": False,
                "_has_unmapped_abn": False,
                "_unmapped_parts": [],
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
            if not canon and unmapped_fix:
                canon = PADCHEST_ALIASES.get(part.strip().lower())
            if canon:
                mapped_any = True
                if first_box is not None:
                    zone = bbox_to_anatomical_zone(first_box, canon, img_w=img_w, img_h=img_h)
                else:
                    zone = _normalize_padchest_zone(loc_str, canon)
                pair = (canon, zone)
                if pair not in entry["_seen_pairs"]:
                    entry["_seen_pairs"].add(pair)
                    entry["findings"].append({"label": canon, "zone": zone})
            else:
                entry["_has_unmapped_abn"] = True
                entry["_unmapped_parts"].append(part)

        if not mapped_any and (parts or has_note):
            entry["_has_unmapped_abn"] = True

    records: list[dict[str, Any]] = []
    skipped_unmapped = 0
    padchest_masked = 0
    for entry in studies.values():
        if entry["findings"]:
            rec_pc = {
                "source": entry["source"],
                "patient_id": entry["patient_id"],
                "group_id": entry["group_id"],
                "image_path": entry["image_path"],
                "findings": entry["findings"],
                "note": None,
            }
            if unmapped_fix and entry["_unmapped_parts"]:
                unann = padchest_unannotated_for(entry["_unmapped_parts"], {f["label"] for f in entry["findings"]})
                if unann:
                    rec_pc["unannotated_labels"] = unann
                    padchest_masked += 1
            records.append(rec_pc)
        elif entry["_explicit_normal"] and not entry["_has_unmapped_abn"]:
            records.append({
                "source": entry["source"],
                "patient_id": entry["patient_id"],
                "group_id": entry["group_id"],
                "image_path": entry["image_path"],
                "findings": [],
                "note": None,
            })
        else:
            skipped_unmapped += 1

    print(
        f"[Loader] PadChest-GR ({split}): kept {len(records)} clean studies "
        f"from {scanned_rows} rows (dropped {skipped_unmapped} unmapped-only studies"
        + (f"; {padchest_masked} studies with unmapped labels got unannotated classes" if unmapped_fix else "") + ")",
        flush=True,
    )
    return records


def load_siim_pneumo_hf(
    max_samples: int | None = None,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    split: str = "train",
    streaming: bool = True,
    positives_only: bool = False,
    vision_cache: bool = False,
) -> list[dict[str, Any]]:
    """
    Streams nwirandx/siim-pneumothorax-256-2400 with uniform contrast normalization & CC boxes.
    When `positives_only=True` (recommended for training), drops `has_pneumo == 0` scans so
    unlabeled NIH non-pneumothorax pathologies are NEVER poisoned into Normal targets.
    """
    import numpy as np
    from datasets import load_dataset

    mode_tag = ", positives only" if positives_only else ""
    print(f"[Loader] Streaming SIIM-Pneumothorax ({split}, uniform norm{mode_tag})...", flush=True)
    if streaming:
        ds = _resilient_stream(lambda: load_dataset("nwirandx/siim-pneumothorax-256-2400", split=split, streaming=True))
    else:
        ds = enumerate(load_dataset("nwirandx/siim-pneumothorax-256-2400", split=split, streaming=False))
    out_img_dir = Path(img_cache_dir) / f"siim_pneumo_{split}"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for idx, row in ds:
        if max_samples and len(records) >= max_samples:
            break
        has_pneumo = int(row.get("has_pneumo", 0) or 0) == 1
        if positives_only and not has_pneumo:
            continue
        pil_img = row.get("image")
        if pil_img is None:
            continue
        img_w, img_h = pil_img.size
        img_file = _save_resized_image(
            pil_img,
            out_img_dir / f"siim_pneumo_{split}_{idx:06d}.jpg",
            image_size,
            vision_cache=vision_cache,
        )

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
                    findings.append({"label": "Pneumothorax", "zone": z})
            else:
                findings.append({
                    "label": "Pneumothorax",
                    "zone": PATHOLOGY_ONTOLOGY["Pneumothorax"]["default_zone"],
                })

        image_id = str(row.get("image_id") or f"{idx:06d}")
        rec_out = {
            "source": f"SIIM-Pneumothorax-{split}",
            "patient_id": f"siim_{image_id}",
            "group_id": f"siim_pneumo_{split}_{idx:06d}",
            "image_path": img_file,
            "findings": findings,
        }
        if not has_pneumo:
            # Only "no pneumothorax" is known for these NIH images; they are never Normal studies.
            rec_out["siim_negative"] = True
        records.append(rec_out)
        if len(records) % 500 == 0:
            print(f"  [SIIM-Pneumothorax-{split}] {len(records)} cached...", flush=True)
    print(f"[Loader] SIIM-Pneumothorax ({split}): loaded {len(records)} studies", flush=True)
    return records


# NIH ChestX-ray14 (official release layout, e.g. the Kaggle dataset "NIH Chest X-rays"):
# Data_Entry_2017*.csv + train_val_list*.txt + images*/images/*.png (1024 px). Labels are text-mined.
NIH_LABELS = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
)
# Infiltration is vague and the noisiest NIH label: never supervised from NIH.
NIH_UNANNOTATED = ("Infiltration",)


def find_nih_release(root: str | Path) -> dict[str, Any]:
    """Locates Data_Entry_2017*.csv, train_val_list*.txt and every *.png under `root`; fails closed."""
    root_p = Path(root)
    if not root_p.is_dir():
        raise FileNotFoundError(f"NIH root not found: {root_p}")
    csvs = sorted(p for p in root_p.rglob("Data_Entry_2017*.csv") if p.is_file())
    lists = sorted(p for p in root_p.rglob("train_val_list*.txt") if p.is_file())
    if len(csvs) != 1:
        raise FileNotFoundError(f"Expected exactly one Data_Entry_2017*.csv under {root_p}, found {[str(p) for p in csvs]}")
    if len(lists) != 1:
        raise FileNotFoundError(f"Expected exactly one train_val_list*.txt under {root_p}, found {[str(p) for p in lists]}")
    images: dict[str, Path] = {}
    for p in root_p.rglob("*.png"):
        if p.name in images:
            raise ValueError(f"Duplicate NIH image name {p.name}: {images[p.name]} and {p}")
        images[p.name] = p
    if not images:
        raise FileNotFoundError(f"No NIH .png images under {root_p}")
    return {"csv": csvs[0], "train_val_list": lists[0], "images": images}


NIH_INFILTRATION_CONFUSABLE = ("Consolidation", "Pneumonia", "Edema")


def select_nih_rows(
    rows: list[dict[str, str]],
    train_val: set[str],
    available: set[str],
    max_samples: int,
    seed: int = 42,
    class_quota: int = 2000,
    normal_quota: int = 6000,
    max_per_patient: int = 3,
) -> list[dict[str, Any]]:
    """
    Deterministic NIH sampler over official train_val images (Study 2):
      1. Abnormal images, rarest class first: for each supervised class in ascending train_val frequency,
         take shuffled images carrying it until that class reaches `class_quota` (images count for every
         class they carry); at most `max_per_patient` images per patient.
      2. Normals: only patients whose every train_val image is No Finding, one image per patient, with the
         AP/PA mix matched to the selected abnormal images; up to `normal_quota`.
      Total capped at `max_samples` (abnormal first). Infiltration-only images and rows with unknown or
      contradictory labels are skipped.
    """
    known = set(NIH_LABELS) | {"No Finding"}
    cands = []
    patient_all_normal: dict[str, bool] = {}
    for r in rows:
        name = str(r.get("Image Index") or "").strip()
        if not name or name not in train_val or name not in available:
            continue
        labels = [x.strip() for x in str(r.get("Finding Labels") or "").split("|") if x.strip()]
        if not labels or any(x not in known for x in labels):
            continue
        if "No Finding" in labels and len(labels) > 1:
            continue
        pid = str(r.get("Patient ID") or "").strip()
        if not pid:
            continue
        normal = labels == ["No Finding"]
        patient_all_normal[pid] = patient_all_normal.get(pid, True) and normal
        supervised = sorted({x for x in labels if x not in NIH_UNANNOTATED and x != "No Finding"})
        if not normal and not supervised:
            continue  # Infiltration-only
        cands.append({"name": name, "patient": pid, "normal": normal,
                      "findings": [canonicalize_label(x) for x in supervised],
                      "infiltration": "Infiltration" in labels,
                      "view": str(r.get("View Position") or "").strip().upper()})
    cands.sort(key=lambda c: c["name"])
    random.Random(seed).shuffle(cands)

    abnormal = [c for c in cands if not c["normal"]]
    freq = Counter(f for c in abnormal for f in c["findings"])
    per_class: Counter = Counter()
    per_patient: Counter = Counter()
    taken: set[str] = set()
    out: list[dict[str, Any]] = []
    for cls in sorted(freq, key=lambda k: (freq[k], k)):
        for c in abnormal:
            if len(out) >= max_samples or per_class[cls] >= class_quota:
                break
            if cls not in c["findings"] or c["name"] in taken or per_patient[c["patient"]] >= max_per_patient:
                continue
            out.append(c)
            taken.add(c["name"])
            per_patient[c["patient"]] += 1
            for f in c["findings"]:
                per_class[f] += 1

    room = max(0, min(normal_quota, max_samples - len(out)))
    if room:
        n_ab = max(1, len(out))
        ap_share = sum(1 for c in out if c["view"] == "AP") / n_ab
        want_ap = int(round(room * ap_share))
        want = {"AP": want_ap, "PA": room - want_ap}
        got = Counter()
        seen_patients: set[str] = set()
        for c in cands:
            if not c["normal"] or not patient_all_normal.get(c["patient"], False):
                continue
            if c["patient"] in seen_patients:
                continue
            v = "AP" if c["view"] == "AP" else "PA"
            if got[v] >= want[v]:
                continue
            out.append(c)
            seen_patients.add(c["patient"])
            got[v] += 1
            if sum(got.values()) >= room:
                break
    return out


def load_nih_cxr14_local(
    root: str | Path,
    max_samples: int = 20000,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    vision_cache: bool = False,
    seed: int = 42,
    class_quota: int = 2000,
    normal_quota: int = 6000,
    max_per_patient: int = 3,
    exclude_patient_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Loads a class-balanced, patient-capped NIH ChestX-ray14 train_val subset from a local release.
    `exclude_patient_ids` (IDs as `nih_<Patient ID>`) are removed BEFORE sampling, so quotas fill from others.
    """
    import csv
    from PIL import Image

    rel = find_nih_release(root)
    with open(rel["csv"], newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if exclude_patient_ids:
        n_before = len(rows)
        rows = [r for r in rows if f"nih_{str(r.get('Patient ID', '')).strip()}" not in exclude_patient_ids]
        print(f"[Loader] NIH ChestX-ray14: removed {n_before - len(rows)} entries of excluded patients before sampling.",
              flush=True)
    train_val = {ln.strip() for ln in Path(rel["train_val_list"]).read_text(encoding="utf-8").splitlines() if ln.strip()}
    picked = select_nih_rows(rows, train_val, set(rel["images"]), max_samples=max_samples, seed=seed,
                             class_quota=class_quota, normal_quota=normal_quota, max_per_patient=max_per_patient)
    print(f"[Loader] NIH ChestX-ray14: {len(rows)} entries, {len(train_val)} official train_val, "
          f"{len(rel['images'])} images found; selected {len(picked)} (quota {class_quota}/class, "
          f"{normal_quota} normals, <= {max_per_patient}/patient).", flush=True)
    out_img_dir = Path(img_cache_dir) / "nih_cxr14"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for i, c in enumerate(picked):
        with Image.open(rel["images"][c["name"]]) as im:
            im.load()
            if im.mode not in ("L", "I", "I;16"):
                im = im.convert("L")
            img_file = _save_resized_image(im, out_img_dir / f"nih_{Path(c['name']).stem}.jpg", image_size,
                                           vision_cache=vision_cache)
        records.append({
            "source": "NIH-CXR14",
            "patient_id": f"nih_{c['patient']}",
            "group_id": f"nih_{c['patient']}",
            "image_path": img_file,
            "findings": [{"label": f, "zone": PATHOLOGY_ONTOLOGY[f]["default_zone"]} for f in c["findings"]],
            "unannotated_labels": list(NIH_UNANNOTATED),
            # On images that also carry Infiltration, NIH uses these labels interchangeably with it, so their
            # negatives there are unreliable (positives are kept).
            "uncertain_labels": ([x for x in NIH_INFILTRATION_CONFUSABLE if x not in c["findings"]]
                                 if c["infiltration"] else []),
            "nih_view": c["view"],
        })
        if (i + 1) % 2000 == 0:
            print(f"  [NIH-CXR14] {i + 1} cached...", flush=True)
    counts = Counter(f["label"] for r in records for f in r["findings"])
    print(f"[Loader] NIH ChestX-ray14: loaded {len(records)} studies "
          f"({sum(1 for r in records if not r['findings'])} No Finding); per class {dict(sorted(counts.items()))}", flush=True)
    return records


# ---------------------------------------------------------------------------------------------------------
# Study 4 public radiologist-labelled data (STUDY4_PREREG.md, "Data additions").
# ---------------------------------------------------------------------------------------------------------
_NIH_IMAGE_RE = re.compile(r"^\d{8}_\d{3}\.png$")


def _read_rsna_mapping(mapping_json: str | Path, rsna_ids: set[str]) -> dict[str, str]:
    """
    RSNA patientId -> original NIH image name, from RSNA's published mapping file (a JSON list of objects).
    Field names are not assumed: in each object, the value that is a known RSNA id and the value that looks like
    an NIH image name ("00000003_000.png") are paired.
    """
    data = json.loads(Path(mapping_json).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    out: dict[str, str] = {}
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        vals = [str(v).strip() for v in item.values() if isinstance(v, (str, int))]
        rid = next((v for v in vals if v in rsna_ids), None)
        nih = next((Path(v).name for v in vals if _NIH_IMAGE_RE.match(Path(v).name)), None)
        if rid and nih:
            out[rid] = nih
    return out


def load_rsna_pneumonia_nih(
    rsna_dir: str | Path,
    mapping_json: str | Path,
    nih_root: str | Path,
    max_samples: int = 12000,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    vision_cache: bool = False,
    seed: int = 42,
    exclude_patient_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    RSNA Pneumonia Detection Challenge labels (radiologist-adjudicated, Society of Thoracic Radiology) applied to
    their original NIH ChestX-ray14 images (already attached for the NIH source), so no new images are needed.
      - class "Lung Opacity" (Target 1) -> Lung Opacity + Pneumonia (only these two classes are annotated)
      - class "Normal"                 -> a normal study (radiologist-read: no abnormality)
      - "No Lung Opacity / Not Normal" -> not used (abnormal, but which finding is unknown)
    Patients are NIH patients (`nih_<Patient ID>`), so NIH test-twin exclusions apply. All positives are kept,
    normals fill up to `max_samples`; at most one image per patient.
    """
    import random as _random

    from PIL import Image

    rsna_p = Path(rsna_dir)
    lab_csv = next(iter(sorted(rsna_p.rglob("stage_2_train_labels.csv"))), None)
    cls_csv = next(iter(sorted(rsna_p.rglob("stage_2_detailed_class_info.csv"))), None)
    if lab_csv is None or cls_csv is None:
        raise FileNotFoundError(f"RSNA: stage_2_train_labels.csv / stage_2_detailed_class_info.csv not under {rsna_p}")
    with open(cls_csv, newline="", encoding="utf-8") as fh:
        cls = {r["patientId"]: r["class"] for r in csv.DictReader(fh)}
    mapping = _read_rsna_mapping(mapping_json, set(cls))
    if len(mapping) < 0.95 * len(cls):
        raise ValueError(f"RSNA mapping covers only {len(mapping)}/{len(cls)} images; refusing to guess the rest")
    rel = find_nih_release(nih_root)
    with open(rel["csv"], newline="", encoding="utf-8") as fh:
        nih_pid = {r["Image Index"]: str(r["Patient ID"]).strip() for r in csv.DictReader(fh)}
    excluded = exclude_patient_ids or set()
    pos, neg, n_excl = [], [], 0
    for rid, c in sorted(cls.items()):
        name = mapping.get(rid)
        if name is None or name not in rel["images"] or name not in nih_pid:
            continue
        pid = f"nih_{nih_pid[name]}"
        if pid in excluded:
            n_excl += 1
            continue
        if c == "Lung Opacity":
            pos.append((rid, name, pid))
        elif c == "Normal":
            neg.append((rid, name, pid))
    rng = _random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    picked, seen = [], set()
    for item in pos + neg:
        if len(picked) >= max_samples:
            break
        if item[2] in seen:
            continue
        seen.add(item[2])
        picked.append(item)
    out_img_dir = Path(img_cache_dir) / "rsna_nih"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    pos_ids = {p[0] for p in pos}
    for i, (rid, name, pid) in enumerate(picked):
        with Image.open(rel["images"][name]) as im:
            im.load()
            if im.mode not in ("L", "I", "I;16"):
                im = im.convert("L")
            img_file = _save_resized_image(im, out_img_dir / f"rsna_{Path(name).stem}.jpg", image_size,
                                           vision_cache=vision_cache)
        findings = ([{"label": c, "zone": PATHOLOGY_ONTOLOGY[c]["default_zone"]} for c in ("Lung Opacity", "Pneumonia")]
                    if rid in pos_ids else [])
        records.append({"source": "RSNA-Pneumonia", "patient_id": pid, "group_id": pid, "image_path": img_file,
                        "findings": findings, "nih_image": name})
        if (i + 1) % 2000 == 0:
            print(f"  [RSNA-Pneumonia] {i + 1} cached...", flush=True)
    print(f"[Loader] RSNA-Pneumonia: {len(cls)} labelled, {len(mapping)} mapped to NIH, {n_excl} excluded (test twins); "
          f"loaded {len(records)} ({sum(1 for r in records if r['findings'])} opacity, "
          f"{sum(1 for r in records if not r['findings'])} normal)", flush=True)
    return records


def siim_rle_to_mask(rle: str, width: int = 1024, height: int = 1024) -> Any:
    """SIIM-ACR relative run-length encoding (column-major) -> boolean mask; '-1' or '' -> empty mask."""
    import numpy as np

    mask = np.zeros(width * height, dtype=bool)
    vals = [int(x) for x in str(rle).split()] if str(rle).strip() not in ("", "-1") else []
    pos = 0
    for start, length in zip(vals[0::2], vals[1::2]):
        pos += start
        mask[pos:pos + length] = True
        pos += length
    return mask.reshape(width, height).T


def load_siim_full_local(
    root: str | Path,
    max_samples: int = 12000,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    vision_cache: bool = False,
    source_size: int = 256,
    exclude_image_ids: set[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Full SIIM-ACR Pneumothorax training set (train-rle.csv + DICOM or PNG images named by ImageId), stored at
    `source_size` px first (256 = the format of the SIIM images already used, nwirandx/siim-pneumothorax-256-2400)
    and then cached like every other source. Labels: Pneumothorax only (as for the existing SIIM source).
    `exclude_image_ids` (SIIM ImageIds of the locked test) are removed before anything is read.
    """
    import random as _random

    import numpy as np
    from PIL import Image

    root_p = Path(root)
    rle_csv = next(iter(sorted(p for p in root_p.rglob("*.csv") if "rle" in p.name.lower())), None)
    if rle_csv is None:
        raise FileNotFoundError(f"SIIM: no *rle*.csv under {root_p}")
    rles: dict[str, list[str]] = defaultdict(list)
    with open(rle_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, skipinitialspace=True):
            keys = {k.strip(): v for k, v in r.items()}
            code = str(keys.get("EncodedPixels") or "-1").strip()
            rles[str(keys["ImageId"]).strip()].append("-1" if code.lower() in ("", "nan", "none") else code)
    files: dict[str, Path] = {}
    for p in sorted(root_p.rglob("*")):  # DICOM wins over a PNG of the same id (e.g. a mask)
        if p.suffix.lower() == ".dcm" or (p.suffix.lower() == ".png" and p.stem not in files
                                           and "mask" not in str(p.relative_to(root_p)).lower()):
            files[p.stem] = p
    excluded = exclude_image_ids or set()
    ids = sorted(i for i in rles if i in files and i not in excluded)
    n_excl = sum(1 for i in rles if i in excluded)
    _random.Random(seed).shuffle(ids)
    ids = ids[:max_samples]
    out_img_dir = Path(img_cache_dir) / "siim_full"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for i, iid in enumerate(ids):
        p = files[iid]
        if p.suffix.lower() == ".dcm":
            import pydicom

            ds = pydicom.dcmread(str(p))
            arr = ds.pixel_array.astype(np.float32)
            if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
                arr = arr.max() - arr
            arr = (255 * (arr - arr.min()) / max(1e-6, float(arr.max() - arr.min()))).astype(np.uint8)
            im = Image.fromarray(arr)
        else:
            with Image.open(p) as src:
                im = src.convert("L")
        w, h = im.size
        im = im.resize((source_size, source_size), Image.BILINEAR)
        img_file = _save_resized_image(im, out_img_dir / f"siim_full_{iid}.jpg", image_size, vision_cache=vision_cache)
        mask = np.zeros((h, w), dtype=bool)
        for code in rles[iid]:
            if code not in ("", "-1"):
                mask |= siim_rle_to_mask(code, w, h)
        findings: list[dict[str, Any]] = []
        if mask.any():
            boxes = _extract_mask_boxes(mask, min_pixels=8)
            zones = [bbox_to_anatomical_zone(b, "Pneumothorax", img_w=w, img_h=h) for b in boxes]
            for z in _merge_component_zones(zones, "Pneumothorax") or [PATHOLOGY_ONTOLOGY["Pneumothorax"]["default_zone"]]:
                findings.append({"label": "Pneumothorax", "zone": z})
        rec = {"source": "SIIM-Pneumothorax-full", "patient_id": f"siim_{iid}", "group_id": f"siim_{iid}",
               "image_path": img_file, "findings": findings}
        if not findings:
            rec["siim_negative"] = True
        records.append(rec)
        if (i + 1) % 2000 == 0:
            print(f"  [SIIM-full] {i + 1} cached...", flush=True)
    print(f"[Loader] SIIM-full: {len(rles)} labelled, {n_excl} locked-test images excluded; loaded {len(records)} "
          f"({sum(1 for r in records if r['findings'])} pneumothorax)", flush=True)
    return records


CHESTX_DET_TRAIN_JSON_SHA256 = "1de7dc214e1436e37868b0f035c1c000da3510ea86dac6621fe412d542eabd3c"  # Deepwise d82eb07


def load_chestx_det_official(
    root: str | Path,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    vision_cache: bool = False,
    labels_json: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    ChestX-Det TRAIN split from Deepwise's official release (ChestX_Det_train.json + train images; 3,025 NIH
    radiographs labelled by certified radiologists, 13 findings). Image-level labels come from `syms` (masks are not
    used). The test split is never read: the locked test contains ChestX-Det test images.
    """
    from PIL import Image

    import hashlib

    root_p = Path(root)
    if labels_json:
        js = Path(labels_json)
    else:
        js = next(iter(sorted(p for p in root_p.rglob("*.json") if p.name.lower() == "chestx_det_train.json")), None)
    if js is None or not js.is_file():
        raise FileNotFoundError(f"ChestX-Det: ChestX_Det_train.json not under {root_p} (pass --chestx-det-labels-json)")
    digest = hashlib.sha256(js.read_bytes()).hexdigest()
    if digest != CHESTX_DET_TRAIN_JSON_SHA256:
        raise ValueError(f"ChestX-Det: {js} is not the official Deepwise train labels (sha256 {digest})")
    items = json.loads(js.read_text(encoding="utf-8"))
    imgs = {p.name: p for p in root_p.rglob("*.png")
            if "test" not in {q.lower() for q in p.relative_to(root_p).parts[:-1]}}
    out_img_dir = Path(img_cache_dir) / "chestx_det_official"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for it in items:
        p = imgs.get(it["file_name"])
        if p is None:
            continue
        with Image.open(p) as im:
            im.load()
            img_file = _save_resized_image(im.convert("L"), out_img_dir / f"cxdet_{Path(it['file_name']).stem}.jpg",
                                           image_size, vision_cache=vision_cache)
        labels = sorted({c for c in (canonicalize_label(s) for s in it.get("syms") or []) if c})
        stem = Path(it["file_name"]).stem
        records.append({"source": "ChestX-Det-official", "patient_id": f"chestxdet_official_{stem}",
                        "group_id": f"chestxdet_official_{stem}", "image_path": img_file,
                        "findings": [{"label": c, "zone": PATHOLOGY_ONTOLOGY[c]["default_zone"]} for c in labels]})
    if items and not records:
        raise RuntimeError(f"ChestX-Det: none of the {len(items)} labelled train images was found under {root_p}")
    print(f"[Loader] ChestX-Det official train: {len(items)} labelled, loaded {len(records)} "
          f"({sum(1 for r in records if not r['findings'])} normal)", flush=True)
    return records


FISABIO_CLASSES = ("Negative for Pneumonia", "Typical Appearance", "Indeterminate Appearance", "Atypical Appearance")


def load_fisabio_covid(
    labels_dir: str | Path,
    images_dir: str | Path,
    img_cache_dir: str = "./.tmp/training_images",
    image_size: int = 512,
    vision_cache: bool = False,
) -> list[dict[str, Any]]:
    """
    SIIM-FISABIO-RSNA COVID-19 study labels (radiologists): "Typical Appearance" -> Pneumonia + Lung Opacity;
    "Negative for Pneumonia" -> Pneumonia negative only (other opacities possible, so Lung Opacity is left
    unannotated); "Indeterminate"/"Atypical" -> not used. One image per study; images are any PNG/JPG copy named
    by image id (e.g. a resized-PNG Kaggle dataset).
    """
    from PIL import Image

    lp = Path(labels_dir)
    st_csv = next(iter(sorted(lp.rglob("train_study_level.csv"))), None)
    im_csv = next(iter(sorted(lp.rglob("train_image_level.csv"))), None)
    if st_csv is None or im_csv is None:
        raise FileNotFoundError(f"FISABIO: train_study_level.csv / train_image_level.csv not under {lp}")
    with open(st_csv, newline="", encoding="utf-8") as fh:
        study = {}
        for r in csv.DictReader(fh):
            sid = r["id"].replace("_study", "")
            study[sid] = next((c for c in FISABIO_CLASSES if str(r.get(c, "0")).strip() == "1"), None)
    files = {p.stem: p for p in Path(images_dir).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    out_img_dir = Path(img_cache_dir) / "fisabio_covid"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with open(im_csv, newline="", encoding="utf-8") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: r["id"])
    for r in rows:
        sid = r["StudyInstanceUID"]
        iid = r["id"].replace("_image", "")
        cls = study.get(sid)
        if sid in seen or cls not in ("Typical Appearance", "Negative for Pneumonia") or iid not in files:
            continue
        seen.add(sid)
        with Image.open(files[iid]) as im:
            im.load()
            img_file = _save_resized_image(im.convert("L"), out_img_dir / f"fisabio_{iid}.jpg", image_size,
                                           vision_cache=vision_cache)
        pos = cls == "Typical Appearance"
        rec = {"source": "FISABIO-COVID", "patient_id": f"fisabio_{sid}", "group_id": f"fisabio_{sid}",
               "image_path": img_file,
               "findings": ([{"label": c, "zone": PATHOLOGY_ONTOLOGY[c]["default_zone"]}
                             for c in ("Lung Opacity", "Pneumonia")] if pos else [])}
        if not pos:
            rec["unannotated_labels"] = ["Lung Opacity"]
        records.append(rec)
    print(f"[Loader] FISABIO-COVID: {len(study)} studies, loaded {len(records)} "
          f"({sum(1 for r in records if r['findings'])} typical pneumonia, "
          f"{sum(1 for r in records if not r['findings'])} negative)", flush=True)
    return records


SUPPLEMENTARY_SOURCES = ("RSNA-Pneumonia", "FISABIO-COVID")
SUPPLEMENTARY_FRACTION = 0.10


def split_supplementary(records: list[dict[str, Any]], seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    """
    Study 4 supplementary pneumonia check: a fixed 10% of RSNA/FISABIO patients (hash of patient id) is held out
    of training entirely, and so is every other record of those patients (e.g. their NIH images). Report-only.
    """
    import hashlib

    def held(pid: str) -> bool:
        h = int(hashlib.sha256(f"{seed}:supp:{pid}".encode()).hexdigest()[:8], 16)
        return h / 0xFFFFFFFF < SUPPLEMENTARY_FRACTION

    held_pids = {str(r["patient_id"]) for r in records
                 if r.get("source") in SUPPLEMENTARY_SOURCES and held(str(r["patient_id"]))}
    supp = [r for r in records if r.get("source") in SUPPLEMENTARY_SOURCES and str(r["patient_id"]) in held_pids]
    keep = [r for r in records if str(r["patient_id"]) not in held_pids]
    return keep, supp, held_pids


def load_locked_siim_ids(manifest: str | Path | None) -> set[str]:
    """SIIM ImageIds of the locked test (patient_id `siim_<ImageId>`), to exclude from SIIM training data."""
    if not manifest:
        return set()
    out = set()
    for line in Path(manifest).read_text(encoding="utf-8").splitlines():
        if line.strip():
            pid = str(json.loads(line).get("patient_id", ""))
            if pid.startswith("siim_"):
                out.add(pid[len("siim_"):])
    return out


def load_vindr_csv(csv_path: str, image_dir: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    """Loads VinDr-CXR train.csv annotations (aggregated by image_id with bounding boxes)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_id = row["image_id"]
            class_name = row.get("class_name", "")
            canon = canonicalize_label(class_name)
            if canon and row.get("x_min"):
                box = [float(row["x_min"]), float(row["y_min"]), float(row["x_max"]), float(row["y_max"])]
                grouped[img_id].append({"label": canon, "bbox": box})
            else:
                grouped.setdefault(img_id, [])

    records: list[dict[str, Any]] = []
    for img_id, raw_items in grouped.items():
        if max_samples and len(records) >= max_samples:
            break
        img_path = Path(image_dir) / f"{img_id}.png"
        if not img_path.exists():
            img_path = Path(image_dir) / f"{img_id}.jpg"
        if not img_path.exists():
            continue
        findings = [
            {"label": it["label"], "zone": bbox_to_anatomical_zone(it["bbox"], it["label"])}
            for it in raw_items
        ]
        records.append({
            "source": "VinDr-CXR",
            "patient_id": f"vindr_{img_id}",
            "group_id": f"vindr_{img_id}",
            "image_path": str(img_path),
            "findings": findings,
        })
    return records


def load_generic_jsonl(jsonl_path: str) -> list[dict[str, Any]]:
    """Loads custom JSONL annotations: {image_path, findings: [{label, bbox?, zone?}]}."""
    records: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            norm_findings = []
            for f_item in item.get("findings", []):
                canon = canonicalize_label(f_item["label"])
                if not canon:
                    continue
                zone = f_item.get("zone") or bbox_to_anatomical_zone(f_item.get("bbox"), canon)
                norm_findings.append({"label": canon, "zone": zone})
            records.append({
                "source": item.get("source", "custom"),
                "patient_id": str(item.get("patient_id") or item.get("group_id") or f"custom_{idx:06d}"),
                "group_id": item.get("group_id") or f"custom_{idx:06d}",
                "image_path": item["image_path"],
                "findings": norm_findings,
                "note": item.get("note"),
            })
    return records


# =====================================================================
# 5. LEAK-FREE SPLITTING, REBALANCING & 3-MODE AUTHENTICATOR FORMATTING
# =====================================================================
PRIORITY_CLASSES: tuple[str, ...] = (
    "Pneumothorax",
    "Effusion",
    "Consolidation",
    "Cardiomegaly",
    "Edema",
    "Nodule",
    "Mass",
    "Atelectasis",
    "Fracture",
)


def _record_patient_key(rec: dict[str, Any], idx: int = 0) -> str:
    """Canonical patient identifier used across leakage filtering, splitting, and assertions."""
    return str(rec.get("patient_id") or rec.get("group_id") or rec.get("image_path") or f"rec_{idx}")


def load_excluded_patient_ids(json_path: str | Path | None) -> set[str]:
    """Loads held-out patient IDs from either a JSON list or a JSONL manifest."""
    if not json_path:
        return set()
    p = Path(json_path)
    if not p.exists():
        raise FileNotFoundError(f"Excluded patients file not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    excluded: set[str] = set()
    if text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            for entry in parsed:
                if isinstance(entry, dict):
                    pid = entry.get("patient_id") or entry.get("group_id")
                    if pid:
                        excluded.add(str(pid))
                elif entry:
                    excluded.add(str(entry))
        elif isinstance(parsed, dict):
            for pid in parsed.get("patient_ids", []):
                if pid:
                    excluded.add(str(pid))
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("patient_id") or obj.get("group_id")
            if pid:
                excluded.add(str(pid))
    return excluded


def filter_excluded_patients(
    records: list[dict[str, Any]],
    excluded_ids: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Strips any study matching an excluded patient/group ID BEFORE splitting or balancing."""
    if not excluded_ids:
        return list(records), 0
    kept: list[dict[str, Any]] = []
    removed = 0
    for idx, rec in enumerate(records):
        pid = _record_patient_key(rec, idx)
        gid = str(rec.get("group_id") or "")
        if pid in excluded_ids or (gid and gid in excluded_ids):
            removed += 1
            continue
        kept.append(rec)
    return kept, removed


def assert_zero_patient_leakage(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    excluded_ids: set[str] | None = None,
) -> None:
    """Asserts strictly zero patient overlap across train, val, and held-out exclusion lists."""
    train_pids = {_record_patient_key(r, i) for i, r in enumerate(train_recs)}
    val_pids = {_record_patient_key(r, i) for i, r in enumerate(val_recs)}
    tv_overlap = train_pids & val_pids
    if tv_overlap:
        raise AssertionError(f"Patient leakage between train and val splits: {sorted(tv_overlap)[:5]}")
    if excluded_ids:
        te_overlap = train_pids & excluded_ids
        ve_overlap = val_pids & excluded_ids
        if te_overlap or ve_overlap:
            raise AssertionError(
                f"Held-out patient leakage detected! train={len(te_overlap)}, val={len(ve_overlap)}"
            )


def _source_family(source: Any) -> str:
    s = str(source or "").lower()
    for key in ("padchest", "chexpert", "siim", "rsna", "fisabio", "nih", "chestx-det", "chestx_det", "vindr"):
        if key in s:
            return key.replace("_", "-")
    return "other"


def _split_family(rec: dict[str, Any]) -> str:
    """Split family: the source family, except Study 3's never-used CheXpert patients ("chexpert-fresh")."""
    if rec.get("val_cohort") == "fresh":
        return "chexpert-fresh"
    return _source_family(rec.get("source"))


def resolve_deferred_u_ones(
    train_recs: list[dict[str, Any]], val_recs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """
    Study 3: CheXpert U-One labels (uncertain read as positive) are positives in TRAINING and uncertain (masked,
    neither positive nor negative) in VALIDATION, so validation never scores an auto-labeler "maybe" as a finding.
    A validation study whose only positives were U-Ones has no certain status (not normal, not certainly
    abnormal) and is dropped from validation.
    """
    stats = {"train_u_one_findings": 0, "val_u_one_masked": 0, "val_dropped_u_one_only": 0}
    for r in train_recs:
        extra = [x for x in r.pop("u_one_labels", []) or [] if x not in {f["label"] for f in r["findings"]}]
        for lbl in extra:
            r["findings"] = list(r["findings"]) + [{"label": lbl, "zone": PATHOLOGY_ONTOLOGY[lbl]["default_zone"]}]
        stats["train_u_one_findings"] += len(extra)
    kept_val = []
    for r in val_recs:
        u = list(r.pop("u_one_labels", []) or [])
        if u:
            stats["val_u_one_masked"] += len(u)
            r["uncertain_labels"] = sorted(set(r.get("uncertain_labels") or []) | set(u))
            if not r["findings"]:
                stats["val_dropped_u_one_only"] += 1
                continue
        kept_val.append(r)
    return train_recs, kept_val, stats


PARENT_CHILD = ("Cardiomegaly", "Enlarged Cardiomediastinum")


def apply_parent_ecm(recs: list[dict[str, Any]]) -> dict[str, int]:
    """
    Study 4 Rule 2: an enlarged heart is part of an enlarged cardiomediastinal silhouette, so a study labelled
    Cardiomegaly is also labelled Enlarged Cardiomediastinum (radiologist test convention). Applied to train and
    validation records alike; an uncertain Cardiomegaly makes Enlarged Cardiomediastinum uncertain (never
    positive). Sources that do not annotate Enlarged Cardiomediastinum keep it masked in training.
    """
    child, parent = PARENT_CHILD
    stats = {"parent_added": 0, "parent_uncertain_added": 0}
    for r in recs:
        labels = {f["label"] for f in r["findings"]}
        if child in labels and parent not in labels:
            r["findings"] = list(r["findings"]) + [{"label": parent, "zone": PATHOLOGY_ONTOLOGY[parent]["default_zone"]}]
            stats["parent_added"] += 1
            unc = set(r.get("uncertain_labels") or [])
            if parent in unc:
                r["uncertain_labels"] = sorted(unc - {parent})
            unann = set(r.get("unannotated_labels") or [])
            if parent in unann:  # a positive parent must be trained (Study 5 review fix)
                r["unannotated_labels"] = sorted(unann - {parent})
        elif child in set(r.get("uncertain_labels") or []) and parent not in labels:
            unc = set(r.get("uncertain_labels") or [])
            if parent not in unc:
                r["uncertain_labels"] = sorted(unc | {parent})
                stats["parent_uncertain_added"] += 1
    return stats


def assign_val_roles(val_recs: list[dict[str, Any]]) -> dict[str, int]:
    """
    Study 3: never-used CheXpert patients ("fresh") form the calibration/gate half of validation; CheXpert
    patients from the Study 2 range ("prior") may only steer epoch selection. Other sources keep the hash split.
    """
    counts = Counter()
    for r in val_recs:
        cohort = r.get("val_cohort")
        if cohort == "fresh":
            r["val_role"] = "calib"
        elif cohort == "prior":
            r["val_role"] = "select"
        counts[r.get("val_role", "hash")] += 1
    return dict(counts)


def split_records_by_group(
    records: list[dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
    source_val_ratio: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Splits studies strictly by patient/group ID BEFORE oversampling so zero patients leak into val.
    `source_val_ratio` (Study 2, e.g. {"padchest": 0.25}): per source family ratio; groups of each family are
    then split separately (other families use `val_ratio`). Default None keeps the v3.1 single global split.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        gid = _record_patient_key(rec, idx)
        grouped[gid].append(rec)

    group_ids = list(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    if len(group_ids) <= 1:
        return list(records), list(records)

    if source_val_ratio:
        def _ratio(fam: str) -> float:
            return float(source_val_ratio.get(fam, val_ratio))

        fam_of = {gid: _split_family(grouped[gid][0]) for gid in group_ids}
        mixed = [gid for gid in group_ids if len({_split_family(r) for r in grouped[gid]}) > 1]
        # A patient whose images come from several sources (Study 4: RSNA labels on NIH images of the same NIH
        # patients) is allowed only when every one of those sources is training-only; the whole patient then stays
        # in training, so no patient can straddle the split.
        bad = [gid for gid in mixed if any(_ratio(_split_family(r)) != 0.0 for r in grouped[gid])]
        if bad:
            raise ValueError(f"Patient groups span several sources, cannot split per source: {bad[:3]}")
        for gid in mixed:
            fam_of[gid] = "__training_only__"
        val_gids = set()
        for fam in sorted(set(fam_of.values())):
            fam_ids = [gid for gid in group_ids if fam_of[gid] == fam]
            ratio = 0.0 if fam == "__training_only__" else _ratio(fam)
            if not 0.0 <= ratio < 1.0:
                raise ValueError(f"source val ratio for {fam} must be in [0, 1), got {ratio}")
            if ratio == 0.0 or not fam_ids:
                continue  # e.g. NIH in Study 2: training only
            val_gids.update(fam_ids[: max(1, int(round(len(fam_ids) * ratio)))])
    else:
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


def _copy_with_variant(rec: dict[str, Any], variant_idx: int) -> dict[str, Any]:
    out = dict(rec)
    out["aug_variant"] = variant_idx
    return out


def balance_records_against_normal_bias(
    records: list[dict[str, Any]],
    max_normal_ratio: float = 0.20,
    min_class_count: int = 400,
    seed: int = 42,
    max_oversample_factor: float | None = None,
) -> list[dict[str, Any]]:
    """
    `max_oversample_factor` (backup only; None = unlimited as in v3.1): a rare class is copied up to at most
    factor x its raw study count, so a class with 40 raw studies reaches 200, not 400.

    Rebalances training dataset to eradicate "Normal-biased" and source-shortcut learning:
      - Oversamples underrepresented etiologies up to `min_class_count`, tagging copies
        with incrementing `aug_variant: k` so training applies distinct non-flip jitter.
      - Enforces per-source Normal balance among sources that carry verified Normals
        (~50/50 if SIIM Normals are present, or skipped cleanly when positives-only SIIM
        has 0 Normal records; ~22% within multi-label sources), while capping global
        Normals at `max_normal_ratio`.
    """
    rng = random.Random(seed)
    normal_recs = [_copy_with_variant(r, 0) for r in records if not r["findings"]]
    abnormal_recs = [_copy_with_variant(r, 0) for r in records if r["findings"]]

    if not abnormal_recs:
        return records

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    copy_counter: Counter[str] = Counter()
    for idx, rec in enumerate(abnormal_recs):
        pid = _record_patient_key(rec, idx)
        seen_in_rec = set()
        for f_item in rec["findings"]:
            lbl = f_item["label"]
            if lbl not in seen_in_rec:
                by_class[lbl].append(rec)
                seen_in_rec.add(lbl)
        copy_counter[pid] = 0

    balanced_abn = list(abnormal_recs)
    for canon in sorted(by_class.keys()):
        class_recs = by_class[canon]
        if 0 < len(class_recs) < min_class_count:
            needed = min_class_count - len(class_recs)
            if max_oversample_factor is not None:
                needed = min(needed, int(math.floor((float(max_oversample_factor) - 1.0) * len(class_recs))))
                if needed <= 0:
                    continue
            picked = rng.choices(class_recs, k=needed)
            for idx, base_rec in enumerate(picked):
                pid = _record_patient_key(base_rec, idx)
                copy_counter[pid] += 1
                balanced_abn.append(_copy_with_variant(base_rec, copy_counter[pid]))

    if not normal_recs:
        rng.shuffle(balanced_abn)
        return balanced_abn

    # Per-source Normal allocation under global max_normal_ratio cap
    max_globals = max(1, int(len(balanced_abn) * (max_normal_ratio / max(1e-5, 1.0 - max_normal_ratio))))
    abn_by_src: Counter[str] = Counter(str(r.get("source", "default")) for r in balanced_abn)
    norm_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in normal_recs:
        norm_by_src[str(r.get("source", "default"))].append(r)

    # Positives-only sources (e.g. SIIM with positives_only=True) have 0 Normals and are intentionally excluded.
    siim_srcs = [s for s in norm_by_src if "siim" in s.lower()]
    other_srcs = [s for s in norm_by_src if "siim" not in s.lower()]

    src_targets: dict[str, int] = {}
    budget_left = max_globals
    for s in siim_srcs:
        abn_cnt = abn_by_src.get(s, 0)
        want = abn_cnt if abn_cnt > 0 else min(len(norm_by_src[s]), max(1, max_globals // 4))
        take_n = min(want, budget_left)
        src_targets[s] = take_n
        budget_left = max(0, budget_left - take_n)

    raw_other_wants: dict[str, int] = {}
    for s in other_srcs:
        abn_cnt = abn_by_src.get(s, 0)
        if abn_cnt > 0:
            raw_other_wants[s] = max(1, int(round(abn_cnt * 0.22 / 0.78)))
        else:
            raw_other_wants[s] = len(norm_by_src[s])

    sum_other = sum(raw_other_wants.values())
    if sum_other > 0 and budget_left > 0:
        for s in other_srcs:
            if sum_other <= budget_left:
                src_targets[s] = raw_other_wants[s]
            else:
                src_targets[s] = max(1 if budget_left >= len(other_srcs) else 0, int(round(raw_other_wants[s] * (budget_left / sum_other))))
    else:
        for s in other_srcs:
            src_targets[s] = 0

    # Enforce strict global budget ceiling if rounding pushed sum slightly over
    total_norm_target = sum(src_targets.values())
    if total_norm_target > max_globals and total_norm_target > 0:
        excess = total_norm_target - max_globals
        for s in sorted(src_targets.keys(), key=lambda k: src_targets[k], reverse=True):
            if excess <= 0:
                break
            drop = min(excess, src_targets[s])
            src_targets[s] -= drop
            excess -= drop

    selected_normals: list[dict[str, Any]] = []
    for s, target_n in src_targets.items():
        pool = norm_by_src[s]
        if target_n <= 0 or not pool:
            continue
        if len(pool) >= target_n:
            selected_normals.extend(rng.sample(pool, target_n))
        else:
            selected_normals.extend(pool)
            needed = target_n - len(pool)
            for idx, base_rec in enumerate(rng.choices(pool, k=needed)):
                pid = _record_patient_key(base_rec, idx)
                copy_counter[pid] += 1
                selected_normals.append(_copy_with_variant(base_rec, copy_counter[pid]))

    combined = balanced_abn + selected_normals
    rng.shuffle(combined)
    return combined


def validate_min_class_counts(
    records: list[dict[str, Any]],
    min_class_count: int,
    strict: bool = True,
) -> dict[str, int]:
    """Counts per-class occurrences across records and fails loudly if any loaded priority class < min_class_count."""
    counts: Counter[str] = Counter()
    for rec in records:
        if not rec.get("findings"):
            counts["Normal"] += 1
        else:
            for lbl in {f["label"] for f in rec["findings"]}:
                counts[lbl] += 1

    if strict and min_class_count > 0:
        shortfalls = {
            cls: counts[cls]
            for cls in PRIORITY_CLASSES
            if 0 < counts[cls] < min_class_count
        }
        if shortfalls:
            raise ValueError(
                f"--strict-min-class failed: loaded priority class(es) below min_class_count={min_class_count}: {shortfalls}"
            )
    return dict(counts)


def print_dataset_summary_table(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
) -> None:
    """Prints Per-Source Normal Balance and Class-Count tables cleanly during build."""
    print("\n" + "=" * 78)
    print("DATASET BUILDER: PER-SOURCE NORMAL BALANCE TABLE (TRAIN / VAL)")
    print("=" * 78)
    print(f"  {'Split/Source':<28} | {'Total':>7} | {'Abnormal':>8} | {'Normal':>7} | {'Normal %':>8}")
    print("-" * 78)
    for split_name, subset in (("TRAIN", train_recs), ("VAL", val_recs)):
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in subset:
            by_src[str(r.get("source", "default"))].append(r)
        for src in sorted(by_src.keys()):
            recs = by_src[src]
            n_tot = len(recs)
            n_norm = sum(1 for r in recs if not r.get("findings"))
            n_abn = n_tot - n_norm
            pct = (100.0 * n_norm / n_tot) if n_tot else 0.0
            print(f"  {f'{split_name}:{src}':<28} | {n_tot:>7} | {n_abn:>8} | {n_norm:>7} | {pct:>7.1f}%")

    class_counts: Counter[str] = Counter()
    for r in train_recs:
        if not r.get("findings"):
            class_counts["Normal"] += 1
        else:
            for lbl in {f["label"] for f in r["findings"]}:
                class_counts[lbl] += 1

    print("-" * 78)
    print("TRAIN CLASS-COUNT TABLE (* = Priority Finding):")
    for cls, cnt in sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        star = "*" if cls in PRIORITY_CLASSES else " "
        print(f"  {star} {cls:<26}: {cnt:>6}")
    print("=" * 78 + "\n", flush=True)


def _build_cad_prompt(cad_summary: str, format_version: str = "v2") -> str:
    """Shared CAD prompt template used identically in Mode 2 (confirm) and Mode 3 (reject)."""
    if format_version == "v3":
        return (
            f"Candidate Ensemble CAD findings: {cad_summary}.\n"
            "Inspect this frontal chest X-ray, authenticate the CAD alerts, and report FINDINGS and IMPRESSION."
        )
    return (
        f"Candidate Ensemble CAD findings: {cad_summary}.\n"
        "Authenticate these CAD alerts against the radiograph and analyze this chest X-ray "
        "step-by-step according to the 5-Rule Clinical Rulebook."
    )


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
    format_version: str = "v3",
) -> dict[str, Any]:
    """Formats a record into SmolVLM chat messages (v3 concise or v2 5-rule) + validates compliance."""
    effective_mode = mode or ("cad_aligned" if include_cad_context else "pure")
    local_rng = rng or random.Random(42)

    rejected_notes: list[str] | None = None
    rejection_subtype: str | None = None

    if effective_mode == "pure":
        if format_version == "v3":
            user_text = "Inspect this frontal chest X-ray and report FINDINGS and IMPRESSION."
        else:
            user_text = "Analyze this chest X-ray step-by-step according to the 5-Rule Clinical Rulebook."
    elif effective_mode == "cad_aligned":
        if not record["findings"]:
            cad_summary = "No acute cardiopulmonary pathology detected above Dual-Gate threshold"
        else:
            cad_summary = "; ".join(
                f"{PATHOLOGY_ONTOLOGY[f['label']]['clinical_name']} at {f['zone']}"
                for f in record["findings"][:4]
            )
        user_text = _build_cad_prompt(cad_summary, format_version=format_version)
    elif effective_mode == "cad_reject":
        cad_summary, rejected_notes, rejection_subtype = _build_mode3_rejection_payload(
            record, local_rng, class_weights=class_weights
        )
        user_text = _build_cad_prompt(cad_summary, format_version=format_version)
    else:
        raise ValueError(f"Unsupported mode: {effective_mode}")

    findings_span: list[int] | None = None
    if format_version == "v3":
        target_report, span_tuple = build_v3_target(
            record["findings"],
            rejected_cad_notes=rejected_notes,
        )
        findings_span = [span_tuple[0], span_tuple[1]]
        system_prompt = SYSTEM_RULEBOOK_V3
    else:
        target_report = build_rulebook_target(
            record["findings"],
            raw_report_note=record.get("note"),
            rejected_cad_notes=rejected_notes,
        )
        system_prompt = SYSTEM_RULEBOOK

    ok, errs = validate_rulebook_compliance(target_report, version=format_version)
    if not ok:
        raise ValueError(f"Generated target failed {format_version} validation: {errs}")

    sample_out: dict[str, Any] = {
        "source": record.get("source", "unknown"),
        "patient_id": str(record.get("patient_id") or record.get("group_id") or ""),
        "group_id": record.get("group_id", ""),
        "image_path": record["image_path"],
        "labels": [f["label"] for f in record["findings"]],
        "mode": effective_mode,
        "rejection_subtype": rejection_subtype,
        "cad_conditioned": effective_mode != "pure",
        "format_version": format_version,
        "aug_variant": int(record.get("aug_variant", 0)),
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": target_report}]},
        ],
    }
    if findings_span is not None:
        sample_out["findings_span"] = findings_span
    if record.get("val_role") in ("select", "calib"):
        sample_out["val_role"] = record["val_role"]
    if "unannotated_labels" in record:
        sample_out["unannotated_labels"] = sorted({str(lbl) for lbl in (record.get("unannotated_labels") or []) if str(lbl)})
    if "uncertain_labels" in record:
        pos_set = set(sample_out["labels"])
        sample_out["uncertain_labels"] = sorted(
            {str(lbl) for lbl in (record.get("uncertain_labels") or []) if str(lbl) and str(lbl) not in pos_set}
        )
    return sample_out


def _emit_three_mode_samples(
    records: list[dict[str, Any]],
    seed: int = 42,
    pure_ratio: float = 0.50,
    cad_aligned_ratio: float = 0.20,
    format_version: str = "v3",
) -> list[dict[str, Any]]:
    """
    Emits 3-Mode mixture with frequency-matched CAD distractors:
      - When pure_ratio >= 0.70 (v3 pure-first default 80/10/10), uses exact pure/aligned/reject
        proportions across both Normal and Abnormal studies.
      - When pure_ratio < 0.70 (legacy v2.2 mix), retains 40/10/50 split on Normal studies.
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
        if (not rec["findings"]) and (pure_ratio < 0.70):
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
        samples.append(
            format_vlm_chat_sample(
                rec,
                mode=mode,
                rng=rng,
                class_weights=class_weights,
                format_version=format_version,
            )
        )
    rng.shuffle(samples)
    return samples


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
    parser = argparse.ArgumentParser(description="Build balanced 3-Mode CXR training JSONL for SmolVLM (v3 default).")
    parser.add_argument("--chestx-det", action="store_true", help="Include HuggingFace natealberti/ChestX-Det.")
    parser.add_argument("--chexpert-hf", action="store_true", help="Include HuggingFace danjacobellis/chexpert.")
    parser.add_argument("--padchest-gr", action="store_true", help="Include HuggingFace JasonZZ0601/PadChest-GR-Xray.")
    parser.add_argument("--siim-pneumo", action="store_true", help="Include HuggingFace nwirandx/siim-pneumothorax-256-2400.")
    parser.add_argument("--max-per-source", type=int, default=None, help="Cap samples per dataset source.")
    parser.add_argument("--max-padchest", type=int, default=None, help="Optional separate cap for heavy 16-bit PadChest-GR.")
    parser.add_argument("--vindr-csv", type=str, default=None, help="Path to VinDr-CXR train.csv.")
    parser.add_argument("--vindr-images", type=str, default=None, help="Path to VinDr-CXR images folder.")
    parser.add_argument("--custom-jsonl", type=str, default=None, help="Path to custom JSONL manifest.")
    parser.add_argument("--exclude-patients-json", type=str, default=None, help="JSON list/JSONL manifest of held-out patient IDs to exclude before splitting.")
    parser.add_argument("--format-version", choices=["v2", "v3"], default="v3", help="Target report format (v3 short FINDINGS/IMPRESSION or v2 5-rule).")
    parser.add_argument("--pure-ratio", type=float, default=0.80, help="Fraction of Pure-Image CoT examples (v3 default 0.80).")
    parser.add_argument("--cad-aligned-ratio", type=float, default=0.10, help="Fraction of CAD-Aligned examples (remainder is CAD-Reject).")
    parser.add_argument("--max-normal-ratio", type=float, default=0.20, help="Max global fraction of Normal studies.")
    parser.add_argument("--min-class-count", type=int, default=400, help="Oversample target per etiology.")
    parser.add_argument("--strict-min-class", action=argparse.BooleanOptionalAction, default=True, help="Fail loudly if any loaded priority class < min_class_count.")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation split fraction (leak-free).")
    parser.add_argument("--nih-root", default=None,
                        help="Study 2: root of a local NIH ChestX-ray14 release (Data_Entry_2017*.csv, train_val_list*.txt, PNGs).")
    parser.add_argument("--max-nih", type=int, default=20000, help="Study 2: max NIH ChestX-ray14 studies.")
    parser.add_argument("--rsna-dir", default=None, help="Study 4: RSNA Pneumonia Detection Challenge folder (labels CSVs).")
    parser.add_argument("--rsna-mapping-json", default=None, help="Study 4: RSNA -> NIH image mapping JSON (RSNA website).")
    parser.add_argument("--max-rsna", type=int, default=12000)
    parser.add_argument("--siim-full-dir", default=None, help="Study 4: full SIIM-ACR training set (train-rle.csv + images).")
    parser.add_argument("--max-siim-full", type=int, default=12000)
    parser.add_argument("--chestx-det-official-dir", default=None,
                        help="Study 4: Deepwise ChestX-Det release (ChestX_Det_train.json + train images); train split only.")
    parser.add_argument("--chestx-det-labels-json", default=None,
                        help="Study 4: ChestX_Det_train.json if it is not inside the image dataset (sha256-checked).")
    parser.add_argument("--fisabio-labels-dir", default=None,
                        help="Study 4: SIIM-FISABIO-RSNA COVID-19 competition folder (train_study_level.csv, train_image_level.csv).")
    parser.add_argument("--fisabio-images-dir", default=None, help="Study 4: images of that competition named by image id.")
    parser.add_argument("--supplementary-out", default=None,
                        help="Study 4: write the held-out supplementary pneumonia set (RSNA/FISABIO) to this JSONL.")
    parser.add_argument("--siim-exclude-manifest", default=None,
                        help="Study 4: locked test manifest; its SIIM ImageIds are never used for training.")
    parser.add_argument("--source-val-ratio", action="append", default=[],
                        help="Study 2: per-source validation ratio, e.g. padchest=0.25 (repeatable).")
    parser.add_argument("--chexpert-u-ones", default="",
                        help="Study 2: comma-separated canonical labels whose CheXpert 'uncertain' counts as present.")
    parser.add_argument("--parent-ecm-from-cardiomegaly", action="store_true",
                        help="Study 4 Rule 2: Cardiomegaly also labels Enlarged Cardiomediastinum (train and val).")
    parser.add_argument("--defer-chexpert-u-ones", action="store_true",
                        help="Study 3: U-Ones are positives in train but masked (uncertain) in validation.")
    parser.add_argument("--chexpert-fresh-after-patient", type=int, default=None,
                        help="Study 3: CheXpert patients numbered above this are 'fresh' (never used before): their "
                             "split family is chexpert-fresh and their validation part is the calibration/gate half.")
    parser.add_argument("--chexpert-jpeg-cache", action="store_true",
                        help="Study 5: cache CheXpert as aspect-kept quality-95 JPEG (fits Kaggle's 20 GB output)")
    parser.add_argument("--padchest-unmapped-fix", action="store_true",
                        help="Study 5: PadChest aliases + unannotated classes for unmapped labels (STUDY5_PREREG.md)")
    parser.add_argument("--max-chexpert", type=int, default=None,
                        help="Study 2: CheXpert cap (default: --max-per-source).")
    parser.add_argument("--siim-train-negatives", action="store_true",
                        help="Backup only: also load SIIM has_pneumo=0 images and add them to TRAIN only "
                             "(capped at the number of SIIM positives); they supervise Pneumothorax=0 only.")
    parser.add_argument("--max-oversample-factor", type=float, default=None,
                        help="Backup only: cap rare-class oversampling at this multiple of the raw count "
                             "(replaces the strict min-class check).")
    parser.add_argument("--image-size", type=int, default=512, help="Cached RGB JPEG size.")
    parser.add_argument(
        "--vision-cache",
        action="store_true",
        default=False,
        help="Opt-in lossless aspect-kept max-512px PNG cache without contrast normalization.",
    )
    parser.add_argument("--img-cache-dir", type=str, default="./.tmp/training_images", help="Image cache folder (use /kaggle/tmp on Kaggle).")
    parser.add_argument("--out-dir", type=str, default="./.tmp/rulebook_dataset", help="Output JSONL directory.")
    parser.add_argument("--export-holdout-dir", type=str, default=None, help="Optionally export unseen ChestX-Det/PadChest-GR test holdout.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-sample", action="store_true", help="Generate a tiny demo dataset from local image.")
    args = parser.parse_args()

    if args.export_holdout_dir:
        export_holdout_benchmarks(
            holdout_dir=args.export_holdout_dir,
            img_cache_dir=args.img_cache_dir,
            image_size=args.image_size,
        )

    records: list[dict[str, Any]] = []
    if args.smoke_sample:
        sample_img = "./1002_IM-0004-1001.dcm.png"
        if not os.path.exists(sample_img):
            raise FileNotFoundError(f"Smoke test image missing: {sample_img}")
        records = [
            {"source": "smoke_normal", "patient_id": "smoke_1", "group_id": "smoke_1", "image_path": sample_img, "findings": []},
            {"source": "smoke_aortic", "patient_id": "smoke_2", "group_id": "smoke_2", "image_path": sample_img, "findings": [
                {"label": "Aortic Enlargement", "zone": "superior mediastinum / left aortic arch"}
            ]},
            {"source": "smoke_ptx", "patient_id": "smoke_3", "group_id": "smoke_3", "image_path": sample_img, "findings": [
                {"label": "Pneumothorax", "zone": "right apical pleural space"}
            ]},
        ]
    else:
        if args.chestx_det:
            records.extend(load_chestx_det_hf(
                max_samples=args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
                vision_cache=args.vision_cache,
            ))
        if args.chexpert_hf:
            records.extend(load_chexpert_hf(
                u_ones=tuple(x.strip() for x in (args.chexpert_u_ones or "").split(",") if x.strip()),
                defer_u_ones=bool(args.defer_chexpert_u_ones),
                fresh_after_patient=args.chexpert_fresh_after_patient,
                jpeg_cache=args.chexpert_jpeg_cache,
                max_samples=args.max_chexpert if args.max_chexpert is not None else args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
                vision_cache=args.vision_cache,
            ))
        if args.padchest_gr:
            records.extend(load_padchest_gr_hf(
                max_samples=args.max_padchest or args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
                vision_cache=args.vision_cache,
                unmapped_fix=args.padchest_unmapped_fix,
            ))
        if args.siim_pneumo:
            records.extend(load_siim_pneumo_hf(
                max_samples=args.max_per_source,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
                split="train",
                positives_only=not args.siim_train_negatives,
                vision_cache=args.vision_cache,
            ))
        if args.nih_root:
            records.extend(load_nih_cxr14_local(
                args.nih_root,
                max_samples=args.max_nih,
                img_cache_dir=args.img_cache_dir,
                image_size=args.image_size,
                vision_cache=args.vision_cache,
                seed=args.seed,
                exclude_patient_ids=load_excluded_patient_ids(args.exclude_patients_json),
            ))
        if args.rsna_dir:
            if not (args.rsna_mapping_json and args.nih_root):
                raise SystemExit("--rsna-dir needs --rsna-mapping-json and --nih-root")
            rsna = load_rsna_pneumonia_nih(
                args.rsna_dir, args.rsna_mapping_json, args.nih_root, max_samples=args.max_rsna,
                img_cache_dir=args.img_cache_dir, image_size=args.image_size, vision_cache=args.vision_cache,
                seed=args.seed, exclude_patient_ids=load_excluded_patient_ids(args.exclude_patients_json))
            rsna_names = {Path(r["nih_image"]).stem for r in rsna}
            n0 = len(records)
            records = [r for r in records if not (str(r.get("source")) == "NIH-CXR14"
                                                  and Path(str(r["image_path"])).stem[len("nih_"):] in rsna_names)]
            print(f"[RSNA] dropped {n0 - len(records)} NIH records whose image now carries RSNA radiologist labels",
                  flush=True)
            records.extend(rsna)
        if args.siim_full_dir:
            records.extend(load_siim_full_local(
                args.siim_full_dir, max_samples=args.max_siim_full, img_cache_dir=args.img_cache_dir,
                image_size=args.image_size, vision_cache=args.vision_cache,
                exclude_image_ids=load_locked_siim_ids(args.siim_exclude_manifest), seed=args.seed))
        if args.chestx_det_official_dir:
            records.extend(load_chestx_det_official(args.chestx_det_official_dir, img_cache_dir=args.img_cache_dir,
                                                    image_size=args.image_size, vision_cache=args.vision_cache,
                                                    labels_json=args.chestx_det_labels_json))
        if args.fisabio_labels_dir:
            if not args.fisabio_images_dir:
                raise SystemExit("--fisabio-labels-dir needs --fisabio-images-dir")
            records.extend(load_fisabio_covid(args.fisabio_labels_dir, args.fisabio_images_dir,
                                              img_cache_dir=args.img_cache_dir, image_size=args.image_size,
                                              vision_cache=args.vision_cache))
        if args.vindr_csv and args.vindr_images:
            records.extend(load_vindr_csv(args.vindr_csv, args.vindr_images, max_samples=args.max_per_source))
        if args.custom_jsonl:
            records.extend(load_generic_jsonl(args.custom_jsonl))

    if not records:
        print("No dataset inputs provided. Pass --chestx-det, --padchest-gr, --chexpert-hf, --siim-pneumo, or --smoke-sample.")
        return

    excluded_ids = load_excluded_patient_ids(args.exclude_patients_json)
    if excluded_ids:
        records, n_excluded = filter_excluded_patients(records, excluded_ids)
        print(f"[Leakage Guard] Excluded {n_excluded} study record(s) matching {len(excluded_ids)} held-out patient IDs.", flush=True)

    # Study 4: supplementary pneumonia check, held out of training entirely (report-only).
    if args.supplementary_out:
        records, supp, held = split_supplementary(records, seed=args.seed)
        sp = Path(args.supplementary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text("".join(json.dumps({
            "study_id": f"supp_{i:06d}", "patient_id": r["patient_id"], "source": r["source"],
            "image_path": r["image_path"], "labels": sorted({f["label"] for f in r["findings"]}),
            "unannotated_labels": r.get("unannotated_labels", [])}) + "\n" for i, r in enumerate(supp)),
            encoding="utf-8")
        print(f"[Supplementary] {len(supp)} studies of {len(held)} patients held out to {sp} (never trained on)",
              flush=True)

    # SIIM negatives (backup only) are held out of the split, the balancing and validation entirely.
    siim_negatives = [r for r in records if r.get("siim_negative")]
    records = [r for r in records if not r.get("siim_negative")]

    # 1. Leak-free group split BEFORE oversampling
    if args.smoke_sample:
        train_recs = records
        val_recs = records[:2]
    else:
        src_ratios = {}
        for item in (args.source_val_ratio or []):
            fam, _, val = item.partition("=")
            src_ratios[fam.strip().lower()] = float(val)
        train_recs, val_recs = split_records_by_group(
            records, val_ratio=args.val_ratio, seed=args.seed, source_val_ratio=src_ratios or None
        )
        train_recs, val_recs, u_stats = resolve_deferred_u_ones(train_recs, val_recs)
        if args.defer_chexpert_u_ones:
            print(f"[U-Ones] {u_stats}", flush=True)
        if args.parent_ecm_from_cardiomegaly:
            print(f"[Parent rule] train {apply_parent_ecm(train_recs)} val {apply_parent_ecm(val_recs)}", flush=True)
        if args.chexpert_fresh_after_patient is not None:
            print(f"[Val roles] {assign_val_roles(val_recs)} (fresh CheXpert patients > "
                  f"{args.chexpert_fresh_after_patient} -> calib; earlier CheXpert -> select)", flush=True)
        assert_zero_patient_leakage(train_recs, val_recs, excluded_ids=excluded_ids)
        raw_train_counts = Counter(f["label"] for r in train_recs for f in {x["label"]: x for x in r["findings"]}.values())
        train_recs = balance_records_against_normal_bias(
            train_recs,
            max_normal_ratio=args.max_normal_ratio,
            min_class_count=args.min_class_count,
            seed=args.seed,
            max_oversample_factor=args.max_oversample_factor,
        )
        assert_zero_patient_leakage(train_recs, val_recs, excluded_ids=excluded_ids)
        if args.max_oversample_factor is not None:
            post_counts = Counter(f["label"] for r in train_recs for f in {x["label"]: x for x in r["findings"]}.values())
            print(f"[Balance] Oversampling capped at {args.max_oversample_factor}x raw count "
                  "(strict min-class check replaced by the cap). Raw -> balanced train studies per class:", flush=True)
            for lbl in sorted(raw_train_counts):
                print(f"  {lbl:28s} {raw_train_counts[lbl]:5d} -> {post_counts.get(lbl, 0):5d}", flush=True)
        else:
            validate_min_class_counts(train_recs, args.min_class_count, strict=args.strict_min_class)
        if siim_negatives:
            n_pos = len({_record_patient_key(r, i) for i, r in enumerate(train_recs)
                         if "siim" in str(r.get("source", "")).lower() and r["findings"]})
            neg_sorted = sorted(siim_negatives, key=lambda r: str(r.get("group_id")))
            random.Random(args.seed).shuffle(neg_sorted)
            kept_neg = neg_sorted[:n_pos]
            train_recs = train_recs + kept_neg
            assert_zero_patient_leakage(train_recs, val_recs, excluded_ids=excluded_ids)
            print(f"[SIIM negatives] Added {len(kept_neg)} of {len(siim_negatives)} has_pneumo=0 images to TRAIN only "
                  f"(cap = {n_pos} SIIM positives); they supervise Pneumothorax=0 only.", flush=True)

    print_dataset_summary_table(train_recs, val_recs)

    # 2. Emit 3-Mode training mix (v3 default: 80% Pure / 10% CAD-Aligned / 10% CAD-Rejection)
    if args.smoke_sample:
        rng = random.Random(args.seed)
        train_samples = [
            format_vlm_chat_sample(train_recs[0], mode="pure", rng=rng, format_version=args.format_version),
            format_vlm_chat_sample(train_recs[1], mode="cad_aligned", rng=rng, format_version=args.format_version),
            format_vlm_chat_sample(train_recs[0], mode="cad_reject", rng=rng, format_version=args.format_version),
            format_vlm_chat_sample(train_recs[2], mode="cad_reject", rng=rng, format_version=args.format_version),
        ]
        val_samples = [
            format_vlm_chat_sample(val_recs[0], mode="pure", rng=rng, format_version=args.format_version),
            format_vlm_chat_sample(val_recs[1], mode="cad_reject", rng=rng, format_version=args.format_version),
        ]
    else:
        train_samples = _emit_three_mode_samples(
            train_recs,
            seed=args.seed,
            pure_ratio=args.pure_ratio,
            cad_aligned_ratio=args.cad_aligned_ratio,
            format_version=args.format_version,
        )
        val_samples = _emit_three_mode_samples(
            val_recs,
            seed=args.seed + 1,
            pure_ratio=args.pure_ratio,
            cad_aligned_ratio=args.cad_aligned_ratio,
            format_version=args.format_version,
        )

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
        if not s["labels"]:
            class_counts["Normal"] += 1
        else:
            for lbl in s["labels"]:
                class_counts[lbl] += 1

    total_train = max(1, len(train_samples))
    normal_pct = 100.0 * class_counts["Normal"] / total_train
    print(f"[Dataset Builder] Wrote {len(train_samples)} train and {len(val_samples)} unseen val samples -> {out_dir}")
    print(f"[Dataset Builder] Mode split: {dict(mode_counts)} | Rejection subtypes: {dict(rej_counts)}")
    print(f"[Dataset Builder] Normal-only share: {normal_pct:.1f}% | Top classes: {dict(class_counts.most_common(15))}")


if __name__ == "__main__":
    main()