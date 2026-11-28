"""
ChestXStudio-VLM: Pure-Text Backup Report Writer & Compliance Validator (Task 04)
Path: execution/report_writer.py
"""

from __future__ import annotations

import re
from typing import Any, Iterable

DISPLAY_NAMES: dict[str, str] = {
    "Pneumothorax": "pneumothorax",
    "Effusion": "pleural effusion",
    "Consolidation": "consolidation",
    "Pneumonia": "pneumonia",
    "Edema": "pulmonary edema",
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Enlarged Cardiomediastinum": "enlarged cardiomediastinal silhouette",
    "Aortic Enlargement": "aortic enlargement",
    "Mediastinal Shift": "mediastinal shift",
    "Lung Opacity": "lung opacity",
    "Infiltration": "pulmonary infiltrate",
    "ILD": "interstitial lung abnormality",
    "Mass": "pulmonary mass",
    "Nodule": "pulmonary nodule",
    "Lung Cavity": "lung cavity",
    "Lung Cyst": "lung cyst",
    "Lung Lesion": "lung lesion",
    "Emphysema": "emphysema",
    "Fibrosis": "pulmonary fibrosis",
    "Pleural Thickening": "pleural thickening",
    "Calcification": "thoracic calcification",
    "Fracture": "fracture",
    "Hernia": "hernia",
    "Support Devices": "support device",
}

URGENCY: dict[str, int] = {
    "Pneumothorax": 1,
    "Mediastinal Shift": 1,
    "Effusion": 2,
    "Enlarged Cardiomediastinum": 2,
    "Mass": 2,
    "Lung Cavity": 2,
    "Consolidation": 3,
    "Pneumonia": 3,
    "Edema": 3,
    "Nodule": 3,
    "Fracture": 3,
    "Cardiomegaly": 4,
    "Lung Lesion": 4,
    "Atelectasis": 5,
    "Lung Opacity": 5,
    "Infiltration": 5,
    "ILD": 5,
    "Emphysema": 5,
    "Fibrosis": 5,
    "Aortic Enlargement": 6,
    "Lung Cyst": 6,
    "Pleural Thickening": 6,
    "Hernia": 6,
    "Calcification": 7,
    "Support Devices": 7,
}

_URGENT_CLASSES: frozenset[str] = frozenset({
    "Pneumothorax",
    "Mediastinal Shift",
    "Mass",
    "Lung Cavity",
})

_NORMAL_IMPRESSION = "No acute cardiopulmonary abnormality detected among evaluated findings."
_SUPPORT_ONLY_IMPRESSION = "Support device present. Device type and position are outside this analysis."

BANNED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "severity_or_size",
        re.compile(
            r"\b(?:small|large|tiny|mild|moderate|severe|massive|extensive|minimal|trace)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "comparison",
        re.compile(
            r"\b(?:new|worsening|worsened|improved|improving|unchanged|stable|resolved|interval|prior)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "causes",
        re.compile(
            r"\b(?:malignan\w*|cancers?|carcinomas?|metasta\w*|tuberculosis|tb|"
            r"infections?|infectious|heart\s+failure|chf|covid|sepsis)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "device_type_or_position",
        re.compile(
            r"\b(?:endotracheal|ett|line\s+tip|catheter\s+tip|malposition\w*|appropriately\s+positioned)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "treatment",
        re.compile(
            r"\b(?:antibiotic\w*|drain|drainage|surgery|biopsy|treat\w*)\b",
            re.IGNORECASE,
        ),
    ),
    ("tension", re.compile(r"\btension\b", re.IGNORECASE)),
    ("normal_chest", re.compile(r"\bnormal\s+chest\b", re.IGNORECASE)),
    ("measurement_unit", re.compile(r"(?:\b|\d)(?:cm|mm)\b", re.IGNORECASE)),
    ("measurement_ratio_ctr", re.compile(r"\b(?:ratio|ctr)\b", re.IGNORECASE)),
    ("measurement_percent", re.compile(r"%")),
]


def write_report(findings: list[dict[str, Any]]) -> str:
    """
    Formats detected findings into a deterministic two-line v3 backup report:
      FINDINGS: <Name capitalized> (<zone>); ...   or   FINDINGS: NONE
      IMPRESSION: <one or two sentences>
    """
    if isinstance(findings, (str, bytes, dict)):
        raise TypeError(f"Expected list of finding dicts, got {type(findings).__name__}")

    grouped_zones: dict[str, list[str]] = {}
    for idx, item in enumerate(findings):
        if not isinstance(item, dict):
            raise ValueError(f"Finding at index {idx} must be a dict, got {type(item).__name__}")
        label = item.get("label")
        if not isinstance(label, str) or label == "Normal" or label not in DISPLAY_NAMES:
            raise ValueError(f"Unsupported or unknown finding label at index {idx}: {label!r}")

        raw_zone = item.get("zone")
        if raw_zone is not None and not isinstance(raw_zone, str):
            raise ValueError(f"Zone for {label!r} at index {idx} must be str or None, got {type(raw_zone).__name__}")

        zones = grouped_zones.setdefault(label, [])
        if raw_zone is not None and raw_zone.strip():
            if raw_zone not in zones and len(zones) < 2:
                zones.append(raw_zone)

    if not grouped_zones:
        return f"FINDINGS: NONE\nIMPRESSION: {_NORMAL_IMPRESSION}"

    ordered_labels = sorted(grouped_zones.keys(), key=lambda cls: (URGENCY[cls], cls))

    finding_items: list[str] = []
    for cls in ordered_labels:
        disp = DISPLAY_NAMES[cls]
        cap_name = disp[0].upper() + disp[1:]
        zones = grouped_zones[cls]
        if zones:
            finding_items.append(f"{cap_name} ({' and '.join(zones)})")
        else:
            finding_items.append(cap_name)
    findings_line = "FINDINGS: " + "; ".join(finding_items)

    if ordered_labels == ["Support Devices"]:
        impression_body = _SUPPORT_ONLY_IMPRESSION
    else:
        prefix = (
            "Urgent clinical review recommended. "
            if any(cls in _URGENT_CLASSES for cls in ordered_labels)
            else ""
        )

        both_ptx_shift = ("Pneumothorax" in grouped_zones) and ("Mediastinal Shift" in grouped_zones)
        imp_items: list[str] = []
        combined_emitted = False
        for cls in ordered_labels:
            if both_ptx_shift and cls in ("Pneumothorax", "Mediastinal Shift"):
                if not combined_emitted:
                    imp_items.append("pneumothorax with mediastinal shift")
                    combined_emitted = True
                continue
            imp_items.append(DISPLAY_NAMES[cls])

        shown = imp_items[:3]
        remaining = len(imp_items) - len(shown)
        if len(shown) == 1:
            detected_str = shown[0]
        elif len(shown) == 2:
            detected_str = f"{shown[0]} and {shown[1]}"
        else:
            detected_str = f"{shown[0]}, {shown[1]} and {shown[2]}"

        impression_body = f"{prefix}Detected: {detected_str}."
        if remaining > 0:
            noun = "finding" if remaining == 1 else "findings"
            impression_body += f" {remaining} additional {noun} listed above."

    return f"{findings_line}\nIMPRESSION: {impression_body}"


def validate_backup_report(report: str, labels: Iterable[str]) -> list[str]:
    """
    Checks a backup report against banned terminology, v3 format compliance,
    and round-trip parser consistency against expected `labels`.
    Returns a list of failure descriptions (empty list = valid).
    """
    if not isinstance(report, str):
        return [f"Report must be str, got {type(report).__name__}"]

    from execution.build_rulebook_dataset import validate_v3_compliance
    from execution.report_parser import (
        _HEDGE_RE,
        _extract_v3_sections,
        parse_report_findings,
        report_has_normal_claim,
    )

    errors: list[str] = []

    expected_set: set[str] = set()
    for lbl in labels:
        if not isinstance(lbl, str) or lbl == "Normal" or lbl not in DISPLAY_NAMES:
            errors.append(f"Invalid expected label: {lbl!r}")
        else:
            expected_set.add(lbl)

    hedge_matches = [m.group(0) for m in _HEDGE_RE.finditer(report)]
    if hedge_matches:
        errors.append(f"Banned hedge word(s) found: {sorted(set(m.lower() for m in hedge_matches))}")

    for category, pattern in BANNED_PATTERNS:
        hits = [m.group(0) for m in pattern.finditer(report)]
        if hits:
            errors.append(f"Banned {category} term(s) found: {sorted(set(m.lower() for m in hits))}")

    v3_ok, v3_errs = validate_v3_compliance(report)
    if not v3_ok:
        errors.extend(v3_errs)

    f_body, i_body = _extract_v3_sections(report)
    if f_body is None:
        errors.append("Missing FINDINGS section.")
    else:
        if not expected_set and f_body.strip().upper() != "NONE":
            errors.append(f"Expected FINDINGS: NONE for empty labels, got {f_body!r}")

        findings_status = parse_report_findings(f"FINDINGS: {f_body}\nIMPRESSION: .")
        f_present = {cls for cls, st in findings_status.items() if st == "present"}
        f_uncertain = {cls for cls, st in findings_status.items() if st == "uncertain"}
        if f_uncertain:
            errors.append(f"Uncertain findings parsed from FINDINGS: {sorted(f_uncertain)}")
        if f_present != expected_set:
            errors.append(
                f"FINDINGS parsed classes {sorted(f_present)} != expected labels {sorted(expected_set)}"
            )

    if i_body:
        imp_status = parse_report_findings(i_body)
        imp_present = {cls for cls, st in imp_status.items() if st == "present"}
        imp_uncertain = {cls for cls, st in imp_status.items() if st == "uncertain"}
        if imp_uncertain:
            errors.append(f"Uncertain findings parsed from IMPRESSION: {sorted(imp_uncertain)}")
        extra_imp = imp_present - expected_set
        if extra_imp:
            errors.append(f"IMPRESSION contains unexpected classes: {sorted(extra_imp)}")

    has_normal = report_has_normal_claim(report)
    if expected_set and has_normal:
        errors.append("Report contains a normal claim despite non-empty findings.")
    if not expected_set and not has_normal:
        errors.append("Normal report (empty labels) must contain a normal claim.")

    return errors
