"""
Study 4 Rule 1 (report parents), shared by calibration (execution/two_stage.py) and inference
(execution/vision_inference.py) so both apply exactly the same rule.

An enlarged heart is part of an enlarged cardiomediastinal silhouette; edema, consolidation, pneumonia and
atelectasis are kinds of lung opacity. When a report lists a child finding it also lists the parent. The rule
only adds findings to studies already reported abnormal, so it never changes normal/abnormal decisions.
"""

from __future__ import annotations

from typing import Mapping, Sequence

TWO_STAGE_RULE = "two_stage_f1_v1"
TWO_STAGE_PARENT_RULE = "two_stage_f1_parent_v1"
TWO_STAGE_RULES: tuple[str, ...] = (TWO_STAGE_RULE, TWO_STAGE_PARENT_RULE)

REPORT_PARENTS: dict[str, tuple[str, ...]] = {
    "Enlarged Cardiomediastinum": ("Cardiomegaly",),
    "Lung Opacity": ("Edema", "Consolidation", "Pneumonia", "Atelectasis"),
}


def add_report_parents(labels: Sequence[str], gate: Mapping[str, float | None] | None = None) -> list[str]:
    """Adds parents of listed children (order kept; a parent disabled in `gate` (null) is never added)."""
    out = list(labels)
    for parent, children in REPORT_PARENTS.items():
        if parent not in out and any(c in out for c in children) and (gate is None or gate.get(parent) is not None):
            out.append(parent)
    return out
