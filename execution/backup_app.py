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

from execution.vision_inference import detect_findings, load_thresholds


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
    status = f"REPORTED ({confidence_tier(probabilities[cls], gate, finding)} confidence)" if cls in listed else "-"
    return [cls, f"{probabilities[cls]:.3f}", fmt(gate), fmt(finding), status]


class BackupVisionReporter:
    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        from execution.vision_core import load_vision_core  # heavy import only when the backup is used

        d = Path(model_dir)
        self.model, _ = load_vision_core(d / "vision_core.pt", device=device)
        self.thresholds = load_thresholds(d / "thresholds.json")
        gng = d / "go_no_go_calibrated.json"
        self.validated = False
        if gng.is_file():
            self.validated = json.loads(gng.read_text(encoding="utf-8")).get("overall") == "PASS_VALIDATION"
        self.device = device

    def analyze(self, image) -> tuple[str, list[list[str]]]:
        res = detect_findings(self.model, image, self.thresholds, device=self.device)
        listed = {f["label"] for f in res["findings"]}
        rows = [_status(res["probabilities"], self.thresholds, c, listed)
                for c in sorted(res["probabilities"], key=lambda c: -res["probabilities"][c])]
        header = "" if self.validated else "[NOT VALIDATED: no PASS_VALIDATION go/no-go in the model folder]\n"
        return header + res["report"], rows
