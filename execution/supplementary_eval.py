"""
Study 4 supplementary pneumonia check (report-only; STUDY4_PREREG.md). Runs the final model and thresholds on the
RSNA/FISABIO patients held out of training by `build_rulebook_dataset.py --supplementary-out`, after the locked
test. It never changes the locked-test decision; it adds the pneumonia/opacity evidence the 5-case locked test
cannot give.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def summarize(rows: list[dict[str, Any]], reported: dict[str, list[str]]) -> dict[str, Any]:
    """rows: supplementary manifest rows; reported: study_id -> reported labels."""
    cnt: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    def add(key: str, hit: bool) -> None:
        cnt[key][0] += int(hit)
        cnt[key][1] += 1

    for r in rows:
        rep = set(reported[r["study_id"]])
        labels = set(r["labels"])
        src = r["source"]
        if "Pneumonia" in labels:
            add(f"{src}: pneumonia sensitivity", "Pneumonia" in rep)
            add("all: pneumonia sensitivity", "Pneumonia" in rep)
            add(f"{src}: lung opacity sensitivity", "Lung Opacity" in rep)
            add(f"{src}: reported abnormal (any finding)", bool(rep))
        else:
            add(f"{src}: pneumonia reported on pneumonia-negative studies", "Pneumonia" in rep)
            if not r.get("unannotated_labels"):  # radiologist-read normal radiographs (RSNA "Normal")
                add(f"{src}: false alarm on normal radiographs", bool(rep))
    return {k: {"rate": round(h / n, 4), "hits": h, "n": n, "ci95": wilson(h, n)} for k, (h, n) in sorted(cnt.items())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Study 4 supplementary pneumonia check (report-only).")
    ap.add_argument("--train-output-dir", required=True)
    ap.add_argument("--calib-dir", required=True, help="Folder with the deciding thresholds.json")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    import torch

    from execution.vision_core import load_vision_core
    from execution.vision_inference import detect_findings, load_thresholds

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_vision_core(Path(args.train_output_dir) / "vision_core.pt", device=device)
    thr = load_thresholds(Path(args.calib_dir) / "thresholds.json")
    rows = [json.loads(x) for x in Path(args.manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    reported, failed = {}, []
    for r in rows:
        try:
            reported[r["study_id"]] = [f["label"] for f in
                                       detect_findings(model, r["image_path"], thr, device=device)["findings"]]
        except Exception as exc:  # noqa: BLE001 - one unreadable image must not lose the whole check
            failed.append({"study_id": r["study_id"], "error": f"{type(exc).__name__}: {exc}"[:200]})
    scored = [r for r in rows if r["study_id"] in reported]
    res = {"report_only": True, "n_studies": len(scored), "n_failed_images": len(failed), "failed": failed[:50],
           "metrics": summarize(scored, reported)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res["metrics"].items():
        print(f"[Supplementary] {k}: {v['rate']:.3f} ({v['hits']}/{v['n']}, 95% CI {v['ci95']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
