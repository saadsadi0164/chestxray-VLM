"""
Heatmap check on the real model (run on the machine that has vision_core.pt). For each image it prints, per
flagged finding, how concentrated the evidence is (fraction of the image needed for half the spatial score;
outline drawn when <= SPREAD_FRACTION) and the map's logit range, and saves outline PNGs next to the output.
Numbers only go to the screen; images stay local. Do NOT run it on locked-test images.

    BACKUP_MODEL_DIR=~/Desktop/results-2/study4_app python3 -m execution.heatmap_check img1.png img2.jpg --out ~/Desktop/heatmap_check
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from execution.backup_app import SPREAD_FRACTION, BackupVisionReporter, evidence_region


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="heatmap_check")
    a = ap.parse_args(argv)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    rep = BackupVisionReporter(os.path.expanduser(os.environ.get("BACKUP_MODEL_DIR", "~/Desktop/results-2/study4_app")))
    for img in a.images:
        full = rep.analyze_full(img)
        flagged = full["findings"] + full["low_reliability"]
        print(f"\n{Path(img).name}: {len(flagged)} flagged")
        for it in flagged:
            m = full["maps"][it["label"]]
            _, _, frac = evidence_region(m)
            base, ov, spread = rep.outline_for(it["label"])
            print(f"  {it['label']:28s} score {it['score']:.2f}  map logits {m.min():6.2f}..{m.max():6.2f}"
                  f"  half-score area {frac:.2f}  -> {'no outline (spread)' if spread else 'outline'}")
            (ov or base).save(out / f"{Path(img).stem}_{it['label'].replace(' ', '_')}.png")
    print(f"\nOutline threshold: half-score area <= {SPREAD_FRACTION}. Images saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
