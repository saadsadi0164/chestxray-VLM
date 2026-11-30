"""
ChestXStudio: Offline CLI Diagnostic Tool
Path: inference.py

    python inference.py --image xray.png                      # audited: CAD ensemble + VLM
    python inference.py --image xray.png --no-vlm             # CAD-only (fast)
    python inference.py --image xray.png --mode pure_vlm      # VLM alone
    python inference.py --image xray.png --save-overlay cam.png --json result.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from execution.analyze_xray import (  # noqa: E402
    DEFAULT_ADAPTER_PATH,
    DEFAULT_BASE_MODEL,
    ChestXRayPipeline,
    find_default_xray,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ChestXStudio-VLM local diagnostic CLI")
    parser.add_argument("--image", default=None, help="Frontal chest X-ray (.png/.jpg/.tif). Defaults to the bundled sample.")
    parser.add_argument("--mode", choices=["audited", "pure_vlm"], default="audited",
                        help="'audited' (CAD ensemble + VLM cross-check) or 'pure_vlm' (VLM alone).")
    parser.add_argument("--sensitivity", default="balanced",
                        help="CAD operating point: sensitive | balanced | specific (audited mode only).")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER_PATH, help="LoRA adapter directory.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--no-vlm", action="store_true", help="Audited mode without the VLM (CAD-only report, no VLM download).")
    parser.add_argument("--no-verify", action="store_true",
                        help="pure_vlm mode: skip the post-hoc check of VLM findings against the CAD ensemble.")
    parser.add_argument("--save-overlay", default=None, help="Write the CAM overlay PNG here.")
    parser.add_argument("--json", default=None, help="Write the full result (report, findings, telemetry) as JSON here.")
    args = parser.parse_args()

    if args.mode == "pure_vlm" and args.no_vlm:
        parser.error("--no-vlm cannot be combined with --mode pure_vlm.")

    image_path = args.image or find_default_xray()
    if not image_path or not os.path.isfile(image_path):
        parser.error(f"Image not found: {image_path!r}. Pass --image <path_to_xray.png>.")

    print("=" * 70)
    print("CHESTXSTUDIO-VLM: LOCAL DIAGNOSTIC AUDIT & INFERENCE")
    print("=" * 70)
    print(f"Study image : {image_path}")
    print(f"Mode        : {args.mode}{' (CAD only)' if args.no_vlm else ''}")
    print("-" * 70)

    pipeline = ChestXRayPipeline(
        base_model_id=args.base_model,
        adapter_path=args.adapter,
        load_cad=(args.mode == "audited" or not args.no_verify),
        load_vlm=not args.no_vlm,
    )
    print(f"Loaded      : {pipeline.describe()}")
    result = pipeline.analyze(
        image=image_path,
        sensitivity_mode=args.sensitivity,
        use_vlm=not args.no_vlm,
        mode=args.mode,
    )

    print("-" * 70)
    print(f"Completed in {result['latency_seconds']} s | mode: {result['mode']}")
    for warning in result["warnings"]:
        print(f"[Note] {warning}")
    print("=" * 70)
    print(result["report"])
    print("=" * 70)

    if args.save_overlay:
        result["overlay_img"].save(args.save_overlay)
        print(f"CAM overlay saved to {args.save_overlay}")
    if args.json:
        serializable = {k: v for k, v in result.items() if k != "overlay_img"}
        serializable["image"] = image_path
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, default=str)
        print(f"JSON result saved to {args.json}")
    print("DISCLAIMER: research/educational use only. Not for clinical diagnosis.")


if __name__ == "__main__":
    main()
