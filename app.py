"""
ChestXStudio: Gradio Clinical Workstation
Path: app.py

Thin UI layer. All CAD, CAM and VLM logic lives in `execution/analyze_xray.py` and
`execution/ensemble_cad.py`.

    python app.py                         # http://127.0.0.1:7860
    python app.py --adapter ./chestxray_smolvlm_lora_v2
    python app.py --no-vlm                # CAD ensemble only (fast, no 1 GB VLM download)
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import traceback
from typing import Any

import gradio as gr

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from execution.analyze_xray import (  # noqa: E402
    DEFAULT_ADAPTER_PATH,
    DEFAULT_BASE_MODEL,
    ChestXRayPipeline,
    find_default_xray,
)
from execution.imaging import describe_image, display_rgb, load_xray_image  # noqa: E402

MODE_AUDITED = "Audited hybrid (CAD ensemble + VLM)"
MODE_PURE = "Pure VLM (image only)"
SENSITIVITY_CHOICES = [
    ("High sensitivity (screening)", "sensitive"),
    ("Balanced (recommended)", "balanced"),
    ("High specificity (strict)", "specific"),
]
TELEMETRY_HEADERS = ["Pathology", "Calibrated", "Raw sigmoid", "Quorum", "Status", "CAM location", "VLM check"]

DISCLAIMER = (
    "Research and educational use only. Not an FDA/CE-cleared medical device and never a "
    "substitute for interpretation by a licensed radiologist or physician."
)


def _empty_outputs(message: str) -> tuple[Any, ...]:
    return None, message, "", [], ""


def _summary_markdown(res: dict[str, Any]) -> str:
    """Short, scannable verdict shown above the full report."""
    lines: list[str] = []
    if res["mode"] == "pure_vlm":
        findings = res.get("vlm_findings") or {}
        verification = res.get("vlm_verification") or {}
        if findings:
            lines.append(f"### VLM reports {len(findings)} finding(s)")
            lines += [
                f"- **{label}**" + (f" — {zone}" if zone else "")
                + (f" · CAD check: {verification[label]}" if label in verification else "")
                for label, zone in findings.items()
            ]
        else:
            lines.append("### VLM report generated")
        lines.append(
            "Format check: " + ("passes the 3-section rulebook" if res.get("format_ok") else
                                "does **not** follow the 3-section rulebook (" + "; ".join(res.get("format_errors", [])) + ")")
        )
        if not verification:
            lines.append("_Pure VLM output was not cross-checked by the CAD ensemble._")
    else:
        findings = res["cad_findings"]
        if findings:
            lines.append(f"### {len(findings)} finding(s) above the Dual-Gate threshold")
            for d in findings:
                vlm = f" · VLM: {d['vlm_check']}" if d.get("vlm_check") else ""
                lines.append(
                    f"- **{d['clinical_name'].capitalize()}** — {d['location']} · "
                    f"{d['cal_prob']:.0%} calibrated (quorum {d['quorum_str']}){vlm}"
                )
        else:
            lines.append("### No finding crossed the Dual-Gate threshold")
        near = res.get("near_misses") or []
        if near:
            lines.append(
                "Watchlist (below threshold): "
                + ", ".join(f"{m['clinical_name']} {m['cal_prob']:.0%} (gate {m['min_cal']:.0%})" for m in near)
            )
    for w in res.get("warnings") or []:
        lines.append(f"> **Note:** {w}")
    lines.append(f"<sub>Completed in {res['latency_seconds']} s</sub>")
    return "\n\n".join(lines)


def build_interface(pipeline: ChestXRayPipeline) -> gr.Blocks:
    def ui_analyze(image_path: str | None, pipeline_mode: str, sensitivity: str, use_vlm: bool):
        if not image_path:
            raise gr.Error("Upload a frontal (PA or AP) chest X-ray first.")
        mode_key = "pure_vlm" if pipeline_mode == MODE_PURE else "audited"
        if mode_key == "pure_vlm" and not pipeline.has_vlm:
            raise gr.Error("The VLM is not loaded (started with --no-vlm or it failed to load).")
        try:
            res = pipeline.analyze(
                image=image_path,
                sensitivity_mode=sensitivity,
                use_vlm=use_vlm and pipeline.has_vlm,
                mode=mode_key,
            )
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"Analysis failed: {type(exc).__name__}: {exc}") from exc

        rows = [list(r) + ["-"] * (len(TELEMETRY_HEADERS) - len(r)) for r in res["telemetry_rows"]]
        return res["overlay_img"], _summary_markdown(res), res["report"], rows, res.get("vlm_raw_text") or ""

    def on_upload(image_path: str | None):
        """Shows a contrast-normalized preview right away (browsers render 12/16-bit PNGs almost black)."""
        if not image_path:
            return None, "Upload an image and press **Analyze**."
        try:
            img = load_xray_image(image_path)
        except Exception as exc:
            raise gr.Error(f"Could not read this image: {exc}") from exc
        return display_rgb(img), f"Loaded {describe_image(img)} image. Press **Analyze**."

    def on_mode_change(pipeline_mode: str):
        audited = pipeline_mode == MODE_AUDITED
        return gr.update(interactive=audited), gr.update(interactive=audited and pipeline.has_vlm)

    with gr.Blocks(title="ChestXStudio") as interface:
        gr.Markdown(
            "# ChestXStudio\n"
            "Frontal chest X-ray analysis: a 4-model CAD ensemble with spatial heatmaps, "
            "cross-checked by a fine-tuned SmolVLM report writer."
        )
        gr.Markdown(f"<sub>**Loaded:** {pipeline.describe()}</sub>  \n<sub>{DISCLAIMER}</sub>")

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=320):
                image_input = gr.Image(
                    type="filepath",
                    image_mode=None,  # keep 12/16-bit PNG/TIFF depth (RGB conversion saturates them)
                    sources=["upload", "clipboard"],
                    label="Chest X-ray (PA or AP; PNG, JPG or TIFF, 8/12/16-bit)",
                    height=380,
                )
                mode_radio = gr.Radio(
                    choices=[MODE_AUDITED, MODE_PURE],
                    value=MODE_AUDITED if pipeline.has_cad else MODE_PURE,
                    label="Mode",
                    interactive=pipeline.has_cad and pipeline.has_vlm,
                )
                sensitivity_radio = gr.Radio(
                    choices=SENSITIVITY_CHOICES,
                    value="balanced",
                    label="Operating threshold",
                    info="Shifts every Dual-Gate threshold (audited mode only).",
                )
                use_vlm_checkbox = gr.Checkbox(
                    value=pipeline.has_vlm,
                    label="Cross-check with the VLM",
                    info="Adds VLM verification to each CAD finding. Uncheck for a faster CAD-only report.",
                    interactive=pipeline.has_vlm,
                )
                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary")
                    submit_btn = gr.Button("Analyze", variant="primary")

                sample_xray = find_default_xray()
                if sample_xray:
                    gr.Examples(examples=[[sample_xray]], inputs=[image_input], label="Sample")

            with gr.Column(scale=1, min_width=320):
                cam_output = gr.Image(
                    type="pil",
                    label="Preview / heatmap of detected findings",
                    interactive=False,
                    buttons=["download", "fullscreen"],
                    height=380,
                )
                summary_md = gr.Markdown("Upload an image and press **Analyze**.")

        with gr.Tabs():
            with gr.Tab("Report"):
                report_text = gr.Textbox(
                    label="5-rule structured report",
                    lines=18,
                    max_lines=40,
                    buttons=["copy"],
                    interactive=False,
                )
            with gr.Tab("Ensemble telemetry"):
                telemetry_table = gr.Dataframe(
                    headers=TELEMETRY_HEADERS,
                    datatype=["str"] * len(TELEMETRY_HEADERS),
                    interactive=False,
                    wrap=True,
                    label="All pathologies scored by the CAD ensemble",
                )
            with gr.Tab("Raw VLM output"):
                raw_vlm_text = gr.Textbox(
                    label="Unfiltered VLM generation (for auditing)",
                    lines=14,
                    max_lines=40,
                    buttons=["copy"],
                    interactive=False,
                )

        outputs = [cam_output, summary_md, report_text, telemetry_table, raw_vlm_text]
        submit_btn.click(
            fn=ui_analyze,
            inputs=[image_input, mode_radio, sensitivity_radio, use_vlm_checkbox],
            outputs=outputs,
            concurrency_limit=1,
        )
        image_input.upload(on_upload, inputs=[image_input], outputs=[cam_output, summary_md])
        mode_radio.change(on_mode_change, inputs=[mode_radio], outputs=[sensitivity_radio, use_vlm_checkbox])
        clear_btn.click(
            lambda: (None, *_empty_outputs("Upload an image and press **Analyze**.")),
            inputs=None,
            outputs=[image_input, *outputs],
        )
    return interface


def find_available_port(preferred_port: int = 7860, host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", preferred_port)) != 0:
            return preferred_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def load_pipeline(args: argparse.Namespace) -> ChestXRayPipeline:
    """Loads CAD + VLM; if the VLM cannot be loaded (e.g. offline), falls back to a CAD-only workstation."""
    common = dict(base_model_id=args.base_model, adapter_path=args.adapter, load_cad=True)
    if args.no_vlm:
        return ChestXRayPipeline(load_vlm=False, **common)
    try:
        return ChestXRayPipeline(load_vlm=True, **common)
    except Exception as exc:
        traceback.print_exc()
        print(f"[ChestXStudio] VLM failed to load ({exc}); starting in CAD-only mode.")
        return ChestXRayPipeline(load_vlm=False, **common)


def main() -> None:
    parser = argparse.ArgumentParser(description="ChestXStudio Gradio workstation")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER_PATH, help="LoRA adapter directory.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--no-vlm", action="store_true", help="Run the CAD ensemble only.")
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to expose on your network.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link.")
    args = parser.parse_args()

    pipeline = load_pipeline(args)
    interface = build_interface(pipeline)
    port = find_available_port(args.port, args.host)
    print(f"[ChestXStudio] Launching on http://{args.host}:{port}")
    interface.queue(max_size=16).launch(
        server_name=args.host,
        server_port=port,
        share=args.share,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
