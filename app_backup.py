"""
Study 4 research app: RAD-DINO Vision Core + calibrated thresholds + template report, with heatmaps.
Does not load the older v3.1 CAD/SmolVLM pipeline in app.py.

    BACKUP_MODEL_DIR=~/Desktop/results-2/study4_app python3 app_backup.py
"""

from __future__ import annotations

import html
import os
import sys

import gradio as gr

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from execution.backup_app import BackupVisionReporter  # noqa: E402

FONT = "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
C = {"bg": "#16181d", "card": "#1f232b", "line": "#2e3440", "text": "#e8eaed", "muted": "#9aa3af",
     "red": "#ef4444", "amber": "#f59e0b", "green": "#22c55e", "blue": "#60a5fa"}


def _pct(v):
    return "n/a" if v is None else f"{round(100 * v)}%"


def _bar(v, colour):
    w = 0 if v is None else max(2, round(100 * v))
    return (f"<div style='background:{C['line']};border-radius:4px;height:6px;width:100%;margin-top:4px'>"
            f"<div style='background:{colour};width:{w}%;height:6px;border-radius:4px'></div></div>")


def _finding_card(it, accent):
    zone = html.escape(it.get("zone") or "location not localised")
    return (f"<div style='background:{C['card']};border:1px solid {C['line']};border-left:4px solid {accent};"
            f"border-radius:10px;padding:12px 14px;margin:8px 0'>"
            f"<div style='display:flex;justify-content:space-between;align-items:baseline'>"
            f"<span style='font-size:17px;font-weight:600;color:{C['text']}'>{html.escape(it['label'])}</span>"
            f"<span style='color:{C['muted']};font-size:13px'>score {it['score']:.2f}</span></div>"
            f"<div style='color:{C['muted']};font-size:13px;margin-top:2px'>{zone} &middot; "
            f"{html.escape(it['certainty'])}</div>"
            f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:8px;font-size:12px;"
            f"color:{C['muted']}'>"
            f"<div>Caught when present: <b style='color:{C['text']}'>{_pct(it['sensitivity'])}</b>"
            f"{_bar(it['sensitivity'], C['blue'])}</div>"
            f"<div>Right when listed: <b style='color:{C['text']}'>{_pct(it['precision'])}</b>"
            f"{_bar(it['precision'], C['green'] if (it['precision'] or 0) >= 0.5 else C['amber'])}</div>"
            f"</div></div>")


def render_summary(full: dict) -> str:
    out = [f"<div style='{FONT}color:{C['text']}'>"]
    if full.get("non_diagnostic"):
        out.append(f"<div style='background:#3b1d1d;border:1px solid {C['red']};border-radius:10px;padding:14px'>"
                   f"{html.escape(full['non_diagnostic'])}</div></div>")
        return "".join(out)
    if full.get("header"):
        out.append(f"<div style='background:#2d2410;border:1px solid {C['amber']};border-radius:10px;padding:10px 14px;"
                   f"font-size:13px;color:#fcd34d'>{html.escape(full['header'].strip('[]'))}</div>")
    for line in full.get("critical", []):
        out.append(f"<div style='background:#3b1d1d;border:1px solid {C['red']};border-radius:10px;padding:12px 14px;"
                   f"margin-top:10px;font-weight:600;color:#fecaca'>&#9888; {html.escape(line)}</div>")
    if full["findings"]:
        out.append(f"<h3 style='margin:16px 0 4px'>Findings ({len(full['findings'])})</h3>")
        out += [_finding_card(it, C["red"] if it["label"] == "Pneumothorax" else C["blue"]) for it in full["findings"]]
    if full["low_reliability"]:
        out.append(f"<h3 style='margin:16px 0 0'>Low-reliability suggestions ({len(full['low_reliability'])})</h3>"
                   f"<div style='color:{C['muted']};font-size:12px'>Listed by the model but right less than 30% of "
                   f"the time in testing. Treat as prompts to look, not findings.</div>")
        out += [_finding_card(it, C["amber"]) for it in full["low_reliability"]]
    if not full["findings"] and not full["low_reliability"]:
        out.append(f"<div style='background:{C['card']};border:1px solid {C['line']};border-left:4px solid "
                   f"{C['green']};border-radius:10px;padding:14px;margin-top:12px'>No abnormality identified among "
                   f"the evaluated findings. This does not exclude disease.</div>")
    notes = "".join(f"<li style='margin:3px 0'>{html.escape(n)}</li>" for n in full.get("notes", []))
    out.append(f"<ul style='color:{C['muted']};font-size:12px;margin-top:14px;padding-left:18px'>{notes}</ul>")
    out.append(f"<div style='color:{C['muted']};font-size:11px'>Reliability figures: out-of-fold test on 4,080 "
               f"held-out validation studies (mostly hospital ICU/inpatient X-rays); real-world precision is lower "
               f"where disease is rarer.</div></div>")
    return "".join(out)


def build_ui(reporter) -> gr.Blocks:
    thr = reporter.thresholds
    gate = thr["gate"] if "rule" in thr else thr
    classes = sorted(c for c, v in gate.items() if v is not None)

    def run(path):
        if not path:
            return ("<div style='color:#9aa3af'>Upload a frontal chest X-ray, then press Analyze.</div>",
                    [], None, "", [])
        full = reporter.analyze_full(path)
        gallery = [(img, f"{cap} - heatmap") for img, cap in full["overlays"]]
        return render_summary(full), gallery, None, full["text"], full["rows"]

    def any_map(cls):
        return reporter.overlay_for(cls) if cls else None

    with gr.Blocks(title="ChestXStudio - research model") as demo:
        gr.HTML(f"<div style='{FONT}padding:6px 0 2px'><span style='font-size:26px;font-weight:700'>ChestXStudio"
                f"</span><span style='margin-left:10px;padding:3px 10px;border-radius:999px;background:#2d2410;"
                f"color:#fcd34d;font-size:12px;vertical-align:middle'>Research model &middot; not validated</span>"
                f"<div style='color:#9aa3af;font-size:13px;margin-top:4px'>Frontal chest X-ray &rarr; findings, "
                f"how reliable each one is, and where the model is looking.</div></div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4):
                upload = gr.File(label="Chest X-ray (PNG, JPG or DICOM)", type="filepath",
                                 file_types=[".png", ".jpg", ".jpeg", ".dcm", ".dicom"])
                go = gr.Button("Analyze", variant="primary", size="lg")
                gallery = gr.Gallery(label="Heatmaps: where the evidence for each finding is strongest",
                                     columns=2, height=440, object_fit="contain", show_label=True)
                with gr.Row():
                    pick = gr.Dropdown(choices=classes, value=None, label="Heatmap for any finding", scale=2)
                    single = gr.Image(label="Selected heatmap", type="pil", height=300, scale=3)
                gr.HTML("<div style='color:#9aa3af;font-size:12px'>Red/yellow = strongest evidence, blue = weak. "
                        "Heatmaps show what drove the score; they are not validated outlines of disease.</div>")
            with gr.Column(scale=5):
                summary = gr.HTML("<div style='color:#9aa3af'>Upload a frontal chest X-ray, then press Analyze."
                                  "</div>")
                with gr.Accordion("Full report text", open=False):
                    report = gr.Textbox(show_label=False, lines=16)
                with gr.Accordion("All scores and thresholds", open=False):
                    table = gr.Dataframe(headers=["Finding", "Score", "Strict threshold", "Listing threshold",
                                                  "Status"], wrap=True)
        outs = [summary, gallery, single, report, table]
        go.click(run, inputs=upload, outputs=outs)
        upload.upload(run, inputs=upload, outputs=outs)
        pick.change(any_map, inputs=pick, outputs=single)
    return demo


if __name__ == "__main__":
    model_dir = os.path.expanduser(os.environ.get("BACKUP_MODEL_DIR", "~/Desktop/results-2/study4_app"))
    build_ui(BackupVisionReporter(model_dir)).launch(server_name="127.0.0.1")
