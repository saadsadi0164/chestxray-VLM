"""
ChestXStudio research app (Study 4 model): one headline, up to three findings in plain words with how often
each was right in testing, one image with an outline of the area behind the selected finding, one warning,
and everything else under "More details". Does not load the older v3.1 pipeline in app.py.

    BACKUP_MODEL_DIR=~/Desktop/results-2/study4_app python3 app_backup.py
"""

from __future__ import annotations

import html
import os
import sys

import gradio as gr

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from execution.backup_app import BackupVisionReporter  # noqa: E402

MAX_MAIN = 3
WARNING = "This research tool can miss problems and can flag healthy lungs, so please show your X-ray to a doctor."
NOTHING = "Nothing flagged does not mean your X-ray is normal."
URGENT = ("Possible collapsed lung. This can be urgent: if you have chest pain or trouble breathing, "
          "get medical help now.")
OUTLINE_NOTE = ("Yellow outline: approximate area where the tool found the most evidence. "
                "It is not an exact outline of a problem.")
SPREAD_NOTE = "No single area stands out for this one; the signal is spread across the image."
F = "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
MUTED = "color:#b8c0cc"
CSS = "footer{display:none !important}"


def in_ten(p):
    """0.73 -> 'about 7 in 10'; None -> None."""
    if p is None:
        return None
    return f"about {max(1, min(9, round(10 * p)))} in 10"


def dots(p):
    n = 0 if p is None else max(1, min(9, round(10 * p)))
    return ("<span style='letter-spacing:2px;font-size:13px'>" + "<span style='color:#e8eaed'>&#9679;</span>" * n
            + "<span style='color:#3a404b'>&#9679;</span>" * (10 - n) + "</span>")


def split(full):
    return full["findings"][:MAX_MAIN], full["findings"][MAX_MAIN:] + full["low_reliability"]


def headline(main, weak):
    if main:
        return f"The tool flagged {len(main)} thing{'s' if len(main) > 1 else ''} worth asking a doctor about."
    if weak:
        return "The tool found only weak signals (see More details)."
    return "The tool did not flag any of the things it checks for."


def render_main(full) -> str:
    if full.get("non_diagnostic"):
        return (f"<div style='{F}font-size:17px'>This image could not be read as a chest X-ray. "
                f"Please upload the original frontal chest X-ray.</div>")
    main, weak = split(full)
    out = [f"<div style='{F}'>"]
    if any(i["label"] == "Pneumothorax" for i in main + weak):
        out.append(f"<div style='background:#3b1d1d;border-left:4px solid #ef4444;padding:10px 12px;"
                   f"border-radius:8px;margin-bottom:12px;color:#fecaca'>{html.escape(URGENT)}</div>")
    out.append(f"<div style='font-size:20px;font-weight:600;margin-bottom:10px'>{headline(main, weak)}</div>")
    for it in main:
        out.append(f"<div style='padding:10px 0;border-top:1px solid #2e3440'>"
                   f"<div style='font-size:17px'>{html.escape(it['plain'])} "
                   f"<span style='{MUTED};font-size:12px'>({html.escape(it['label'])})</span></div>"
                   f"<div style='{MUTED};font-size:13px;margin-top:3px'>{dots(it['precision'])}&nbsp; "
                   f"Right {in_ten(it['precision'])} times when flagged in testing</div></div>")
    if not main:
        out.append(f"<div style='{MUTED};font-size:14px'>{NOTHING}</div>")
    out.append(f"<div style='{MUTED};font-size:13px;margin-top:14px'>{html.escape(WARNING)}</div></div>")
    return "".join(out)


def render_details(full) -> str:
    if full.get("non_diagnostic"):
        return ""
    main, weak = split(full)
    out = [f"<div style='{F}font-size:13px'>"]
    if weak:
        out.append("<b>Weaker signals</b> (often wrong in testing, or not measured):<ul>")
        for it in weak:
            r = in_ten(it["precision"])
            out.append(f"<li>{html.escape(it['plain'])} ({html.escape(it['label'])}): "
                       f"{'right ' + r + ' times' if r else 'reliability not measured'}</li>")
        out.append("</ul>")
    out.append("<b>Limits</b><ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in full.get("notes", [])) + "</ul>")
    out.append(f"<div style='{MUTED}'>{html.escape(full.get('header', ''))}</div></div>")
    return "".join(out)


def build_ui(reporter) -> gr.Blocks:
    def show(cls, outline=True, ctx=None):
        if not cls or ctx is None:
            return None, ""
        base, ov, spread = reporter.outline_for(cls, ctx)
        if base is None:
            return None, ""
        if spread or ov is None:
            return base, SPREAD_NOTE
        return (ov if outline else base), OUTLINE_NOTE

    def run(path):
        if not path:
            return ("<div style='color:#9aa3af'>Upload a frontal chest X-ray to start.</div>",
                    gr.update(choices=[], value=None, visible=False), None, "", "", "", [], None)
        full = reporter.analyze_full(path)
        main, weak = split(full)
        choices = [(i["plain"], i["label"]) for i in main]  # weak signals stay in More details
        first = choices[0][1] if choices else None
        ctx = full.get("outline_ctx")
        img, cap = show(first, True, ctx) if first else (None, "")
        return (render_main(full), gr.update(choices=choices, value=first, visible=bool(choices)), img, cap,
                render_details(full), full["text"], full["rows"], ctx)

    old_gradio = int(gr.__version__.split(".")[0]) < 6  # Gradio < 6 takes css on Blocks, 6+ in launch()
    with gr.Blocks(title="ChestXStudio", **({"css": CSS} if old_gradio else {})) as demo:
        state = gr.State(None)  # per-user outline context
        gr.HTML(f"<div style='{F}'><span style='font-size:24px;font-weight:700'>ChestXStudio</span>"
                f"<span style='{MUTED};font-size:13px;margin-left:10px'>research tool &middot; not for diagnosis"
                f"</span></div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                upload = gr.File(label="Upload a chest X-ray (PNG, JPG or DICOM)", type="filepath",
                                 file_types=[".png", ".jpg", ".jpeg", ".dcm", ".dicom"])
                image = gr.Image(show_label=False, type="pil", height=460, interactive=False)
                caption = gr.Markdown("")
            with gr.Column(scale=1):
                main = gr.HTML("<div style='color:#9aa3af'>Upload a frontal chest X-ray to start.</div>")
                pick = gr.Radio(label="Show on the image", choices=[], visible=False)
                outline = gr.Checkbox(value=True, label="Show outline")
                with gr.Accordion("More details", open=False):
                    details = gr.HTML("")
                    with gr.Accordion("For researchers", open=False):
                        report = gr.Textbox(label="Template report (what the model is scored on)", lines=8)
                        table = gr.Dataframe(headers=["Finding", "Score", "Strict thr.", "Listing thr.", "Status"],
                                             label="All scores", wrap=True)
        upload.change(run, inputs=upload, outputs=[main, pick, image, caption, details, report, table, state])
        pick.change(show, inputs=[pick, outline, state], outputs=[image, caption])
        outline.change(show, inputs=[pick, outline, state], outputs=[image, caption])
    return demo


def launch(demo, **kw):
    if int(gr.__version__.split(".")[0]) >= 6:
        kw["css"] = CSS
    demo.launch(server_name="127.0.0.1", **kw)


if __name__ == "__main__":
    model_dir = os.path.expanduser(os.environ.get("BACKUP_MODEL_DIR", "~/Desktop/results-2/study4_app"))
    launch(build_ui(BackupVisionReporter(model_dir)))
