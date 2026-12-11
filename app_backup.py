"""
ChestXStudio research app (Study 4 model), styled to the "ChestXStudio UI design" canvas: near-black ground,
Fraunces headline, Geist body, Geist Mono figures, one amber accent for the evidence outline.
One headline, up to three findings in plain words with how often each was right in testing, one image with an
outline of the area behind the selected finding, one warning, and everything else under "More details".
Does not load the older v3.1 pipeline in app.py.

    BACKUP_MODEL_DIR=~/Desktop/results-2/study4_app python3 app_backup.py
"""

from __future__ import annotations

import html
import inspect
import os
import sys

import gradio as gr

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from execution.backup_app import BackupVisionReporter  # noqa: E402

MAX_MAIN = 3
WARNING = "This research tool can miss problems and can flag healthy lungs, so please show your X-ray to a doctor."
NOTHING = ("Nothing flagged does not mean your X-ray is normal. This tool checks for ten common findings only "
           "and can miss problems.")
URGENT = ("Possible collapsed lung. This can be urgent: if you have chest pain or trouble breathing, "
          "get medical help now.")
OUTLINE_NOTE = "The outline is approximate: where the tool found the most evidence, not an exact outline of a problem."
SPREAD_NOTE = "No single area stands out for this one; the signal is spread across the image."
WORDS = {1: "One thing", 2: "Two things", 3: "Three things"}

INK, MUTED, SOFT, LINE, AMBER = "#ECEDEE", "#A1A6AE", "#C9CDD3", "#22252B", "#F5B73B"
SERIF = "font-family:Fraunces,Georgia,serif;font-weight:300;font-variation-settings:'opsz' 144"
MONO = "font-family:'Geist Mono',ui-monospace,monospace"
FONTS = ("https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400"
         "&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500&display=swap")
CSS = f"""
@import url('{FONTS}');
:root, .dark {{
  --body-background-fill:#0E0F12; --background-fill-primary:#0E0F12; --background-fill-secondary:#121418;
  --block-background-fill:#0E0F12; --block-border-color:transparent; --block-label-background-fill:transparent;
  --block-label-text-color:{MUTED}; --block-title-text-color:{MUTED}; --body-text-color:{INK};
  --body-text-color-subdued:{MUTED}; --border-color-primary:#2A2D33; --border-color-accent:{AMBER};
  --color-accent:{AMBER}; --color-accent-soft:#2a2214; --input-background-fill:#121418;
  --checkbox-background-color:#121418; --checkbox-background-color-selected:{AMBER};
  --checkbox-border-color-selected:{AMBER}; --checkbox-label-background-fill:transparent;
  --checkbox-label-background-fill-selected:#1a1712; --checkbox-label-border-color:#2A2D33;
  --checkbox-label-border-color-selected:{AMBER}; --checkbox-label-text-color-selected:{INK};
  --font:'Geist',system-ui,sans-serif; --font-mono:'Geist Mono',ui-monospace,monospace;
  --radius-lg:14px; --radius-md:999px; --shadow-drop:none; --shadow-drop-lg:none; --block-shadow:none;
}}
body, .gradio-container {{ background:#0E0F12 !important; color:{INK}; font-family:'Geist',system-ui,sans-serif; }}
.gradio-container {{ max-width:1296px !important; margin:0 auto !important; padding:0 24px 48px !important; }}
footer {{ display:none !important; }}
#xray-image {{ background:#08090B; border:1px solid #1E2126 !important; border-radius:22px !important; overflow:hidden; }}
#upload {{ border:1px dashed #3A3E45 !important; border-radius:18px !important; background:#121418 !important; }}
#pick label {{ border-radius:999px !important; padding:10px 16px !important; min-height:44px; }}
#details {{ border:0 !important; border-top:1px solid {LINE} !important; border-radius:0 !important; background:transparent !important; }}
#details > button {{ font-size:14px; padding:18px 0 !important; }}
#caption p {{ color:{MUTED}; font-size:13px; line-height:1.5; margin:4px 0 0; }}
"""


def in_ten(p):
    """0.73 -> 'about 7 in 10'; None -> None."""
    if p is None:
        return None
    return f"about {max(1, min(9, round(10 * p)))} in 10"


def bars(p):
    n = 0 if p is None else max(1, min(9, round(10 * p)))
    seg = "<span style='display:inline-block;width:14px;height:4px;border-radius:2px;margin-right:3px;background:{}'></span>"
    return "<span aria-hidden='true'>" + "".join(seg.format(INK if k < n else "#2A2D33") for k in range(10)) + "</span>"


def split(full):
    return full["findings"][:MAX_MAIN], full["findings"][MAX_MAIN:] + full["low_reliability"]


def headline(main, weak):
    if main:
        return f"{WORDS[len(main)]} worth asking a doctor about."
    if weak:
        return "Only weak signals were found."
    return "The tool did not flag anything it checks for."


def _eyebrow(text):
    return (f"<div style=\"{MONO};font-size:11px;letter-spacing:0.14em;text-transform:uppercase;color:{MUTED};"
            f"margin-bottom:10px\">{text}</div>")


def render_main(full, picked: str | None = None) -> str:
    if full.get("non_diagnostic"):
        return (f"<div>{_eyebrow('Result')}<h1 style=\"{SERIF};font-size:40px;line-height:1.05;letter-spacing:-0.03em;"
                f"margin:0\">This image could not be read.</h1><p style='color:{SOFT};font-size:16px;line-height:1.6'>"
                f"Please upload the original front-view chest X-ray.</p></div>")
    main, weak = split(full)
    picked = picked or (main[0]["label"] if main else None)
    out = ["<div>"]
    if any(i["label"] == "Pneumothorax" for i in main + weak):
        out.append(f"<div role='alert' style='background:#2A1416;border:1px solid #5C2327;border-radius:14px;"
                   f"padding:16px 18px;margin-bottom:28px;color:#FECACA;font-size:15px;line-height:1.5'>"
                   f"{html.escape(URGENT)}</div>")
    out.append(_eyebrow("Result"))
    out.append(f"<h1 style=\"{SERIF};font-size:clamp(36px,3.6vw,52px);line-height:1.05;letter-spacing:-0.03em;"
               f"margin:0;color:{INK}\">{headline(main, weak)}</h1>")
    if main:
        out.append(f"<ul style='list-style:none;margin:36px 0 0;padding:0;border-top:1px solid {LINE}'>")
        for it in main:
            dot = AMBER if it["label"] == picked else "#3A3E45"
            out.append(
                f"<li style='border-bottom:1px solid {LINE};padding:20px 0;display:flex;gap:16px;align-items:flex-start'>"
                f"<span style='flex:none;width:8px;height:8px;border-radius:50%;margin-top:9px;background:{dot}'></span>"
                f"<span style='flex:1;min-width:0'>"
                f"<span style='display:block;font-size:18px;font-weight:500;letter-spacing:-0.01em;line-height:1.35'>"
                f"{html.escape(it['plain'])}</span>"
                f"<span style='display:block;font-size:13px;color:{MUTED};margin-top:2px'>{html.escape(it['label'])}</span>"
                f"<span style='display:flex;align-items:center;gap:12px;margin-top:12px;flex-wrap:wrap'>{bars(it['precision'])}"
                f"<span style=\"{MONO};font-size:12px;letter-spacing:0.02em;color:{SOFT}\">"
                f"Right {in_ten(it['precision'])} times in testing</span></span></span></li>")
        out.append("</ul>")
    else:
        out.append(f"<p style='margin:24px 0 0;font-size:16px;line-height:1.6;color:{SOFT};max-width:460px'>{NOTHING}</p>")
    out.append(f"<p style='margin:28px 0 0;font-size:14px;line-height:1.6;color:{MUTED};max-width:520px'>"
               f"{html.escape(WARNING)}</p></div>")
    return "".join(out)


def render_details(full) -> str:
    if full.get("non_diagnostic"):
        return ""
    _, weak = split(full)

    def block(title, body):
        return (f"<div style='margin-bottom:18px'><div style='color:{INK};font-weight:500;margin-bottom:4px'>"
                f"{title}</div>{body}</div>")

    out = [f"<div style='font-size:13px;line-height:1.65;color:{MUTED}'>"]
    if weak:
        items = "; ".join(f"{html.escape(i['plain'])} ({html.escape(i['label'])}), "
                          + (f"right {in_ten(i['precision'])} times" if i["precision"] is not None else "not measured")
                          for i in weak)
        out.append(block("Weaker signals", f"Often wrong in testing: {items}."))
    out.append(block("What this tool does not check", "<br>".join(html.escape(n) for n in full.get("notes", []))))
    out.append(block("About the outline", html.escape(OUTLINE_NOTE)))
    if full.get("header"):
        out.append(f"<div style=\"{MONO};font-size:11px;letter-spacing:0.04em;color:#8A9099\">"
                   f"{html.escape(full['header'].strip('[]'))}</div>")
    out.append("</div>")
    return "".join(out)


HEADER = (f"<div style='display:flex;align-items:baseline;gap:12px;padding:28px 0 20px'>"
          f"<span style='font-size:17px;font-weight:500;letter-spacing:-0.02em;color:{INK}'>ChestXStudio</span>"
          f"<span style=\"{MONO};font-size:11px;letter-spacing:0.14em;text-transform:uppercase;color:{MUTED}\">"
          f"Research preview</span></div>")
EMPTY = (f"<div>{_eyebrow('Start')}<h1 style=\"{SERIF};font-size:clamp(36px,3.6vw,52px);line-height:1.05;"
         f"letter-spacing:-0.03em;margin:0;color:{INK}\">A second look at your chest X-ray.</h1>"
         f"<p style='margin:20px 0 0;font-size:16px;line-height:1.6;color:{MUTED};max-width:460px'>Upload a front-view "
         f"chest X-ray. The tool points out common findings in plain words, and shows where it looked.</p></div>")
FOOT = (f"<div style=\"{MONO};font-size:11px;letter-spacing:0.08em;color:#8A9099;margin-top:40px\">"
        f"Research model, not validated · Not for diagnosis</div>")


def build_ui(reporter) -> gr.Blocks:
    def show(cls, outline, st):
        if not cls or not st or st.get("ctx") is None:
            return None, ""
        base, ov, spread = reporter.outline_for(cls, st["ctx"])
        if base is None:
            return None, ""
        if spread or ov is None:
            return base, SPREAD_NOTE
        return (ov if outline else base), OUTLINE_NOTE

    def run(path):
        if not path:
            return EMPTY, gr.update(choices=[], value=None, visible=False), None, "", "", "", [], None
        full = reporter.analyze_full(path)
        main, _ = split(full)
        st = {"ctx": full.get("outline_ctx"), "full": {k: v for k, v in full.items() if k not in ("outline_ctx", "maps")}}
        choices = [(i["plain"], i["label"]) for i in main]  # weak signals stay in More details
        first = choices[0][1] if choices else None
        img, cap = show(first, True, st) if first else (None, "")
        return (render_main(st["full"], first), gr.update(choices=choices, value=first, visible=bool(choices)), img, cap,
                render_details(st["full"]), full["text"], full["rows"], st)

    def pick_changed(cls, outline, st):
        img, cap = show(cls, outline, st)
        return img, cap, (render_main(st["full"], cls) if st else EMPTY)

    old = "css" in inspect.signature(gr.Blocks.__init__).parameters  # Gradio < 6 takes css/theme on Blocks
    with gr.Blocks(title="ChestXStudio", **({"css": CSS, "theme": gr.themes.Base()} if old else {})) as demo:
        state = gr.State(None)  # per-user: outline context + last result
        gr.HTML(HEADER)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=360):
                image = gr.Image(show_label=False, type="pil", height=560, interactive=False, elem_id="xray-image")
                caption = gr.Markdown("", elem_id="caption")
                upload = gr.File(label="Upload a chest X-ray (PNG, JPG or DICOM)", type="filepath", elem_id="upload",
                                 file_types=[".png", ".jpg", ".jpeg", ".dcm", ".dicom"])
            with gr.Column(scale=1, min_width=360):
                main = gr.HTML(EMPTY)
                pick = gr.Radio(label="Show on the image", choices=[], visible=False, elem_id="pick")
                outline = gr.Checkbox(value=True, label="Show outline")
                with gr.Accordion("More details", open=False, elem_id="details"):
                    details = gr.HTML("")
                    with gr.Accordion("For researchers", open=False):
                        report = gr.Textbox(label="Template report (what the model is scored on)", lines=8)
                        table = gr.Dataframe(headers=["Finding", "Score", "Strict thr.", "Listing thr.", "Status"],
                                             label="All scores", wrap=True)
        gr.HTML(FOOT)
        upload.change(run, inputs=upload, outputs=[main, pick, image, caption, details, report, table, state])
        pick.change(pick_changed, inputs=[pick, outline, state], outputs=[image, caption, main])
        outline.change(show, inputs=[pick, outline, state], outputs=[image, caption])
    return demo


def launch(demo, **kw):
    if "css" in inspect.signature(gr.Blocks.launch).parameters:  # Gradio 6+
        kw.setdefault("css", CSS)
        kw.setdefault("theme", gr.themes.Base())
    demo.launch(server_name="127.0.0.1", **kw)


if __name__ == "__main__":
    model_dir = os.path.expanduser(os.environ.get("BACKUP_MODEL_DIR", "~/Desktop/results-2/study4_app"))
    launch(build_ui(BackupVisionReporter(model_dir)))
