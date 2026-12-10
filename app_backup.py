"""
Study 4 research app: RAD-DINO Vision Core + calibrated thresholds + template report only.
Does not load the older v3.1 CAD/SmolVLM pipeline in app.py.

    BACKUP_MODEL_DIR=~/Desktop/results-2/study4_app python3 app_backup.py
"""

from __future__ import annotations

import os
import sys

import gradio as gr

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from execution.backup_app import BackupVisionReporter  # noqa: E402

model_dir = os.path.expanduser(os.environ.get("BACKUP_MODEL_DIR", "~/Desktop/results-2/study4_app"))
reporter = BackupVisionReporter(model_dir)  # refuses weights that do not match the thresholds


def run(image_path: str | None):
    if not image_path:
        return "Upload a frontal chest X-ray (PNG, JPG or DICOM).", []
    return reporter.analyze(image_path)


with gr.Blocks(title="ChestXStudio - Study 4 research model") as demo:
    gr.Markdown("## ChestXStudio - Study 4 research model (NOT VALIDATED, research use only)")
    with gr.Row():
        img = gr.File(label="Chest X-ray (PNG, JPG or DICOM)", type="filepath")
        report = gr.Textbox(label="Report", lines=22)
    table = gr.Dataframe(headers=["Finding", "Score", "Strict threshold", "Listing threshold", "Status"],
                         label="Per-finding scores")
    gr.Button("Analyze", variant="primary").click(run, inputs=img, outputs=[report, table])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
