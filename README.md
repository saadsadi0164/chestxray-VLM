# ChestXStudio-VLM

**Author:** M. Saad Sadi

Local chest X-ray workstation and VLM training framework. A 4-model CAD ensemble detects and
localizes findings; a fine-tuned **SmolVLM-500M** writes a structured report under a 5-rule
clinical rulebook and (v2/v3 adapters) independently confirms or rejects each CAD alert.

> **Disclaimer:** research and educational use only. Not an FDA/CE-cleared medical device.

---

## How it works

1. **Stage 1 — CAD ensemble + heatmap** ([`execution/ensemble_cad.py`](execution/ensemble_cad.py))
   - 3× DenseNet121 @ 224 (`all`, `chex`, `mimic_ch`) + 1× ResNet50 @ 512 (TorchXRayVision).
   - 12/16-bit-safe preprocessing, 3-view test-time augmentation, `op_norm` calibration,
     Dual-Gate (calibrated + raw probability) and multi-model quorum.
   - Fused 16×16 class-activation map → laterality + lung zone for every finding.
2. **Stage 2 — VLM** ([`execution/analyze_xray.py`](execution/analyze_xray.py))
   - `HuggingFaceTB/SmolVLM-500M-Instruct` + LoRA adapter.
   - **v2 adapters** (folder contains `rulebook_v2.json`): receive the CAD alerts in the exact
     training prompt format and act as a *CAD authenticator*. Their Section 2/3 verdict marks each
     CAD finding as `confirmed` / `not confirmed`; disagreement downgrades the Rule-5 phrasing.
     Findings the VLM reports that the CAD did not are listed separately as unverified.
   - **v1 adapter** (the bundled OpenI `chestxray_smolvlm_lora/`): free-text commentary that is
     filtered clause-by-clause against the CAD findings.
   - If the VLM fails, the CAD report is still returned.

### 5-rule clinical rulebook (v3, evidence-only)
1. **Systematic search** — one short line per region, fixed order: lines/devices, lungs, pleura, heart/mediastinum, bones.
2. **Observation before etiology** — the visual feature first, the diagnosis in brackets after it.
3. **Spatial grounding** — side and zone for every finding (trained only from real boxes/masks/sides).
4. **Explicit negatives** — absent emergencies are stated as absent, but only trained where a label verifies absence.
5. **Evidence only** — no priors, comparisons, measurements or history; CAD alerts not visible are rejected;
   broken or non-chest images are called non-diagnostic. (In audited mode the CAD probabilities additionally set
   calibrated phrasing.)

Training targets supervise only statements the dataset label actually supports; everything else is excluded from
the loss. Details and the research behind each rule: [`directives/train_vlm.md`](directives/train_vlm.md).
Pure-VLM reports are post-hoc verified against the CAD ensemble, and every report is checked for internal consistency.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the TorchXRayVision weights (GitHub) and SmolVLM (Hugging Face, ~1 GB).

## Usage

```bash
# Gradio workstation (http://127.0.0.1:7860)
python app.py
python app.py --adapter ./chestxray_smolvlm_lora_v2   # use a newly trained adapter
python app.py --no-vlm                                # CAD ensemble only

# Single study from the command line
python inference.py --image xray.png
python inference.py --image xray.png --no-vlm --save-overlay cam.png --json result.json
python inference.py --image xray.png --mode pure_vlm

# Batch CAD audit of a folder (CSV + heatmaps in ./.tmp/ensemble_audit_outputs/)
python evaluate_ensemble.py ./my_xrays --save-cam

# Tests
python -m unittest discover -s tests -v
```

Accepted inputs: PNG, JPG, TIFF, BMP, WebP, including 12/16-bit grayscale.

## Training a new adapter

The full workflow (dataset build → train on a CUDA GPU → benchmark) is in
[`directives/train_vlm.md`](directives/train_vlm.md). Short version:

```bash
python execution/build_rulebook_dataset.py --chestx-det --padchest-gr --chexpert-hf --siim-pneumo \
    --max-per-source 3000 --out-dir ./.tmp/rulebook_dataset
python execution/train_rulebook_vlm.py \
    --train-jsonl ./.tmp/rulebook_dataset/train.jsonl --val-jsonl ./.tmp/rulebook_dataset/val.jsonl \
    --output-dir ./chestxray_smolvlm_lora_v2 --adapt-vision --save-every-steps 200
python app.py --adapter ./chestxray_smolvlm_lora_v2
```

The best epoch is saved to `--output-dir` together with `rulebook_v2.json` (which records the rulebook
version; v3 is the default) and `metrics.json` (format compliance, label precision/recall, normal specificity,
CAD false-alert rejection, missed-finding recovery, non-diagnostic detection and subgroup recall by side,
source, sex and age, measured on unseen validation studies).

Promote a new adapter only if it beats the current one on the same unseen studies **and** does not
hallucinate more often:

```bash
python execution/compare_adapters.py --baseline ./chestxray_smolvlm_lora --candidate ./chestxray_smolvlm_lora_v2 \
    --val-jsonl ./.tmp/rulebook_dataset/val.jsonl
```

**Before starting a new study, read [`directives/LESSONS_LEARNED.md`](directives/LESSONS_LEARNED.md):** every
run so far, the biases each one exposed and how to remove them.

---

## Repository layout

| Path | Purpose |
| --- | --- |
| [`app.py`](app.py) | Gradio workstation (audited hybrid + pure VLM) |
| [`inference.py`](inference.py) | Single-study CLI |
| [`evaluate_ensemble.py`](evaluate_ensemble.py) | Batch CAD evaluator (CSV + heatmaps) |
| [`execution/ensemble_cad.py`](execution/ensemble_cad.py) | CAD ensemble, calibration, Dual-Gate, CAM |
| [`execution/analyze_xray.py`](execution/analyze_xray.py) | End-to-end pipeline, VLM, guardrail, report synthesis |
| [`execution/imaging.py`](execution/imaging.py) | Image loading and the shared intensity normalization |
| [`execution/build_rulebook_dataset.py`](execution/build_rulebook_dataset.py) | Prompts, ontology, multi-dataset training-set builder, report parser |
| [`execution/train_rulebook_vlm.py`](execution/train_rulebook_vlm.py) | LoRA / QLoRA trainer with validation audit |
| [`execution/benchmark_etiologies.py`](execution/benchmark_etiologies.py) | Holdout benchmark (acceptance gates 1–4) |
| [`execution/compare_adapters.py`](execution/compare_adapters.py) | Head-to-head adapter comparison (same studies, same scorer) |
| [`directives/LESSONS_LEARNED.md`](directives/LESSONS_LEARNED.md) | Run history, bias catalogue, next-study checklist |
| [`directives/`](directives) | Standard operating procedures |
| [`tests/`](tests) | Unit and regression tests |
| [`chestxray_smolvlm_lora/`](chestxray_smolvlm_lora) | Bundled v1 (OpenI) adapter |
