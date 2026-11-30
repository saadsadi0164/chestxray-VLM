# Directive: Multi-Dataset Anti-Hallucination VLM Training

## Goal
Train `HuggingFaceTB/SmolVLM-500M-Instruct` across diverse multi-institutional chest X-ray datasets covering 25 thoracic etiologies and findings while strictly enforcing the 5-Rule Clinical Rulebook and eliminating "Normal-biased" and laterality hallucinations.

## Why Current Weights Need Multi-Dataset Retraining
- `./chestxray_smolvlm_lora` was trained exclusively on Indiana University (OpenI) outpatient studies, which skew heavily normal (~70-80%) and lack bounding-box spatial annotations or broad acute emergency coverage (`Pneumothorax`, `Mass`, `Fracture`, `Lung Cavity`, `Edema`).
- Training previously targeted only LLM decoder projections (`q/k/v/o/gate/up/down_proj`), leaving the ViT `out_proj` and `connector` modality projector frozen.

## Execution Tools (Layer 3)
1. **Dataset Synthesizer:** [`execution/build_rulebook_dataset.py`](../execution/build_rulebook_dataset.py)
2. **Rulebook QLoRA/LoRA Trainer:** [`execution/train_rulebook_vlm.py`](../execution/train_rulebook_vlm.py)

## Rulebook v3: Evidence-Only Supervision (default since Nov 30, 2026)
`build_rulebook_dataset.py` now writes **v3** targets by default (`--rulebook-version 3`). An adapter trained on
v2 data keeps working (inference reads `rulebook_version` from `rulebook_v2.json` and uses the matching system
prompt), but **v3 behaviour requires rebuilding the dataset and retraining**. Never mix versions in one run
(the trainer refuses).

What changed and why (research basis in brackets):
1. **Only label-verified statements are supervised.** Each source declares a `label_scope` (classes it verifies
   as present/absent). Negatives, "normal" summaries and zones the label does not support are kept in the text
   for format consistency but excluded from the loss via `target_mask_spans` (weight 0, label -100).
   - SIIM negatives verify only "no pneumothorax" (they were previously written as fully normal chests).
   - CheXpert: only value `2` (explicitly absent) is a negative; `0` (unmentioned) and `1` (uncertain) are not.
   - CheXpert/default zones are guesses -> never supervised; zones are learned from boxes/masks/sides only.
   - The airway claim and "no free subdiaphragmatic air" were never labelled anywhere and were removed.
   [Template/text-prior shortcuts: ShoViR 2026; template collapse 2026; ICLR 2026 topic-guided findings]
2. **Region-by-region Section 1** in fixed order (Lines and devices -> Lungs -> Pleura -> Heart and mediastinum
   -> Bones), one short line each, observation then etiology in brackets. Long narrative context reduces image
   reliance. [ICLR 2026 LLaVA-TA; CURE 2026; RGRG CVPR 2023]
3. **No measurements, priors or history** ("CTR > 0.50", "> 3 cm" removed; Rule 5 is now "Evidence Only").
   [FactCheXcker CVPR 2025 measurement hallucinations; DPO for hallucinated prior exams, MLHC 2024]
4. **CAD false alerts are drawn only from verified-absent classes**, so the model is never trained to "reject"
   something that might actually be present.
5. **New `cad_incomplete` mode** (15% of abnormal studies): the CAD prompt omits >= 1 true finding and the target
   still reports it ("CAD did not flag ..."), so the model cannot learn "CAD silent -> normal".
6. **Non-diagnostic hard negatives** (`--non-diagnostic-ratio`, default 3%): patch-shuffled, uniform and noise
   images, half with fake CAD alerts, answered with the fixed non-diagnostic report. A model that ignores pixels
   cannot pass these. [hard-negative visual-reliance training 2026; laterality/broken-input refusal benchmarks]
7. **New audit metrics** in `metrics.json`: `pure_laterality_accuracy`, `cad_missed_finding_recovery`,
   `non_diagnostic_detection` (plus precision/recall, sensitivity, normal-bias, specificity, false-alert rejection).

 (25 Unified Thoracic Classes)
- **ChestX-Det** (`--chestx-det`): HuggingFace `natealberti/ChestX-Det` — 13 pathologies extracted from exact semantic masks (`id2label` 1..13, `255` = background) with pixel bounding boxes.
- **PadChest-GR** (`--padchest-gr`): HuggingFace `JasonZZ0601/PadChest-GR-Xray` — grounded radiological findings, anatomical locations, and English sentences.
- **CheXpert** (`--chexpert-hf`): HuggingFace `danjacobellis/chexpert` — frontal/AP/PA studies across 13 acute/device classes (`label == 3` positives).
- **SIIM-Pneumothorax** (`--siim-pneumo`): HuggingFace `nwirandx/siim-pneumothorax-256-2400` — pneumothorax masks -> boxes.
- **VinDr-CXR** (`--vindr-csv`, `--vindr-images`): 22 critical findings + physician bounding boxes (pixel boxes are grounded with the real image size read from the file header).
- **Custom / NIH / MIMIC-CXR / RSNA / OpenI** (`--custom-jsonl`): Normalized JSONL manifest with `image_path` and `findings: [{label, bbox, zone}]` (relative image paths resolve against the JSONL's folder).

All sources (streamed and local) are written to `--img-cache-dir` through the same `normalize_cxr_to_rgb` (512x512 RGB JPEG), which is also what v2 inference applies.

## Standard Operating Workflow

### Step 1: Build Balanced 5-Rule CoT Dataset
```bash
source .venv/bin/activate
python execution/build_rulebook_dataset.py \
  --chestx-det \
  --padchest-gr \
  --chexpert-hf \
  --max-per-source 3000 \
  --max-normal-ratio 0.35 \
  --min-class-count 250 \
  --out-dir ./.tmp/rulebook_dataset
```
*(Add `--vindr-csv` / `--vindr-images` or `--custom-jsonl` when running on Kaggle/Cloud GPU with full datasets.)*

### Step 2: Train on Cloud GPU (4-bit NF4 QLoRA + Vision/Projector Adaptation)
```bash
python execution/train_rulebook_vlm.py \
  --train-jsonl ./.tmp/rulebook_dataset/train.jsonl \
  --val-jsonl ./.tmp/rulebook_dataset/val.jsonl \
  --output-dir ./chestxray_smolvlm_lora_v2 \
  --epochs 3 \
  --batch-size 2 \
  --grad-accum 8 \
  --lr 1e-4 \
  --lora-r 32 \
  --lora-alpha 64 \
  --adapt-vision \
  --save-every-steps 200
```
- Add `--quantize-4bit` only if fp16 runs out of GPU memory (SmolVLM-500M fits a 16 GB T4 in fp16).
- On Kaggle, point `--output-dir` at `/kaggle/working/...` so the adapter survives the session.

### Step 2b: Read the Results
- `<output-dir>/` holds the **best epoch** (lowest Section-1/2/3 validation loss) + `rulebook_v2.json` + `metrics.json`.
- `<output-dir>/last/` holds the rolling `--save-every-steps` checkpoint (crash recovery only).
- `metrics.json` is measured on the best checkpoint with real generation on unseen validation studies:
  `pure_rulebook_compliance`, `pure_label_precision/recall/f1`, `pure_abnormal_sensitivity`,
  `pure_abnormal_normal_bias`, `pure_normal_specificity`, `cad_false_alert_rejection`.

### Step 2c: Use the Adapter
```bash
python app.py --adapter ./chestxray_smolvlm_lora_v2
python execution/benchmark_etiologies.py --adapter ./chestxray_smolvlm_lora_v2 \
  --manifest ./.tmp/eval_holdout/holdout_manifest.json --test-authenticator-fp --max-samples 200
```

### Step 3: Local Smoke Test (8 GB Apple Silicon Mac)
Do **not** run full multi-dataset training on an 8 GB MacBook (disk/RAM bound). Use `--smoke-sample` and `--dry-run-steps 1` locally only to verify code integrity:
```bash
python execution/build_rulebook_dataset.py --smoke-sample --out-dir ./.tmp/smoke_ds
python execution/train_rulebook_vlm.py \
  --train-jsonl ./.tmp/smoke_ds/train.jsonl \
  --val-jsonl ./.tmp/smoke_ds/val.jsonl \
  --output-dir ./.tmp/smoke_ckpt \
  --dry-run-steps 1 --adapt-vision --grad-accum 1
```

## Anti-Hallucination Training Safeguards
1. **Assistant-Only Loss Masking:** Prompt/system/`<image>` tokens are masked (`labels[:prompt_len] = -100`) so cross-entropy optimizes only the structured 3-section report.
2. **Class Rebalancing:** `--max-normal-ratio 0.35`, `--min-class-count` and `--max-oversample 3` prevent both majority-normal collapse and an over-calling (abnormal) prior.
3. **Dual-Conditioned CoT Samples:** Every image yields both a Pure-Image CoT target and a CAD-Grounded CoT target.
4. **Validation Audit Gate:** Post-training evaluation reloads the best checkpoint and checks 5-Rule structure compliance plus exact per-label precision/recall parsed from Sections 2-3.

## Learnings & Edge Cases
- **Run history and bias catalogue:** see [`LESSONS_LEARNED.md`](LESSONS_LEARNED.md). Add every run there, pass or fail.
- **Effusion over-calling (CPU v3 run):** the most frequent training label became the most hallucinated one (11/22). Cap per-class share, not only normals.
- **Pneumothorax 0/20:** the 256 px SIIM set is too small to show a thin pleural line; use full-resolution data.
- **Prompts are frozen:** `SYSTEM_RULEBOOK`, `PURE_USER_PROMPT` and `build_cad_prompt` live in `execution/build_rulebook_dataset.py` and are imported by inference. Changing them invalidates trained adapters.
- **4-bit + `--adapt-vision`:** the connector is trained full-rank (`modules_to_save`), so it must be excluded from NF4 quantization (`llm_int8_skip_modules=["connector", "lm_head"]`); a quantized copy cannot receive gradients.
- **Audit metric:** never score "finding mentioned" by the first word of a label (e.g. "lung" for *Lung Opacity* matched every report). Use `parse_report_findings`.
- **Corrupt images:** the dataset skips unreadable files (logged once) instead of crashing hours into a run.
- **Builder dependencies:** the dataset builder imports only NumPy/Pillow (+ `datasets`), not torch/torchxrayvision.
- **Custom JSONL scope:** add `"exhaustive": true` or `"label_scope": [...]` per line; otherwise only positives are supervised.
- **Check `[Evidence Check]`** at trainer start: it prints the share of target text excluded as unverified. A very high
  share (> 50%) means most sources only verify a few classes; add exhaustively labelled data (ChestX-Det, VinDr, PadChest-GR).
