# Directive: Chest X-Ray Vision-Language Model Analysis (ChestXStudio)

## Goal
Execute deterministic, hallucination-resistant multimodal analysis of frontal chest radiographs (AP/PA) under the 5-Rule Clinical Rulebook, using a 2-stage architecture:
1. **Stage 1 (Multi-Resolution CAD & 16x16 CAM):** 4-model TorchXRayVision ensemble (`densenet121-res224-all`, `densenet121-res224-chex`, `densenet121-res224-mimic_ch`, `resnet50-res512-all`) with 16-bit-safe grayscale extraction, 3-view aspect-preserved TTA, piecewise `op_norm`, Dual-Gate + Quorum voting, and fused 16x16 Class Activation Mapping (CAM).
2. **Stage 2 (LoRA VLM & Guardrail):** `HuggingFaceTB/SmolVLM-500M-Instruct` with local medical QLoRA adapter (`./chestxray_smolvlm_lora`), `do_image_splitting = False`, clause-level anti-hallucination sentence filtering, and strict 5-Rule report synthesis.

## Inputs
- **Radiograph Image**: Frontal projection (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`), including 12-bit/16-bit PNGs.
- **Radiograph Image**: also accepted as a file path; 12/16-bit PNG/TIFF depth is preserved end to end.
- **Operating Threshold Mode**: `sensitive` (+0.04), `balanced` (0.00), `specific` (-0.05) (UI labels are also accepted).
- **Pipeline Mode**: `audited` (Stage 1 + Stage 2, default) or `pure_vlm` (standalone SmolVLM+LoRA CoT).

## Execution Tools (Layer 3)
- **Ensemble CAD Engine:** [`execution/ensemble_cad.py`](../execution/ensemble_cad.py)
- **Unified VLM + Rulebook Pipeline:** [`execution/analyze_xray.py`](../execution/analyze_xray.py)
- **Interactive Gradio Workstation:** [`app.py`](../app.py)
- **Offline CLI Runner:** [`inference.py`](../inference.py)
- **Batch CSV Evaluator:** [`evaluate_ensemble.py`](../evaluate_ensemble.py)
- **Image I/O & normalization:** [`execution/imaging.py`](../execution/imaging.py)

## Expected Outputs
- Structured 3-section report enforcing:
  1. Systematic Search (airways, lungs/pleura, mediastinum, heart, osseous cage)
  2. Observation Before Etiology (visual evidence before diagnosis)
  3. Spatial Grounding (laterality & zone from fused 16x16 CAM)
  4. Explicit Negatives (absence of unpresent acute emergencies)
  5. Uncertainty Calibration (probabilistic phrasing tied to Dual-Gate telemetry)
- Batch CSV telemetry and CAM overlays saved under `./.tmp/ensemble_audit_outputs/`.

## Edge Cases & Learnings
- **Image Splitting:** Always keep `processor.image_processor.do_image_splitting = False` on `SmolVLM-500M-Instruct` — splitting induces anatomical laterality hallucinations.
- **CAM Weight Normalization:** Always track `cam_weights_224[label]` and `cam_weights_512[label]` separately from total ensemble `weights[label]` because 7 of 18 classes are missing from CheXpert/MIMIC DenseNets and 2 classes have NaN thresholds in ResNet50-512.
- **Clause-Level Negation:** Always split sentences on clause delimiters before negation masking so a normal first clause cannot mask a hallucinated pathology later in the sentence.
- **Offline Cache:** Check `./.tmp/torchxrayvision/models_data` and `~/.torchxrayvision/models_data` before downloading, and use `local_files_only=True` fallback for HuggingFace assets.
- **CAM Coordinates:** Only TTA View 0 (full-image letterbox) may feed the CAM. Views 1/2 are crops in different coordinates; blending them shifted and smeared the heatmap.
- **16-bit Uploads:** Never let a UI convert uploads to RGB/L (Gradio's `gr.Image(type="pil")` defaults to `image_mode="RGB"`, which saturated ~94% of a 12-bit image to white). The app uses `type="filepath", image_mode=None` and `execution/imaging.load_xray_image`.
- **v2 Adapter = CAD Authenticator:** For adapters with `rulebook_v2.json`, the CAD alerts must be sent with `format_cad_summary` + `build_cad_prompt` (ontology clinical names, lower-case zones, max 4) — the exact training format. The VLM verdict is read with `parse_report_findings` (Sections 2-3 only; Section 1 contains Rule-4 negatives and CAD refutations) and attached to each finding as `vlm_check`. A `not confirmed` verdict downgrades the Rule-5 phrase one level but never deletes a CAD finding.
- **Degenerate VLM Text:** v1 free-text sentences must look like language and mention a chest-radiology term before the clause guardrail even runs (an untrained/garbled model otherwise leaked token soup into reports).
- **VLM Failure:** A VLM exception must never lose the CAD report; `analyze()` returns the CAD-only report with a warning.
- **Missing Adapter:** A missing adapter directory now prints a loud warning and the UI shows "base model (NO adapter)"; it used to fall back silently.
- **Prompt Version:** v1 adapters use the native OpenI prompt, v2 `SYSTEM_RULEBOOK`, v3 `SYSTEM_RULEBOOK_V3`, chosen from `rulebook_version` in `rulebook_v2.json` (`system_prompt_for`). A mismatched system prompt silently degrades a trained adapter.
- **Post-hoc Verification (pure VLM mode):** every VLM-asserted finding is checked against the CAD ensemble's image-derived scores (`verify_findings_against_cad`): supported / NOT supported (possible hallucination) / outside CAD coverage. `inference.py --mode pure_vlm` loads the CAD for this unless `--no-verify`. [CheXPoT 2026; V-RAG entity probing 2025]
- **Consistency Check:** `check_report_consistency` flags Impression findings missing from Localization (and vice versa) and findings that are both asserted and negated; an inconsistent v2/v3 verdict is labelled unreliable.
- **Non-diagnostic Verdict:** if the VLM answers "non-diagnostic", CAD findings are marked "image non-diagnostic" and the user is warned to check image quality.
- **Medical Disclaimer:** All outputs must carry non-diagnostic research disclaimers.
