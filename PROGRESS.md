# ChestXStudio-VLM: Project Status

Engineering status for anyone (human or AI assistant) resuming work. Architecture and usage
are in [`README.md`](README.md); procedures are in [`directives/`](directives).

## Current state

- **Inference** (`app.py`, `inference.py`, `evaluate_ensemble.py`) runs end to end on CPU, CUDA and MPS.
  The bundled adapter `chestxray_smolvlm_lora/` is the v1 OpenI adapter.
- **v2 training** (`execution/build_rulebook_dataset.py` → `execution/train_rulebook_vlm.py`) is
  ready for a CUDA GPU (Kaggle/Colab). A trained v2 adapter is used by passing `--adapter <dir>`.
- **Tests:** `python -m unittest discover -s tests -v` (55 tests).

## Reliability & UX audit (November 30, 2026)

Fixed:
1. **16-bit uploads in the app were saturated to white** (Gradio converted them to RGB). The app now
   passes the original file through, shows a contrast-normalized preview on upload, and every entry
   point loads images through `execution/imaging.py` (EXIF rotation, LA/P/CMYK modes, 12/16-bit).
2. **v2 adapter verdict was ignored.** In audited mode the v2 VLM now receives CAD alerts in the exact
   training format; its Sections 2-3 are parsed so each CAD finding is marked VLM `confirmed` /
   `not confirmed` (shown in the report, telemetry and UI summary). VLM-only findings are listed as unverified.
3. **CAD heatmap mixed two coordinate frames** (letterboxed view + center crop). CAM now uses View 0 only.
   Redundant (merged) findings no longer paint the heatmap; the 4-finding cap is now 6.
4. **Trainer:** 4-bit + `--adapt-vision` quantized the connector it trains full-rank (now excluded from
   NF4); the final audit used last-epoch weights instead of the saved best (now reloads best); the audit's
   hit metric matched the first word of a label ("lung" for Lung Opacity) — replaced with exact label
   precision/recall + false-CAD-alert rejection, written to `metrics.json`; corrupt images are skipped;
   `--save-every-steps` rolling checkpoint; ETA logging; picklable collate for `--num-workers > 0`.
5. **Dataset builder:** no longer imports torch/torchxrayvision/peft; VinDr/custom pixel boxes were divided
   by width=1 (every box became "left lower zone"); local sources are normalized like streamed ones; image
   cache writes are atomic. Prompt text and image normalization are byte-identical to before, so adapters
   already being trained stay compatible.
6. **Inference robustness:** a VLM failure returns the CAD report with a warning; a missing adapter warns
   loudly instead of silently using the base model; `inference.py --no-vlm` no longer loads the VLM;
   adapter paths resolve from the repo root; garbled VLM text is filtered.
7. **Cleanup:** removed the duplicate `agent.md`, dead `file:///Users/...` links, the empty model-card
   template; added `requirements.txt`.

## Rulebook v3: evidence-only interpretation (November 30, 2026)

Research-driven changes to stop the model from asserting unverified findings (details and citations in
`directives/train_vlm.md`): label-verified supervision with masked unverified spans, region-by-region findings,
no measurements/priors, verified-only CAD distractors, new CAD-miss mode, non-diagnostic hard negatives,
post-hoc CAD verification of pure-VLM findings, and a report consistency check. v2 adapters remain supported;
v3 needs a dataset rebuild + retrain.

## CPU stopgap training run (November 30, 2026) — NOT promoted

SmolVLM-500M + v3 rulebook, 1 epoch, 2,707 samples (ChestX-Det/CheXpert/SIIM, 800 each), cloud CPU, ~3.7 h.
Head-to-head on the same 80 unseen validation studies (`execution/compare_adapters.py`, same scorer for both):

| metric | v1 OpenI (bundled) | v3 CPU run |
| --- | --- | --- |
| recall of true findings | 0.026 | **0.545** |
| precision | 0.667 | 0.656 |
| F1 | 0.050 | **0.596** |
| studies with a hallucinated (verified-absent) finding | **1.3%** | 15.0% |
| 3-section format compliance | 0% | 31% |

Promotion rule (higher F1 AND no more hallucinating studies) -> **not promoted**. The v1 adapter almost never
reports anything (normal-biased), which is why it rarely hallucinates. The v3 run mostly over-calls pleural
effusion (11 of 22 hallucinations); pneumothorax was missed by both (20/20). Adapter kept out of git.

## Next steps

1. Finish the current v2 run, then rebuild the dataset (v3 is now the default) and retrain; compare both
   adapters' `metrics.json` (especially `pure_label_precision`, `cad_false_alert_rejection`,
   `cad_missed_finding_recovery`, `non_diagnostic_detection`).
2. Benchmark it on the holdout set with `execution/benchmark_etiologies.py --test-authenticator-fp`.
3. If it passes the gates, point the app at it (`python app.py --adapter <dir>`) or replace `chestxray_smolvlm_lora/`.
