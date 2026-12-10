# Directive: Lessons Learned — read before starting any new study

Append-only record of what every training run / study taught us about **making the model report only what is
in the image** and **removing bias**. Add a row to the evidence log and update the bias catalogue after every
run, pass or fail. Never delete or rewrite an earlier entry; correct it with a dated note instead.

Machine-readable run records live in [`run_records/`](run_records).

---

## 1. Where the work lives (three lines of development)

| Branch | System | Status (2026-12-01) |
| --- | --- | --- |
| `main` | v2.2.1 SmolVLM rulebook trainer (base for everything) | frozen |
| `fix/normal-bias` | v3/v3.1 SmolVLM: short `FINDINGS/IMPRESSION` format, offset loss, source-masked aux head, 300-study locked test set, `report_parser.py` | Kaggle v3.1 run |
| `feat/data-integrity` | Studies 2-4: RAD-DINO vision core + calibrated two-stage gate + template report writer; pre-registered gates (`DECISION_RULE.md`, `STUDY*_PREREG.md`, `OWNER_RULES.md`) | Study 3 FAILED validation; Study 4 training on Kaggle |
| `claude/blissful-gates-ymudh7` | Reliability/UX audit, evidence-only rulebook v3 (label-scoped masking), bias controls, `compare_adapters.py`, this file | CPU v3 run NOT promoted |

The ideas below are independent of the branch: each one names the file/function where it is implemented.

---

## 2. Evidence log

| Date | Run | Test data | Key numbers | Decision |
| --- | --- | --- | --- | --- |
| 2026-11 | v1 OpenI adapter (`chestxray_smolvlm_lora/`), Phase 0/1 on `fix/normal-bias` | 300-study locked holdout | normal bias 85-86.5%, macro sensitivity 0.1-0.3%, false alarm 7-13%, rulebook compliance 0% | baseline only |
| 2026-11-30 | v1 OpenI adapter, `compare_adapters.py` | 80 unseen val studies (49 abnormal) | recall 0.026, precision 0.667, F1 0.050, hallucinating studies 1.3% | baseline |
| 2026-11-30 | SmolVLM-500M + rulebook v3, 1 epoch CPU, 2,707 samples ([record](run_records/2026-11-30_cpu_v3_vs_v1.json)) | same 80 studies | recall 0.545, precision 0.656, F1 0.596, hallucinating studies 15%, format 31%; trainer audit: normal specificity 0, non-diagnostic detection 0, CAD false-alert rejection 0.40 | **not promoted** (more hallucinating studies) |
| 2026-12-01 | Study 3 (RAD-DINO core + two-stage gate, `feat/data-integrity`) | validation only (locked test not run) | macro sensitivity 0.504 single-threshold / 0.587 two-stage (needed >= 0.67), false alarm 0.163 (< 0.25 OK), normal bias 0.087 (< 0.15 OK); weakest: Pneumonia 0.11, Consolidation 0.40, Atelectasis 0.60, Pneumothorax 0.63 | **FAIL, not shipped** |
| pending | Study 4 (Kaggle) | `vision_calib_2s/go_no_go_calibrated.json` decides | — | — |

---

## 3. The two failure modes (every run so far has had one of them)

1. **Says "normal" to everything** (v1). Looks safe — almost no false findings — but it is blind: 2.6% recall.
   A low hallucination rate means nothing without recall. Always read recall and hallucination **together**.
2. **Over-calls frequent findings** (CPU v3). Recall jumped to 55% but 15% of studies got a finding the label
   says is absent, 4/31 normal studies got one, and normal specificity in the trainer audit was 0.

The target sits between them, so every comparison must have **two** gates: a recall/F1 gate and a
hallucination/false-alarm gate. A model that wins one by losing the other is not better.

---

## 4. Bias catalogue — how each bias was found and how to remove it

| # | Bias | How it showed up | Fix (where) | Status |
| --- | --- | --- | --- | --- |
| B1 | **Normal-template bias**: model copies the most common report | v1: normal bias 86%, recall 2.6% | cap normals `--max-normal-ratio 0.35` (`balance_records_against_normal_bias`); decision-token weighting (boilerplate 0.4x, findings 6x, decision tokens 8x in `_compute_decision_token_weights`); short format with findings first (`fix/normal-bias`) | fixed in training, verify every run |
| B2 | **Label-frequency prior**: the most frequent training finding is the most hallucinated | CPU v3: Effusion was the top label (413 pure samples) and 11 of 22 hallucinations | cap each class's share as well as normals, not just a minimum per class; report hallucinations **per class** and refuse promotion if one class dominates; prefer per-class calibrated thresholds (Study 2-4 two-stage gate) | **open** — next run must add a per-class cap |
| B3 | **False negatives from unlabelled classes**: a source that never labels a class is treated as "absent" | SIIM negatives were written as fully normal chests; CheXpert `0` (unmentioned) treated as negative | each source declares `label_scope`; unverified statements are masked from the loss (`target_mask_spans`, `resolve_label_scope`, `verified_negatives`); SIIM positives-only (`fix/normal-bias`); source-masked aux BCE (`_source_to_aux_mask`) and source-masked loss (Study 2+) | fixed |
| B4 | **Uncertain labels as truth** | CheXpert `1` = uncertain | only `2` = verified absent and `3` = present; uncertain is masked (both branches) | fixed |
| B5 | **Laterality bias** | CPU v3: recall left 0.60 vs right 0.33; laterality accuracy 0.40 | mirrored CAD distractor zones (`_with_mirrored_sides`); **never** horizontal-flip augment (it swaps the true side); zones only from real boxes/masks; track `bias_recall_side_*` | partly fixed — still low after 1 epoch |
| B6 | **Source / resolution bias** | Pneumothorax 0/20 for both models; SIIM-source recall 0.0 — the SIIM set used is 256 px, too small for a thin pleural line | use full-resolution pneumothorax data (full SIIM, RSNA — Study 4 rule 4); 320-token image splitting (`fix/normal-bias` v3.1); track `bias_recall_source_*` | open for the VLM; addressed in Study 4 |
| B7 | **CAD anchoring**: VLM repeats whatever the CAD says, or says normal when the CAD is silent | trainer audit: false-alert rejection 0.40, missed-finding recovery 0.54 | `cad_reject` mode with fake alerts drawn **only from verified-absent classes**; `cad_incomplete` mode (CAD omits a true finding); in the app, CAD decides and the VLM only confirms | trained, needs more epochs |
| B8 | **Ignoring pixels** (text-only shortcut) | non-diagnostic detection 0.0 after 1 epoch | synthetic non-diagnostic images (patch-shuffle, uniform, noise) -> fixed `NON_DIAGNOSTIC_REPORT` (`make_non_diagnostic_records`); increase share if still 0 | open |
| B9 | **Oversampling memorisation** | rare classes repeated many times | `--max-oversample 3` | fixed |
| B10 | **Demographic bias** | only CheXpert has sex/age | `bias_recall_sex_*`, `bias_recall_age_*` in `metrics.json`; report gaps > 0.10 | measured only |
| B11 | **Evaluation bias**: each system scored by a scorer that favours its own format | free text vs rulebook scored differently | one scorer for every system (`compare_adapters.py` / `report_parser.py` at a fixed commit); FP counted only on verified-absent classes; related findings (opacity vs consolidation) not penalised | fixed |
| B12 | **Leakage / test peeking** | — | patient-grouped splits, locked test set with SHA-256, gates written before results (`DECISION_RULE.md`), never re-run a failed study with changed gates | rule |

---

## 5. The "thinking process" that keeps reports evidence-only

These are the rules the model is trained on (rulebook v3, `SYSTEM_RULEBOOK_V3`) and that the pipeline enforces:

1. Look region by region in a fixed order (lines/devices, lungs, pleura, heart/mediastinum, bones); one line each.
2. Say what is **seen** first, then the diagnosis in brackets.
3. Give side and zone only when it is visible.
4. State a finding as absent only when the image shows it is absent; never fill in "normal" by habit.
5. No measurements, prior exams, history or comparisons — none of those are in a single image.
6. A CAD alert that is not visible is rejected; a finding the CAD missed is still reported.
7. A broken or non-chest image is called non-diagnostic instead of being described.
8. After generation: every pure-VLM finding is checked against the CAD ensemble (`verify_findings_against_cad`)
   and the report is checked for contradictions (`check_report_consistency`). Unconfirmed findings are labelled.

---

## 6. Checklist for the next study

Before training
- [ ] Gates written down before any result is seen (recall/F1 **and** hallucination/false-alarm).
- [ ] Every source has a `label_scope`; nothing unlabelled is trained as absent.
- [ ] Class mix printed: no single finding > ~15% of positives; normals <= 35%; oversample <= 3x.
- [ ] Pneumothorax and other thin-line findings come from full-resolution images.
- [ ] No horizontal flips. Patient-grouped split. Test set hashes match.

After training — read in this order
1. Recall **and** hallucinating-study rate on the same unseen studies, same scorer, against the current model.
2. Hallucinations per class (B2) and normal-study false alarms.
3. Subgroup recall: side, source, sex, age (B5, B6, B10).
4. CAD false-alert rejection, missed-finding recovery, non-diagnostic detection (B7, B8).
5. Add a row to section 2 and a JSON file to `run_records/`. Promote only if all gates pass.

How to compare a new SmolVLM adapter with the current one:
```bash
python execution/compare_adapters.py --baseline ./chestxray_smolvlm_lora --candidate <new_adapter> \
    --val-jsonl .tmp/rulebook_dataset_v3/val.jsonl
```
Non-SmolVLM systems (Studies 2-4) are judged by their own pre-registered `go_no_go_calibrated.json` and the
locked test set.

---

## 7. What to keep and what is disposable

Keep (required): `chestxray_smolvlm_lora/` (never delete — owner rule), `execution/`, `directives/` (including
this file and `run_records/`), `tests/`, the sample image `1002_IM-0004-1001.dcm.png` (default input), the locked
test files under `.tmp/reports/` on the owner's Mac.

Disposable (regenerated, never committed): everything else in `.tmp/` (datasets, image caches, logs),
`__pycache__/`, rolling `last/` checkpoints, and any adapter that lost its comparison (record its numbers here
instead of committing the weights).

---

## 8. Next-run recommendations (from the evidence above)

1. Train on a GPU for 2-3 epochs; one CPU epoch left normal specificity at 0 and non-diagnostic detection at 0.
2. Add a per-class positive cap (B2) and check that Effusion is no longer the top hallucination.
3. Replace the 256 px SIIM set with full-resolution pneumothorax data (B6).
4. Keep the two-gate promotion rule; never ship on F1 alone.
5. Combine the strongest pieces of the three branches: label-scoped masking (this branch), source-masked aux loss
   and the locked 300-study test (`fix/normal-bias`), calibrated per-class thresholds and pre-registration
   (`feat/data-integrity`).

---

## 9. 2026-12-01 note (branch `feat/data-integrity`): what Study 4 took from this file

Copied verbatim from `claude/blissful-gates-ymudh7` (f47d82c); sections 1-8 above are unchanged.

| Lesson | Study 4 / backup app status |
| --- | --- |
| Two gates, recall **and** false alarm (section 3) | already binding: macro sensitivity + false alarm + normal bias (`test_aligned_v1`) |
| B2 frequency prior | per-class thresholds are set from normal reference X-rays, so a frequent class does not get a lower bar; per-finding listed precision is reported (`two_stage._listing_stats`) - no class cap added |
| B3 unlabelled = absent | source masks for every new source (RSNA, FISABIO, ChestX-Det); FISABIO negatives leave Lung Opacity unannotated |
| B5 no horizontal flips | confirmed: `_augment_cxr_mild` never flips |
| B6 256 px SIIM | kept at 256 px on purpose: the locked test's SIIM images are 256 px, so training at that size matches what is scored; full-resolution deployment is a known limitation to revisit after Study 4 |
| B8 non-diagnostic images | training: quality filter (rule 5); app: blank/unreadable uploads are refused with a NON-DIAGNOSTIC message (`backup_app.non_diagnostic_reason`) |
| e3d77e1 16-bit uploads saturated by RGB conversion | fixed in `app.py`: uploads are passed as file paths to the backup path |
| B10 demographics | not measured by the backup yet (candidate report-only metric for a later study) |

## 10. 2026-12-10: MedGemma CXR knowledge-transfer review (owner-supplied summary)

Gap analysis against the backup model (RAD-DINO + calibrated thresholds + template report). Most items in that
summary are prompt modules for a generative VLM and do not apply to a classifier with a template report.

| Item | Status here |
| --- | --- |
| C01 pad to square, resolution matched to the encoder | present: centred black letterbox, 512 cache -> 518 RAD-DINO input |
| C02 DICOM to 8-bit (rescale, VOI window, MONOCHROME1 inversion) | present: `preprocess._load_dicom_float32` |
| C09/M4 no invented device details, C14/V3 no temporal words | present: `report_writer.BANNED_PATTERNS` (device type/position, comparison words) |
| C11 uncertainty states, C15 preliminary framing, C16 critical flag, V7 normal guard | added 2026-12-10, display only (`backup_app.safety_sections`); the scored `write_report` text is unchanged |
| C17 self-consistency / C18 second model | ensemble checked as Study 5, not run (see STUDY4_PREREG.md) |
| C05/C19 boxes and RL, C20 report SFT, M2-M6 prompt rules | not applicable (no generative model in the backup path; MedGemma box data needs PhysioNet) |
| Encoder: MedGemma 2 kept a generic frozen encoder; MG1.5's medical encoder (MedSigLIP) scored higher | we already use a medical encoder (RAD-DINO) with partial fine-tuning |
| External reference: every MedGemma version scores only ~49-51 macro F1 on CheXpert labels | supports the Study 4 reading that CheXpert report-derived labels (pneumonia, consolidation) cap validation scores |
