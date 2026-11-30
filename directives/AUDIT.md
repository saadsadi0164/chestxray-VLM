# ChestXStudio-VLM audit: `fix/normal-bias` @ 10ebd01 and the Stage-1 Vision Core prompt
Audit date: 2026-11-28. Research and education only. Not a medical device, not a diagnosis.

## Scope and what was checked
- Cloned the public repo. The remote has only `main` (3e4c269) and `fix/normal-bias` (10ebd01). No vision-core commit is on the remote.
- Ran the tests on a clean Linux clone (CPU): 51 ran, 48 passed, 3 skipped, 0 failed.
  Skips: SmolVLM processor not cached (2), held-out manifest not built (1). They may pass on your machine.
- Read in full or in the relevant sections: preprocess.py, the dataset builder, held-out builder, trainer, metrics, comparator, Kaggle script. Not a line-by-line review of the whole repo.
- NOT checked: any GPU run, any Kaggle log, any `.tmp/reports` file (not in git), your Mac, your Antigravity session.
  The v1 / v2.2.1 metrics in the handoff are therefore unverified.

## A. Fix before any training (blockers)

### A1. The threshold rule works against the false-alarm gate
Spec: each class may have false-alarm rate < 0.30. The Phase 4 metric (`report_parser.compute_clinical_metrics`)
calls a Normal study a false alarm if ANY finding is `present`.
If class errors were independent: 8 classes at 30% each -> 94.2% study-level false alarm; 25 classes -> about 100%.
To get under 25%: about 3.5% per class (8 classes) or 1.1% (25 classes).
Real errors are correlated, so the true figure will be lower than this, but the spec has no study-level constraint at all.
CHANGE: choose thresholds jointly on calibration data: maximize priority-group sensitivity subject to
study-level false alarm on calibration Normals <= 0.20 (margin under the 25% gate; the margin is a design choice).
State exactly which classes can raise an alarm (never the `Normal` output).
Keep the sensitivity >= 0.85 point as a separately reported screening tier. It does not decide the gate.
Sensitivity and false-alarm gates may not both be reachable. Report FAIL if so.

### A2. Spec contradiction on the 0.85 rule
It says: pick tau with sensitivity >= 0.85 AND false alarm < 0.30, else fall back to the best sensitivity under 0.30.
Test 7 says the code "enforces sensitivity >= 0.85". Both cannot hold when the target is infeasible.
CHANGE: test two cases: feasible -> `met_85_target: true`; infeasible -> fallback and `false`.
Also define behavior for classes with zero or very few calibration positives (do not emit a made-up threshold).

### A3. "Uncertain" can game two gates (reproduced)
An abnormal study whose only prediction is `uncertain` scores normal_bias = 0 while sensitivity = 0.
An uncertain prediction on a Normal study is also not a false alarm.
CHANGE: vision-core gate evaluation emits only `present` / `absent` at tau. Confidence tiers are display text only.
Also report how often the VLM runs emit uncertain-only results.

### A4. "Macro sensitivity" is not what the handoff says
Handoff: macro over 8 priority findings. Code: mean over EVERY class present in the ground truth.
Reproduced: 1/1 priority hit plus 3 missed non-priority classes -> 0.25.
`compare_runs.py` also lists 9 findings (Nodule and Mass separate), not 8 groups.
CHANGE: decide the binding definition BEFORE opening v3_test.json. Recommended: keep the code's definition
(it produced the baselines) and report the 8-group number beside it (Nodule/Mass = OR).
Switching after seeing results amounts to moving the gate. If you have already seen them, keep the code's definition.

### A5. The Compliance gate does not apply to a vision model
RAD-DINO writes no report. A templated report would score about 100% by construction and prove nothing about a model.
`compare_runs.py` prints a missing value as 0.0%.
CHANGE: report compliance as `null` / "N/A", update compare_runs.py to render it, and state that the
vision core alone cannot "pass Phase 4"; it is judged on three gates until a report layer is defined.
The test "compare_runs parses it" is weak: the comparator ignores AUROC and specificity.

### A6. The test set and val.jsonl may not exist where the plan expects them
- `.tmp/` is gitignored; no manifest or patient-ID file is in the repo.
- The script rebuilds the test set from streamed datasets if missing. `build_manifest` deletes `test_images/`
  and rewrites the manifest. An identical rebuild is not guaranteed.
- The v3.1 dataset goes to `/kaggle/tmp`, which is not kept after a Commit. "The exact v3.1 val.jsonl"
  can only be rebuilt unless you saved it.
CHANGE: download `test_manifest.jsonl`, `heldout_patient_ids.json`, `test_images/` from the v3.1 run.
Store SHA-256 hashes. The runner must verify them and STOP if missing, never rebuild silently.
Save train/val JSONL (or their hashes) to `/kaggle/working`.
- The committed `run_kaggle_v3.sh` says max-per-source 3500 and 4 epochs; the handoff says the queued run
  uses 2500 and 3 epochs. Commit the real settings. Confirm in the Kaggle log which commit was cloned
  (a plain clone gets `main`).

### A7. One val set does four jobs
Checkpoint selection, temperature, thresholds and Go/No-Go all use val.jsonl, so the val numbers are optimistic.
CHANGE: split val by patient, deterministically, into `val_select` (checkpoint) and `val_calib`
(temperature, thresholds). Run Go/No-Go on val_calib and label it as not independent of calibration
(AUROC is unaffected by calibration; thresholded sensitivity is). Both come from val.jsonl, so your rule holds.
Report positive counts per class; rare classes will be noisy.

### A8. Go/No-Go and checkpoint score have no defined threshold
"Macro Sensitivity >= 0.72" and priority F1 are computed during training, before calibration. At which threshold?
ASL shifts probabilities, so a fixed 0.5 is arbitrary.
CHANGE: select checkpoints by priority AUROC (or average precision). Evaluate the sensitivity gate after
thresholds are fitted. This changes the spec's selection formula, so approve it before training. Gate values stay.

### A9. CheXpert uncertain labels become hard negatives (existing bug)
In `load_chexpert_hf`, `has_uncertain` only blocks the Normal label. A study with one positive and another
finding marked uncertain is kept, the uncertain finding is not listed, and the source mask marks it annotated.
It trains as target 0. Unlabeled (0) is also treated as negative; that is a policy choice to document.
CHANGE: store `uncertain_labels` per record, carry it into the JSONL, set the mask to 0 for those classes.
This affects the v3.1 aux head too. Do not change the running job.

### A10. Training and test images take different preprocessing paths (reproduced)
Train: normalize -> square 512 JPEG q95 -> normalize AGAIN (percentiles now include black padding) -> model size.
Test: aspect-kept PNG, max side 512 -> normalize once -> model size.
On the repo's sample image at 518: mean absolute difference 0.86/255 (99th percentile 3);
cropped to a 4:3-type landscape: 1.77 (p99 9). Real but modest; effect on accuracy not measured.
For RAD-DINO both paths also upscale from 512 to 518.
CHANGE: add an opt-in cache mode (lossless, aspect kept, no normalization, long side >= 518) for the vision core,
so both paths normalize once. Same records and split; only image files differ. Default stays unchanged.
A "same function, byte-identical" test does not catch this; test train-cache path against test-cache path.

## B. Evaluation validity (disclose; do not edit the test set)

### B1. Pneumothorax is confounded with source
Per the handoff, 36 of the 43 test pneumothorax cases are SIIM-test, and SIIM is positives-only in both
training and test. SIIM's mask allows only Pneumothorax, so every SIIM training sample is a positive with
no SIIM negative. A model can score by recognizing SIIM images. Augmentation does not prove this is gone.
CHANGE: report every metric per source, and pneumothorax sensitivity without SIIM (about 7 cases, very wide
uncertainty). Consider an ablation without SIIM training data, chosen on val only.

### B2. RAD-DINO pretraining very likely includes test-source images
Model card: CheXpert 223,648; NIH-CXR 112,120; PadChest 136,787 (total 882,775 with MIMIC-CXR and BRAX).
CheXpert's 223,414 train + 234 validation = 223,648 exactly, which strongly suggests validation was included.
ChestX-Det is taken from NIH ChestX-14 (Deepwise README). PadChest-GR overlap: unknown.
This is label-free pretraining, not label leakage, but these test images are probably not unseen by the backbone.
CHANGE: check the model repo's `training_images.csv` and disclose the overlap in every results file.

### B3. "Patient-grouped, zero overlap" is weaker than stated
SIIM `patient_id` is an image ID. ChestX-Det falls back to a row index if Deepwise verification fails, and
train and test ID prefixes then cannot collide. ChestX-Det and (to my knowledge, not verified here) SIIM
both draw on NIH, and cross-dataset patient or image overlap is not checked.
CHANGE: add an exact and near-duplicate image-hash check between test images and train/val; say what IDs cannot prove.

## C. Implementation corrections
1. Forward contract: spec trains on `global_logits` and `spatial_logits`, but `forward` returns only
   `(logits, spatial_maps)`. Add `forward_components()`; `forward()` calls it and returns the pair.
2. Offline loading: `AutoModel.from_pretrained` at load time can need the network. Save the backbone config in
   the checkpoint and build from it in `load_vision_core`. Test with sockets blocked.
3. Normalization: mean 0.5307 / std 0.2583 match the published preprocessor config. Hard-code them.
   The card resizes shortest side to 518; your letterbox is a deliberate difference. Document it.
4. Localization: the map covers the padded square, and the helper gets no padding info, so zones can be wrong
   on non-square films. Pass padding metadata and unpad first. The vocabulary to reuse is
   `localize_from_cam_grid` in `ensemble_cad.py` (not analyze_xray.py); its capitalization differs from the spec.
   Synthetic hotspot tests check the mapping only. Image-level labels do not guarantee accurate localization;
   measure it on val boxes before claiming it.
5. ASL: cast logits with `.float()`; disabling autocast alone does not convert fp16 tensors.
6. Calibration: one temperature cannot correct a probability offset, which ASL can introduce. Report ECE/Brier;
   do not call probabilities calibrated unless measured. Consider per-class Platt scaling (val_calib only).
   Temperature does not improve ranking, and thresholds fitted afterwards absorb its effect on decisions.
7. A CUDA autocast test cannot run on a Mac. Use a CPU-autocast fp32 test that always runs, plus a CUDA check
   in the Kaggle smoke step, so "0 skips" stays honest.
8. App size: 86.6M params is about 173 MB in fp16. With the handoff's VLM 400 + CAD 120 + runtime 350 MB,
   the total is about 1,043 MB, over the < 1 GB limit (these are budget figures, not measurements).
9. "~35 minutes" is an unmeasured estimate. Time the smoke test and extrapolate; include dataset streaming.
10. A failed Go/No-Go must be recorded in the output files, not only printed.

## D. App behavior
`analyze_xray.py` (`DEFAULT_ADAPTER_PATH`) and `inference.py` default to `./chestxray_smolvlm_lora` (v1).
Training-code fixes do not change what the app predicts until you have new weights AND point inference at them.

## E. Order of work (one task per fresh Antigravity conversation)
0. You, by hand: save Kaggle outputs (A6); fix the metric definition (A4).
1. Data integrity: A6, A9, A10, B3  (TASK_01)
2. Model + loss: C1-C5, C7
3. Trainer: A7, A8, C9, C10
4. Calibration + evaluation: A1, A2, A3, A5, B1, C6
5. Kaggle runner, directive, PROGRESS.md: A6, B2, C8
Review and test each before starting the next.
