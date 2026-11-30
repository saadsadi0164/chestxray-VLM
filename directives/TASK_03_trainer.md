# TASK 03: vision-core trainer (do only this)

Base: commit `95c0021` on `feat/data-integrity`. Follow `AGENTS.md`. Context: `directives/AUDIT.md` A7, A8, C9, C10.
This file is the spec for Task 03. Where it differs from AUDIT.md or an older prompt, this file wins.
Owner decision: the best checkpoint is chosen by AUROC.
Research and education only. Not a medical device, not a diagnosis.

## Scope
Code and offline tests only. No real training, no weight download, no GPU, no network.
Out of scope: temperature scaling, thresholds, sensitivity, any test-set use (Task 4); Kaggle script and docs (Task 5).
Do not edit any existing file, including `vision_core.py`, `vision_loss.py`, the dataset builder and existing tests.
If a fix seems to need an existing file changed, stop and tell me.

## Files (all new)
- `execution/vision_data.py`: input checks, val split, dataset
- `execution/vision_metrics.py`: AUROC and grouping
- `execution/train_vision_core.py`: training CLI
- `tests/test_train_vision_core.py`

## 1. Inputs and fail-closed checks
CLI: `--train-jsonl`, `--val-jsonl`, `--exclude-patients-json` (required), `--output-dir`, `--seed` (default 42),
`--resume`, `--dry-run-steps N`, `--batch-size 16`, `--grad-accum 2`, `--num-workers 2`.
Gate values, split salt and group list are constants, not CLI options.

Before loading any model, fail with a clear message if any of these is true:
1. The excluded-ids file is not a non-empty JSON list of strings or `{"patient_ids": [...]}`. Parse it yourself.
   Do not use `load_excluded_patient_ids` (it crashes on multi-line JSONL and returns an empty set for
   single-line JSONL). Never accept the test manifest itself.
2. A record has no non-empty string `patient_id`, or its stripped `patient_id` or `group_id` is in the excluded set.
3. Any patient appears in both train and val (use `_record_patient_key`).
4. The source is not ChestX-Det, CheXpert, PadChest-GR or SIIM (`_source_to_aux_mask` silently supervises all 26
   classes for anything else).
5. A ChestX-Det id matches `^chestxdet_(train|test)_\d{6}$` (the fallback when official labels failed to load; then
   pneumothorax becomes a false negative), or a CheXpert id matches `^chexpert_\d{6}$` (no real patient id).
6. A CheXpert record has no `uncertain_labels` key (the dataset was built before Task 01).
7. A label is not in `AUX_CLASSES`.
8. An image is missing, fails to fully decode, has a mode other than L, I, I;16 or RGB (palette images give
   wrong pixel values), or its long side is not 512. A dataset built with `--vision-cache` is required.
   Say in the docstring that these checks cannot prove an image was never contrast-normalized.
9. Two images in train, val_select or val_calib have identical decoded pixels across different patients.
   Say this misses resized or re-encoded copies.
10. Any SIIM row in val is negative (SIIM is positives-only).

## 2. Validation split
Split val by patient into `val_select` and `val_calib`: a patient goes to val_select when the first byte of
sha256("vision-val-v1:" + patient key) is even. Independent of row order.
This task trains on train and scores ONLY val_select. val_calib is never opened during training, except for the
pixel-hash check in section 1. Task 4 uses val_calib.
Write `val_select.jsonl`, `val_calib.jsonl`, SHA-256 of every input and split file, and counts per split, source
and class (positives, negatives, unique patients) to the output dir, before training.

## 3. Dataset
image = `preprocess_to_rgb_image(path, model.image_size)`.
Train only: `_augment_cxr_nonflip(image, model.image_size, aug_variant=record.get("aug_variant", 0))`. Assert the
result is model.image_size square. Never flip. Val: no augmentation.
Then `rgb_image_to_tensor`. targets = `_labels_to_multihot(labels)`;
mask = `_sample_to_aux_mask(source, uncertain_labels, positive_labels=labels)`.
No extra class weights and no sampler (the builder already oversamples).
Seeded DataLoader generator, `persistent_workers=False`, train shuffle on, val shuffle off.

## 4. Model, loss and gradient accumulation
`RadDinoVisionCore`, `SourceMaskedAsymmetricLoss`, `combined_vision_loss` from Task 02.
Accumulation: the loss is divided by each batch's mask sum, so averaging batch losses gives wrong gradients
(a SIIM batch has 1 annotated class per row, PadChest 26). For each accumulation window, compute
n_i = mask sum of batch i and N = sum of n_i over the window. Backpropagate `loss_i * n_i / N` and do not divide by
the number of batches again. This also covers a short last window. If N = 0, skip the step and log it.
To get n_i before backward, read the window's batches first, or compute the masks from the dataset beforehand.

## 5. Schedule
Stage A: 2 epochs. `set_training_stage("A")`. Backbone in eval mode at all times: call `backbone.eval()` after
every `model.train()`, including after validation. Heads lr 1e-3, AdamW, weight decay 1e-2.
Stage B: 8 epochs. Starts from the end-of-Stage-A weights. `set_training_stage("B", 6)`, backbone train mode.
New AdamW: backbone lr 2e-5, heads lr 3e-4. Weight decay 1e-2, none on biases and 1-D (norm) parameters.
Cosine schedule with linear warmup over the first 10% of Stage B optimizer steps; optimizer steps per epoch =
ceil(batches per epoch / grad_accum).
Gradient clipping at 1.0. All 10 epochs can be chosen as best.
CUDA: fp16 autocast + GradScaler; unscale before clipping. CPU and MPS: float32, no autocast.
Use one GPU only, even if more are visible.

## 6. Non-finite values
- Non-finite training loss: drop that window's gradients, skip the remaining batches of that window, do not call
  unscale, optimizer step, scaler update or scheduler step. Log it. A second one in the run: abort, non-zero exit.
- Without a scaler, a non-finite gradient norm means no optimizer or scheduler step. Count it; abort at 3.
- With a scaler, a skipped step (detect it by the scale dropping) with a finite loss is an overflow, not a loss
  event. Log it; abort after 20 consecutive skips. The scheduler steps only when the optimizer stepped.
- Non-finite validation logits: abort before scoring or saving.

## 7. Selection metric (on val_select)
Priority groups: Pneumothorax, Effusion, Consolidation, Cardiomegaly, Edema, Nodule/Mass, Atelectasis, Fracture.
Score = sigmoid of the raw fused logits (no temperature).
Nodule/Mass: score = max(sigmoid(Nodule), sigmoid(Mass)). A member counts only if its mask is 1. Positive if any
counted member is positive; negative only if both are counted and negative; otherwise the row is left out.
Other groups: rows where the class mask is 0 are left out.
All SIIM rows are left out of the selection metric.
AUROC: Mann-Whitney with average ranks for ties, own implementation.
`selection_score` = unweighted mean of the 8 group AUROCs. Best checkpoint = strictly higher score; a tie keeps the
earlier epoch.
Before loading the model, count each group in val_select AND val_calib (non-SIIM). If a group has no positives or
no negatives in either half, abort with INSUFFICIENT_DATA. If a group has fewer than 20 positive or 20 negative
patients, continue but mark it LOW_COUNT in every output.
Also report each epoch, but never use them for selection: AUROC with SIIM included; per source; a source-
stratified AUROC (pairs only within a source, pooled over sources); member AUROCs for Nodule and Mass.

## 8. Outputs and checkpoints
Every file is written to a temp file in the same folder, then renamed.
- `vision_core.pt`: best epoch, via `save_vision_core`. `vision_core_last.pt`: last epoch.
- `train_vision_core_log.jsonl`: every 10 optimizer steps (stage, epoch, step, loss, learning rates, grad norm,
  scale, seconds).
- `epoch_metrics.jsonl`: all metrics above, every epoch.
- `run_config.json`: arguments, seed, library versions, git commit and whether the tree had uncommitted changes,
  input and split hashes, and these limitations: CheXpert blank (unlabeled) values are trained as negatives;
  shared images between sources from NIH ChestX-ray14 (ChestX-Det, likely SIIM) are not checked beyond exact
  pixel matches; SIIM positives-only data can teach a source shortcut; the up-to-5% crop can remove lung apices or
  costophrenic angles.
- `go_no_go.json` (also written when the gate fails):
  - `auroc_gate`: threshold 0.85, value from val_select, status FAIL if below, otherwise
    "PROVISIONAL_SELECTION_SPLIT" (optimistic, because the same split chose the epoch). LOW_COUNT if any group is.
  - `sensitivity_gate`: threshold 0.72, status "PENDING_TASK4" (needs thresholds).
  - `overall`: FAIL if the AUROC gate fails, else PENDING. The trainer never writes PASS.
  - Per group: AUROC, positive and negative patient counts, patient-bootstrap 95% interval (1000 resamples, fixed
    seed), labeled as not counting selection optimism.
  - All epoch scores, selected epoch, SHA-256 of `vision_core.pt`, input and split hashes.
  - A note that Task 4 must re-score the frozen checkpoint once on val_calib, and that the gate can only pass if
    both halves meet it.
  An aborted or dry run never writes `go_no_go.json`.

## 9. Resume
At each epoch end, save `last_state.pt` atomically: model, optimizer, scheduler, scaler, stage, next epoch, step
counters, best score and epoch, non-finite counters, all random states, config and input hashes.
`--resume` continues from it into a non-empty output dir, and refuses if the config or any hash differs.
Without `--resume`, the output dir must be new or empty. An interrupted epoch is rerun from its start.

## 10. Dry run
`--dry-run-steps N`: N optimizer steps in Stage A and N in Stage B (with real Stage B steps), validation on at most
32 val_select rows. Report seconds per step for data loading and compute separately (skip the first 2 steps),
peak GPU memory allocated and reserved per stage, and a projected full-run time per stage including validation and
saving. Save the checkpoint as `vision_core_DRYRUN.pt` only. Mark the run as dry in `run_config.json`.

## 11. Tests (`tests/test_train_vision_core.py`, offline)
Use a tiny real `transformers.Dinov2Model` with at least 8 layers at image_size 518, dropout 0, synthetic 512 PNGs.
1. Split: deterministic, independent of row order, no patient in both halves.
2. Every check in section 1 fails loudly on a bad input and passes on a good one.
3. Train images are augmented and stay 518; val images are identical across calls; never flipped.
4. Masks use uncertain labels.
5. AUROC equals hand values, with ties; masked and SIIM rows are left out; Nodule/Mass rule in all cases.
6. Accumulation: with unequal mask sums (SIIM batch + PadChest batch) and a short last window, the gradients equal
   one combined batch.
7. Stage A: backbone weights unchanged and backbone in eval mode after validation. Stage B: only the last 6 blocks
   and final layernorm change; no weight decay on biases and norms; scheduler step count right after skipped steps.
8. Non-finite rules: loss abort, gradient-norm skip, overflow with `GradScaler("cpu")` (or the device-agnostic
   scaler on this torch version), validation abort.
9. Interrupted then resumed run equals an uninterrupted run on CPU.
10. End to end: all outputs written; `vision_core.pt` reloads with `load_vision_core`; best = highest score;
    val_calib images are never read by the dataset; go_no_go never says PASS; dry run writes no go_no_go.json.
11. INSUFFICIENT_DATA abort and LOW_COUNT marking.
Show at least test 6 failing on a naive average before the correct code exists.
If a value in this spec seems wrong, report it and stop. Do not weaken a test to make it pass.

## 12. Report (`.tmp/task03_review.txt`)
1. The failing output from before the fix, and why it failed.
2. Full unittest output (baseline: 67 ran, 66 passed, 1 skipped). No new skips.
3. `git status --short`, `git log --oneline -2`.
4. The full contents of the four new files.
5. Anything changed from this spec, and anything untested.
Do not commit or push.

## Later (not this task; record them in the report as known issues)
- The dataset builder should fail when ChestX-Det official labels don't load, instead of only printing.
- `load_excluded_patient_ids` crashes on multi-line JSONL.
- Image-level overlap between NIH-derived sources and the test set needs a provenance or near-duplicate check.
- Palette PNGs should be converted before caching.

Stop after showing your plan, and wait for approval before editing.
Last line check: when asked, repeat this exact code: TASK03-END-R7P2.
