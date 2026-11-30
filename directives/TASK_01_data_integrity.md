# TASK 01: data integrity (do only this)
Context: read `directives/AUDIT.md` items A6, A9, A10, B3. Follow `AGENTS.md`.
Do not create any vision-core model code in this task. Do not touch the running v3.1 job.

1. CheXpert uncertain labels. In `load_chexpert_hf`, record `uncertain_labels` (canonical names of columns
   with value 1, excluding any class also positive in that record). Carry the field through
   `format_vlm_chat_sample` into train/val JSONL. In `RulebookCXRDataset.__getitem__` and
   `compute_aux_pos_weights`, set the aux mask to 0 for those classes. Keep `_source_to_aux_mask(source)`
   backward compatible. Records without the field behave as before.
2. Vision cache mode. Add an opt-in builder flag (default off, current output unchanged) that caches each
   training image losslessly with aspect ratio kept, no contrast normalization, no padding, long side 518
   (reuse the logic of `_save_raw_aspect_512` with max_dim=518; keep 16-bit input intact).
   It must not change which records are selected or the train/val split.
3. Locked-set check. New module `execution/verify_locked_testset.py`: write and verify SHA-256 of the manifest,
   the patient-ID file and each test image. Missing or mismatched -> non-zero exit. It never rebuilds anything.
   Writing hashes must refuse to overwrite an existing hash file.
4. Duplicate check. In the same module, compare test images with train/val images by exact pixel hash and a
   perceptual hash, both computed after the same normalization. Report matches; delete nothing.
   Document the perceptual threshold and that near-duplicate detection is not proof of patient separation.

Required tests (new file `tests/test_data_integrity.py`, offline):
- positive Edema + uncertain Atelectasis -> Atelectasis mask 0, Edema mask 1 (must fail before the fix)
- flag off -> cache output unchanged; flag on -> non-square 16-bit PNG keeps aspect and bit depth
- same records and split with the flag on and off
- on one non-square image, the training-cache path and test-cache path give matching model-size pixels
  (state any tolerance and why)
- hash verification fails on a changed byte and on a missing file
- duplicate check finds a planted copy

Stop after showing the plan, and wait for my approval before editing.
Last line check: when asked, repeat this exact code: TASK01-END-7Q4.
