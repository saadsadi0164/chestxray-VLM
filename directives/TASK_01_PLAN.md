# Implementation Plan — TASK 01: Data Integrity (Revised)

> Research and education only: "not a medical device, not a diagnosis".  
> Branch: `feat/data-integrity` only. Leave `.tmp/reports/` completely untouched (do not run `--write`, do not create/edit/delete any file under `.tmp/reports/`, and never run [`execution/build_heldout_test_set.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/build_heldout_test_set.py) or `build_manifest`). Do not create any vision-core model code, do not touch the running v3.1 job, do not change existing tests or add skips, and do not commit or push after implementation.

---

## Preconditions & TDD Order (`AGENTS.md`)

1. Before editing any code, run and show `git rev-parse --show-toplevel`, `git branch --show-current`, and `git log -1 --oneline` (confirming `feat/data-integrity`).
2. **TDD First (Bug A9):** Create [`tests/test_data_integrity.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/tests/test_data_integrity.py) starting with `test_chexpert_uncertain_labels_masked_offline` using an offline `FakeProcessor` (zero HF downloads, zero skips), testing `load_chexpert_hf` -> `format_vlm_chat_sample` -> `RulebookCXRDataset` directly on existing symbols so it fails on unmodified code because the `Atelectasis` mask is `1.0` (`AssertionError`), **not** due to `ImportError` or a missing helper. Show that failure output before editing production code.
3. Apply Changes 1–4 below, add the remaining offline tests to `tests/test_data_integrity.py`, verify the failing test passes, and run `./.venv/bin/python -m unittest discover -s tests -v`.
4. Finish by showing the full test command + complete output (ran / passed / failed / skipped with reasons), `git diff --stat`, and `git status --short` (no commit or push).

---

## Planned File & Function Changes

### 1. CheXpert Uncertain Labels (`A9`)

- **[`execution/build_rulebook_dataset.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/build_rulebook_dataset.py) — `load_chexpert_hf`**:
  - Record canonical names of `chex_cols` with value `1` (`uncertain`) into `uncertain_set`, compute `pos_labels = {f["label"] for f in findings}`, and attach `"uncertain_labels": sorted(uncertain_set - pos_labels)` on each kept CheXpert record.
- **[`execution/build_rulebook_dataset.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/build_rulebook_dataset.py) — `format_vlm_chat_sample`**:
  - If `"uncertain_labels"` is present in `record`, carry `"uncertain_labels"` into `sample_out` excluding any class present in `sample_out["labels"]`. Records without `"uncertain_labels"` retain exact existing keys and behavior (`split_records_by_group`, `balance_records_against_normal_bias`, `_copy_with_variant`, and `_emit_three_mode_samples` preserve record dicts).
- **[`execution/train_rulebook_vlm.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/train_rulebook_vlm.py) — `_source_to_aux_mask`, `_sample_to_aux_mask` (new helper), `RulebookCXRDataset.compute_aux_pos_weights`, `RulebookCXRDataset.__getitem__`**:
  - Keep `_source_to_aux_mask(source: str | None) -> torch.Tensor` completely backward compatible.
  - Add `_sample_to_aux_mask(source, uncertain_labels=None, positive_labels=None) -> torch.Tensor` which starts from `_source_to_aux_mask(source)` and zeroes out entries in `uncertain_labels` unless present in `positive_labels`.
  - Use `_sample_to_aux_mask` in both `RulebookCXRDataset.compute_aux_pos_weights` and `RulebookCXRDataset.__getitem__` (`batch["aux_mask"]`). Records lacking `"uncertain_labels"` produce identical masks to before.

---

### 2. Opt-In Vision Cache Mode (`A10`, `max_dim=512`)

- **[`execution/preprocess.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/preprocess.py) — `save_lossless_aspect_image(pil_img, out_path, max_dim=512)` (new shared helper)**:
  - Reuses the exact proportional scaling and lossless PNG encoding logic of `_save_raw_aspect_512` (in [`execution/build_heldout_test_set.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/build_heldout_test_set.py)) with `max_dim=512` so train-cache and locked test-cache output match identically, without importing `build_heldout_test_set` (avoiding circular imports) and without editing `build_heldout_test_set.py`:
    - Aspect ratio preserved (`scale = min(max_dim / max(w, 1), max_dim / max(h, 1))`, bilinear resize if `(new_w, new_h) != (w, h)`, including scaling up inputs smaller than `512`).
    - No 1st–99th percentile contrast normalization, no square padding, lossless PNG output.
    - 16-bit inputs (`np.uint16` / `I;16` / `I;16L` / `I;16B` / `I` / `F`) resized cleanly via `mode="F"` and clipped/rounded to `uint16` PNG (kept intact).
- **[`execution/build_rulebook_dataset.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/build_rulebook_dataset.py) — `_save_resized_image`, `load_chestx_det_hf`, `load_chexpert_hf`, `load_padchest_gr_hf`, `load_siim_pneumo_hf`, `main`**:
  - Add `--vision-cache` CLI flag (`action="store_true"`, default `False`) and `vision_cache: bool = False` on the HF loaders.
  - When `vision_cache=False` (default): behavior is unchanged (`_save_resized_image` writes `512x512` JPEG q95 after `normalize_cxr_to_rgb`).
  - When `vision_cache=True`: writes `.png` (`out_path.with_suffix(".png")`) via `save_lossless_aspect_image(..., max_dim=512)` so it never collides with stale `.jpg` cache files. Record filtering, grouping, `findings`, and `split_records_by_group` remain independent of image cache format.

---

### 3. Portable Locked-Set SHA-256 Verification (`execution/verify_locked_testset.py`, `A6`)

- **[`execution/verify_locked_testset.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/verify_locked_testset.py) (new module)**:
  - Never rebuilds anything, never rewrites the manifest, and refuses to overwrite an existing hash file (`open(hash_file, "x")` / `FileExistsError` -> non-zero exit).
  - **Portable filename-keyed image hashing**:
    - Keys `images` strictly by file name (`Path(row["image_path"]).name`), rejecting duplicate file names across manifest rows.
    - Resolves image files from `--images-dir` (default: `manifest_path.parent / "test_images"`).
  - **Dual manifest hashes**:
    - `manifest_sha256`: raw byte SHA-256 of `manifest_path`.
    - `manifest_path_independent_sha256`: SHA-256 computed in memory by stripping only the folder prefix of each row's `image_path` to its basename (`Path(row["image_path"]).name`), serialized deterministically without rewriting the manifest, allowing Mac and Kaggle copies to be compared.
  - `write_locked_hashes(manifest_path, patient_ids_path, hash_file_path, images_dir=None)`: writes `manifest_sha256`, `manifest_path_independent_sha256`, `patient_ids_sha256`, and `{filename: sha256}` (fails if `hash_file_path` already exists or any image is missing/duplicated).
  - `verify_locked_hashes(manifest_path, patient_ids_path, hash_file_path, images_dir=None) -> tuple[bool, list[str], dict[str, str]]`:
    - Fails non-zero on missing hash file, missing/changed `manifest_path` or `patient_ids_path`, duplicate image filenames, missing images, SHA-256 mismatches, or any extra file in `images_dir` not listed in the manifest/hash record.
    - Succeeds cleanly when the whole folder (`manifest`, `patient_ids`, `test_images/`, hash file) is copied to a new location.

---

### 4. Strict Normalized Duplicate Check (`execution/verify_locked_testset.py`, `B3`)

- **[`execution/verify_locked_testset.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/execution/verify_locked_testset.py) — `compute_normalized_image_hashes`, `find_cross_split_duplicates`, `main`**:
  - Resolves test images via `images_dir / Path(row["image_path"]).name` and train/val images from the supplied `--compare-jsonl` files (`train.jsonl`, `val.jsonl`).
  - **Strict fail-closed input checks (never skip silently):** If the test manifest or any train/val JSONL file is missing or empty, or if any listed train, val, or test image is missing or unreadable/corrupt, exit non-zero cleanly (`FileNotFoundError` / `ValueError`).
  - Normalizes every image through the exact same `normalize_cxr_to_rgb(path, image_size=norm_size)` path (`uint8` grayscale channel `[norm_size, norm_size]`), then computes:
    1. **Exact pixel hash**: `hashlib.sha256(norm_u8.tobytes()).hexdigest()`.
    2. **Configurable perceptual hash (`--phash-threshold`, default `6`)**: 64-bit DCT-II pHash (`32x32` float32 -> top-left `8x8` thresholded against the median of the `63` non-DC coefficients), compared by Hamming distance (`<= threshold`).
  - **Output & caveats**:
    - Reports exact matches and perceptual matches (explicitly labeled **`"candidates for manual review"`** with each pair's Hamming `distance`). Deletes nothing.
    - Explicitly documents in code, CLI output, and JSON report that `--phash-threshold` (default `6`) is **unvalidated on real chest X-rays** (making no claim that it limits false matches between real chest X-rays), and that **near-duplicate image detection is not proof of patient separation**.

---

### 5. Offline Verification Suite ([`tests/test_data_integrity.py`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/tests/test_data_integrity.py))

All tests run 100% offline in temporary directories without touching `.tmp/reports/` or skipping any case:

1. **CheXpert uncertain labels (TDD first, `FakeProcessor` offline):** `Edema=3, Atelectasis=1` via `load_chexpert_hf` -> `format_vlm_chat_sample` -> `RulebookCXRDataset` asserts `Atelectasis` mask is `0.0`, `Edema` mask is `1.0`, positive weights reflect the masked `Atelectasis` exclusion, and records without `uncertain_labels` keep prior `_source_to_aux_mask` behavior. (Verified failing on unmodified code with `Atelectasis == 1.0` before fixing.)
2. **Vision cache off vs on + parity with `_save_raw_aspect_512` (zero tolerance):**
   - Flag off writes unchanged `512x512` 8-bit JPEG; flag on writes lossless `max_dim=512` PNG keeping aspect and 16-bit depth (`np.uint16`).
   - Imports `_save_raw_aspect_512` from `execution.build_heldout_test_set` (never runs script or `build_manifest`) and tests a non-square 8-bit image, a non-square 16-bit image, and an image smaller than `512`: asserts `save_lossless_aspect_image(..., max_dim=512)` and `_save_raw_aspect_512` produce **exactly equal** decoded pixels (`np.array_equal`), dtype, shape, and **exact equal** `normalize_cxr_to_rgb(..., image_size=518)` output (zero tolerance).
3. **Record & split invariance:** Identical selected records (`patient_id`, `group_id`, `findings`, order) and `split_records_by_group` split when `vision_cache=False` vs `vision_cache=True`.
4. **Portable SHA-256 locked-set verification:** In temp dirs, `--write` creates hash file, second `--write` refuses overwrite cleanly (non-zero exit), `--verify` passes, **copying the whole folder elsewhere (`manifest`, `patient_ids`, `test_images/`, hash file) still verifies**, path-independent manifest hash matches even if `image_path` folder prefixes differ while raw manifest hash differs, duplicate filenames fail, and missing / changed-byte / extra image files each fail non-zero.
5. **Duplicate check & strict input errors:** Planted exact copy and re-encoded/resized copy are detected and reported as `"candidates for manual review"` with distance (zero deletions); two clearly different synthetic images do not match at default threshold (explicitly noted as **not** validating the threshold on real X-rays); and missing/unreadable image or empty JSONL exits non-zero.

---

## Out-of-Scope Issues Noticed (Left Unfixed)

- `"Pleural Other"` in `load_chexpert_hf` (`execution/build_rulebook_dataset.py`) maps to `None` in `canonicalize_label`.
- `_collect_chexpert_val` (`execution/build_heldout_test_set.py`) shares `has_uncertain` handling without `uncertain_labels` (untouched per Hard Rule 3 and Task 01 scope).
- Remaining [`directives/AUDIT.md`](file:///Users/saadsadi/Desktop/chest%20x-ray%20VLM/directives/AUDIT.md) items (`A1–A5`, `A7–A8`, `B1–B2`, `C1–C10`, `D`) belong to later tasks.
