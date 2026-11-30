# TASK 02: vision model and loss (do only this)

Base: commit `7452a5d` on `feat/data-integrity`. Follow `AGENTS.md`. Context: `directives/AUDIT.md` items C1-C5, C7, A10.
This file is the spec for Task 02. Where it differs from AUDIT.md or an older prompt, this file wins.
(AUDIT.md A10 says 518 for the cache size. That is superseded: the cache is 512, the model input is 518.)

Research and education only. Not a medical device, not a diagnosis.

## Out of scope
No trainer, optimizer, schedule, metrics, calibration, thresholds, evaluation, Kaggle script, SOP or PROGRESS.md change.
No training. Do not change `inference.py`, `analyze_xray.py`, `app.py` or any existing test.
Do not edit `train_rulebook_vlm.py` or `ensemble_cad.py`; import from them.

## Files
- new `execution/vision_core.py`
- new `execution/vision_loss.py`
- new `tests/test_vision_core.py`
- `execution/preprocess.py`: only the resize refactor in section 1

If another file must change, stop and ask.

## 1. Preprocessing: one path for training and inference
Training and locked test images are first cached at long side 512 (`save_lossless_aspect_image`, max_dim=512),
then normalized at 518. A raw image sent straight to 518 does NOT give the same pixels
(measured on the repo sample film: mean difference 1.13/255, p99 4). So inference must do the 512 step too.

- Move the resize math of `save_lossless_aspect_image` into an in-memory function in `preprocess.py`, used by both.
  The saved files must stay pixel- and bit-depth identical to the current behavior. Keep its signature.
  It resizes smaller images up as well; keep that. On an image already at long side 512 it changes nothing.
- In `vision_core.py`:
  - `preprocess_to_rgb_image(image_or_path, image_size=518) -> PIL.Image`:
    512 step, then `normalize_cxr_to_rgb(..., image_size)`. (Task 3 augments this PIL image.)
  - `rgb_image_to_tensor(img) -> Tensor`: float32 [3,H,W], /255, then (x-0.5307)/0.2583.
  - `preprocess_for_vision_core(image_or_path, image_size=518)`: the two above, in order.
  - `get_letterbox_meta(image_or_path) -> dict`: width and height AFTER the 512 step.
- Accept PIL images and paths. For DICOM paths, use the repo's existing DICOM loader, then resize the float32
  array without rounding it to integers. DICOM inputs were not part of the training cache; say so in the docstring.
- Constants: mean 0.5307, std 0.2583 on all three channels. The letterbox differs from the model card
  (shortest side 518). Document that this is deliberate.

## 2. `RadDinoVisionCore(nn.Module)`
- `AUX_CLASSES` comes from `execution/train_rulebook_vlm.py` (26 classes). No copied class list.
- Constructor accepts an injected backbone. Without one, load `microsoft/rad-dino` at a pinned revision.
  The model page showed latest commit `110cbc18d5133582e320b43d53bf5c44e410c936`. Verify this.
- Verify `config.json` and `preprocessor_config.json` from that revision by reading only those two small files.
  Report model_type, hidden_size, patch_size, image_size, register token count (if any), mean and std.
  Do not download weights. If you cannot read the files, say so; do not fill values from memory.
- Tokens: grid_h/grid_w from the input size and `backbone.config.patch_size`.
  CLS = hidden[:, 0]; patches = the LAST grid_h*grid_w tokens (works with or without register tokens).
  Fail loudly if H or W is not divisible by patch_size or the sequence is too short.
- Global head: concat(CLS, patch mean, patch max) -> LayerNorm(3H) -> Dropout(0.2) -> Linear(3H, 26).
- Spatial head: patches reshaped to [B,H,grid_h,grid_w] -> Conv2d(H, 26, 1).
- `spatial_logits = logsumexp(spatial_maps.flatten(2), -1) - log(num_patches)`.
- `logits = 0.7*global_logits + 0.3*spatial_logits`.
- `forward_components(pixel_values)` returns a dict: logits, global_logits, spatial_logits, spatial_maps.
  `forward()` calls it and returns `(logits, spatial_maps)`.
- `set_training_stage(stage, unfreeze_blocks=6)`:
  "A": every backbone parameter frozen, both heads trainable.
  "B": only the last k of `backbone.encoder.layer` plus `backbone.layernorm` unfrozen, both heads trainable.
  Switching B -> A refreezes. Raise if the stage is invalid, k is outside 1..number of blocks, or the
  expected modules are missing. It must never silently unfreeze nothing.

## 3. Localization: `localize_spatial_map(spatial_map_2d, label, letterbox_meta=None, image_size=518) -> str`
Input is one class's map of LOGITS. Reuse `localize_from_cam_grid` from `execution/ensemble_cad.py`
(not analyze_xray.py) and return its strings unchanged.
Do NOT pass it logits or plain sigmoid values: it clips negatives to zero, and a flat sigmoid map returned
"Bilateral mid lung zone" in a check, a location with no evidence behind it. Use this order:
1. sigmoid
2. bilinear upsample to image_size
3. if letterbox_meta is given, crop away the padding (same integer padding rule as `normalize_cxr_to_rgb`,
   scaled to image_size)
4. bilinear resize to a square grid of the map's original size (the helper assumes a square grid)
5. evidence = clip(x - median(x), 0, none)
6. call the helper

Raise for "Normal" and for unknown labels.
Docstring limits: the helper returns a fixed string for Cardiomegaly, Enlarged Cardiomediastinum, Hernia,
Edema and Emphysema whatever the map shows, so that text is not evidence of localization. A non-flat noisy
map still yields a zone. Localization accuracy is not validated.

## 4. Checkpoints (offline)
- `save_vision_core(model, path, temperatures=None, thresholds_path=None)` stores: state_dict, backbone
  config as a plain dict, backbone_id, backbone_revision, image_size, patch_size, classes, norm_mean,
  norm_std, temperatures, thresholds_path, format version, and the research-only notice.
- `load_vision_core(path, device=None)` builds the backbone from the SAVED config (no `from_pretrained`,
  no network), loads with `torch.load(..., weights_only=True)` and a strict state dict, converts to float32,
  sets eval mode, and returns the model and metadata. Raise if classes, normalization or format version
  do not match the code.

## 5. `execution/vision_loss.py`: `SourceMaskedAsymmetricLoss`
Arguments: gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-8. Inputs: logits, targets, mask, all [B,26].
- Compute in float32: autocast disabled for the input's device type AND logits/targets/mask cast with `.float()`.
- p = sigmoid(x); p_neg = clamp(p - clip, min=0)
- loss = -[ y*(1-p)^gamma_pos*log(max(p,eps)) + (1-y)*p_neg^gamma_neg*log(max(1-p_neg,eps)) ]
- result = sum(loss*mask) / max(sum(mask), 1)
- Keep gradients through the focal weights (no detach).
- `combined_vision_loss(components, targets, mask, criterion)` = 0.7*ASL(global_logits) + 0.3*ASL(spatial_logits).
  The fused logits are not supervised separately.
- The mask is an input. Task 3 will build it with `_sample_to_aux_mask` (Task 01), not `_source_to_aux_mask` alone.

## 6. Tests (`tests/test_vision_core.py`, offline, no weight download, no network)
Use a tiny real `transformers.Dinov2Model` (small `Dinov2Config`, image_size=518, patch_size=14, 8 blocks),
not a hand-written fake, so module names are real. Add a small stub only for the register-token case.
1. Preprocessing: on a non-square 16-bit PNG, `preprocess_for_vision_core(raw)` equals
   `preprocess_for_vision_core(cached_512_file)` exactly. Shape [3,518,518], float32, aspect kept in the padding.
   Include a check of the normalization numbers. Existing Task 01 cache tests still pass unchanged.
2. Forward and backward at 518: shapes [B,26] and [B,26,37,37]; fusion formula checked from the components;
   `forward` matches `forward_components`; with 1+4+1369 tokens the last 1369 are the ones used
   (assert on values, not only shapes).
3. Stages: A freezes 100% of backbone params; B unfreezes exactly the last k blocks + layernorm;
   embeddings stay frozen; B -> A refreezes; bad inputs raise.
4. Loss matches an independent hand calculation on a few elements; masked classes get exactly zero gradient
   on logits (ChestX-Det Edema; every non-Pneumothorax class on SIIM; an uncertain CheXpert class through
   `_sample_to_aux_mask`); masked rows of the final Linear and Conv2d get exactly zero gradient;
   an all-zero mask gives a finite zero; extreme logits give finite values and gradients.
5. fp32: under CPU autocast, and with float16 input logits, the output is float32 and finite. This always runs.
   Do NOT add a CUDA-only or skipped test. The CUDA check goes into the Kaggle smoke step in Task 5.
6. Localization, using a 3x3 hotspot (logit 4 on a -6 background, center given as row,col on 37x37):
   (8,8) Pneumothorax -> "Right apical pleural space"
   (29,28) Effusion -> "Left costophrenic angle and lower pleural space"
   (24,18) Cardiomegaly -> "Central mediastinum and cardiac silhouette" (label-based, see section 3)
   (15,8) Pneumothorax with a 512x256 image: with meta -> "Right apical pleural space";
   without meta -> "Right apicolateral pleural space"
   a flat map -> "Bilateral lung parenchyma and thoracic cavity"
   shifting all logits by -8 keeps the apical result.
7. Save/load round trip with `socket.socket.connect` patched to raise: identical outputs, float32 even if
   the saved model was float16, eval mode, metadata intact; changed class list raises.
8. `torch.jit.trace` of `forward` reproduces outputs on a second input of the same size.
   This is NOT proof of Core ML export; do not claim it.

Show that a test fails for the right reason before the code exists where that is meaningful
(for localization: show the no-padding-removal version failing the 512x256 case).
If an expected value here does not match what correct code produces, report it and stop. Do not change the
expected string to make a test pass.

## 7. Report (write to `.tmp/task02_review.txt`)
1. What you verified from the two config files, or that you could not.
2. Versions of torch and transformers on this machine.
3. Full unittest output (baseline before this task: 57 ran, 56 passed, 1 skipped). No new skips.
4. `git status --short`, `git log --oneline -2`, `git diff --stat`.
5. The full `git diff` of preprocess.py and the full contents of the three new files.
6. Anything you changed from this spec, and anything untested.
Do not commit or push.

Stop after showing your plan, and wait for approval before editing.
Last line check: when asked, repeat this exact code: TASK02-END-M4K9.
