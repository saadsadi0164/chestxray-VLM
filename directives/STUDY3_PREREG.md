# Study 3 pre-registration (written 2026-11-30, before any Study 3 model is trained)

Append-only. `DECISION_RULE.md`, `AMENDMENT_01.md` and `STUDY2_PREREG.md` are not edited.
**Study 3 is the final study of the backup.** If it does not reach `PASS_VALIDATION`, the backup is not shipped,
the locked test stays unscored by any backup model, and no further study is run.

## Status and disclosures
- Study 1: v3.1 failed the locked 300-study test; backup runs 1 and 2 failed validation -> SHIP_NEITHER.
- Study 2 (commit d971bad): ran cleanly (3+4 epochs, no deadline stop) and failed validation (source-stratified
  8-group AUROC 0.820 / 0.814 < 0.85; no feasible operating point) -> SHIP_NEITHER; locked test not run.
- Every validation failure so far: run 1 AUROC 0.793/0.740, run 2 0.754/0.762, Study 2 0.820/0.814; all
  NO_FEASIBLE_OPERATING_POINT.
- Amendment 01's "hard stop, no further tuning on validation" has now been overridden twice (Studies 2 and 3),
  each by the owner.
- **The Study 3 changes were chosen from Study 2's validation outputs** (validation probabilities, epoch curve,
  twin report), reviewed by three independent expert reviewers. Their conditions are folded in below.
- Information about the locked test that was read: source composition, normal counts, and the class counts of the
  175 deciding studies (used for the >= 5-case macro rule in Study 2 and for the deciding-finding list and the
  test-mix weights below). No model output on the locked test has ever been seen.
- v3.1 has been scored on these 175 studies (it failed).
- The validation gate was changed after a failure (see "Gate"). The locked-test targets are unchanged.
- Consequence: a Study 3 pass is weaker evidence than a pass on fresh test data; the final report says so.

## Owner decisions (2026-11-30)
1. Run Study 3 as the final study.
2. Gate = test-aligned out-of-fold estimates (below); the AUROC >= 0.85 gate and the 8-group sensitivity gate are
   computed and reported, not binding.
3. The CheXpert-only false-alarm rule is report-only.

## Deciding test (unchanged from Study 2)
The 175 locked-test studies not from ChestX-Det, verified against `directives/study2_deciding_ids.json` before
any model load. Same parser, report text only, same four targets: normal bias < 0.15; macro sensitivity >= 0.60
over the findings with >= 5 positive studies in the deciding set; false alarm < 0.25; compliance >= 0.95.
Backup passes all four -> SHIP_BACKUP; otherwise SHIP_NEITHER. The full 300 are reported, non-deciding.
`run_backup_test.py` accepts this file as the decision rule only together with the deciding-subset flags.

## Gate before the one-time test: `test_aligned_v1` (calibrate_vision_core.py)
Computed out-of-fold on val_calib (patient 2-fold cross-fitting, rule `study_max_z_crossfit_v1`, t grid
0.5..6.0 step 0.1), operating sources CheXpert, PadChest-GR, SIIM:
- False alarm, weighted to the deciding set's normal mix (CheXpert 26, PadChest-GR 37): <= 0.18.
- Normal bias, weighted to its abnormal mix (CheXpert 67, PadChest-GR 9, SIIM 36): <= 0.10.
- Macro sensitivity over the 10 deciding findings (Lung Opacity, Enlarged Cardiomediastinum, Pneumothorax, Edema,
  Support Devices, Cardiomegaly, Atelectasis, Effusion, Consolidation, Pneumonia), each needing >= 5 validation
  positives: >= 0.67.
- Data minimums: >= 100 CheXpert and >= 50 PadChest-GR normals; >= 100 CheXpert, >= 10 PadChest-GR and >= 10
  SIIM abnormal studies. Otherwise the gate fails.
- Margins give about a 90% chance per target that a model at the limit meets the locked-test target (biostatistics
  review: FA 0.18 on 63 normals -> P(< 0.25) = 0.91; NB 0.10 on 112 abnormals -> P(< 0.15) = 0.95; macro test SD
  about 0.05).
- Chosen t = feasible t with the highest 10-finding macro (ties -> larger t); thresholds refitted on all val_calib
  normals. `PASS_VALIDATION` iff such a t exists. Claude reviews it with the owner before `STAGE=test`.
- Reported, not binding: AUROC gate, 8-group sensitivity, pooled limits and bootstrap bounds, per-source false
  alarm (CheXpert, PadChest-GR), Wilson intervals.
- Replay on Study 2's outputs (for transparency): it would have failed (macro 0.60 at test-mix FA 0.19; only 78
  CheXpert normals).

## Decision classes (frozen rule)
Non-deciding finding classes with fewer than 10 positive operating val_calib studies are suppressed: they never
make a study abnormal and are never reported (threshold null, also at test time). Deciding findings are never
suppressed.

## Frozen development procedure (code at the commit named in the Kaggle cell)
Data
- As Study 2 (NIH ChestX-ray14 training-only, PadChest-GR cap 10,000, SIIM train with train-only negatives,
  ChestX-Det not used, class balancing as before) except:
- CheXpert cap 50,000 frontal studies (was 25,000).
- U-Ones (Atelectasis, Edema) are positives in training and masked as uncertain in validation; a validation study
  whose only positives were U-Ones is dropped.
- Fresh validation: CheXpert patients numbered above 8,024 were never used by Study 2 (it streamed patients
  1-8,024). They form their own split family (validation ratio 0.15); their validation studies are the CheXpert
  part of val_calib (calibration and gate). Earlier CheXpert validation patients only steer epoch selection
  (val_select). PadChest-GR and SIIM validation patients come from the same seeded patient split as before; with
  more CheXpert records the draw differs from Study 2, so their validation mixes patients that Study 2 used for
  validation and for training (no fresh data exists for these sources). Their val_select / val_calib halves use
  the unchanged patient hash.
- NIH twin exclusion is source-aware: every match within pHash distance 6 to a locked-test image is reported; a
  matched NIH patient is excluded if the test image is SIIM (<= 6) or ChestX-Det (<= 2, the true-twin band; not
  deciding); matches to CheXpert or PadChest-GR test images are cross-hospital look-alikes and do not exclude a
  patient before sampling. pHash distances are always even (32 set bits). The post-build duplicate check (<= 6;
  NIH flagged images remove the whole patient) and the SIIM-validation twin removal are unchanged, so any sampled
  image within distance 6 of any locked-test image is still removed; the source-aware rule only changes which NIH
  patients the sampler may draw from.
Training: Stage A 2 epochs (heads), Stage B 4 epochs (last 6 blocks), top backbone LR 2e-5 with layer-wise decay
0.75, heads 3e-4, EMA of weights 0.999 with the standard warm-up min(0.999, (1+n)/(10+n)) (EMA weights are
validated and saved), mild non-flip augmentation
(rotation +-5 deg, scale 0.9-1.1, translation +-3%, light JPEG, brightness/contrast; no downscale-and-back),
ASL gamma_neg 2, source-stratified epoch selection, seed 42. Per-epoch val_select logits and the last epoch's
weights are kept. Run deadline 11.5 h after setup (Study 2 rules); at least 5 GB must be free after the data build and before
training.

## Restarts
One run. A restart is allowed only for an infrastructure failure before any calibration result exists, with
identical code; earlier logs are kept and reported.

## Expectation stated in advance
Reviewers estimated about 8% chance of passing the old gates; with this gate, the chance the locked test passes
is uncertain, roughly 20-35%, limited by Enlarged Cardiomediastinum and Lung Opacity (noisy auto-labels in
training, radiologist labels in the test).
