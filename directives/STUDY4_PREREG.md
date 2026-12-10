# Study 4 pre-registration: parent-finding rules (written 2026-11-30, before any Study 4 data or training)

Runs only if Study 3 ends without SHIP_BACKUP (its validation gate FAILs, or its one-time test returns
SHIP_NEITHER). Everything in `STUDY3_PREREG.md` and `STUDY3_AMENDMENT_A.md` still applies except the three
rules below. Select it with `STUDY=4` in `scripts/run_kaggle_backup.sh` (default stays `STUDY=3`).

## Disclosures
- Written while Study 3 is running; no Study 3 output had been seen.
- No new data. CheXthought, PhysioNet data, Ark+ and MedImageInsight weights are not used (owner decision;
  Ark+ also chose its checkpoint on the CheXpert validation set, which is part of our locked test).
- The parent pattern (rules 1-2) was noticed in public CheXpert label files. Those files include the CheXpert
  validation labels, i.e. the locked test's CheXpert part; Claude saw their label structure (not our test
  outputs). The same pattern holds 100%/100% in the independent CheXpert **test** set (500 patients, not in our
  locked test), and parent-child label structure for CheXpert is published (Pham et al., arXiv 1911.06475).
  Rules 1-2 are justified by that independent evidence alone.
- If Study 3 ran the locked test, Study 4's test is a second look at the same 300 studies and is reported so.

## The rules
1. **Report parents** (rule `two_stage_f1_parent_v1`, `execution/report_parents.py`): when a report lists
   Cardiomegaly it also lists Enlarged Cardiomediastinum; when it lists Edema, Consolidation, Pneumonia or
   Atelectasis it also lists Lung Opacity. Applied identically in calibration (cross-fitting) and inference.
   It only adds findings to studies already reported abnormal, so false alarm and normal bias are unchanged.
2. **Parent label** (`--parent-ecm-from-cardiomegaly`): a Cardiomegaly label also sets Enlarged
   Cardiomediastinum in training and validation records (all sources; sources that do not annotate it keep it
   masked). An uncertain Cardiomegaly makes it uncertain, never positive. The locked test is not touched.
3. **More U-Ones**: CheXpert "uncertain" counts as positive in training (masked in validation, as in Study 3)
   for Cardiomegaly and Enlarged Cardiomediastinum, in addition to Atelectasis and Edema.

4. **Public radiologist-labelled data** (added 2026-11-30, still before any Study 4 data or training):
   - **RSNA Pneumonia Detection Challenge** labels (adjudicated by Society of Thoracic Radiology radiologists)
     applied to their original NIH images (RSNA's published RSNA->NIH mapping; the NIH images are already
     attached). "Lung Opacity" -> Lung Opacity + Pneumonia; "Normal" -> a radiologist-read normal study;
     "No Lung Opacity / Not Normal" is not used. Training only (`rsna=0` validation), one image per patient,
     up to 12,000 (all opacity cases first), NIH test-twin patients excluded; NIH images that now carry RSNA
     labels are dropped from the NIH source. Source `RSNA` supervises only Lung Opacity and Pneumonia (normals:
     every class).
   - **Full SIIM-ACR training set** (train-rle.csv) replaces the 2,400-image SIIM subset, stored at 256 px like
     the subset already used, Pneumothorax only; the locked test's SIIM ImageIds are excluded by id, and the
     existing image-twin checks run on everything. RSNA training patients twinned with SIIM validation images
     are removed like NIH ones.
   - Not added (and why): full PadChest (1 TB, BIMCV registration; PadChest-GR test patients would need
     exclusion) and CANDID-PTX (separate agreement) - possible later; Ark+/MedImageInsight/xrv weights (may have
     seen locked-test images with labels); CheXthought (owner decision).
   - Licences: RSNA allows research and commercial use with attribution; SIIM per its Kaggle competition rules.
   - Known limitation: SIIM images of the same NIH patient have different ImageIds, so SIIM train/validation is
     split by image, as in Studies 2-3.

5. **Data-quality filter** (`execution/quality_filter.py`, after the build and twin checks, before training):
   drops unreadable images; blank or washed-out images (grey-level std < 8, 1st-99th percentile range < 20, or
   > 60% of pixels at the extremes; 16-bit images are rescaled first); training images that appear twice with
   contradicting labels on a class both copies supervise (every copy) or twice with the same labels (one kept);
   and training images identical to a validation image. Validation only loses unreadable/blank images. The
   stage fails if more than 10% of images are dropped. Checked on the 300 locked-test images (no labels used):
   0 flagged.

6. **More radiologist-labelled sources + supplementary pneumonia check** (added 2026-11-30, before any Study 4
   data or training), training only (validation ratio 0), twin-checked like NIH:
   - **ChestX-Det official train split** (Deepwise JSON, 3,025 NIH radiographs, certified radiologists; 1,349
     consolidation, 249 atelectasis, 223 cardiomegaly, 1,185 effusion, 154 pneumothorax, 547 normal). Image
     labels from `syms`; the test split (part of the locked test) is never read. (Amendment 01 dropped the
     Hugging Face copy because its masks were misaligned; masks are not used here.)
   - **SIIM-FISABIO-RSNA COVID-19** study labels (radiologists): "Typical Appearance" -> Pneumonia + Lung Opacity;
     "Negative for Pneumonia" -> Pneumonia negative only; indeterminate/atypical unused; one image per study.
   - **Supplementary pneumonia check** (report-only, never decides): a fixed 10% of RSNA and FISABIO patients
     (hash of patient id, seed 42) is held out of training together with every other record of those patients;
     after the locked test, `execution/supplementary_eval.py` reports pneumonia and lung-opacity sensitivity,
     pneumonia on pneumonia-negative studies and false alarm on radiologist-read normals, with 95% intervals
     (about 1,000+ studies vs 5 locked-test pneumonia cases). The locked test and its targets do not change.
   - Not added: VinDr-CXR / VinBigData (its licence is the PhysioNet credentialed agreement; owner decision
     pending), full PadChest (no official Kaggle copy).

## Safeguards against findings that are not there
- The backup cannot write free text: a report lists only the 14 trained classes, and only when calibrated
  probabilities cross thresholds (no generative model, no invented wording).
- Normal X-rays: a study is called abnormal only if a class crosses its strict gate threshold (set from normal
  reference X-rays); false alarm is limited in validation (test-mix <= 0.18) and on the test (< 0.25).
- Abnormal X-rays: extra findings are listed only at each class's F1-optimal threshold (precision and recall
  weighted equally); parent findings (rule 1) are added only when their child is listed.
- Rules 4-6 add radiologist-read negatives (RSNA and ChestX-Det normals, FISABIO pneumonia-negatives) and rule 5
  removes contradictory duplicate labels, so the model sees more true "not there" examples.
- Reported, not deciding: listed-finding precision overall and per finding on validation (cross-fitted), the
  locked test's per-finding precision tp/(tp+fp) and specificity, and the supplementary false alarm on
  radiologist-read normal X-rays. The app labels each reported finding's confidence (high = crosses its own gate
  threshold; moderate = listing threshold only; implied = parent of a reported child).
- Considered and not adopted: a hard per-finding precision floor. Simulated on Study 2 outputs, a floor of 0.25
  raised listed-finding precision from 0.48 to 0.56 but cut the 10-finding macro from 0.711 to 0.637 and the
  estimated pass probability from 0.78 to 0.64 (most of the "false" listings it removed were enlarged
  cardiomediastinum, whose validation labels under-count it compared with radiologists).
- Owner decision (2026-11-30): keep the F1 balance without a hard precision floor; precision is reported and
  reviewed, not deciding.

Kaggle inputs: ChestX-Det = `mathurinache/chestxdetdataset` (CC BY-NC-SA 4.0); FISABIO labels = competition
`siim-covid19-detection`, images = `xhlulu/siim-covid19-resized-to-512px-png`; SIIM = `jesperdramsch/siim-acr-pneumothorax-segmentation-data` (rehosted with SIIM/ACR
permission; `train-rle.csv` + DICOM); RSNA = competition `rsna-pneumonia-detection-challenge`; RSNA->NIH
mapping JSON from RSNA's challenge page (not on Kaggle); NIH = `nih-chest-xrays/data` (already used).

Unchanged: data sources and caps (except rule 4), RAD-DINO backbone and training recipe, two-stage F1 listing, the
`test_aligned_v1` gate and its limits, deciding findings, data minimums, the 175-study deciding set and the four
test targets (normal bias < 0.15, macro sensitivity >= 0.60 over findings with >= 5 cases, false alarm < 0.25,
compliance >= 0.95). Pass all four -> SHIP_BACKUP, else SHIP_NEITHER.

## Calibration patients
The CheXpert calibration/gate slice must be patients never used for validation by Study 2 or Study 3:
`CHEXPERT_FRESH_AFTER_PATIENT` is set to the highest CheXpert patient number in Study 3's data log before
Study 4's data stage, and that value is recorded here (append-only) before the run.

Recorded 2026-12-01 from Study 3's data (before any Study 4 data): the highest CheXpert patient Study 3 used is
15810, so `CHEXPERT_FRESH_AFTER_PATIENT=15810`, and the CheXpert stream is raised from 50,000 to 75,000 studies
so that fresh patients exist (`STUDY=4` sets both; the runner hard-codes them).

## Study 3 outcome that Study 4 starts from (2026-12-01)
Study 3 FAILED validation; the locked test was not run (SHIP_NEITHER). Single-threshold: at t = 2.4 false alarm
0.163 and normal bias 0.087 met their limits, macro 0.504 did not (>= 0.67). Amendment A two-stage (official
deciding re-calibration): macro 0.587 at t = 2.4, still FAIL. Replaying Study 4 rules 1-2 on Study 3's saved
validation probabilities (development data): macro 0.611 (rule 1), 0.638 (rule 2), 0.654 (rules 1+2) at the same
false alarm / normal bias. Weakest findings at t = 2.4: Pneumonia 0.11, Consolidation 0.40, Atelectasis 0.60,
Pneumothorax 0.63 - the targets of rules 3-6.

2026-12-02: the first Study 4 data run (CPU, commit 4d8f513) stopped at the train/validation split before
writing any dataset: NIH patients with both NIH and RSNA images were refused as "spanning several sources".
Fix (20985aa): such patients are allowed when every source involved is training-only, and stay wholly in
training. No data, labels, model or result was produced or seen; the data stage is re-run from scratch.

2026-12-02 independent review (second AI, read-only) - adopted without changing any Study 4 rule:
runner works on older bash; Study 4 label files are checked before streaming; a flagged RSNA image removes the
whole NIH patient (as for NIH); unreferenced cached images are deleted after the quality filter (disk);
the supplementary set gets the unreadable/blank checks and its evaluation skips (and counts) unreadable images;
SIIM rows with an empty mask code are negatives and DICOM is preferred over same-named PNGs; ChestX-Det loading
fails loudly if no image matches. Known limitations, disclosed rather than changed: ChestX-Det images are NIH
radiographs renumbered without NIH patient ids, so patient-level exclusion cannot reach them (image-level
duplicate and twin checks still apply); the normal-ratio balancing keeps far fewer than the ~6,000 RSNA normals
quoted in rule 4 (the build log reports the actual count); ChestX-Det normals only negate ChestX-Det's own classes.

## Order of stages
data (STUDY=4) -> train -> calibrate -> recalibrate (rule 1) -> Claude reviews `vision_calib_2s` with the owner
-> test once, only if `PASS_VALIDATION`. `vision_calib_2s/go_no_go_calibrated.json` decides.

## Simulation (development data only: Study 2's val_calib probabilities, 2-fold cross-fit, t = 2.4)
| Variant | 10-finding macro | ECM sens. | LO sens. | FA CheXpert / PadChest |
|---|---|---|---|---|
| Study 2 two-stage (auto labels) | 0.636 | 0.12 | 0.87 | 0.333 / 0.092 |
| + rule 1 | 0.645 | 0.15 | 0.94 | unchanged |
| labels with rule 2 (test convention) | 0.696 | 0.73 | 0.87 | unchanged |
| labels with rule 2 + rule 1 | 0.711 | 0.82 | 0.93 | unchanged |
| rule 2 as a score (max of heart/ECM) instead of labels | 0.666-0.673 | 0.43 | | unchanged (rejected) |

Rule 3 changes training only and cannot be replayed; it moves label rates towards radiologist rates
(CheXpert train vs independent CheXpert test: Cardiomegaly 12% -> 16% vs 30%; ECM with rule 2 5% -> 25% vs
49%). Monte Carlo of the locked test (175 studies, test sampling noise plus logit-SD 0.4 transfer uncertainty,
Study 2 false-alarm rates): pass probability 0.37 (Study 2 two-stage, weak findings 15% worse on the test),
0.58 with rules 1-2 (range 0.44-0.68 for 30% worse to no shift). False alarm (< 0.25 with probability ~0.76)
is now the main risk. These are estimates, not results. Rule 4 changes training data only and is not in these numbers: it targets
Pneumothorax (about 4x the SIIM examples), Lung Opacity, Consolidation and Pneumonia (about 6,000
radiologist-read opacity cases) and false alarms (about 6,000 radiologist-read normals).


## Outcome (recorded 2026-12-07; append-only)
Study 4 FAILED validation; the locked test was NOT run (SHIP_NEITHER). Data commit 6e07274 (session 1, CPU),
training/calibration commit bee7bd4 (session 2, 2x T4, 469 min, best epoch 5). Validation AUROC 0.823 select /
0.826 calib (Study 3: 0.836 / 0.818).
- Single threshold (report-only): no t meets all limits.
- Deciding two-stage + parent rule (`vision_calib_2s`): FAIL, no feasible t. Replayed from the saved
  probabilities: the first t meeting false alarm <= 0.18 is t = 2.5 (FA 0.157, NB 0.084), where the 10-finding
  macro is 0.634 vs the required 0.67 (Study 3 with the same rule: 0.605).
- Per finding at t = 2.5 (Study 3 in brackets): Lung Opacity 0.86 (0.84), ECM 0.56 (0.37), Pneumothorax 0.75
  (0.63), Edema 0.80 (0.72), Support Devices 0.91 (0.90), Cardiomegaly 0.58 (0.66), Atelectasis 0.51 (0.58),
  Effusion 0.81 (0.82), Consolidation 0.40 (0.40), Pneumonia 0.17 (0.11; 99 CheXpert-labelled cases).
- CheXpert per-class AUROC (val_calib): Atelectasis 0.68, Lung Opacity 0.70, Consolidation 0.75, Pneumonia 0.76.

## Study 5 (ensemble) feasibility check (recorded 2026-12-10; append-only)
Proposed Study 5 = mean of Study 3 and Study 4 probabilities, scored on Study 4's val_calib. Overlap check
(computed on the owner's machine; only patient keys left it): Study 3 trained on 186 val_calib patients
(PadChest-GR 166 studies, SIIM 21; no CheXpert, all above patient 15810). A fair ensemble score must drop them.
Study 4 alone on the remaining 3,893 studies (replayed from saved probabilities, deciding parent rule):
t = 2.5 FA 0.182 (fails 0.18), t = 2.6 FA 0.143 / NB 0.102 (fails 0.10), macro 0.60-0.61 vs 0.67. The ensemble
would need about +0.06 to +0.07 macro, above the usual +0.01 to +0.03 from averaging two models of the same
backbone; estimated pass chance 10-15%. Not run. The same comparison shows the val_calib macro moves by about
0.03 when 5% of studies are removed, i.e. validation noise is of the same size as Study 4's 0.036 shortfall.

## Research operating point for the app (recorded 2026-12-10; append-only)
Validation stays FAIL. So the app can run Study 4 for research, `execution/research_operating_point.py` wrote
thresholds by a fixed rule (smallest grid t meeting both safety limits, no data problems): t = 2.5, cross-fitted
FA 0.157, NB 0.084, macro 0.634. go_no_go says overall FAIL / RESEARCH_OPERATING_POINT and records
vision_core.pt sha256 3dbb85f1...07e0 (checked against the Study 4 calibration go/no-go); the app refuses other
weights and shows NOT VALIDATED with the 0.63 vs 0.67 figure. The locked-test runner refuses it (it requires
PASS_VALIDATION). Independent review (separate model, 2026-12-10): pairing check made mandatory, duplicate-study
check added, certainty wording softened ("possible, above the strict threshold"), normal line says it does not
exclude disease. Files: owner's results-2/study4_app/.

## Practical check and app heatmaps (recorded 2026-12-10; report-only, append-only)
`execution/practical_check.py` re-scored all 4,080 val_calib studies out-of-fold at t = 2.5 (each patient fold
judged by thresholds fitted on the other). Sensitivities equal the calibration figures. Precision (val_calib
prevalence): Support Devices 0.79, Effusion 0.73, Pneumothorax 0.65, Lung Opacity 0.53, Cardiomegaly 0.52,
Edema 0.49, ECM 0.46, Atelectasis 0.27, Consolidation 0.16, Pneumonia 0.11. Per source: CheXpert normals flagged
22%, abnormals missed 10%; PadChest normals flagged 11%, abnormals missed 30%; SIIM abnormals missed 1%.
The app shows listed findings with precision < 0.30 as "low-reliability suggestions" (display rule fixed before
viewing any app output) and overlays the model's own per-class spatial evidence maps as heatmaps (alignment
checked on a synthetic non-square image). The scored report text is unchanged.

## Simplified app and evidence outlines (recorded 2026-12-11; display-only, append-only)
Based on the research report "Chest Xray heatmaps UX and accuracy" (owner's request for a simpler screen and a
heatmap that marks the finding). Rainbow min-max heatmaps removed: they always showed a hot spot. The outline
now marks the fewest patches holding 50% of softmax(map), the exact per-patch share of the LSE spatial term
(r = 1; the spatial term is 30% of the image logit), padding excluded; no outline when that needs > 25% of the
image or > 3 separate pieces. Fixed rules, not tuned (no localisation ground truth available here; tuning on
CheXlocalize validation would be the next step). Main screen: headline, up to 3 findings with measured
precision >= 0.30 in plain words with "right about X in 10 times", one warning; everything else in "More
details". Scored report text unchanged. Reviews: Haiku visual checklist, Sonnet code review (2 outline bugs fixed).
Accuracy changes (re-picked thresholds, ensemble with Study 3, verifier features, mild TTA) change scored output
and need a new pre-registered study with one locked-test run; not done here.
