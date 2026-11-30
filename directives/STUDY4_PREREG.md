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

Unchanged: data sources and caps, RAD-DINO backbone and training recipe, two-stage F1 listing, the
`test_aligned_v1` gate and its limits, deciding findings, data minimums, the 175-study deciding set and the four
test targets (normal bias < 0.15, macro sensitivity >= 0.60 over findings with >= 5 cases, false alarm < 0.25,
compliance >= 0.95). Pass all four -> SHIP_BACKUP, else SHIP_NEITHER.

## Calibration patients
The CheXpert calibration/gate slice must be patients never used for validation by Study 2 or Study 3:
`CHEXPERT_FRESH_AFTER_PATIENT` is set to the highest CheXpert patient number in Study 3's data log before
Study 4's data stage, and that value is recorded here (append-only) before the run.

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
is now the main risk. These are estimates, not results.
