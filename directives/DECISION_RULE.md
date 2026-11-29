# Decision rule (written 2026-11-29, before any v3.1 test result was read)

Fixed now. It must not be changed after any test result is seen.

## Test set
- The 300-study held-out manifest (`test_manifest.jsonl`) with `heldout_patient_ids.json` and `test_images/`.
- A score only counts if the Kaggle copies of those files match the locked Mac copies byte for byte
  (SHA-256). If they differ, the test sets are not the same and the result is reported as
  "different test set", not as a pass or fail against the locked set.

## How every system is scored
- Only from report text, with `execution/report_parser.py` as it is at commit `f39232d`
  (`benchmark_baseline.py --rescore` style scoring). No system may supply its own `pred_status` or
  `rulebook_compliant` fields.
- The parser is not edited between scoring v3.1 and scoring the backup.
- Known parser quirk, kept for both systems: the phrase "cavitary pulmonary lesion" is also scored as
  Lung Lesion. The backup's writer does not use that phrase; v3.1 may.

## Gates (point estimates, `compute_clinical_metrics` definitions)
1. Normal bias rate < 0.15
2. Macro sensitivity >= 0.60 (the code definition: mean over every ground-truth class with at least one
   positive in the test set)
3. False alarm rate < 0.25
4. Rulebook compliance >= 0.95 (for the backup this is automatic for template reports and is reported as
   such)

## Rule
1. v3.1 passes all four gates -> ship v3.1. The backup is not needed for release.
2. Otherwise, the backup is trained, must reach PASS_VALIDATION in `go_no_go_calibrated.json`, and is
   then scored once on the same test set. Passes all four -> ship the backup.
3. Otherwise -> ship neither. Report FAIL with the numbers.
A failed or partial run is never re-run with changes to gates, parser, thresholds or the test set to make
it pass.

## Reported but not deciding
Wilson 95% intervals for the rates; the 8-group macro sensitivity; per-class and per-source sensitivity;
paired comparison of v3.1 and the backup on the same 300 studies (McNemar for normal bias and false alarm,
paired bootstrap for macro sensitivity).
