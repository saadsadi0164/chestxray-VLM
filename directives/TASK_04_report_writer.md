# TASK 04: report writer (do only this)

Base: commit `ae6d865` on `feat/data-integrity`. Follow `AGENTS.md`.
This file is the spec for Task 04. Where it differs from AUDIT.md or older task files, this file wins.

## Goal
Turn the vision core's detected findings into a short report in the existing v3 format:
```
FINDINGS: <Name> (<zone>); <Name> (<zone>) ...   or   FINDINGS: NONE
IMPRESSION: <one or two sentences>
```
The report is the backup system's only output. Later it is scored ONLY from this text by the existing parser
(`execution/report_parser.py`), the same way as the v3.1 model. So the text must parse back to exactly the
findings that were detected: nothing more, nothing less.

## Out of scope
No threshold fitting, no metrics, no test-set use, no Kaggle script, no app changes. No training.
Do not edit `report_parser.py`, `build_rulebook_dataset.py`, `ensemble_cad.py` or the trainer files.

## Files
- new `execution/report_writer.py`: pure text functions, no torch import
- new `execution/vision_inference.py`: image -> detected findings -> report
- new `tests/test_report_writer.py`
- edit `execution/vision_core.py` and `tests/test_vision_core.py` ONLY for the disclaimer removal in section 6

## 1. Writer input and output
`write_report(findings: list[dict]) -> str`. Each finding: `{"label": <class in AUX_CLASSES, not "Normal">,
"zone": <str or None>}`. Duplicate labels are merged (keep the first two distinct zones). Unknown labels or
"Normal" raise ValueError. Empty list -> the normal report (section 4).
Deterministic: same input, same text.

## 2. Names
Use a writer-owned table `DISPLAY_NAMES` for all 25 finding classes. Do NOT use the ontology's `observation`
text, and do not reuse a `clinical_name` that states something the model did not measure. Required changes:
- Lung Cavity: "lung cavity" (the ontology's "cavitary pulmonary lesion" is also parsed as Lung Lesion)
- Fracture: "fracture" (not "rib or clavicular": the model does not know which bone)
- Calcification: "thoracic calcification"
- Support Devices: "support device"
- Pneumonia: "pneumonia" ; Edema: "pulmonary edema"
For the other classes, the ontology `clinical_name` may be used if it passes the round-trip test.
Every name must: parse back to exactly its own class; contain no hedge word (parser `_HEDGE_RE`), no negation
word (`_CLAUSE_NEG_RE`), and no banned word (section 5). Item names with hedge or negation words are silently
dropped by the parser, so this is a correctness rule, not style.

## 3. FINDINGS line
Order by a writer-owned urgency table: the ontology `urgency`, except Enlarged Cardiomediastinum = 2.
Ties: alphabetical. Each item: `<Name capitalized> (<zone>)`; two zones joined with " and "; no zone -> just the
name. Zones come from `localize_spatial_map` and are used unchanged.

## 4. IMPRESSION
- No findings: "No acute cardiopulmonary abnormality detected among evaluated findings."
- Otherwise: "Detected: <name>, <name> and <name>." using at most the 3 most urgent names, plus
  "<N> additional finding(s) listed above." when there are more. No zones in the impression (zone strings such as
  "thoracic cavity" contain class words).
- If Pneumothorax, Mediastinal Shift, Mass or Lung Cavity is present, start with
  "Urgent clinical review recommended. ". If Pneumothorax and Mediastinal Shift are both present, write
  "pneumothorax with mediastinal shift" as one item. Never write "tension".
- If the ONLY finding is Support Devices: "Support device present. Device type and position are outside this
  analysis."
- The impression names only detected classes. Never map one class to another (Consolidation never becomes
  pneumonia; Opacity never becomes infection).

## 5. Banned content (enforced by a check function `validate_backup_report(report, labels) -> list[str]`)
Report fails if it contains any of: hedge words (`_HEDGE_RE`); severity or size words (small, large, tiny, mild,
moderate, severe, massive, extensive, minimal, trace); comparison words (new, worsening, worsened, improved,
improving, unchanged, stable, resolved, interval, prior); causes (malignan*, cancer, carcinoma, metasta*,
tuberculosis, TB, infection, infectious, heart failure, CHF, COVID, sepsis); device type or position words
(endotracheal, ETT, line tip, catheter tip, malposition*, appropriately positioned); treatment words
(antibiotic*, drain, drainage, surgery, biopsy, treat*); "tension"; "normal chest"; any measurement
(cm, mm, ratio, CTR, %).
It also checks: `validate_v3_compliance(report)` passes; the classes parsed from FINDINGS equal `labels`; the
classes parsed from the IMPRESSION are a subset of `labels`; normal report <-> empty labels.
Use word boundaries so "pleural" or "mediastinal" never trip a ban.

## 6. Disclaimer removal (owner decision)
Remove `RESEARCH_ONLY_NOTICE` and the `"notice"` checkpoint field from `vision_core.py`, the research-only text
in its docstrings, and only the matching notice assertions in `tests/test_vision_core.py`. Loading a checkpoint
saved with a `"notice"` field must still work. No report text contains a disclaimer.

## 7. `execution/vision_inference.py`
- `load_thresholds(path) -> dict[str, float | None]`: JSON object with all 25 finding classes. A value is a
  probability in (0, 1), or null meaning "class disabled, never reported". Missing class, extra class,
  "Normal", NaN or out-of-range values raise.
- `detect_findings(model, image_or_path, thresholds, device=None) -> dict`: `preprocess_for_vision_core`,
  `get_letterbox_meta`, one forward pass in eval/no_grad, sigmoid of the FUSED logits. A class is present if
  enabled and prob >= its threshold. The "Normal" output never decides anything. For each present class,
  zone = `localize_spatial_map(spatial_map[class], label, letterbox_meta)`. Returns
  `{"findings": [...], "probabilities": {class: float}, "report": write_report(findings)}`.
  Probabilities are for internal use; they are never written into the report.
- `run_backup_on_manifest(model, thresholds, manifest_path, out_path)`: for each row writes
  `{"study_id", "report"}` only. It must NOT write `pred_status` or `rulebook_compliant` (the existing scorer
  would trust them instead of parsing the text). Refuse to overwrite an existing out_path. This function is not
  run on the test set in this task.
- No network: works with a model from `load_vision_core`. Logs never contain image paths or file names.

## 8. Tests (`tests/test_report_writer.py`, offline)
1. Round trip, exhaustive: for every single class, every pair of classes, and 3000 random subsets (fixed seed),
   each class combined with every zone string `localize_from_cam_grid` can return: `parse_report_findings` of
   the written report gives exactly the input classes as "present" and every other class "absent". The run
   must report 0 failures. Show the count.
2. The normal report parses to no findings and `report_has_normal_claim` is True; any non-empty report gives
   False.
3. Every DISPLAY_NAMES entry passes section 2's rules; the banned list catches each banned word in a sample
   sentence and does not flag "pleural", "mediastinal", "lateral", "basilar".
4. Ordering, the 3-name cap with the "additional finding(s)" sentence, the urgent prefix, the combined
   pneumothorax with mediastinal shift item, the support-device-only sentence, duplicate merging.
5. `validate_backup_report` fails on: a hedge word, a severity word, an extra class in the impression, a missing
   header, a normal sentence with findings.
6. `load_thresholds` rejects each bad input; null disables a class.
7. `detect_findings` with a tiny real Dinov2 backbone and fixed head weights: classes above threshold appear,
   disabled classes never appear even at probability 1.0, "Normal" never appears, the report parses back to the
   detected set, socket connect blocked during the call.
8. `run_backup_on_manifest` writes only study_id and report, refuses to overwrite.
9. Existing vision-core tests still pass after the disclaimer edit, with only the notice assertions removed.
Show test 1 failing first against a writer that uses the ontology clinical names unchanged (it must catch the
Lung Cavity -> Lung Lesion leak). Do not weaken a test to make it pass. If a rule here conflicts with what the
parser does, report it and stop.

## 9. Report (`.tmp/task04_review.txt`)
The failing output before the fix and why; full unittest output (baseline: 79 ran, 78 passed, 1 skipped; no new
skips); `git status --short`; `git log --oneline -2`; anything changed from this spec; anything untested.
Do not commit or push.

Stop after showing your plan, and wait for approval before editing.
Last line check: when asked, repeat this exact code: TASK04-END-W3N8.
