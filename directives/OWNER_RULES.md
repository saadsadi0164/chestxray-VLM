# ChestXStudio-VLM: project rules

Owner decision: do not add a research-only or "not a medical device" disclaimer to code, reports or outputs. The owner will add one later if needed.

## Hard rules (these override any general workflow advice)
1. Work only on branch `feat/data-integrity`. Never merge into or push to `main`. Never force-push.
2. Never delete, move or regenerate `./chestxray_smolvlm_lora/` or any model weights.
3. `.tmp/reports/test_manifest.jsonl`, `heldout_patient_ids.json` and `test_images/` are locked.
   Never delete, edit or rebuild them, and never run `execution/build_heldout_test_set.py`.
   The rest of `.tmp/` is not safe to delete without asking.
4. Never train, tune, select checkpoints or fit thresholds on test studies. Use validation data only.
5. Never invent or hand-edit a metric. Never relax or redefine an acceptance gate. Report FAIL as FAIL.
6. No paid or cloud GPU runs.
7. Do not edit existing tests to make them pass. Do not add skips.
8. Do not push until I approve the diff.

## Layout
`execution/` modules, `scripts/` runners, `directives/` SOPs, `tests/` tests.

## How to work
- Before editing: run `git rev-parse --show-toplevel`, `git branch --show-current`, `git log -1 --oneline`
  and show me the output. If the branch is not `feat/data-integrity`, stop.
- Read the files you will change before proposing changes. Name file and function for each change.
- Do only the current task. List other problems you notice; do not fix them.
- If the task conflicts with these rules or with the code, stop and ask.
- For every bug fix: first write a test that fails, show the failure, fix it, show the pass.
- Finish by showing: the full test command and its real output (ran / passed / failed / skipped with
  reasons) and `git diff --stat`. "Done" without that output does not count.
- Tests: `./.venv/bin/python -m unittest discover -s tests -v`
