"""Offline unit tests for scripts/run_kaggle_backup.sh and scripts/make_kaggle_bundle.sh."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "run_kaggle_backup.sh"
BUNDLE_SCRIPT = REPO_ROOT / "scripts" / "make_kaggle_bundle.sh"
V3_SCRIPT = REPO_ROOT / "scripts" / "run_kaggle_v3.sh"


def _write_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_recording_python(bin_dir: Path, log_path: Path, exit_code: int = 0) -> Path:
    """Creates a fake PYTHON_BIN shell script that logs every call's argv as JSONL."""
    py_stub = bin_dir / "fake_python.sh"
    script = f"""#!/usr/bin/env bash
set -euo pipefail
python_real="{shlex.quote(os.environ.get('REAL_PY_FOR_LOG', ''))}"
# Record exact arguments as a JSON array line using printf cleanly via python
{shlex.quote(os.sys.executable)} -c '
import json, sys
with open(sys.argv[1], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[2:]) + "\\n")
' {shlex.quote(str(log_path))} "$@"
if [[ "${{1:-}}" == "execution/nih_test_twins.py" ]]; then
  prev=""
  for a in "$@"; do
    if [[ "$prev" == "--out-report" ]]; then printf '{{"excluded_nih_patients": []}}' > "$a"; fi
    if [[ "$prev" == "--out-exclusions" ]]; then printf '{{"patient_ids": ["p1"]}}' > "$a"; fi
    prev="$a"
  done
fi
if [[ "${{1:-}}" == "execution/remove_val_twins.py" ]]; then
  prev=""
  for a in "$@"; do
    if [[ "$prev" == "--data-dir" ]]; then mkdir -p "$a"; printf '{{"removed_train_patients": []}}' > "$a/val_twin_removed.json"; printf '{{}}' > "$a/quality_filter.json"; fi
    prev="$a"
  done
fi
exit {int(exit_code)}
"""
    return _write_executable(py_stub, script)


def _create_fake_locked_dir(locked_dir: Path) -> Path:
    locked_dir.mkdir(parents=True, exist_ok=True)
    (locked_dir / "test_manifest.jsonl").write_text('{"study_id":"s1"}\n', encoding="utf-8")
    (locked_dir / "heldout_patient_ids.json").write_text('["p1"]\n', encoding="utf-8")
    (locked_dir / "test_images").mkdir(exist_ok=True)
    return locked_dir


def _parse_v3_build_flags() -> list[str]:
    """Parses execution/build_rulebook_dataset.py arguments from scripts/run_kaggle_v3.sh."""
    lines = V3_SCRIPT.read_text(encoding="utf-8").splitlines()
    cmd_lines: list[str] = []
    capturing = False
    for raw in lines:
        s = raw.strip()
        if "execution/build_rulebook_dataset.py" in s:
            capturing = True
            cmd_lines.append(s.rstrip("\\").strip())
            if not s.endswith("\\"):
                break
            continue
        if capturing:
            cmd_lines.append(s.rstrip("\\").strip())
            if not s.endswith("\\"):
                break
    joined = " ".join(cmd_lines)
    tokens = shlex.split(joined)
    idx = next(i for i, t in enumerate(tokens) if t.endswith("build_rulebook_dataset.py"))
    return tokens[idx + 1 :]


class TestKaggleBackupScripts(unittest.TestCase):
    def _base_env(self, root: Path, py_bin: Path | str) -> dict[str, str]:
        work = root / "work"
        env = os.environ.copy()
        env.update({
            "WORK": str(work),
            "IMG_DIR": str(work / "vision_images"),
            "DATA_DIR": str(work / "vision_dataset"),
            "SMOKE_DIR": str(work / "vision_smoke"),
            "TRAIN_DIR": str(work / "vision_train"),
            "CALIB_DIR": str(work / "vision_calib"),
            "CALIB2_DIR": str(work / "vision_calib_2s"),
            "TEST_DIR": str(work / "vision_test"),
            "LOCKED_DIR": str(root / "locked_input"),
            "V31_JSON": str(root / "v31_input" / "v3_test.json"),
            "PYTHON_BIN": str(py_bin),
            "NIH_DIR": str(root / "nih_input"),
            "MIN_FREE_GB_DATA": "0", "MIN_FREE_GB_TRAIN": "0",
        })
        (root / "nih_input").mkdir(parents=True, exist_ok=True)
        return env

    def _run_stage(self, stage: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        run_env = dict(env)
        run_env["STAGE"] = stage
        return subprocess.run(
            ["bash", str(RUNNER_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )

    def _read_recorded_calls(self, log_path: Path) -> list[list[str]]:
        if not log_path.is_file():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_01_data_flags_match_v3_and_check_duplicates(self) -> None:
        v3_flags = _parse_v3_build_flags()
        self.assertIn("--chestx-det", v3_flags)
        self.assertIn("--strict-min-class", v3_flags)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            locked = _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)

            res = self._run_stage("data", env)
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")

            calls = self._read_recorded_calls(call_log)
            build_calls = [c for c in calls if c and c[0] == "execution/build_rulebook_dataset.py"]
            self.assertEqual(len(build_calls), 1)
            build_args = build_calls[0][1:]

            # Check every flag from run_kaggle_v3.sh (adapting path flags) + --vision-cache
            i = 0
            # Amendment 01: the backup deliberately drops ChestX-Det (labels not aligned with images);
            # every other v3.1 data flag must still be passed unchanged.
            self.assertNotIn("--chestx-det", build_args)
            for extra in ("--siim-train-negatives", "--max-oversample-factor", "--val-ratio"):
                self.assertIn(extra, build_args)
            self.assertEqual(build_args[build_args.index("--max-oversample-factor") + 1], "5")
            # Study 2 (STUDY2_PREREG.md): scaled data; PadChest cap raised (replaces the v3.1 value 1500).
            self.assertEqual([build_args[k + 1] for k, a in enumerate(build_args) if a == "--source-val-ratio"],
                             ["padchest=0.25", "nih=0", "chexpert-fresh=0.15"])
            # Study 3: CheXpert 50k, U-Ones masked in validation, fresh patients (> 8024) as the gate slice.
            study2 = {"--val-ratio": "0.10", "--nih-root": env["NIH_DIR"],
                      "--max-nih": "20000", "--max-chexpert": "50000", "--max-padchest": "10000",
                      "--chexpert-u-ones": "Atelectasis,Edema", "--chexpert-fresh-after-patient": "8024"}
            self.assertEqual(build_args.count("--defer-chexpert-u-ones"), 1)
            for flag, val in study2.items():
                self.assertEqual(build_args.count(flag), 1, msg=flag)
                self.assertEqual(build_args[build_args.index(flag) + 1], val, msg=flag)
            while i < len(v3_flags):
                flag = v3_flags[i]
                if flag == "--chestx-det":
                    i += 1
                    continue
                if flag == "--max-padchest":
                    i += 2
                    continue
                self.assertIn(flag, build_args, msg=f"Missing v3.1 flag {flag}")
                if flag == "--exclude-patients-json":
                    # Study 2: held-out patients + NIH patients with a twin of a locked-test image.
                    pos = build_args.index(flag)
                    self.assertEqual(build_args[pos + 1],
                                     str(Path(env["WORK"]) / "study2_exclusions" / "train_exclusion_patient_ids.json"))
                    i += 2
                elif flag == "--img-cache-dir":
                    pos = build_args.index(flag)
                    self.assertEqual(build_args[pos + 1], env["IMG_DIR"])
                    i += 2
                elif flag == "--out-dir":
                    pos = build_args.index(flag)
                    self.assertEqual(build_args[pos + 1], env["DATA_DIR"])
                    i += 2
                elif i + 1 < len(v3_flags) and not v3_flags[i + 1].startswith("--"):
                    pos = build_args.index(flag)
                    self.assertEqual(build_args[pos + 1], v3_flags[i + 1])
                    i += 2
                else:
                    i += 1
            self.assertIn("--vision-cache", build_args)

            # Study 2: NIH twin check runs first, against the locked set, merging the held-out IDs.
            twin_calls = [c for c in calls if c and c[0] == "execution/nih_test_twins.py"]
            self.assertEqual(len(twin_calls), 1)
            tw = twin_calls[0]
            self.assertEqual(tw[tw.index("--nih-root") + 1], env["NIH_DIR"])
            self.assertEqual(tw[tw.index("--manifest") + 1], str(locked / "test_manifest.jsonl"))
            self.assertEqual(tw[tw.index("--images-dir") + 1], str(locked / "test_images"))
            self.assertEqual(tw[tw.index("--heldout-patient-ids") + 1], str(locked / "heldout_patient_ids.json"))
            self.assertLess(calls.index(tw), calls.index(build_calls[0]))
            self.assertEqual([tw[k + 1] for k, a in enumerate(tw) if a == "--source-threshold"],
                             ["chexpert=none", "padchest=none", "chestx-det=2", "siim=6"])
            for name in ("nih_test_twins.json", "train_exclusion_patient_ids.json"):
                self.assertTrue((Path(env["DATA_DIR"]) / name).is_file(), msg=name)

            # Duplicate check call against locked set -> test_duplicate_check.json
            # Check -> remove flagged train/val rows -> re-check (must be clean) -> preflight
            dup_calls = [c for c in calls if c and c[0] == "execution/verify_locked_testset.py"]
            self.assertEqual(len(dup_calls), 2)
            for dup_call, report_name in zip(dup_calls, ("test_duplicate_check.json", "test_duplicate_check_after.json")):
                dup_args = dup_call[1:]
                self.assertIn("--check-duplicates", dup_args)
                self.assertIn(str(Path(env["DATA_DIR"]) / "train.jsonl"), dup_args)
                self.assertIn(str(Path(env["DATA_DIR"]) / "val.jsonl"), dup_args)
                self.assertIn(str(Path(env["DATA_DIR"]) / report_name), dup_args)
            dedup_calls = [c for c in calls if c and c[0] == "execution/remove_test_duplicates.py"]
            self.assertEqual(len(dedup_calls), 1)
            self.assertEqual(
                dedup_calls[0][1:],
                ["--report", str(Path(env["DATA_DIR"]) / "test_duplicate_check.json"), "--data-dir", env["DATA_DIR"],
                 "--expand-patient-source", "nih"],
            )
            order = [c[0] for c in calls if c and c[0] in (
                "execution/verify_locked_testset.py", "execution/remove_test_duplicates.py")]
            self.assertEqual(order, [
                "execution/verify_locked_testset.py",
                "execution/remove_test_duplicates.py",
                "execution/verify_locked_testset.py",
            ])
            after_checks = [c for c in calls if c and c[0] == "-c" and "After removal" in c[1]]
            self.assertEqual(len(after_checks), 1)
            self.assertEqual(after_checks[0][2], str(Path(env["DATA_DIR"]) / "test_duplicate_check_after.json"))

            # Preflight runs at end of data, after the SIIM-validation twin removal
            vt = [c for c in calls if c and c[0] == "execution/remove_val_twins.py"]
            self.assertEqual(len(vt), 1)
            self.assertEqual(vt[0][1:], ["--data-dir", env["DATA_DIR"], "--val-source", "SIIM",
                                         "--train-source", "NIH-CXR14"])
            pre = next(i for i, c in enumerate(calls) if c and c[0] == "-c" and "validate_and_split_inputs" in c[1])
            self.assertLess(calls.index(vt[0]), pre)
            self.assertGreater(calls.index(vt[0]), calls.index(dup_calls[1]))

            # Copied heldout_patient_ids.json into DATA_DIR so downstream stages never touch LOCKED_DIR
            self.assertTrue((Path(env["DATA_DIR"]) / "heldout_patient_ids.json").is_file())

    def test_02_refuses_existing_dirs_and_train_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)

            # Existing DATA_DIR refused without calling Python
            Path(env["DATA_DIR"]).mkdir(parents=True)
            res_data = self._run_stage("data", env)
            self.assertNotEqual(res_data.returncode, 0)
            self.assertEqual(self._read_recorded_calls(call_log), [])

            # Existing SMOKE_DIR refused without calling Python
            Path(env["SMOKE_DIR"]).mkdir(parents=True)
            res_smoke = self._run_stage("smoke", env)
            self.assertNotEqual(res_smoke.returncode, 0)
            self.assertEqual(self._read_recorded_calls(call_log), [])

            # Non-empty TRAIN_DIR without last_state.pt refused
            train_dir = Path(env["TRAIN_DIR"])
            train_dir.mkdir(parents=True)
            (train_dir / "stray.txt").write_text("x", encoding="utf-8")
            res_train_bad = self._run_stage("train", env)
            self.assertNotEqual(res_train_bad.returncode, 0)
            self.assertEqual(self._read_recorded_calls(call_log), [])

            # Empty TRAIN_DIR runs without --resume
            (train_dir / "stray.txt").unlink()
            res_train_clean = self._run_stage("train", env)
            self.assertEqual(res_train_clean.returncode, 0, msg=res_train_clean.stderr)
            calls = self._read_recorded_calls(call_log)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "execution/train_vision_core.py")
            self.assertNotIn("--resume", calls[0])

            # With last_state.pt, --resume is added automatically
            call_log.unlink()
            (train_dir / "last_state.pt").write_text("ckpt", encoding="utf-8")
            res_train_resume = self._run_stage("train", env)
            self.assertEqual(res_train_resume.returncode, 0, msg=res_train_resume.stderr)
            calls_res = self._read_recorded_calls(call_log)
            self.assertEqual(len(calls_res), 1)
            self.assertIn("--resume", calls_res[0])

    def test_02b_train_timeout_124_saves_cleanly_other_nonzero_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_fake_locked_dir(root / "locked_input")

            # Fake trainer that sleeps past TRAIN_TIME_LIMIT=1s
            slow_py = _write_executable(
                root / "bin" / "slow_py.sh",
                "#!/usr/bin/env bash\nexec /usr/bin/env python3 -c 'import time; time.sleep(10)'\n",
            )
            env = self._base_env(root, slow_py)
            env["TRAIN_TIME_LIMIT"] = "1s"
            res_timeout = self._run_stage("train", env)
            self.assertEqual(res_timeout.returncode, 0, msg=res_timeout.stderr + res_timeout.stdout)
            self.assertIn(
                "Time limit reached; last completed epoch is saved. Run STAGE=restore then STAGE=train in the next session.",
                res_timeout.stdout,
            )

            # Non-124 failure must stay a failure
            fail_py = _make_recording_python(root / "bin", root / "fail_calls.jsonl", exit_code=1)
            env_fail = self._base_env(root, fail_py)
            env_fail["TRAIN_TIME_LIMIT"] = "30s"
            res_fail = self._run_stage("train", env_fail)
            self.assertEqual(res_fail.returncode, 1)

    def test_03_test_stage_gates_and_required_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            locked = _create_fake_locked_dir(root / "locked_input")
            v31_path = root / "v31_input" / "v3_test.json"
            v31_path.parent.mkdir(parents=True)
            v31_path.write_text("{}", encoding="utf-8")
            env = self._base_env(root, fake_py)

            # 1) Missing go_no_go_calibrated.json -> refuse without calling Python
            res_missing = self._run_stage("test", env)
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertEqual(self._read_recorded_calls(call_log), [])

            # 2) FAIL go_no_go_calibrated.json -> refuse without calling Python
            # (Study 3 Amendment A: the test reads the two-stage folder; a PASS in vision_calib alone is not enough)
            single = Path(env["CALIB_DIR"]); single.mkdir(parents=True)
            (single / "go_no_go_calibrated.json").write_text(json.dumps({"overall": "PASS_VALIDATION"}), encoding="utf-8")
            calib_dir = Path(env["CALIB2_DIR"])
            calib_dir.mkdir(parents=True)
            go_no_go = calib_dir / "go_no_go_calibrated.json"
            go_no_go.write_text(json.dumps({"overall": "FAIL"}), encoding="utf-8")
            res_fail = self._run_stage("test", env)
            self.assertNotEqual(res_fail.returncode, 0)
            self.assertEqual(self._read_recorded_calls(call_log), [])

            # 3) PASS_VALIDATION -> calls run_backup_test.py with all required args
            go_no_go.write_text(json.dumps({"overall": "PASS_VALIDATION"}), encoding="utf-8")
            res_pass = self._run_stage("test", env)
            self.assertEqual(res_pass.returncode, 0, msg=res_pass.stderr + res_pass.stdout)
            calls = self._read_recorded_calls(call_log)
            test_calls = [c for c in calls if c and c[0] == "execution/run_backup_test.py"]
            self.assertEqual(len(test_calls), 1)
            args = test_calls[0][1:]
            expected_pairs = {
                "--calib-dir": env["CALIB2_DIR"],
                "--train-output-dir": env["TRAIN_DIR"],
                "--reports-dir": str(locked),
                "--hash-file": "directives/locked_testset_sha256.json",
                "--decision-rule": "directives/STUDY3_AMENDMENT_A.md",
                "--v31-results": str(v31_path),
                "--out-dir": env["TEST_DIR"],
            }
            for k, v in expected_pairs.items():
                self.assertIn(k, args)
                self.assertEqual(args[args.index(k) + 1], v)

    def test_04_restore_copies_refuses_existing_and_detects_missing_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev = root / "prev_session"
            for name in ("vision_images", "vision_dataset", "vision_smoke", "vision_train", "vision_calib"):
                (prev / name).mkdir(parents=True)
            (prev / "vision_train" / "vision_core.pt").write_text("weights", encoding="utf-8")
            img_ok = prev / "vision_images" / "img1.png"
            img_ok.write_text("pngdata", encoding="utf-8")

            env = self._base_env(root, os.sys.executable)
            env["PREV_DIR"] = str(prev)

            # Dataset image paths point to restored WORK/vision_images/img1.png
            restored_img_path = Path(env["WORK"]) / "vision_images" / "img1.png"
            (prev / "vision_dataset" / "train.jsonl").write_text(
                json.dumps({"image_path": str(restored_img_path)}) + "\n", encoding="utf-8"
            )
            (prev / "vision_dataset" / "val.jsonl").write_text(
                json.dumps({"image_path": str(restored_img_path)}) + "\n", encoding="utf-8"
            )

            res_ok = self._run_stage("restore", env)
            self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr + res_ok.stdout)
            self.assertTrue((Path(env["TRAIN_DIR"]) / "vision_core.pt").is_file())
            self.assertTrue(restored_img_path.is_file())
            self.assertTrue((Path(env["WORK"]) / "vision_images").is_symlink())  # linked, not copied

            # Second restore refuses existing target without modifying anything
            res_second = self._run_stage("restore", env)
            self.assertNotEqual(res_second.returncode, 0)

            # Missing image path in val.jsonl fails loudly
            env2 = self._base_env(root / "run2", os.sys.executable)
            env2["PREV_DIR"] = str(prev)
            (prev / "vision_dataset" / "val.jsonl").write_text(
                json.dumps({"image_path": str(Path(env2["WORK"]) / "vision_images" / "missing.png")}) + "\n",
                encoding="utf-8",
            )
            res_missing = self._run_stage("restore", env2)
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("missing", res_missing.stdout.lower() + res_missing.stderr.lower())

    def test_05_unknown_stage_exits_2_and_all_stages_write_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)

            res_bad = self._run_stage("nonexistent_stage", self._base_env(root / "bad", fake_py))
            self.assertEqual(res_bad.returncode, 2)
            self.assertIn("check", res_bad.stderr)
            self.assertIn("restore", res_bad.stderr)

            for stage in ("check", "data", "preflight", "smoke", "train", "calibrate", "recalibrate", "test", "restore"):
                sroot = root / f"s_{stage}"
                _create_fake_locked_dir(sroot / "locked_input")
                env = self._base_env(sroot, fake_py)
                if stage == "test":
                    cdir = Path(env["CALIB2_DIR"])
                    cdir.mkdir(parents=True)
                    (cdir / "go_no_go_calibrated.json").write_text('{"overall":"PASS_VALIDATION"}', encoding="utf-8")
                    v31_p = Path(env["V31_JSON"])
                    v31_p.parent.mkdir(parents=True)
                    v31_p.write_text("{}", encoding="utf-8")
                elif stage == "calibrate":
                    # The fake PYTHON_BIN writes nothing; leave the file a real calibrator always writes.
                    cdir = Path(env["CALIB_DIR"])
                    cdir.mkdir(parents=True)
                    (cdir / "go_no_go_calibrated.json").write_text('{"overall":"FAIL"}', encoding="utf-8")
                elif stage == "restore":
                    pdir = sroot / "prev"
                    (pdir / "vision_images").mkdir(parents=True)
                    env["PREV_DIR"] = str(pdir)

                res = self._run_stage(stage, env)
                self.assertEqual(res.returncode, 0, msg=f"stage={stage}: {res.stderr}\n{res.stdout}")
                logs = list((Path(env["WORK"]) / "logs").glob(f"{stage}_*.log"))
                self.assertEqual(len(logs), 1, msg=f"Missing log file for stage={stage}")
                self.assertTrue(logs[0].read_text(encoding="utf-8").strip())

    def test_06_only_check_data_test_reference_locked_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            prev = root / "prev"
            (prev / "vision_images").mkdir(parents=True)
            env["PREV_DIR"] = str(prev)

            for stage in ("preflight", "smoke", "train", "calibrate", "restore"):
                call_log.unlink(missing_ok=True)
                if stage == "calibrate":
                    Path(env["CALIB_DIR"]).mkdir(parents=True, exist_ok=True)
                    (Path(env["CALIB_DIR"]) / "go_no_go_calibrated.json").write_text('{"overall":"FAIL"}', encoding="utf-8")
                if stage == "restore":
                    shutil.rmtree(env["CALIB_DIR"], ignore_errors=True)
                res = self._run_stage(stage, env)
                self.assertEqual(res.returncode, 0, msg=f"stage={stage}: {res.stderr}\n{res.stdout}")
                for argv in self._read_recorded_calls(call_log):
                    for tok in argv:
                        self.assertNotIn(env["LOCKED_DIR"], tok, msg=f"stage={stage} leaked LOCKED_DIR in {argv}")

    def test_06b_nested_input_location_and_ambiguity_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)

            # Nested locked dir (1 level deeper) + nested V31_JSON (1 level deeper)
            env = self._base_env(root / "ok", fake_py)
            nested_locked = Path(env["LOCKED_DIR"]) / "chestxray-locked-backup"
            _create_fake_locked_dir(nested_locked)
            nested_v31 = Path(env["V31_JSON"]).parent / "nested_v31" / "v3_test.json"
            nested_v31.parent.mkdir(parents=True)
            nested_v31.write_text("{}", encoding="utf-8")

            res_chk = self._run_stage("check", env)
            self.assertEqual(res_chk.returncode, 0, msg=res_chk.stderr + res_chk.stdout)
            self.assertIn(str(nested_locked), res_chk.stdout)
            self.assertIn(str(nested_v31), res_chk.stdout)
            calls = self._read_recorded_calls(call_log)
            verify_call = next(c for c in calls if c and c[0] == "execution/verify_locked_testset.py")
            self.assertIn(str(nested_locked / "test_manifest.jsonl"), verify_call)

            # Test stage also resolves nested LOCKED_DIR and nested V31_JSON
            call_log.unlink()
            cdir = Path(env["CALIB2_DIR"])
            cdir.mkdir(parents=True)
            (cdir / "go_no_go_calibrated.json").write_text('{"overall":"PASS_VALIDATION"}', encoding="utf-8")
            res_test = self._run_stage("test", env)
            self.assertEqual(res_test.returncode, 0, msg=res_test.stderr + res_test.stdout)
            test_calls = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/run_backup_test.py"]
            self.assertEqual(len(test_calls), 1)
            self.assertEqual(test_calls[0][test_calls[0].index("--reports-dir") + 1], str(nested_locked))
            self.assertEqual(test_calls[0][test_calls[0].index("--v31-results") + 1], str(nested_v31))

            # 0 matches for locked -> error
            env0 = self._base_env(root / "zero", fake_py)
            Path(env0["LOCKED_DIR"]).mkdir(parents=True)
            self.assertNotEqual(self._run_stage("check", env0).returncode, 0)

            # 2 matches for locked -> error
            env2 = self._base_env(root / "two_locked", fake_py)
            _create_fake_locked_dir(Path(env2["LOCKED_DIR"]) / "a")
            _create_fake_locked_dir(Path(env2["LOCKED_DIR"]) / "b")
            self.assertNotEqual(self._run_stage("check", env2).returncode, 0)

            # 0 matches for V31_JSON in test -> error
            env_v0 = self._base_env(root / "v31_zero", fake_py)
            _create_fake_locked_dir(Path(env_v0["LOCKED_DIR"]))
            Path(env_v0["V31_JSON"]).parent.mkdir(parents=True)
            Path(env_v0["CALIB2_DIR"]).mkdir(parents=True)
            (Path(env_v0["CALIB2_DIR"]) / "go_no_go_calibrated.json").write_text(
                '{"overall":"PASS_VALIDATION"}', encoding="utf-8"
            )
            self.assertNotEqual(self._run_stage("test", env_v0).returncode, 0)

            # 2 matches for V31_JSON in test -> error
            env_v2 = self._base_env(root / "v31_two", fake_py)
            _create_fake_locked_dir(Path(env_v2["LOCKED_DIR"]))
            for sub in ("a", "b"):
                p = Path(env_v2["V31_JSON"]).parent / sub / "v3_test.json"
                p.parent.mkdir(parents=True)
                p.write_text("{}", encoding="utf-8")
            Path(env_v2["CALIB_DIR"]).mkdir(parents=True)
            (Path(env_v2["CALIB_DIR"]) / "go_no_go_calibrated.json").write_text(
                '{"overall":"PASS_VALIDATION"}', encoding="utf-8"
            )
            self.assertNotEqual(self._run_stage("test", env_v2).returncode, 0)

    def test_07_make_kaggle_bundle_temp_git_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)

            (repo / "execution").mkdir()
            (repo / "execution" / "hello.py").write_text("print('hi')\n", encoding="utf-8")
            (repo / "README.md").write_text("docs\n", encoding="utf-8")
            subprocess.run(["git", "add", "execution/hello.py", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            full_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            short_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()

            # Uncommitted / untracked artifacts must NOT enter bundle
            (repo / ".tmp" / "scratch").mkdir(parents=True)
            (repo / ".tmp" / "scratch" / "secret.txt").write_text("no", encoding="utf-8")
            (repo / "vision_core.pt").write_text("weights", encoding="utf-8")
            (repo / "train.jsonl").write_text("data", encoding="utf-8")
            (repo / "execution" / "uncommitted.py").write_text("x=1\n", encoding="utf-8")

            res1 = subprocess.run(
                ["bash", str(BUNDLE_SCRIPT)],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res1.returncode, 0, msg=res1.stderr + res1.stdout)
            zip_path = repo / ".tmp" / "kaggle_bundle" / f"chestxray_code_{short_sha}.zip"
            self.assertTrue(zip_path.is_file())
            self.assertIn(str(zip_path), res1.stdout)
            self.assertIn("SHA-256", res1.stdout)

            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("execution/hello.py", names)
                self.assertIn("README.md", names)
                self.assertIn("BUNDLE_COMMIT.txt", names)
                self.assertEqual(zf.read("BUNDLE_COMMIT.txt").decode("utf-8").strip(), full_sha)
                self.assertNotIn("execution/uncommitted.py", names)
                self.assertNotIn("vision_core.pt", names)
                self.assertNotIn("train.jsonl", names)
                self.assertFalse(any(n.startswith(".tmp/") for n in names))

            # Refuses to overwrite existing zip
            res2 = subprocess.run(
                ["bash", str(BUNDLE_SCRIPT)],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res2.returncode, 0)

    def test_08a_bash_syntax_valid(self) -> None:
        import re

        for script in (RUNNER_SCRIPT, BUNDLE_SCRIPT):
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=f"bash -n failed for {script}: {res.stderr}")

        runner_text = RUNNER_SCRIPT.read_text(encoding="utf-8")
        snippets = re.findall(r'"\$\{PYTHON_BIN\}" -c \'\n(.*?)\n\'', runner_text, flags=re.DOTALL)
        self.assertGreaterEqual(len(snippets), 6)
        for idx, code in enumerate(snippets):
            compile(code, f"run_kaggle_backup_inline_{idx}.py", "exec")

    def test_08b_shellcheck_if_installed(self) -> None:
        sc = shutil.which("shellcheck")
        if sc is None:
            self.skipTest("shellcheck is not installed")
        for script in (RUNNER_SCRIPT, BUNDLE_SCRIPT):
            res = subprocess.run([sc, str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=f"shellcheck failed for {script}:\n{res.stdout}\n{res.stderr}")

    def test_09_calibrate_summary_reads_actual_go_no_go_keys(self) -> None:
        realistic_go_no_go = {
            "overall": "PASS_VALIDATION",
            "status": "OK",
            "note": "Validation results do not replace the test run.",
            "auroc_gate": {
                "threshold": 0.75,
                "val_select": 0.81,
                "val_calib": 0.82,
                "status": "PASS",
            },
            "sensitivity_gate": {
                "threshold": 0.60,
                "metric": "cross_fitted_8_group_macro_sensitivity (Nodule/Mass = either; SIIM excluded)",
                "value": 0.68,
                "status": "PASS",
                "reason": None,
            },
            "operating_point": {
                "feasible_q_exists": True,
                "chosen_q": 0.15,
                "optimistic_full_val_calib_note": "OPTIMISTIC_FULL_VAL_CALIB_DIAGNOSTIC_ONLY",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload_file = root / "realistic_go_no_go.json"
            payload_file.write_text(json.dumps(realistic_go_no_go, indent=2), encoding="utf-8")

            calib_stub = _write_executable(
                root / "bin" / "calib_py.sh",
                f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "-c" ]]; then
  exec {shlex.quote(os.sys.executable)} "$@"
fi
mkdir -p {shlex.quote(str(root / "work" / "vision_calib"))}
cp {shlex.quote(str(payload_file))} {shlex.quote(str(root / "work" / "vision_calib" / "go_no_go_calibrated.json"))}
""",
            )
            env = self._base_env(root, calib_stub)
            res = self._run_stage("calibrate", env)
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertNotIn("None", res.stdout)
            self.assertIn("PASS_VALIDATION", res.stdout)
            self.assertIn("0.81", res.stdout)
            self.assertIn("0.82", res.stdout)
            self.assertIn("0.68", res.stdout)
            self.assertIn("True", res.stdout)
            self.assertIn("0.15", res.stdout)


    def test_10_data_stage_fails_if_duplicates_remain_after_removal(self) -> None:
        """The post-removal re-check is a hard gate: any exact or near match left stops before preflight."""
        for after_exact, after_near, should_pass in ((0, 0, True), (0, 1, False), (1, 0, False)):
            with self.subTest(after_exact=after_exact, after_near=after_near):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _create_fake_locked_dir(root / "locked_input")
                    call_log = root / "calls.jsonl"
                    real_py = shlex.quote(os.sys.executable)
                    stub = f"""#!/usr/bin/env bash
set -euo pipefail
{real_py} -c 'import json,sys; open(sys.argv[1],"a").write(json.dumps(sys.argv[2:])+"\\n")' {shlex.quote(str(call_log))} "$@"
if [[ "$1" == "execution/verify_locked_testset.py" ]]; then
  out=""; prev=""
  for a in "$@"; do [[ "$prev" == "--dup-report-json" ]] && out="$a"; prev="$a"; done
  if [[ "$out" == *_after.json ]]; then e={after_exact}; n={after_near}; else e=1; n=3; fi
  printf '{{"exact_match_count": %s, "perceptual_match_count": %s}}' "$e" "$n" > "$out"
  exit 0
fi
if [[ "$1" == "-c" ]]; then
  case "$2" in *"removal:"*) exec {real_py} "$@";; esac
fi
if [[ "${{1:-}}" == "execution/nih_test_twins.py" ]]; then
  prev=""
  for a in "$@"; do
    if [[ "$prev" == "--out-report" ]]; then printf '{{"excluded_nih_patients": []}}' > "$a"; fi
    if [[ "$prev" == "--out-exclusions" ]]; then printf '{{"patient_ids": ["p1"]}}' > "$a"; fi
    prev="$a"
  done
fi
if [[ "${{1:-}}" == "execution/remove_val_twins.py" ]]; then
  prev=""
  for a in "$@"; do
    if [[ "$prev" == "--data-dir" ]]; then mkdir -p "$a"; printf '{{"removed_train_patients": []}}' > "$a/val_twin_removed.json"; printf '{{}}' > "$a/quality_filter.json"; fi
    prev="$a"
  done
fi
exit 0
"""
                    fake_py = _write_executable(root / "bin" / "dispatch_py.sh", stub)
                    env = self._base_env(root, fake_py)
                    res = self._run_stage("data", env)
                    calls = self._read_recorded_calls(call_log)
                    preflight_called = any(c and c[0] == "-c" and "validate_and_split_inputs" in c[1] for c in calls)
                    self.assertIn("Before removal: exact duplicate matches: 1, near-duplicate candidates: 3", res.stdout)
                    if should_pass:
                        self.assertEqual(res.returncode, 0, msg=res.stderr)
                        self.assertTrue(preflight_called)
                    else:
                        self.assertNotEqual(res.returncode, 0)
                        self.assertIn("duplicates remain", res.stdout + res.stderr)
                        self.assertFalse(preflight_called)



    def test_11_smoke_and_train_pass_amendment01_schedule(self) -> None:
        expected = ["--stage-a-epochs", "2", "--stage-b-epochs", "4", "--stage-b-backbone-lr", "2e-5",
                    "--stage-b-llrd", "0.75", "--ema-decay", "0.999", "--augmentation", "mild",
                    "--asl-gamma-neg", "2", "--selection-metric", "source_stratified"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            for stage in ("smoke", "train"):
                if call_log.exists():
                    call_log.unlink()
                res = self._run_stage(stage, env)
                calls = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/train_vision_core.py"]
                self.assertEqual(len(calls), 1, msg=res.stdout + res.stderr)
                args = calls[0]
                for k in range(0, len(expected), 2):
                    pos = args.index(expected[k])
                    self.assertEqual(args[pos + 1], expected[k + 1])

    def test_12_calibrate_prints_summary_on_failure_and_keeps_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_py = shlex.quote(os.sys.executable)
            stub = f"""#!/usr/bin/env bash
if [[ "$1" == "execution/calibrate_vision_core.py" ]]; then
  out=""; prev=""
  for a in "$@"; do [[ "$prev" == "--out-dir" ]] && out="$a"; prev="$a"; done
  mkdir -p "$out"
  printf '{{"overall": "FAIL", "status": "NO_FEASIBLE_OPERATING_POINT", "operating_point": {{"rule": "study_max_z_crossfit_v1", "feasible_q_exists": false, "chosen_t": null}}}}' > "$out/go_no_go_calibrated.json"
  exit 1
fi
exec {real_py} "$@"
"""
            fake_py = _write_executable(root / "bin" / "calib_py.sh", stub)
            env = self._base_env(root, fake_py)
            res = self._run_stage("calibrate", env)
            self.assertEqual(res.returncode, 1)
            self.assertIn("Calibration overall : FAIL", res.stdout)
            self.assertIn("study_max_z_crossfit_v1", res.stdout)



    def test_13_calibrate_without_output_file_fails_even_if_exit_code_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_py = _make_recording_python(root / "bin", root / "calls.jsonl")
            env = self._base_env(root, fake_py)
            res = self._run_stage("calibrate", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("produced no go_no_go_calibrated.json", res.stdout + res.stderr)



    def test_14_study2_calibrate_test_and_cleanup_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            cdir = Path(env["CALIB_DIR"])
            cdir.mkdir(parents=True)
            (cdir / "go_no_go_calibrated.json").write_text('{"overall":"PASS_VALIDATION"}', encoding="utf-8")
            c2 = Path(env["CALIB2_DIR"]); c2.mkdir(parents=True)
            (c2 / "go_no_go_calibrated.json").write_text('{"overall":"PASS_VALIDATION"}', encoding="utf-8")
            self._run_stage("calibrate", env)
            cal = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/calibrate_vision_core.py"][0]
            self.assertEqual([cal[i + 1] for i, a in enumerate(cal) if a == "--operating-source"],
                             ["CheXpert", "PadChest-GR", "SIIM"])
            self.assertEqual([cal[i + 1] for i, a in enumerate(cal) if a == "--per-source-fa"], ["CheXpert", "PadChest-GR"])
            self.assertEqual(cal[cal.index("--gate-rule") + 1], "test_aligned_v1")
            self.assertEqual(cal[cal.index("--suppress-classes-below") + 1], "10")
            v31 = Path(env["V31_JSON"])
            v31.parent.mkdir(parents=True)
            v31.write_text("{}", encoding="utf-8")
            call_log.unlink()
            self._run_stage("test", env)
            tst = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/run_backup_test.py"][0]
            self.assertEqual(tst[tst.index("--deciding-exclude-source") + 1], "ChestX-Det")
            self.assertEqual(tst[tst.index("--decision-rule") + 1], "directives/STUDY3_AMENDMENT_A.md")
            self.assertEqual(tst[tst.index("--calib-dir") + 1], env["CALIB2_DIR"])
            self.assertEqual(tst[tst.index("--deciding-ids-file") + 1], "directives/study2_deciding_ids.json")
            self.assertTrue((REPO_ROOT / "directives" / "STUDY3_AMENDMENT_A.md").is_file())
            # cleanup removes bulky intermediates only
            img = Path(env["IMG_DIR"]); img.mkdir(parents=True); (img / "a.png").write_bytes(b"x")
            tr = Path(env["TRAIN_DIR"]); tr.mkdir(parents=True)
            for n in ("vision_core.pt", "last_state.pt", "vision_core_last.pt", "go_no_go.json"):
                (tr / n).write_bytes(b"x")
            res = self._run_stage("cleanup", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertFalse(img.exists())
            # Study 3 keeps vision_core_last.pt for diagnosis; only last_state.pt is removed.
            self.assertEqual(sorted(p.name for p in tr.iterdir()), ["go_no_go.json", "vision_core.pt", "vision_core_last.pt"])
            self.assertTrue((cdir / "go_no_go_calibrated.json").exists())

    def test_15_data_stage_fails_closed_without_nih_or_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_py = _make_recording_python(root / "bin", root / "calls.jsonl")
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            env["NIH_DIR"] = str(root / "missing_nih")
            res = self._run_stage("data", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("NIH_DIR does not exist", res.stdout + res.stderr)
            env = self._base_env(root, fake_py)
            env["MIN_FREE_GB_DATA"] = "999999"
            res = self._run_stage("data", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("GB free", res.stdout + res.stderr)

    def test_16_run_deadline_bounds_training(self) -> None:
        import time as _time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            now = int(_time.time())
            env["RUN_DEADLINE_UNIX"] = str(now + 5 * 3600)
            res = self._run_stage("train", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            tr = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/train_vision_core.py"][0]
            dl = int(float(tr[tr.index("--deadline-unix") + 1]))
            self.assertAlmostEqual(dl, now + 4 * 3600, delta=120)  # 60 min reserved for calibrate + cleanup
            self.assertIn("Run deadline", res.stdout)
            # Too little time left: refuse without calling Python.
            call_log.unlink()
            env["RUN_DEADLINE_UNIX"] = str(now + 3600 + 170 * 60)  # 170 min < MIN_TRAIN_MIN (180)
            res = self._run_stage("train", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("left for training", res.stdout + res.stderr)
            self.assertEqual(self._read_recorded_calls(call_log), [])
            env["RUN_DEADLINE_UNIX"] = "tomorrow"
            res = self._run_stage("train", env)
            self.assertNotEqual(res.returncode, 0)
            # Without a deadline, no flag (manual sessions unchanged).
            env.pop("RUN_DEADLINE_UNIX")
            res = self._run_stage("train", env)
            tr = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/train_vision_core.py"][0]
            self.assertNotIn("--deadline-unix", tr)

    def test_17_data_stage_fails_if_twin_check_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            stub = f"""#!/usr/bin/env bash
{shlex.quote(os.sys.executable)} -c 'import json,sys; open(sys.argv[1],"a").write(json.dumps(sys.argv[2:])+"\\n")' {shlex.quote(str(call_log))} "$@"
exit 0
"""
            fake_py = _write_executable(root / "bin" / "silent_py.sh", stub)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            res = self._run_stage("data", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("NIH twin check did not write", res.stdout + res.stderr)
            calls = self._read_recorded_calls(call_log)
            self.assertFalse(any(c and c[0] == "execution/build_rulebook_dataset.py" for c in calls))

    def test_18_deadline_bounds_data_build_and_timeouts_fail(self) -> None:
        import time as _time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            now = int(_time.time())
            # 11.5 h deadline: build limited to 11.5h - 60 - 180 - 20 min.
            env["RUN_DEADLINE_UNIX"] = str(now + int(11.5 * 3600))
            res = self._run_stage("data", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertIn("Data build time limit: 430 min", res.stdout.replace("429 min", "430 min"))
            # Deadline too close for data + training: refuse before building.
            shutil.rmtree(env["DATA_DIR"]); call_log.unlink()
            env["RUN_DEADLINE_UNIX"] = str(now + 4 * 3600)
            res = self._run_stage("data", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("left for the data build", res.stdout + res.stderr)
            self.assertFalse(any(c and c[0] == "execution/build_rulebook_dataset.py"
                                 for c in self._read_recorded_calls(call_log)))
        # A stalled build (timeout) fails clearly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_py = shlex.quote(os.sys.executable)
            stub = f"""#!/usr/bin/env bash
if [[ "$1" == "execution/build_rulebook_dataset.py" ]]; then exec {real_py} -c 'import time; time.sleep(30)'; fi
""" + '''if [[ "${1:-}" == "execution/nih_test_twins.py" ]]; then
  prev=""; for a in "$@"; do
    if [[ "$prev" == "--out-report" || "$prev" == "--out-exclusions" ]]; then printf '{"patient_ids": ["p1"]}' > "$a"; fi
    prev="$a"; done
fi
exit 0
'''
            fake_py = _write_executable(root / "bin" / "stall_py.sh", stub)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            env["MIN_DATA_MIN"] = "0"
            env["RUN_DEADLINE_UNIX"] = str(int(_time.time()) + (60 + 180 + 20) * 60 + 3)
            res = self._run_stage("data", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("did not finish within", res.stdout + res.stderr)
        # Train hard timeout in a deadline run is a failure (no go_no_go.json for calibrate).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slow_py = _write_executable(root / "bin" / "slow.sh",
                                        "#!/usr/bin/env bash\nexec /usr/bin/env python3 -c 'import time; time.sleep(10)'\n")
            env = self._base_env(root, slow_py)
            env["RUN_DEADLINE_UNIX"] = str(int(_time.time()) + 10 * 3600)
            env["TRAIN_TIME_LIMIT"] = "1s"
            res = self._run_stage("train", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("stopped by the hard time limit", res.stdout + res.stderr)

    def test_19_data_stage_fails_if_val_twin_check_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            stub = f"""#!/usr/bin/env bash
{shlex.quote(os.sys.executable)} -c 'import json,sys; open(sys.argv[1],"a").write(json.dumps(sys.argv[2:])+"\\n")' {shlex.quote(str(call_log))} "$@"
""" + '''if [[ "${1:-}" == "execution/nih_test_twins.py" ]]; then
  prev=""; for a in "$@"; do
    if [[ "$prev" == "--out-report" || "$prev" == "--out-exclusions" ]]; then printf '{"patient_ids": ["p1"]}' > "$a"; fi
    prev="$a"; done
fi
exit 0
'''
            fake_py = _write_executable(root / "bin" / "no_valtwin_py.sh", stub)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            res = self._run_stage("data", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("validation-twin check did not write", res.stdout + res.stderr)
            calls = self._read_recorded_calls(call_log)
            self.assertFalse(any(c and c[0] == "-c" and "validate_and_split_inputs" in c[1] for c in calls))

    def test_20_train_refuses_without_disk_headroom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            env = self._base_env(root, fake_py)
            env["MIN_FREE_GB_TRAIN"] = "999999"
            res = self._run_stage("train", env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("need at least 999999 GB free", res.stdout + res.stderr)
            self.assertFalse(any(c and c[0] == "execution/train_vision_core.py"
                                 for c in self._read_recorded_calls(call_log)))

    def test_21_recalibrate_stage_args_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            env = self._base_env(root, fake_py)
            res = self._run_stage("recalibrate", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            rc = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/recalibrate_two_stage.py"]
            self.assertEqual(len(rc), 1)
            a = rc[0]
            self.assertEqual(a[a.index("--train-output-dir") + 1], env["TRAIN_DIR"])
            self.assertEqual(a[a.index("--calib-dir") + 1], env["CALIB_DIR"])
            self.assertEqual(a[a.index("--out-dir") + 1], env["CALIB2_DIR"])
            self.assertEqual([a[i + 1] for i, x in enumerate(a) if x == "--operating-source"],
                             ["CheXpert", "PadChest-GR", "SIIM"])
            self.assertEqual(a[a.index("--suppress-classes-below") + 1], "10")
            Path(env["CALIB2_DIR"]).mkdir(parents=True)
            res2 = self._run_stage("recalibrate", env)
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("refusing to overwrite", res2.stdout + res2.stderr)

    def test_22_study4_selector_passes_rules_and_rejects_unknown_study(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            env["STUDY"] = "4"
            res = self._run_stage("data", env)  # Study 4 inputs missing -> refused before any build
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("RSNA_DIR RSNA_MAPPING_JSON SIIM_FULL_DIR CHESTXDET_DIR FISABIO_LABELS_DIR FISABIO_IMAGES_DIR",
                          res.stdout + res.stderr)
            for k in ("RSNA_DIR", "SIIM_FULL_DIR", "CHESTXDET_DIR", "FISABIO_LABELS_DIR", "FISABIO_IMAGES_DIR"):
                (root / k).mkdir()
                env[k] = str(root / k)
            (root / "map.json").write_text("[]")
            env["RSNA_MAPPING_JSON"] = str(root / "map.json")
            res = self._run_stage("data", env)  # folders exist but label files are missing -> refused early
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("has no stage_2_detailed_class_info.csv", res.stdout + res.stderr)
            for k, f in (("RSNA_DIR", "stage_2_detailed_class_info.csv"), ("SIIM_FULL_DIR", "train-rle.csv"),
                         ("FISABIO_LABELS_DIR", "train_study_level.csv"), ("FISABIO_LABELS_DIR", "train_image_level.csv")):
                (root / k / f).write_text("x\n")
            (root / "map.json").write_text("[]")
            env["RSNA_MAPPING_JSON"] = str(root / "map.json")
            env["CHESTXDET_JSON"] = str(root / "ChestX_Det_train.json")
            res = self._run_stage("data", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            calls = self._read_recorded_calls(call_log)
            b = [c for c in calls if c and c[0] == "execution/build_rulebook_dataset.py"][0]
            self.assertNotIn("--siim-pneumo", b)
            self.assertEqual(b[b.index("--max-chexpert") + 1], "75000")
            self.assertEqual(b[b.index("--chexpert-fresh-after-patient") + 1], "15810")
            self.assertEqual(b[b.index("--siim-full-dir") + 1], env["SIIM_FULL_DIR"])
            self.assertTrue(b[b.index("--siim-exclude-manifest") + 1].endswith("test_manifest.jsonl"))
            self.assertEqual(b[b.index("--rsna-dir") + 1], env["RSNA_DIR"])
            self.assertEqual(b[b.index("--rsna-mapping-json") + 1], env["RSNA_MAPPING_JSON"])
            self.assertTrue({"rsna=0", "chestx-det=0", "fisabio=0"} <=
                            {b[i + 1] for i, x in enumerate(b) if x == "--source-val-ratio"})
            self.assertEqual(b[b.index("--chestx-det-official-dir") + 1], env["CHESTXDET_DIR"])
            self.assertEqual(b[b.index("--chestx-det-labels-json") + 1], env["CHESTXDET_JSON"])
            self.assertEqual(b[b.index("--fisabio-labels-dir") + 1], env["FISABIO_LABELS_DIR"])
            self.assertEqual(b[b.index("--fisabio-images-dir") + 1], env["FISABIO_IMAGES_DIR"])
            self.assertTrue(b[b.index("--supplementary-out") + 1].endswith("supplementary_pneumonia.jsonl"))
            tw = [c for c in calls if c and c[0] == "execution/remove_val_twins.py"][0]
            self.assertEqual([tw[i + 1] for i, x in enumerate(tw) if x == "--train-source"], ["NIH-CXR14", "RSNA", "ChestX-Det"])
            qf = [c for c in calls if c and c[0] == "execution/quality_filter.py"]
            self.assertEqual(len(qf), 2)
            self.assertIn("--prune-images", qf[1])
            dup = [c for c in calls if c and c[0] == "execution/remove_test_duplicates.py"][0]
            self.assertEqual([dup[i + 1] for i, x in enumerate(dup) if x == "--expand-patient-source"], ["nih", "rsna"])
            self.assertEqual(b[b.index("--chexpert-u-ones") + 1],
                             "Atelectasis,Edema,Cardiomegaly,Enlarged Cardiomediastinum")
            self.assertEqual(b.count("--parent-ecm-from-cardiomegaly"), 1)
            res = self._run_stage("recalibrate", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            rc = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/recalibrate_two_stage.py"][0]
            self.assertEqual(rc[rc.index("--report-rule") + 1], "two_stage_f1_parent_v1")
            self.assertTrue((REPO_ROOT / "directives" / "STUDY4_PREREG.md").is_file())
            # Default stays Study 3: no parent flag, Amendment A rule.
            env3 = self._base_env(root / "s3", fake_py)
            call_log.unlink()
            _create_fake_locked_dir(root / "s3" / "locked_input")
            self.assertEqual(self._run_stage("data", env3).returncode, 0)
            b3 = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/build_rulebook_dataset.py"][0]
            self.assertNotIn("--parent-ecm-from-cardiomegaly", b3)
            self.assertIn("--siim-pneumo", b3)
            self.assertEqual(b3[b3.index("--max-chexpert") + 1], "50000")
            self.assertEqual(b3[b3.index("--chexpert-fresh-after-patient") + 1], "8024")
            self.assertNotIn("--rsna-dir", b3)
            self.assertNotIn("--chestx-det-labels-json", b3)
            self.assertFalse(any(c and c[0] == "execution/quality_filter.py" for c in self._read_recorded_calls(call_log)))
            self.assertEqual(b3[b3.index("--chexpert-u-ones") + 1], "Atelectasis,Edema")
            env["STUDY"] = "6"  # Study 5 became a valid study on 2026-12-11; 6 is the unknown example now
            bad = self._run_stage("check", env)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("STUDY must be 3, 4 or 5", bad.stderr)

    def test_23_study5_selector_drops_chestxdet_and_passes_fixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_log = root / "calls.jsonl"
            fake_py = _make_recording_python(root / "bin", call_log)
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            env["STUDY"] = "5"
            for k in ("RSNA_DIR", "SIIM_FULL_DIR", "FISABIO_LABELS_DIR", "FISABIO_IMAGES_DIR"):
                (root / k).mkdir()
                env[k] = str(root / k)
            for k, f in (("RSNA_DIR", "stage_2_detailed_class_info.csv"), ("SIIM_FULL_DIR", "train-rle.csv"),
                         ("FISABIO_LABELS_DIR", "train_study_level.csv"), ("FISABIO_LABELS_DIR", "train_image_level.csv")):
                (root / k / f).write_text("x\n")
            (root / "map.json").write_text("[]")
            env["RSNA_MAPPING_JSON"] = str(root / "map.json")
            res = self._run_stage("data", env)  # no CHESTXDET_DIR needed
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            calls = self._read_recorded_calls(call_log)
            b = [c for c in calls if c and c[0] == "execution/build_rulebook_dataset.py"][0]
            self.assertEqual(b[b.index("--max-chexpert") + 1], "140000")
            self.assertEqual(b[b.index("--chexpert-fresh-after-patient") + 1], "15810")
            self.assertIn("--padchest-unmapped-fix", b)
            self.assertIn("--chexpert-jpeg-cache", b)
            self.assertNotIn("--chestx-det-official-dir", b)
            self.assertNotIn("chestx-det=0", b)
            tw = [c for c in calls if c and c[0] == "execution/remove_val_twins.py"][0]
            self.assertEqual([tw[i + 1] for i, x in enumerate(tw) if x == "--train-source"], ["NIH-CXR14", "RSNA"])
            self.assertEqual(len([c for c in calls if c and c[0] == "execution/quality_filter.py"]), 2)
            res = self._run_stage("recalibrate", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            rc = [c for c in self._read_recorded_calls(call_log) if c and c[0] == "execution/recalibrate_two_stage.py"][0]
            self.assertIn("--exclude-uncertain", rc)
            self.assertEqual(rc[rc.index("--decision-rule") + 1], "directives/STUDY5_PREREG.md")


    def test_24_restore_links_images_from_prev_images_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_py = _make_recording_python(root / "bin", root / "calls.jsonl")
            _create_fake_locked_dir(root / "locked_input")
            env = self._base_env(root, fake_py)
            s1, s2 = root / "s1", root / "s2"
            (s1 / "vision_images" / "chexpert").mkdir(parents=True)
            (s1 / "vision_images" / "chexpert" / "a.jpg").write_bytes(b"x")
            (s2 / "vision_train").mkdir(parents=True)
            (s2 / "vision_train" / "last_state.pt").write_bytes(b"x")
            (s2 / "vision_dataset").mkdir()
            env["PREV_DIR"], env["PREV_IMAGES_DIR"] = str(s2), str(s1)
            res = self._run_stage("restore", env)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            img = Path(env["IMG_DIR"])
            self.assertTrue(img.is_symlink())
            self.assertTrue((img / "chexpert" / "a.jpg").is_file())
            self.assertTrue((Path(env["WORK"]) / "vision_train" / "last_state.pt").is_file())

if __name__ == "__main__":
    unittest.main()
