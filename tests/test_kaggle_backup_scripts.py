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
            "TEST_DIR": str(work / "vision_test"),
            "LOCKED_DIR": str(root / "locked_input"),
            "V31_JSON": str(root / "v31_input" / "v3_test.json"),
            "PYTHON_BIN": str(py_bin),
        })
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
            self.assertEqual(build_args[build_args.index("--val-ratio") + 1], "0.20")
            while i < len(v3_flags):
                flag = v3_flags[i]
                if flag == "--chestx-det":
                    i += 1
                    continue
                self.assertIn(flag, build_args, msg=f"Missing v3.1 flag {flag}")
                if flag == "--exclude-patients-json":
                    pos = build_args.index(flag)
                    self.assertEqual(build_args[pos + 1], str(locked / "heldout_patient_ids.json"))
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
                ["--report", str(Path(env["DATA_DIR"]) / "test_duplicate_check.json"), "--data-dir", env["DATA_DIR"]],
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

            # Preflight runs at end of data
            self.assertTrue(any(c and c[0] == "-c" and "validate_and_split_inputs" in c[1] for c in calls))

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
            calib_dir = Path(env["CALIB_DIR"])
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
                "--calib-dir": env["CALIB_DIR"],
                "--train-output-dir": env["TRAIN_DIR"],
                "--reports-dir": str(locked),
                "--hash-file": "directives/locked_testset_sha256.json",
                "--decision-rule": "directives/DECISION_RULE.md",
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

            for stage in ("check", "data", "preflight", "smoke", "train", "calibrate", "test", "restore"):
                sroot = root / f"s_{stage}"
                _create_fake_locked_dir(sroot / "locked_input")
                env = self._base_env(sroot, fake_py)
                if stage == "test":
                    cdir = Path(env["CALIB_DIR"])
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
            cdir = Path(env["CALIB_DIR"])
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
            Path(env_v0["CALIB_DIR"]).mkdir(parents=True)
            (Path(env_v0["CALIB_DIR"]) / "go_no_go_calibrated.json").write_text(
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
        expected = ["--stage-a-epochs", "4", "--stage-b-epochs", "4", "--stage-b-backbone-lr", "1e-5",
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


if __name__ == "__main__":
    unittest.main()
