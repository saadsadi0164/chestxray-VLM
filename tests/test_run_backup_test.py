"""
ChestXStudio-VLM: Automated Offline Tests for Task 06 One-Time Locked Test Runner
Path: tests/test_run_backup_test.py

All tests use tiny offline Dinov2 models and synthetic temporary files only.
Never reads real locked test files or v3.1 results folders.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from transformers import Dinov2Config, Dinov2Model

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import execution.benchmark_baseline as benchmark_baseline
import execution.run_backup_test as rbt
from execution.calibrate_vision_core import wilson_95_interval
from execution.report_writer import write_report
from execution.run_backup_test import (
    LockedTestInputError,
    compute_exact_mcnemar,
    compute_paired_macro_sensitivity_bootstrap,
    decide_shipment,
    evaluate_decision_gates,
    main as locked_test_main,
    run_backup_test,
    validate_locked_test_inputs,
)
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX
from execution.verify_locked_testset import write_locked_hashes
from execution.vision_core import RAD_DINO_IMAGE_SIZE, RadDinoVisionCore, save_vision_core
from execution.vision_data import sha256_file
from execution.vision_inference import FINDING_CLASSES, detect_findings


def _build_tiny_vision_core(seed: int = 23) -> RadDinoVisionCore:
    torch.manual_seed(seed)
    cfg = Dinov2Config(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        mlp_ratio=2,
        image_size=RAD_DINO_IMAGE_SIZE,
        patch_size=37,
        num_channels=3,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = RadDinoVisionCore(backbone=Dinov2Model(cfg))
    with torch.no_grad():
        for p in model.global_head.parameters():
            p.zero_()
        model.spatial_head.weight.zero_()
        model.spatial_head.bias.fill_(-5.0)
        model.global_head[-1].bias.fill_(-5.0)
        # Predict Pneumothorax on every study (simple deterministic backup output)
        ptx_idx = AUX_CLASS_TO_IDX["Pneumothorax"]
        model.global_head[-1].bias[ptx_idx] = 5.0
        model.spatial_head.bias[ptx_idx] = 5.0
    model.eval()
    return model


def _write_png(path: Path, seed_val: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((256, 256), (seed_val * 37 + 40) % 220, dtype=np.uint8)
    arr[:64, :64] = (seed_val * 73 + 90) % 250
    Image.fromarray(arr, mode="L").save(path, format="PNG")
    return path


def _build_fake_locked_setup(root: Path, overall_validation: str = "PASS_VALIDATION") -> dict[str, Path]:
    train_dir = root / "train_output"
    calib_dir = root / "calib_output"
    reports_dir = root / "reports"
    images_dir = reports_dir / "test_images"
    train_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # Model & trainer go_no_go.json
    model = _build_tiny_vision_core()
    ckpt_path = train_dir / "vision_core.pt"
    save_vision_core(model, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)
    trainer_gng_path = train_dir / "go_no_go.json"
    trainer_gng_path.write_text(
        json.dumps({"vision_core_sha256": ckpt_sha, "overall": "PENDING"}, indent=2),
        encoding="utf-8",
    )

    # Thresholds & calibration reports
    thresholds = {cls: 0.5 for cls in FINDING_CLASSES}
    thresh_path = calib_dir / "thresholds.json"
    thresh_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    thresh_sha = sha256_file(thresh_path)

    cal_hashes = {
        "vision_core_pt_sha256": ckpt_sha,
        "thresholds_json_sha256": thresh_sha,
    }
    cal_rep_path = calib_dir / "calibration_report.json"
    cal_rep_path.write_text(json.dumps({"status": "OK", "hashes": cal_hashes}, indent=2), encoding="utf-8")

    gng_cal_path = calib_dir / "go_no_go_calibrated.json"
    gng_cal_path.write_text(
        json.dumps(
            {
                "overall": overall_validation,
                "auroc_gate": {"status": "PASS" if overall_validation == "PASS_VALIDATION" else "FAIL"},
                "sensitivity_gate": {
                    "status": "PASS" if overall_validation == "PASS_VALIDATION" else "FAIL",
                    "reason": None if overall_validation == "PASS_VALIDATION" else "cross_fit_failed",
                },
                "hashes": cal_hashes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Locked synthetic test manifest (4 studies: 2 PadChest, 1 ChestX-Det, 1 SIIM)
    studies_spec = [
        ("st_001", "pat_001", "PadChest-GR-test", "img_001.png", ["Pneumothorax"]),
        ("st_002", "pat_002", "ChestX-Det-test", "img_002.png", ["Effusion"]),
        ("st_003", "pat_003", "PadChest-GR-test", "img_003.png", []),
        ("st_004", "pat_004", "SIIM-Pneumothorax-test", "img_004.png", ["Pneumothorax"]),
    ]

    manifest_rows = []
    v31_records = []
    for idx, (sid, pid, src, fname, gt) in enumerate(studies_spec):
        img_p = _write_png(images_dir / fname, seed_val=idx + 1)
        manifest_rows.append({
            "study_id": sid,
            "patient_id": pid,
            "source": src,
            "image_path": f"/kaggle/tmp/other_dir/{fname}",
            "gt_findings": gt,
        })
        # v3.1 predicts empty normal report on st_001 (normal bias), correct on others
        v31_rep = write_report([]) if idx == 0 else write_report([{"label": g, "zone": None} for g in gt])
        v31_records.append({
            "study_id": sid,
            "patient_id": pid,
            "source": src,
            "image_path": f"/kaggle/working/reports/test_images/{fname}",
            "gt_findings": gt,
            "report": v31_rep,
            "latency_seconds": 0.25,
            # Supply misleading pre-scored fields to verify rescore_report_file ignores them!
            "pred_status": {"Fracture": "present"},
            "rulebook_compliant": False,
        })

    manifest_path = reports_dir / "test_manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(r) + "\n" for r in manifest_rows), encoding="utf-8")

    pids_path = reports_dir / "heldout_patient_ids.json"
    pids_path.write_text(json.dumps([r["patient_id"] for r in manifest_rows], indent=2), encoding="utf-8")

    hash_file_path = root / "locked_testset_sha256.json"
    write_locked_hashes(manifest_path, pids_path, hash_file_path, images_dir=images_dir)

    rule_path = root / "DECISION_RULE.md"
    rule_path.write_text("# Decision rule\nNormal bias < 0.15\n", encoding="utf-8")

    v31_path = root / "v3_test.json"
    v31_path.write_text(
        json.dumps(
            {
                "metadata": {"adapter": "v3.1", "llm_device": "cuda", "llm_dtype": "torch.float16"},
                "summary": {},
                "records": v31_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "train_dir": train_dir,
        "calib_dir": calib_dir,
        "reports_dir": reports_dir,
        "manifest_path": manifest_path,
        "pids_path": pids_path,
        "images_dir": images_dir,
        "hash_file_path": hash_file_path,
        "decision_rule_path": rule_path,
        "v31_path": v31_path,
        "ckpt_path": ckpt_path,
        "thresh_path": thresh_path,
        "cal_rep_path": cal_rep_path,
        "gng_cal_path": gng_cal_path,
        "trainer_gng_path": trainer_gng_path,
    }


def _make_summary(
    nb_cnt: int,
    abn_n: int,
    fa_cnt: int,
    norm_n: int,
    macro_sens: float,
    comp_cnt: int,
    total_n: int,
) -> dict[str, object]:
    return {
        "total_studies": total_n,
        "abnormal_studies": abn_n,
        "normal_studies": norm_n,
        "normal_bias_count": nb_cnt,
        "false_alarm_count": fa_cnt,
        "rulebook_compliant_count": comp_cnt,
        "normal_bias_rate": round(nb_cnt / abn_n, 4),
        "false_alarm_rate": round(fa_cnt / norm_n, 4),
        "macro_sensitivity": macro_sens,
        "rulebook_compliance": round(comp_cnt / total_n, 4),
        "per_finding": {},
    }


class TestRunBackupTest(unittest.TestCase):
    def test_01_section3_checks_fail_closed_and_valid_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base = _build_fake_locked_setup(root / "base")
            out_ok = root / "out_valid"
            res = validate_locked_test_inputs(
                base["calib_dir"],
                base["train_dir"],
                base["reports_dir"],
                base["hash_file_path"],
                base["decision_rule_path"],
                base["v31_path"],
                out_ok,
            )
            self.assertEqual(len(res["manifest_studies"]), 4)

            # 1a. Existing out_dir fails
            existing_out = root / "existing_out"
            existing_out.mkdir()
            with self.assertRaises(FileExistsError):
                validate_locked_test_inputs(
                    base["calib_dir"], base["train_dir"], base["reports_dir"],
                    base["hash_file_path"], base["decision_rule_path"], base["v31_path"], existing_out,
                )

            # 1b. Tampered image fails verify_locked_hashes
            with tempfile.TemporaryDirectory() as sub:
                d = _build_fake_locked_setup(Path(sub))
                (d["images_dir"] / "img_001.png").write_bytes(b"corrupt")
                with self.assertRaises(LockedTestInputError):
                    validate_locked_test_inputs(
                        d["calib_dir"], d["train_dir"], d["reports_dir"],
                        d["hash_file_path"], d["decision_rule_path"], d["v31_path"], Path(sub) / "out",
                    )

            # 1c. Tampered manifest or patient_ids fails verify_locked_hashes
            with tempfile.TemporaryDirectory() as sub:
                d = _build_fake_locked_setup(Path(sub))
                d["pids_path"].write_text('["tampered"]', encoding="utf-8")
                with self.assertRaises(LockedTestInputError):
                    validate_locked_test_inputs(
                        d["calib_dir"], d["train_dir"], d["reports_dir"],
                        d["hash_file_path"], d["decision_rule_path"], d["v31_path"], Path(sub) / "out",
                    )

            # 1d. Validation gate FAIL refuses run
            with tempfile.TemporaryDirectory() as sub:
                d = _build_fake_locked_setup(Path(sub), overall_validation="FAIL")
                with self.assertRaises(LockedTestInputError):
                    validate_locked_test_inputs(
                        d["calib_dir"], d["train_dir"], d["reports_dir"],
                        d["hash_file_path"], d["decision_rule_path"], d["v31_path"], Path(sub) / "out",
                    )

            # 1e. thresholds.json hash mismatch vs calibration_report or go_no_go_calibrated
            for key in ("cal_rep_path", "gng_cal_path"):
                with tempfile.TemporaryDirectory() as sub:
                    d = _build_fake_locked_setup(Path(sub))
                    obj = json.loads(d[key].read_text(encoding="utf-8"))
                    obj["hashes"]["thresholds_json_sha256"] = "0" * 64
                    d[key].write_text(json.dumps(obj), encoding="utf-8")
                    with self.assertRaises(LockedTestInputError):
                        validate_locked_test_inputs(
                            d["calib_dir"], d["train_dir"], d["reports_dir"],
                            d["hash_file_path"], d["decision_rule_path"], d["v31_path"], Path(sub) / "out",
                        )

            # 1f. vision_core.pt hash mismatch vs trainer go_no_go, calibration_report, or go_no_go_calibrated
            for key in ("trainer_gng_path", "cal_rep_path", "gng_cal_path"):
                with tempfile.TemporaryDirectory() as sub:
                    d = _build_fake_locked_setup(Path(sub))
                    obj = json.loads(d[key].read_text(encoding="utf-8"))
                    if key == "trainer_gng_path":
                        obj["vision_core_sha256"] = "1" * 64
                    else:
                        obj["hashes"]["vision_core_pt_sha256"] = "1" * 64
                    d[key].write_text(json.dumps(obj), encoding="utf-8")
                    with self.assertRaises(LockedTestInputError):
                        validate_locked_test_inputs(
                            d["calib_dir"], d["train_dir"], d["reports_dir"],
                            d["hash_file_path"], d["decision_rule_path"], d["v31_path"], Path(sub) / "out",
                        )

            # 1g. v31-results mismatches: study_id, gt_findings, patient_id, source, image basename
            mutations = [
                ("study_id", "wrong_id"),
                ("gt_findings", ["Cardiomegaly"]),
                ("patient_id", "wrong_patient"),
                ("source", "CheXpert"),
                ("image_path", "/tmp/different_name.png"),
            ]
            for field, bad_val in mutations:
                with tempfile.TemporaryDirectory() as sub:
                    d = _build_fake_locked_setup(Path(sub))
                    v31 = json.loads(d["v31_path"].read_text(encoding="utf-8"))
                    v31["records"][0][field] = bad_val
                    d["v31_path"].write_text(json.dumps(v31), encoding="utf-8")
                    with self.assertRaises(LockedTestInputError, msg=f"Did not reject v31 mismatch on {field}"):
                        validate_locked_test_inputs(
                            d["calib_dir"], d["train_dir"], d["reports_dir"],
                            d["hash_file_path"], d["decision_rule_path"], d["v31_path"], Path(sub) / "out",
                        )

    def test_02_refused_run_never_loads_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_locked_setup(root, overall_validation="FAIL")
            out_dir = root / "out_refused"

            with patch.object(rbt, "load_vision_core", side_effect=AssertionError("Model should not be loaded!")) as mock_load:
                rc = locked_test_main([
                    "--calib-dir", str(d["calib_dir"]),
                    "--train-output-dir", str(d["train_dir"]),
                    "--reports-dir", str(d["reports_dir"]),
                    "--hash-file", str(d["hash_file_path"]),
                    "--decision-rule", str(d["decision_rule_path"]),
                    "--v31-results", str(d["v31_path"]),
                    "--out-dir", str(out_dir),
                    "--device", "cpu",
                ])
            self.assertNotEqual(rc, 0)
            mock_load.assert_not_called()
            self.assertFalse(out_dir.exists())

    def test_03_second_run_refused_and_sentinel_written_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_locked_setup(root)
            out_dir = root / "out_once"

            sentinel_seen_before_detect: list[bool] = []
            orig_detect = detect_findings

            def _spy_detect(model, img_p, thresholds, device=None):
                sentinel_seen_before_detect.append((out_dir / "TEST_RUN_STARTED.json").is_file())
                return orig_detect(model, img_p, thresholds, device=device)

            with patch.object(rbt, "detect_findings", side_effect=_spy_detect):
                run_backup_test(
                    d["calib_dir"], d["train_dir"], d["reports_dir"],
                    d["hash_file_path"], d["decision_rule_path"], d["v31_path"], out_dir, device="cpu",
                )

            self.assertEqual(len(sentinel_seen_before_detect), 4)
            self.assertTrue(all(sentinel_seen_before_detect))
            self.assertTrue((out_dir / "TEST_RUN_STARTED.json").is_file())

            # Second run into the same out_dir is refused
            with self.assertRaises(FileExistsError):
                run_backup_test(
                    d["calib_dir"], d["train_dir"], d["reports_dir"],
                    d["hash_file_path"], d["decision_rule_path"], d["v31_path"], out_dir, device="cpu",
                )

    def test_04_preregistration_hashes_and_written_before_first_detect(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_locked_setup(root)
            out_dir = root / "out_prereg"

            prereg_seen_before_detect: list[bool] = []
            orig_detect = detect_findings

            def _spy_detect(model, img_p, thresholds, device=None):
                prereg_seen_before_detect.append((out_dir / "preregistration.json").is_file())
                return orig_detect(model, img_p, thresholds, device=device)

            with patch.object(rbt, "detect_findings", side_effect=_spy_detect):
                run_backup_test(
                    d["calib_dir"], d["train_dir"], d["reports_dir"],
                    d["hash_file_path"], d["decision_rule_path"], d["v31_path"], out_dir, device="cpu",
                )

            self.assertTrue(all(prereg_seen_before_detect))
            prereg = json.loads((out_dir / "preregistration.json").read_text(encoding="utf-8"))
            repo_root = Path(__file__).resolve().parent.parent
            expected_hashes = {
                "decision_rule_md_sha256": sha256_file(d["decision_rule_path"]),
                "thresholds_json_sha256": sha256_file(d["thresh_path"]),
                "vision_core_pt_sha256": sha256_file(d["ckpt_path"]),
                "test_manifest_jsonl_sha256": sha256_file(d["manifest_path"]),
                "heldout_patient_ids_json_sha256": sha256_file(d["pids_path"]),
                "locked_hash_file_json_sha256": sha256_file(d["hash_file_path"]),
                "report_writer_py_sha256": sha256_file(repo_root / "execution" / "report_writer.py"),
                "report_parser_py_sha256": sha256_file(repo_root / "execution" / "report_parser.py"),
                "benchmark_baseline_py_sha256": sha256_file(repo_root / "execution" / "benchmark_baseline.py"),
                "vision_inference_py_sha256": sha256_file(repo_root / "execution" / "vision_inference.py"),
                "run_backup_test_py_sha256": sha256_file(repo_root / "execution" / "run_backup_test.py"),
            }
            for k, expected_sha in expected_hashes.items():
                self.assertEqual(prereg["hashes"][k], expected_sha.lower(), k)

            self.assertEqual(prereg["gates"]["normal_bias_rate_lt"], 0.15)
            self.assertEqual(prereg["gates"]["macro_sensitivity_ge"], 0.60)
            self.assertEqual(prereg["gates"]["false_alarm_rate_lt"], 0.25)
            self.assertEqual(prereg["gates"]["rulebook_compliance_ge"], 0.95)

    def test_05_backup_scoring_equals_rescore_and_reports_jsonl_minimal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_locked_setup(root)
            out_dir = root / "out_score"

            run_backup_test(
                d["calib_dir"], d["train_dir"], d["reports_dir"],
                d["hash_file_path"], d["decision_rule_path"], d["v31_path"], out_dir, device="cpu",
            )

            rep_lines = [
                json.loads(l)
                for l in (out_dir / "backup_reports.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(rep_lines), 4)
            for row in rep_lines:
                self.assertEqual(set(row.keys()), {"study_id", "report"})

            backup_test = json.loads((out_dir / "backup_test.json").read_text(encoding="utf-8"))
            re_in = root / "manual_reinput.json"
            re_out = root / "manual_rescored.json"
            manifest_studies = benchmark_baseline.load_manifest(d["manifest_path"])
            rep_by_id = {r["study_id"]: r["report"] for r in rep_lines}
            re_in.write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "records": [
                            {
                                "study_id": s["study_id"],
                                "patient_id": s["patient_id"],
                                "source": s["source"],
                                "image_path": str(d["images_dir"] / Path(s["image_path"]).name),
                                "gt_findings": s["gt_findings"],
                                "report": rep_by_id[s["study_id"]],
                                "latency_seconds": 0.0,
                            }
                            for s in manifest_studies
                        ],
                    }
                ),
                encoding="utf-8",
            )
            manual = benchmark_baseline.rescore_report_file(re_in, re_out)
            self.assertEqual(backup_test["summary"], manual["summary"])

    def test_06_decision_rule_outcomes_and_exact_boundaries(self) -> None:
        passing = _make_summary(14, 100, 24, 100, 0.60, 95, 100)  # nb=0.14, fa=0.24, sens=0.60, comp=0.95
        failing_nb = _make_summary(15, 100, 10, 100, 0.80, 100, 100)  # nb=0.15 FAILS (< 0.15)
        failing_sens = _make_summary(10, 100, 10, 100, 0.5999, 100, 100)  # sens=0.5999 FAILS (>= 0.60)
        failing_fa = _make_summary(10, 100, 25, 100, 0.80, 100, 100)  # fa=0.25 FAILS (< 0.25)
        failing_comp = _make_summary(10, 100, 10, 100, 0.80, 94, 100)  # comp=0.94 FAILS (>= 0.95)

        g_pass = evaluate_decision_gates(passing, is_backup=True)
        self.assertTrue(g_pass["all_passed"])
        self.assertEqual(g_pass["rulebook_compliance"]["note"], "automatic for template reports")

        self.assertFalse(evaluate_decision_gates(failing_nb)["normal_bias"]["pass"])
        self.assertFalse(evaluate_decision_gates(failing_nb)["all_passed"])
        self.assertFalse(evaluate_decision_gates(failing_sens)["macro_sensitivity"]["pass"])
        self.assertFalse(evaluate_decision_gates(failing_fa)["false_alarm"]["pass"])
        self.assertFalse(evaluate_decision_gates(failing_comp)["rulebook_compliance"]["pass"])

        # Exact boundary passes
        self.assertTrue(evaluate_decision_gates(_make_summary(1499, 10000, 2499, 10000, 0.60, 95, 100))["all_passed"])

        # All three decision outcomes
        self.assertEqual(decide_shipment(g_pass, evaluate_decision_gates(failing_nb)), "SHIP_V31")
        self.assertEqual(decide_shipment(g_pass, g_pass), "SHIP_V31")
        self.assertEqual(decide_shipment(evaluate_decision_gates(failing_nb), g_pass), "SHIP_BACKUP")
        self.assertEqual(decide_shipment(evaluate_decision_gates(failing_nb), evaluate_decision_gates(failing_fa)), "SHIP_NEITHER")

    def test_07_mcnemar_wilson_hand_calc_and_paired_bootstrap_deterministic(self) -> None:
        # Discordant pairs: b=8 (v31=True, bak=False), c=2 (v31=False, bak=True), n_disc=10
        # Two-sided exact binomial p = 2 * (C(10,0)+C(10,1)+C(10,2)) / 2^10 = 2 * 56 / 1024 = 112 / 1024
        v31_f = [True] * 8 + [False] * 2 + [True] * 3 + [False] * 5
        bak_f = [False] * 8 + [True] * 2 + [True] * 3 + [False] * 5
        mc = compute_exact_mcnemar(v31_f, bak_f)
        self.assertEqual(mc["v31_only"], 8)
        self.assertEqual(mc["backup_only"], 2)
        self.assertEqual(mc["discordant_total"], 10)
        self.assertAlmostEqual(mc["p_value_two_sided"], 112.0 / 1024.0, places=12)

        # Zero discordant pairs -> p = 1.0
        self.assertEqual(compute_exact_mcnemar([True, False], [True, False])["p_value_two_sided"], 1.0)

        # Wilson 95% interval hand check for k=3, n=10
        w = wilson_95_interval(3, 10)
        z = 1.959963984540054
        z2 = z * z
        denom = 1.0 + z2 / 10.0
        center = (0.3 + z2 / 20.0) / denom
        half = (z * math.sqrt(0.3 * 0.7 / 10.0 + z2 / 400.0)) / denom
        self.assertAlmostEqual(w["ci_low"], center - half, places=6)
        self.assertAlmostEqual(w["ci_high"], center + half, places=6)

        # Paired bootstrap deterministic for seed 42
        recs_v31 = [
            {"study_id": "s1", "gt_findings": ["Pneumothorax"], "pred_findings": []},
            {"study_id": "s2", "gt_findings": ["Effusion"], "pred_findings": ["Effusion"]},
            {"study_id": "s3", "gt_findings": ["Pneumothorax"], "pred_findings": ["Pneumothorax"]},
            {"study_id": "s4", "gt_findings": ["Effusion"], "pred_findings": []},
        ]
        recs_bak = [
            {"study_id": "s1", "gt_findings": ["Pneumothorax"], "pred_findings": ["Pneumothorax"]},
            {"study_id": "s2", "gt_findings": ["Effusion"], "pred_findings": ["Effusion"]},
            {"study_id": "s3", "gt_findings": ["Pneumothorax"], "pred_findings": ["Pneumothorax"]},
            {"study_id": "s4", "gt_findings": ["Effusion"], "pred_findings": ["Effusion"]},
        ]
        pb1 = compute_paired_macro_sensitivity_bootstrap(recs_v31, recs_bak, n_resamples=1000, seed=42)
        pb2 = compute_paired_macro_sensitivity_bootstrap(recs_v31, recs_bak, n_resamples=1000, seed=42)
        self.assertEqual(pb1, pb2)
        self.assertAlmostEqual(pb1["point_difference"], 0.5, places=12)

    def test_09_study2_subset_end_to_end_and_guards(self) -> None:
        import hashlib
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_locked_setup(root)
            ids = ["st_001", "st_003", "st_004"]  # every study except the ChestX-Det one
            ids_file = root / "study2_deciding_ids.json"
            ids_file.write_text(json.dumps({
                "exclude_sources": ["ChestX-Det"], "count": 3, "study_ids": ids,
                "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}), encoding="utf-8")
            prereg = root / "STUDY2_PREREG.md"
            prereg.write_text("# Study 2\n", encoding="utf-8")
            common = [d["calib_dir"], d["train_dir"], d["reports_dir"], d["hash_file_path"]]

            # Wrong rule file for a deciding subset: refused before any output exists.
            out_bad = root / "out_bad_rule"
            with self.assertRaises(ValueError):
                run_backup_test(*common, d["decision_rule_path"], d["v31_path"], out_bad, device="cpu",
                                deciding_exclude_sources=("ChestX-Det",), deciding_ids_file=ids_file)
            self.assertFalse(out_bad.exists())
            # Tampered IDs file: refused before any output exists.
            bad_ids = root / "bad_ids.json"
            bad_ids.write_text(json.dumps({"exclude_sources": ["ChestX-Det"], "count": 2,
                                           "study_ids": ids[:2], "sha256": "0" * 64}), encoding="utf-8")
            out_bad2 = root / "out_bad_ids"
            with self.assertRaises(ValueError):
                run_backup_test(*common, prereg, d["v31_path"], out_bad2, device="cpu",
                                deciding_exclude_sources=("ChestX-Det",), deciding_ids_file=bad_ids)
            self.assertFalse(out_bad2.exists())

            # Study 2 rule without the subset flags: refused (never silently decided on all 300).
            out_bad3 = root / "out_bad_flags"
            with self.assertRaises(ValueError):
                run_backup_test(*common, prereg, d["v31_path"], out_bad3, device="cpu")
            with self.assertRaises(ValueError):
                run_backup_test(*common, prereg, d["v31_path"], out_bad3, device="cpu",
                                deciding_exclude_sources=("ChestX-Det",))
            self.assertFalse(out_bad3.exists())

            out_dir = root / "out_study2"
            res = run_backup_test(*common, prereg, d["v31_path"], out_dir, device="cpu",
                                  deciding_exclude_sources=("ChestX-Det",), deciding_ids_file=ids_file)
            dec = json.loads((out_dir / "decision.json").read_text(encoding="utf-8"))
            self.assertEqual(dec["decision_rule"], "STUDY2_PREREG.md")
            self.assertIn(dec["decision"], ("SHIP_BACKUP", "SHIP_NEITHER"))
            self.assertEqual(dec["deciding_set"]["studies"], 3)
            self.assertEqual(dec["deciding_set"]["macro_sensitivity_min_support"], 5)
            self.assertEqual(dec["full_set_non_deciding"]["studies"], 4)
            self.assertIn("full_set_non_deciding", dec)
            pr = json.loads((out_dir / "preregistration.json").read_text(encoding="utf-8"))
            self.assertEqual(pr["hashes"]["decision_rule_md_sha256"], sha256_file(prereg))
            self.assertEqual(pr["deciding_set"]["registered_file"]["count"], 3)
            self.assertIsInstance(res, dict)

    def test_08_inputs_byte_identical_after_end_to_end_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_locked_setup(root)
            out_dir = root / "out_e2e"

            before = {
                "v31": d["v31_path"].read_bytes(),
                "manifest": d["manifest_path"].read_bytes(),
                "pids": d["pids_path"].read_bytes(),
                "hash_file": d["hash_file_path"].read_bytes(),
            }

            rc = locked_test_main([
                "--calib-dir", str(d["calib_dir"]),
                "--train-output-dir", str(d["train_dir"]),
                "--reports-dir", str(d["reports_dir"]),
                "--hash-file", str(d["hash_file_path"]),
                "--decision-rule", str(d["decision_rule_path"]),
                "--v31-results", str(d["v31_path"]),
                "--out-dir", str(out_dir),
                "--device", "cpu",
            ])
            self.assertEqual(rc, 0)

            self.assertEqual(d["v31_path"].read_bytes(), before["v31"])
            self.assertEqual(d["manifest_path"].read_bytes(), before["manifest"])
            self.assertEqual(d["pids_path"].read_bytes(), before["pids"])
            self.assertEqual(d["hash_file_path"].read_bytes(), before["hash_file"])

            for fname in (
                "TEST_RUN_STARTED.json",
                "preregistration.json",
                "backup_reports.jsonl",
                "backup_test.json",
                "v31_rescored.json",
                "decision.json",
                "backup_vs_v31.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing output file {fname}")

            md = (out_dir / "backup_vs_v31.md").read_text(encoding="utf-8")
            self.assertIn("Locked Test Decision:", md)
            self.assertIn("v31_rescored", md)
            self.assertIn("backup_test", md)
            self.assertIn("automatic for template reports", md)

            # Verify v31_rescored ignored bogus pre-scored pred_status/rulebook_compliant
            v31_re = json.loads((out_dir / "v31_rescored.json").read_text(encoding="utf-8"))
            self.assertEqual(v31_re["records"][0]["normal_bias"], True)
            self.assertEqual(v31_re["records"][1]["pred_findings"], ["Effusion"])
            self.assertTrue(v31_re["records"][1]["rulebook_compliant"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
