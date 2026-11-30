"""
ChestXStudio-VLM: Automated Offline Tests for Task 05 Calibration & Validation Gates
Path: tests/test_calibrate_vision_core.py
"""

from __future__ import annotations

import builtins
import copy
import json
import math
import os
import random
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from execution.vision_data import canonical_source
from PIL import Image
import torch
from transformers import Dinov2Config, Dinov2Model

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import execution.benchmark_baseline as benchmark_baseline
from execution.calibrate_vision_core import (
    DECIDING_FINDINGS,
    Q_GRID_SIZE,
    Q_MAX,
    Q_MIN,
    CalibrationInputError,
    assign_calib_fold,
    build_calibrated_go_no_go,
    build_q_grid,
    build_source_auroc_diagnostics,
    build_t_grid,
    compute_max_z_thresholds,
    compute_patient_bootstrap_upper_bounds,
    compute_quantile_thresholds,
    main as calibrate_main,
    run_calibration,
    run_cross_fitting,
    select_operating_point,
    select_operating_point_crossfit,
    validate_calibration_inputs,
)
from execution.ensemble_cad import localize_from_cam_grid
from execution.report_parser import parse_report_findings
from execution.report_writer import write_report
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX
from execution.vision_core import RAD_DINO_IMAGE_SIZE, RadDinoVisionCore, save_vision_core
from execution.vision_data import patient_split_bucket, sha256_file
from execution.vision_inference import FINDING_CLASSES, detect_findings, load_thresholds
from execution.vision_metrics import PRIORITY_GROUPS, evaluate_val_select


def _build_tiny_vision_core(seed: int = 19) -> RadDinoVisionCore:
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
    bb = Dinov2Model(cfg)
    model = RadDinoVisionCore(backbone=bb)
    model.eval()
    return model


def _write_png(path: Path, value: int, pattern: str = "ramp", size: tuple[int, int] = (512, 384)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    if pattern == "ramp":
        # Smooth non-linear vertical ramp whose shape survives [p1, p99] percentile normalization
        gamma = 0.7 + (float(value % 100) * 0.03)
        y = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
        ramp = (y ** gamma) * 250.0
        arr = np.broadcast_to(ramp, (h, w)).astype(np.uint8).copy()
    elif pattern == "split_lr":
        arr = np.full((h, w), 15, dtype=np.uint8)
        arr[:, : w // 2] = max(120, min(255, value))
    else:
        arr = np.full((h, w), 20, dtype=np.uint8)
        arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = max(120, min(255, value))
    Image.fromarray(arr, mode="L").save(path, format="PNG")
    return str(path)


def _pick_ids_for_calib_folds(fold_target: str, count: int, prefix: str) -> list[str]:
    found: list[str] = []
    idx = 0
    while len(found) < count:
        cand = f"{prefix}_{idx:04d}"
        if patient_split_bucket(cand) == "val_calib" and assign_calib_fold(cand) == fold_target:
            found.append(cand)
        idx += 1
    return found


def _pick_ids_for_select(count: int, prefix: str) -> list[str]:
    found: list[str] = []
    idx = 0
    while len(found) < count:
        cand = f"{prefix}_{idx:04d}"
        if patient_split_bucket(cand) == "val_select":
            found.append(cand)
        idx += 1
    return found


def _configure_separable_model(
    model: RadDinoVisionCore,
    normal_img_path: str,
    abnormal_img_path: str,
) -> None:
    """Sets final Linear layer weights so abnormal_img yields high positive logits and normal_img yields low logits."""
    from execution.vision_core import preprocess_for_vision_core

    model.eval()
    with torch.no_grad():
        x_norm = preprocess_for_vision_core(normal_img_path, image_size=model.image_size).unsqueeze(0)
        x_abn = preprocess_for_vision_core(abnormal_img_path, image_size=model.image_size).unsqueeze(0)

        def _global_feat(x: torch.Tensor) -> torch.Tensor:
            out = model.backbone(pixel_values=x)
            hidden = out.last_hidden_state
            n_p = (model.image_size // model.patch_size) ** 2
            cls_tok = hidden[:, 0, :]
            patch_toks = hidden[:, -n_p:, :]
            feat = torch.cat([cls_tok, patch_toks.mean(dim=1), patch_toks.max(dim=1).values], dim=-1)
            return model.global_head[0](feat)

        f_norm = _global_feat(x_norm)[0]
        f_abn = _global_feat(x_abn)[0]
        direction = f_abn - f_norm
        direction = direction / (direction.norm() + 1e-8)

        # Force spatial head to neutral constant so fused logit = 0.7*global + 0.3*(-4.0)
        model.spatial_head.weight.zero_()
        model.spatial_head.bias.fill_(-4.0)

        lin = model.global_head[-1]
        mid_proj = 0.5 * float(torch.dot(direction, f_abn + f_norm).item())
        gain = 10.0 / max(1e-4, float(torch.dot(direction, f_abn - f_norm).item()))

        for c_idx in range(len(model.classes)):
            lin.weight[c_idx] = direction * gain
            lin.bias[c_idx] = -gain * mid_proj


def _build_fake_trainer_dir(
    root: Path,
    val_select_auroc: float = 0.91,
    make_separable: bool = True,
) -> dict[str, Path]:
    train_dir = root / "train_output"
    train_dir.mkdir(parents=True, exist_ok=True)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    sel_pids = _pick_ids_for_select(3, "sel_pat")
    fold_a_pids = _pick_ids_for_calib_folds("A", 19, "cal_a")
    fold_b_pids = _pick_ids_for_calib_folds("B", 19, "cal_b")

    all_priority_a = [
        "Pneumothorax",
        "Effusion",
        "Consolidation",
        "Cardiomegaly",
        "Edema",
        "Nodule",
        "Atelectasis",
        "Fracture",
    ]
    all_priority_b = [
        "Pneumothorax",
        "Effusion",
        "Consolidation",
        "Cardiomegaly",
        "Edema",
        "Mass",
        "Atelectasis",
        "Fracture",
    ]

    norm_img = _write_png(img_dir / "norm_base.png", value=40, pattern="ramp")
    abn_img = _write_png(img_dir / "abn_base.png", value=235, pattern="split_lr")

    val_select_records = [
        {
            "study_id": "vs_001",
            "source": "PadChest-GR-val",
            "patient_id": sel_pids[0],
            "group_id": sel_pids[0],
            "image_path": abn_img,
            "labels": list(all_priority_a),
        },
        {
            "study_id": "vs_002",
            "source": "PadChest-GR-val",
            "patient_id": sel_pids[1],
            "group_id": sel_pids[1],
            "image_path": norm_img,
            "labels": [],
        },
        {
            "study_id": "vs_003",
            "source": "CheXpert",
            "patient_id": sel_pids[2],
            "group_id": sel_pids[2],
            "image_path": norm_img,
            "labels": [],
            "uncertain_labels": [],
        },
    ]

    # Build fold A & fold B with all 8 priority groups in val_calib, 16 distinct normals per fold, + SIIM + CheXpert
    val_calib_records: list[dict[str, object]] = [
        # Fold A abnormals (3 studies covering all 8 priority groups + SIIM)
        {
            "study_id": "vc_a_abn1",
            "source": "PadChest-GR-val",
            "patient_id": fold_a_pids[0],
            "group_id": fold_a_pids[0],
            "image_path": _write_png(img_dir / "vc_a_abn1.png", value=235, pattern="split_lr"),
            "labels": list(all_priority_a),
        },
        {
            "study_id": "vc_a_abn2",
            "source": "ChestX-Det-val",
            "patient_id": fold_a_pids[1],
            "group_id": fold_a_pids[1],
            "image_path": _write_png(img_dir / "vc_a_abn2.png", value=230, pattern="split_lr"),
            "labels": ["Pneumothorax", "Effusion", "Cardiomegaly", "Mass"],
        },
        {
            "study_id": "vc_a_siim",
            "source": "SIIM-Pneumothorax-val",
            "patient_id": fold_a_pids[2],
            "group_id": fold_a_pids[2],
            "image_path": _write_png(img_dir / "vc_a_siim.png", value=240, pattern="split_lr"),
            "labels": ["Pneumothorax"],
        },
        # Fold B abnormals (3 studies covering all 8 priority groups)
        {
            "study_id": "vc_b_abn1",
            "source": "PadChest-GR-val",
            "patient_id": fold_b_pids[0],
            "group_id": fold_b_pids[0],
            "image_path": _write_png(img_dir / "vc_b_abn1.png", value=238, pattern="split_lr"),
            "labels": list(all_priority_b),
        },
        {
            "study_id": "vc_b_abn2",
            "source": "CheXpert",
            "patient_id": fold_b_pids[1],
            "group_id": fold_b_pids[1],
            "image_path": _write_png(img_dir / "vc_b_abn2.png", value=232, pattern="split_lr"),
            "labels": ["Cardiomegaly", "Edema", "Effusion"],
            "uncertain_labels": [],
        },
        {
            "study_id": "vc_b_abn3",
            "source": "ChestX-Det-val",
            "patient_id": fold_b_pids[2],
            "group_id": fold_b_pids[2],
            "image_path": _write_png(img_dir / "vc_b_abn3.png", value=242, pattern="split_lr"),
            "labels": ["Consolidation", "Atelectasis", "Fracture", "Nodule"],
        },
    ]

    for n_i in range(16):
        is_chx_a = n_i % 3 == 2
        rec_a: dict[str, object] = {
            "study_id": f"vc_a_norm_{n_i}",
            "source": "CheXpert" if is_chx_a else "PadChest-GR-val",
            "patient_id": fold_a_pids[3 + n_i],
            "group_id": fold_a_pids[3 + n_i],
            "image_path": _write_png(img_dir / f"vc_a_norm_{n_i}.png", value=10 + 2 * n_i, pattern="ramp"),
            "labels": [],
        }
        if is_chx_a:
            rec_a["uncertain_labels"] = []
        val_calib_records.append(rec_a)

        is_chx_b = n_i % 3 == 2
        rec_b: dict[str, object] = {
            "study_id": f"vc_b_norm_{n_i}",
            "source": "CheXpert" if is_chx_b else "PadChest-GR-val",
            "patient_id": fold_b_pids[3 + n_i],
            "group_id": fold_b_pids[3 + n_i],
            "image_path": _write_png(img_dir / f"vc_b_norm_{n_i}.png", value=11 + 2 * n_i, pattern="ramp"),
            "labels": [],
        }
        if is_chx_b:
            rec_b["uncertain_labels"] = []
        val_calib_records.append(rec_b)

    model = _build_tiny_vision_core(seed=19)
    if make_separable:
        _configure_separable_model(model, norm_img, abn_img)

    ckpt_path = train_dir / "vision_core.pt"
    save_vision_core(model, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    val_select_path = train_dir / "val_select.jsonl"
    val_calib_path = train_dir / "val_calib.jsonl"
    val_select_path.write_text("".join(json.dumps(r) + "\n" for r in val_select_records), encoding="utf-8")
    val_calib_path.write_text("".join(json.dumps(r) + "\n" for r in val_calib_records), encoding="utf-8")

    split_hashes = {
        "val_select_jsonl": {"sha256": sha256_file(val_select_path), "rows": len(val_select_records)},
        "val_calib_jsonl": {"sha256": sha256_file(val_calib_path), "rows": len(val_calib_records)},
    }

    manifest = {
        "splits": split_hashes,
    }
    manifest_path = train_dir / "data_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    go_no_go = {
        "auroc_gate": {
            "threshold": 0.85,
            "value": float(val_select_auroc),
            "split": "val_select",
            "status": "FAIL" if val_select_auroc < 0.85 else "PROVISIONAL_SELECTION_SPLIT",
        },
        "sensitivity_gate": {
            "threshold": 0.72,
            "value": None,
            "status": "PENDING_TASK4",
        },
        "overall": "FAIL" if val_select_auroc < 0.85 else "PENDING",
        "selected_epoch": 5,
        "vision_core_sha256": ckpt_sha,
        "split_hashes": split_hashes,
    }
    go_no_go_path = train_dir / "go_no_go.json"
    go_no_go_path.write_text(json.dumps(go_no_go, indent=2), encoding="utf-8")

    run_config_path = train_dir / "run_config.json"
    run_config_path.write_text(json.dumps({"dry_run": False}, indent=2), encoding="utf-8")

    return {
        "train_dir": train_dir,
        "ckpt_path": ckpt_path,
        "val_select_path": val_select_path,
        "val_calib_path": val_calib_path,
        "manifest_path": manifest_path,
        "go_no_go_path": go_no_go_path,
        "run_config_path": run_config_path,
    }


def _make_synthetic_studies(
    n_norm: int,
    n_abn: int,
    labels_per_abn: list[list[str]] | None = None,
    source_norm: str = "PadChest-GR-val",
    source_abn: str = "PadChest-GR-val",
    prefix: str = "syn",
) -> list[dict[str, Any]]:
    studies: list[dict[str, Any]] = []
    for i in range(n_norm):
        studies.append({
            "study_id": f"{prefix}_norm_{i}",
            "patient_key": f"{prefix}_p_norm_{i}",
            "patient_id": f"{prefix}_p_norm_{i}",
            "source": source_norm,
            "image_path": f"/tmp/unused_{i}.png",
            "gt_findings": [],
            "gt_is_normal": True,
        })
    for i in range(n_abn):
        lbls = list(labels_per_abn[i]) if labels_per_abn is not None else ["Pneumothorax"]
        studies.append({
            "study_id": f"{prefix}_abn_{i}",
            "patient_key": f"{prefix}_p_abn_{i}",
            "patient_id": f"{prefix}_p_abn_{i}",
            "source": source_abn,
            "image_path": f"/tmp/unused_abn_{i}.png",
            "gt_findings": sorted(lbls),
            "gt_is_normal": len(lbls) == 0,
        })
    return studies


class TestCalibrateVisionCore(unittest.TestCase):
    def test_01_input_checks_fail_closed_and_valid_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base = _build_fake_trainer_dir(root / "base")
            valid_out = root / "out_valid"
            res = validate_calibration_inputs(base["train_dir"], valid_out)
            self.assertEqual(len(res["val_calib_studies"]), 38)

            # Existing empty out_dir is accepted
            empty_out = root / "out_empty"
            empty_out.mkdir()
            validate_calibration_inputs(base["train_dir"], empty_out)

            # Non-empty out_dir fails
            non_empty = root / "out_non_empty"
            non_empty.mkdir()
            (non_empty / "existing.txt").write_text("hi", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                validate_calibration_inputs(base["train_dir"], non_empty)

            # Missing each required file fails
            for req in ("vision_core.pt", "val_calib.jsonl", "val_select.jsonl", "go_no_go.json", "data_split_manifest.json"):
                with tempfile.TemporaryDirectory() as sub:
                    sub_p = Path(sub)
                    d = _build_fake_trainer_dir(sub_p)
                    (d["train_dir"] / req).unlink()
                    with self.assertRaises(FileNotFoundError):
                        validate_calibration_inputs(d["train_dir"], sub_p / "out")

            # vision_core.pt SHA mismatch
            with tempfile.TemporaryDirectory() as sub:
                sub_p = Path(sub)
                d = _build_fake_trainer_dir(sub_p)
                gng = json.loads(d["go_no_go_path"].read_text(encoding="utf-8"))
                gng["vision_core_sha256"] = "0" * 64
                d["go_no_go_path"].write_text(json.dumps(gng), encoding="utf-8")
                with self.assertRaises(CalibrationInputError):
                    validate_calibration_inputs(d["train_dir"], sub_p / "out")

            # val_calib SHA mismatch vs manifest and vs go_no_go
            for target_key in ("manifest_path", "go_no_go_path"):
                with tempfile.TemporaryDirectory() as sub:
                    sub_p = Path(sub)
                    d = _build_fake_trainer_dir(sub_p)
                    obj = json.loads(d[target_key].read_text(encoding="utf-8"))
                    key_root = "splits" if target_key == "manifest_path" else "split_hashes"
                    obj[key_root]["val_calib_jsonl"]["sha256"] = "a" * 64
                    d[target_key].write_text(json.dumps(obj), encoding="utf-8")
                    with self.assertRaises(CalibrationInputError):
                        validate_calibration_inputs(d["train_dir"], sub_p / "out")

            # val_select SHA mismatch vs manifest and vs go_no_go
            for target_key in ("manifest_path", "go_no_go_path"):
                with tempfile.TemporaryDirectory() as sub:
                    sub_p = Path(sub)
                    d = _build_fake_trainer_dir(sub_p)
                    obj = json.loads(d[target_key].read_text(encoding="utf-8"))
                    key_root = "splits" if target_key == "manifest_path" else "split_hashes"
                    obj[key_root]["val_select_jsonl"]["sha256"] = "b" * 64
                    d[target_key].write_text(json.dumps(obj), encoding="utf-8")
                    with self.assertRaises(CalibrationInputError):
                        validate_calibration_inputs(d["train_dir"], sub_p / "out")

            # Dry-run flags fail (both go_no_go and run_config)
            for target_key in ("go_no_go_path", "run_config_path"):
                with tempfile.TemporaryDirectory() as sub:
                    sub_p = Path(sub)
                    d = _build_fake_trainer_dir(sub_p)
                    obj = json.loads(d[target_key].read_text(encoding="utf-8"))
                    obj["dry_run"] = True
                    d[target_key].write_text(json.dumps(obj), encoding="utf-8")
                    with self.assertRaises(CalibrationInputError):
                        validate_calibration_inputs(d["train_dir"], sub_p / "out")

            # Patient overlap between val_calib and val_select fails (with updated hashes!)
            with tempfile.TemporaryDirectory() as sub:
                sub_p = Path(sub)
                d = _build_fake_trainer_dir(sub_p)
                sel_rows = [json.loads(l) for l in d["val_select_path"].read_text(encoding="utf-8").splitlines() if l.strip()]
                cal_rows = [json.loads(l) for l in d["val_calib_path"].read_text(encoding="utf-8").splitlines() if l.strip()]
                cal_rows[0]["patient_id"] = sel_rows[0]["patient_id"]
                cal_rows[0]["group_id"] = sel_rows[0]["patient_id"]
                d["val_calib_path"].write_text("".join(json.dumps(r) + "\n" for r in cal_rows), encoding="utf-8")

                new_cal_sha = sha256_file(d["val_calib_path"])
                man = json.loads(d["manifest_path"].read_text(encoding="utf-8"))
                man["splits"]["val_calib_jsonl"]["sha256"] = new_cal_sha
                d["manifest_path"].write_text(json.dumps(man), encoding="utf-8")
                gng = json.loads(d["go_no_go_path"].read_text(encoding="utf-8"))
                gng["split_hashes"]["val_calib_jsonl"]["sha256"] = new_cal_sha
                d["go_no_go_path"].write_text(json.dumps(gng), encoding="utf-8")

                with self.assertRaises(CalibrationInputError):
                    validate_calibration_inputs(d["train_dir"], sub_p / "out")

    def test_02_quantile_rule_hand_calc_and_q_grid(self) -> None:
        grid = build_q_grid()
        self.assertEqual(len(grid), Q_GRID_SIZE)
        self.assertAlmostEqual(float(grid[0]), Q_MIN, places=12)
        self.assertAlmostEqual(float(grid[-1]), Q_MAX, places=12)
        ratios = grid[1:] / grid[:-1]
        self.assertTrue(np.allclose(ratios, ratios[0], rtol=1e-9, atol=1e-12))

        # 4 normal samples: class 0 = [0.1, 0.2, 0.3, 0.4], class 1 = [0.0, 0.0, 0.0, 0.0], class 2 = [1.0, 1.0, 1.0, 1.0]
        ref = np.full((4, len(FINDING_CLASSES)), 0.5, dtype=np.float64)
        ref[:, 0] = [0.1, 0.2, 0.3, 0.4]
        ref[:, 1] = [0.0, 0.0, 0.0, 0.0]
        ref[:, 2] = [1.0, 1.0, 1.0, 1.0]

        # At q=0.25 -> 1-q=0.75 -> virtual idx=2.25 -> method="higher" picks index 3 -> 0.4
        t_25 = compute_quantile_thresholds(ref, q=0.25)
        self.assertAlmostEqual(t_25[FINDING_CLASSES[0]], 0.4, places=12)
        self.assertAlmostEqual(t_25[FINDING_CLASSES[1]], 1e-6, places=12)
        self.assertAlmostEqual(t_25[FINDING_CLASSES[2]], 1.0 - 1e-6, places=12)

        # At q=0.50 -> 1-q=0.50 -> virtual idx=1.5 -> method="higher" picks index 2 -> 0.3
        t_50 = compute_quantile_thresholds(ref, q=0.50)
        self.assertAlmostEqual(t_50[FINDING_CLASSES[0]], 0.3, places=12)

        # Every returned threshold is strictly inside (0, 1)
        for v in t_25.values():
            self.assertGreater(v, 0.0)
            self.assertLess(v, 1.0)

    def test_03_operating_point_selection_ties_and_infeasible(self) -> None:
        # Case A: 20 normals + 20 abnormals; two classes ("Pneumothorax", "Effusion")
        # Normal probs for Pneumothorax: 19 at 0.05, 1 at 0.50 (top 5% of normals)
        # Abnormal probs:
        #   - 10 Pneumothorax studies at 0.60
        #   - 10 Effusion studies: 6 at 0.60 (always caught), 4 at 0.20 (caught only when q is large -> pushes FA > 0.18!)
        # Normal probs for Effusion: 15 at 0.05, 5 at 0.30 (25% FA if tau <= 0.30)
        # At q in [0.0005, 0.04]: tau_ptx = 0.50 (FA=1/20=0.05), tau_eff = 0.30 (FA=5/20=0.25 -> wait, adjust so FA <= 0.10!)
        # Let's make FA exactly 0 on normals for q <= 0.02, and 0.10 (with UB_90 < 0.25) for q <= 0.08,
        # while macro_sensitivity ties across q in [0.005, 0.04] and drops/becomes infeasible later!
        n_norm = 40
        n_abn = 40
        lbls = [["Pneumothorax"] if i < 20 else ["Effusion"] for i in range(n_abn)]
        studies = _make_synthetic_studies(n_norm, n_abn, labels_per_abn=lbls, prefix="t3")
        probs = np.zeros((n_norm + n_abn, len(FINDING_CLASSES)), dtype=np.float64)

        ptx_i = FINDING_CLASSES.index("Pneumothorax")
        eff_i = FINDING_CLASSES.index("Effusion")

        # Normals: 0..36 -> 0.0 (below 1e-6 clip, so tau=1e-6 never triggers), 37 -> 0.15, 38 -> 0.30, 39 -> 0.90
        # Add 0.05 to background classes on indices 30..39? No, put 0.05 on index 39 ONLY for small q,
        # and make indices 25..39 equal 0.02 on ptx/eff? Even cleaner:
        # For ptx_i and eff_i on normals: indices 0..29 = 0.0, 30..36 = 0.05, 37 = 0.15, 38 = 0.30, 39 = 0.90
        # - For q <= 0.025 (tau=0.90): FA = 1/40 = 0.025, sensitivity = 0.0
        # - For q in (0.025, 0.05] (tau=0.30): FA = 2/40 = 0.05, boot90_ub < 0.25, sensitivity = 1.0 (TIED!)
        # - For q in (0.05, 0.075] (tau=0.15): FA = 3/40 = 0.075, boot90_ub < 0.25, sensitivity = 1.0 (TIED!)
        # - For q > 0.075 (tau=0.05): FA = 10/40 = 0.25 > 0.18 -> INFEASIBLE!
        probs[:30, ptx_i] = 0.0
        probs[30:37, ptx_i] = 0.05
        probs[37, ptx_i] = 0.15
        probs[38, ptx_i] = 0.30
        probs[39, ptx_i] = 0.90

        probs[:30, eff_i] = 0.0
        probs[30:37, eff_i] = 0.05
        probs[37, eff_i] = 0.15
        probs[38, eff_i] = 0.30
        probs[39, eff_i] = 0.90

        # Abnormals: all 20 ptx at 0.50, all 20 eff at 0.50 (0.0 on other classes)
        probs[n_norm : n_norm + 20, ptx_i] = 0.50
        probs[n_norm + 20 :, eff_i] = 0.50

        res = select_operating_point(studies, probs, seed=42, n_resamples=1000)
        self.assertTrue(res["feasible"])
        feasible_rows = [g for g in res["grid"] if g["feasible"]]
        max_sens = max(g["macro_sensitivity"] for g in feasible_rows)
        tied_best_qs = sorted(g["q"] for g in feasible_rows if g["macro_sensitivity"] == max_sens)
        self.assertGreaterEqual(len(tied_best_qs), 2, "Test setup must create >=2 tied feasible q values")
        self.assertAlmostEqual(res["chosen_q"], tied_best_qs[0], places=12)
        self.assertAlmostEqual(res["chosen_entry"]["macro_sensitivity"], max_sens, places=12)

        # Verify highest macro_sensitivity wins when a strictly higher feasible sensitivity exists
        # Make 1 abnormal ptx have prob 0.25 (detected at tau=0.15, missed at tau=0.30) while tau=0.15 stays feasible (FA=3/40=0.075)
        probs_best = probs.copy()
        probs_best[n_norm, ptx_i] = 0.25
        res_best = select_operating_point(studies, probs_best, seed=42, n_resamples=1000)
        self.assertTrue(res_best["feasible"])
        self.assertAlmostEqual(res_best["chosen_entry"]["macro_sensitivity"], 1.0, places=4)

        # Infeasible case: all abnormals have prob 0.001 (below every normal prob >= 0.01) -> normal_bias = 1.0 > 0.10 everywhere
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, make_separable=False)
            # Zero model weights so all studies (normal and abnormal) get identical probabilities -> normal_bias or false_alarm fails
            ckpt_payload = torch.load(d["ckpt_path"], map_location="cpu", weights_only=True)
            for k in ckpt_payload["state_dict"]:
                if k.startswith("global_head") or k.startswith("spatial_head"):
                    ckpt_payload["state_dict"][k].zero_()
            ckpt_payload["state_dict"]["global_head.2.bias"].fill_(-5.0)
            ckpt_payload["state_dict"]["spatial_head.bias"].fill_(-5.0)
            torch.save(ckpt_payload, d["ckpt_path"])
            new_sha = sha256_file(d["ckpt_path"])
            gng = json.loads(d["go_no_go_path"].read_text(encoding="utf-8"))
            gng["vision_core_sha256"] = new_sha
            d["go_no_go_path"].write_text(json.dumps(gng), encoding="utf-8")

            out_inf = root / "out_infeasible"
            rc = calibrate_main([
                "--train-output-dir", str(d["train_dir"]),
                "--out-dir", str(out_inf),
                "--seed", "42",
                "--device", "cpu",
            ])
            self.assertNotEqual(rc, 0)
            self.assertFalse((out_inf / "thresholds.json").exists())
            self.assertFalse((out_inf / "val_calib_reports.jsonl").exists())
            self.assertTrue((out_inf / "calibration_report.json").is_file())
            self.assertTrue((out_inf / "go_no_go_calibrated.json").is_file())

            cal_rep = json.loads((out_inf / "calibration_report.json").read_text(encoding="utf-8"))
            self.assertEqual(cal_rep["status"], "NO_FEASIBLE_OPERATING_POINT")
            self.assertEqual(len(cal_rep["cross_fitted_grid"]), len(build_t_grid()))
            self.assertIsNone(cal_rep["chosen_t"])
            self.assertEqual(cal_rep["operating_rule"], "study_max_z_crossfit_v1")
            gng_cal = json.loads((out_inf / "go_no_go_calibrated.json").read_text(encoding="utf-8"))
            self.assertEqual(gng_cal["overall"], "FAIL")

    def test_04_patient_bootstrap_upper_bound_deterministic_and_ge_point(self) -> None:
        studies = _make_synthetic_studies(20, 20, prefix="t4")
        scored: list[dict[str, Any]] = []
        pkeys: list[str] = []
        for idx, s in enumerate(studies):
            if s["gt_is_normal"]:
                rep = write_report([{"label": "Pneumothorax", "zone": None}]) if idx < 3 else write_report([])
            else:
                rep = write_report([]) if idx < 22 else write_report([{"label": "Pneumothorax", "zone": None}])
            scored.append(benchmark_baseline._score_record(s, rep, 0.0))
            pkeys.append(s["patient_key"])

        fa_point = 3.0 / 20.0
        nb_point = 2.0 / 20.0

        b1 = compute_patient_bootstrap_upper_bounds(scored, pkeys, n_resamples=1000, seed=123)
        b2 = compute_patient_bootstrap_upper_bounds(scored, pkeys, n_resamples=1000, seed=123)
        self.assertEqual(b1, b2)
        self.assertGreaterEqual(b1["false_alarm_upper_bound"], fa_point)
        self.assertGreaterEqual(b1["normal_bias_upper_bound"], nb_point)

    def test_05_cross_fit_folds_disjoint_order_independent_and_isolated(self) -> None:
        fold_a_pids = _pick_ids_for_calib_folds("A", 20, "cf_a")
        fold_b_pids = _pick_ids_for_calib_folds("B", 20, "cf_b")

        studies: list[dict[str, Any]] = []
        for i, pid in enumerate(fold_a_pids):
            is_norm = i < 14
            studies.append({
                "study_id": f"cfa_{i}",
                "patient_key": pid,
                "patient_id": pid,
                "source": "PadChest-GR-val",
                "image_path": f"/tmp/unused_a_{i}.png",
                "gt_findings": [] if is_norm else ["Pneumothorax"],
                "gt_is_normal": is_norm,
            })
        for i, pid in enumerate(fold_b_pids):
            is_norm = i < 14
            studies.append({
                "study_id": f"cfb_{i}",
                "patient_key": pid,
                "patient_id": pid,
                "source": "PadChest-GR-val",
                "image_path": f"/tmp/unused_b_{i}.png",
                "gt_findings": [] if is_norm else ["Pneumothorax"],
                "gt_is_normal": is_norm,
            })

        probs = np.zeros((len(studies), len(FINDING_CLASSES)), dtype=np.float64)
        ptx_i = FINDING_CLASSES.index("Pneumothorax")
        for i, s in enumerate(studies):
            if s["gt_is_normal"]:
                probs[i, ptx_i] = 0.08 if s["study_id"].endswith("_0") else 0.0
            else:
                probs[i, ptx_i] = 0.90

        cf1 = run_cross_fitting(studies, probs, seed=42)
        self.assertTrue(cf1["available"])
        fold_a_set = {s["patient_key"] for s in studies if assign_calib_fold(s["patient_key"]) == "A"}
        fold_b_set = {s["patient_key"] for s in studies if assign_calib_fold(s["patient_key"]) == "B"}
        self.assertTrue(fold_a_set.isdisjoint(fold_b_set))

        # Order independence: shuffle rows identically for studies and probs
        rng = random.Random(99)
        perm = list(range(len(studies)))
        rng.shuffle(perm)
        studies_shuf = [studies[i] for i in perm]
        probs_shuf = probs[perm]
        cf_shuf = run_cross_fitting(studies_shuf, probs_shuf, seed=42)
        self.assertEqual(cf1["fold_a_fit_score_b"]["chosen_q"], cf_shuf["fold_a_fit_score_b"]["chosen_q"])
        self.assertEqual(cf1["fold_a_fit_score_b"]["chosen_thresholds"], cf_shuf["fold_a_fit_score_b"]["chosen_thresholds"])
        self.assertEqual(cf1["fold_b_fit_score_a"]["chosen_q"], cf_shuf["fold_b_fit_score_a"]["chosen_q"])
        self.assertEqual(cf1["fold_b_fit_score_a"]["chosen_thresholds"], cf_shuf["fold_b_fit_score_a"]["chosen_thresholds"])

        # Isolation: radically corrupt Fold B probabilities -> Fold A's fitted thresholds & q_A must NOT change
        probs_mut_b = probs.copy()
        for i, s in enumerate(studies):
            if assign_calib_fold(s["patient_key"]) == "B":
                probs_mut_b[i, :] = 0.999 if s["gt_is_normal"] else 0.001
        cf_mut_b = run_cross_fitting(studies, probs_mut_b, seed=42)
        self.assertEqual(
            cf1["fold_a_fit_score_b"]["chosen_thresholds"],
            cf_mut_b["fold_a_fit_score_b"]["chosen_thresholds"],
        )
        self.assertEqual(
            cf1["fold_a_fit_score_b"]["chosen_q"],
            cf_mut_b["fold_a_fit_score_b"]["chosen_q"],
        )

    def test_06_zone_none_vs_real_zones_identical_score_record(self) -> None:
        # Collect real zone strings from localize_from_cam_grid
        grid_r = np.zeros((16, 16), dtype=np.float32)
        grid_r[2, 2] = 1.0
        grid_l = np.zeros((16, 16), dtype=np.float32)
        grid_l[13, 13] = 1.0
        for idx, cls in enumerate(FINDING_CLASSES):
            real_zone = localize_from_cam_grid(grid_r if idx % 2 == 0 else grid_l, cls)
            study = {
                "study_id": f"z_{idx}",
                "patient_id": f"zp_{idx}",
                "source": "PadChest-GR-val",
                "image_path": "/tmp/unused.png",
                "gt_findings": [cls],
            }
            rep_none = write_report([{"label": cls, "zone": None}])
            rep_zone = write_report([{"label": cls, "zone": real_zone}])
            rec_none = benchmark_baseline._score_record(study, rep_none, 0.0)
            rec_zone = benchmark_baseline._score_record(study, rep_zone, 0.0)

            for field in ("pred_findings", "pred_uncertain", "pred_status", "rulebook_compliant", "normal_bias", "false_alarm"):
                self.assertEqual(rec_none[field], rec_zone[field], f"Mismatch on {cls} ({real_zone}) field={field}")
            self.assertEqual(parse_report_findings(rep_none), parse_report_findings(rep_zone))

    def test_07_validation_gates_and_trainer_go_no_go_untouched(self) -> None:
        fold_a_pids = _pick_ids_for_calib_folds("A", 12, "g7_a")
        fold_b_pids = _pick_ids_for_calib_folds("B", 12, "g7_b")
        studies: list[dict[str, Any]] = []
        for idx, pid in enumerate(fold_a_pids + fold_b_pids):
            is_norm = (idx % 2 == 0)
            studies.append({
                "study_id": f"g7_{idx}",
                "patient_key": pid,
                "patient_id": pid,
                "source": "PadChest-GR-val",
                "image_path": f"/tmp/unused_g7_{idx}.png",
                "gt_findings": [] if is_norm else ["Pneumothorax"],
                "gt_is_normal": is_norm,
            })

        perfect_eval = {
            "selection_score": 0.90,
            "groups": {g: {"auroc": 0.90} for g in PRIORITY_GROUPS},
            "low_count": False,
            "low_count_flag": "OK",
            "low_count_groups": [],
        }
        good_cf = {
            "available": True,
            "reason": None,
            "oof_scored_records": [
                benchmark_baseline._score_record(
                    s,
                    write_report([] if s["gt_is_normal"] else [{"label": "Pneumothorax", "zone": None}]),
                    0.0,
                )
                for s in studies
            ],
            "oof_clinical": {
                "normal_studies": 12,
                "abnormal_studies": 12,
                "false_alarm_count": 0,
                "normal_bias_count": 0,
                "macro_sensitivity": 1.0,
                "rulebook_compliance": 1.0,
                "per_finding": {"Pneumothorax": {"tp": 12, "support": 12}},
            },
            "oof_eight_group": {
                "macro_sensitivity": 0.85,
                "groups": {g: {"tp": 1, "fn": 0, "support": 1, "sensitivity": 1.0} for g in PRIORITY_GROUPS},
            },
        }
        good_full_opt = {"status": "OK", "feasible": True, "chosen_q": 0.01}
        hashes = {"vision_core_pt_sha256": "x", "val_calib_jsonl_sha256": "y", "val_select_jsonl_sha256": "z", "thresholds_json_sha256": "t", "calibrate_vision_core_py_sha256": "c"}

        # 1. Both >= 0.85 and sensitivity >= 0.72 -> PASS_VALIDATION
        g_pass = build_calibrated_go_no_go(0.88, perfect_eval, good_cf, good_full_opt, studies, hashes)
        self.assertEqual(g_pass["auroc_gate"]["status"], "PASS")
        self.assertEqual(g_pass["sensitivity_gate"]["status"], "PASS")
        self.assertEqual(g_pass["overall"], "PASS_VALIDATION")

        # 2. val_select < 0.85 while val_calib >= 0.85 -> AUROC FAIL, overall FAIL
        g_low_sel = build_calibrated_go_no_go(0.84, perfect_eval, good_cf, good_full_opt, studies, hashes)
        self.assertEqual(g_low_sel["auroc_gate"]["status"], "FAIL")
        self.assertEqual(g_low_sel["overall"], "FAIL")

        # 3. val_select >= 0.85 while val_calib < 0.85 -> AUROC FAIL, overall FAIL
        low_cal_eval = dict(perfect_eval, selection_score=0.84)
        g_low_cal = build_calibrated_go_no_go(0.92, low_cal_eval, good_cf, good_full_opt, studies, hashes)
        self.assertEqual(g_low_cal["auroc_gate"]["status"], "FAIL")
        self.assertEqual(g_low_cal["overall"], "FAIL")

        # 4. Cross-fitted sensitivity < 0.72 -> FAIL even if full_val_calib would be 1.0
        low_cf = copy.deepcopy(good_cf)
        low_cf["oof_eight_group"]["macro_sensitivity"] = 0.71
        g_low_sens = build_calibrated_go_no_go(0.92, perfect_eval, low_cf, good_full_opt, studies, hashes)
        self.assertEqual(g_low_sens["sensitivity_gate"]["status"], "FAIL")
        self.assertAlmostEqual(g_low_sens["sensitivity_gate"]["value"], 0.71)
        self.assertEqual(g_low_sens["overall"], "FAIL")

        # 5. One cross-fit fold has no feasible q -> cross-fitted estimates unavailable, sensitivity gate FAIL
        #    (reason recorded), overall FAIL, and NEVER falls back to full-val_calib even when full_val_calib is feasible with 100% sensitivity!
        probs_one_fold_inf = np.full((len(studies), len(FINDING_CLASSES)), 0.02, dtype=np.float64)
        ptx_i = FINDING_CLASSES.index("Pneumothorax")
        for idx, s in enumerate(studies):
            if assign_calib_fold(s["patient_key"]) == "A":
                # Fold A cleanly separable (normals=0.05, abnormals=0.95)
                probs_one_fold_inf[idx, ptx_i] = 0.05 if s["gt_is_normal"] else 0.95
            else:
                # Fold B: 4 out of 6 abnormals have prob 0.01 (below normal 0.05) -> Fold B infeasible (normal_bias=4/6 > 0.10)
                # Wait: on FULL val_calib, wait - 4/12 abnormals missed -> normal_bias=4/12 > 0.10 on full too if all 4 missed.
                # Instead: make Fold B have 6 normals with FA=2/6=0.33 (3 normals at 0.90) while Fold A has 20 normals at 0.05 ->
                # Wait: let's add more Fold A patients OR give Fold B normals at 0.95 on 3 out of 6 normals while Fold A has 24 normals at 0.05!
                pass

        # Build explicit 24 Fold-A + 6 Fold-B setup where Full val_calib easily passes (FA=3/30=0.10, UB<0.25; NB=0)
        # while Fold B alone fails (FA=3/6=0.50 > 0.18 -> NO_FEASIBLE_OPERATING_POINT in Fold B!)
        fa_many = _pick_ids_for_calib_folds("A", 30, "g7a_big")
        fb_few = _pick_ids_for_calib_folds("B", 6, "g7b_small")
        skew_studies: list[dict[str, Any]] = []
        for idx, pid in enumerate(fa_many):
            is_norm = idx < 24  # 24 normals, 6 abnormals in Fold A
            skew_studies.append({
                "study_id": f"sk_a_{idx}",
                "patient_key": pid,
                "patient_id": pid,
                "source": "PadChest-GR-val",
                "image_path": f"/tmp/unused_ska_{idx}.png",
                "gt_findings": [] if is_norm else ["Pneumothorax"],
                "gt_is_normal": is_norm,
            })
        for idx, pid in enumerate(fb_few):
            is_norm = idx < 4  # 4 normals, 2 abnormals in Fold B
            skew_studies.append({
                "study_id": f"sk_b_{idx}",
                "patient_key": pid,
                "patient_id": pid,
                "source": "PadChest-GR-val",
                "image_path": f"/tmp/unused_skb_{idx}.png",
                "gt_findings": [] if is_norm else ["Pneumothorax"],
                "gt_is_normal": is_norm,
            })
        skew_probs = np.zeros((len(skew_studies), len(FINDING_CLASSES)), dtype=np.float64)
        for idx, s in enumerate(skew_studies):
            if assign_calib_fold(s["patient_key"]) == "A":
                if s["gt_is_normal"]:
                    skew_probs[idx, ptx_i] = 0.05 if s["study_id"] == "sk_a_0" else 0.0
                else:
                    skew_probs[idx, ptx_i] = 0.98
            else:
                # 2 out of 4 normals in Fold B have prob 0.95 -> Fold B alone has FA >= 2/4 = 0.50 (infeasible)
                if s["gt_is_normal"]:
                    skew_probs[idx, ptx_i] = 0.95 if s["study_id"] in ("sk_b_0", "sk_b_1") else 0.0
                else:
                    skew_probs[idx, ptx_i] = 0.98

        cf_one_inf = run_cross_fitting(skew_studies, skew_probs, seed=42)
        full_opt_ok = select_operating_point(skew_studies, skew_probs, seed=42)
        self.assertTrue(full_opt_ok["feasible"])
        self.assertEqual(full_opt_ok["chosen_entry"]["eight_group_macro_sensitivity"], 1.0)
        self.assertFalse(cf_one_inf["available"])
        self.assertFalse(cf_one_inf["fold_b_fit_score_a"]["feasible"])

        g_one_fold_fail = build_calibrated_go_no_go(0.95, perfect_eval, cf_one_inf, full_opt_ok, skew_studies, hashes)
        self.assertTrue(g_one_fold_fail["operating_point"]["feasible_q_exists"])
        self.assertFalse(g_one_fold_fail["cross_fitted_metrics"]["available"])
        self.assertEqual(g_one_fold_fail["sensitivity_gate"]["status"], "FAIL")
        self.assertIsNone(g_one_fold_fail["sensitivity_gate"]["value"])
        self.assertIn("Fold B", g_one_fold_fail["sensitivity_gate"]["reason"])
        self.assertEqual(g_one_fold_fail["overall"], "FAIL")

        # 6. Trainer's go_no_go.json must remain byte-for-byte unchanged after end-to-end calibration
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            before_bytes = d["go_no_go_path"].read_bytes()
            run_calibration(d["train_dir"], root / "out_cal", seed=42, device="cpu")
            after_bytes = d["go_no_go_path"].read_bytes()
            self.assertEqual(before_bytes, after_bytes)

    def test_08_never_opens_test_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            out_dir = root / "out_guard"

            orig_open = builtins.open
            orig_path_open = Path.open
            forbidden = ("test_manifest", "heldout_patient_ids", "test_images")

            def _guarded_open(file, *args, **kwargs):
                s = str(file).lower()
                for tok in forbidden:
                    if tok in s:
                        raise AssertionError(f"Attempted to open forbidden test path: {file!r}")
                return orig_open(file, *args, **kwargs)

            def _guarded_path_open(self_p, *args, **kwargs):
                s = str(self_p).lower()
                for tok in forbidden:
                    if tok in s:
                        raise AssertionError(f"Attempted Path.open on forbidden test path: {self_p!r}")
                return orig_path_open(self_p, *args, **kwargs)

            with patch("builtins.open", side_effect=_guarded_open):
                with patch.object(Path, "open", _guarded_path_open):
                    res = run_calibration(d["train_dir"], out_dir, seed=42, device="cpu")
            self.assertEqual(res["exit_code"], 0)

    def test_09_end_to_end_fake_dir_load_and_detect_findings_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            out_dir = root / "out_e2e"

            with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                rc = calibrate_main([
                    "--train-output-dir", str(d["train_dir"]),
                    "--out-dir", str(out_dir),
                    "--seed", "42",
                    "--device", "cpu",
                ])
            self.assertEqual(rc, 0)

            expected_files = (
                "val_calib_probabilities.jsonl",
                "thresholds.json",
                "calibration_report.json",
                "val_calib_reports.jsonl",
                "go_no_go_calibrated.json",
            )
            for fname in expected_files:
                self.assertTrue((out_dir / fname).is_file(), f"Missing output {fname}")

            thresholds = load_thresholds(out_dir / "thresholds.json")
            self.assertEqual(set(thresholds.keys()), set(FINDING_CLASSES))
            self.assertTrue(all(isinstance(v, float) and 0.0 < v < 1.0 for v in thresholds.values()))

            rep_rows = [json.loads(l) for l in (out_dir / "val_calib_reports.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rep_rows), 38)
            for row in rep_rows:
                self.assertEqual(set(row.keys()), {"study_id", "report"})

            cal_rep = json.loads((out_dir / "calibration_report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cal_rep["t_grid"]), len(build_t_grid()))
            self.assertEqual(len(cal_rep["cross_fitted_grid"]), len(build_t_grid()))
            self.assertIsNotNone(cal_rep["chosen_t"])
            self.assertIn("source_auroc_diagnostics", cal_rep)
            self.assertIn("optimistic: fitted and scored on the same data", cal_rep["full_val_calib_metrics"]["label"])
            self.assertIn("calibrate_vision_core_py_sha256", cal_rep["hashes"])
            self.assertEqual(cal_rep["hashes"]["thresholds_json_sha256"], sha256_file(out_dir / "thresholds.json"))

            gng_cal = json.loads((out_dir / "go_no_go_calibrated.json").read_text(encoding="utf-8"))
            self.assertIn(gng_cal["overall"], ("PASS_VALIDATION", "FAIL"))
            self.assertEqual(gng_cal["app_targets_preview"]["compliance"]["note"], "automatic for template reports")
            self.assertEqual(sum(gng_cal["source_study_counts"].values()), 38)
            self.assertEqual(set(gng_cal["per_class"].keys()), set(FINDING_CLASSES))
            self.assertEqual(gng_cal["per_class"]["Pneumothorax"]["status"], "LOW_COUNT")
            self.assertIn("PadChest-GR", gng_cal["per_source"])
            self.assertIn("SIIM", gng_cal["per_source"])
            self.assertTrue(gng_cal["cross_fitted_metrics"]["available"])
            self.assertIn("wilson_95_ci", gng_cal["cross_fitted_metrics"]["false_alarm_rate"])
            self.assertIn("wilson_95_ci", gng_cal["cross_fitted_metrics"]["normal_bias_rate"])

            # Verify detect_findings reproduces the exact same present set as the calibration pass on 3 sample studies
            from execution.vision_core import load_vision_core

            with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                loaded_model, _ = load_vision_core(d["ckpt_path"], device="cpu")

            cal_rows = [json.loads(l) for l in d["val_calib_path"].read_text(encoding="utf-8").splitlines() if l.strip()]
            prob_rows = [json.loads(l) for l in (out_dir / "val_calib_probabilities.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

            # Pick 3 diverse studies: PadChest abnormal, SIIM positive, PadChest normal
            sample_indices = [0, 2, 6]
            for idx in sample_indices:
                img_path = cal_rows[idx]["image_path"]
                cal_probs = prob_rows[idx]["probabilities"]
                expected_present = {cls for cls in FINDING_CLASSES if cal_probs[cls] >= thresholds[cls]}
                parsed_cal_rep = {
                    cls for cls, st in parse_report_findings(rep_rows[idx]["report"]).items() if st == "present"
                }
                self.assertEqual(parsed_cal_rep, expected_present)

                with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                    det = detect_findings(loaded_model, img_path, thresholds, device="cpu")
                det_present = {f["label"] for f in det["findings"]}
                self.assertEqual(det_present, expected_present, f"Mismatch on study idx={idx}")
                det_parsed = {
                    cls for cls, st in parse_report_findings(det["report"]).items() if st == "present"
                }
                self.assertEqual(det_parsed, expected_present)


def _synthetic_studies(n_norm: int, n_abn: int, separation: float, seed: int = 0):
    """Normals ~ low probs on all classes; abnormals have one class raised by `separation` (logit units)."""
    rng = np.random.default_rng(seed)
    studies, rows = [], []
    k = len(FINDING_CLASSES)
    for i in range(n_norm + n_abn):
        logit = rng.normal(-2.0, 0.5, size=k)
        findings = []
        if i >= n_norm:
            c = int(rng.integers(0, 8))
            logit[c] += separation
            findings = [FINDING_CLASSES[c]]
        rows.append(1.0 / (1.0 + np.exp(-logit)))
        studies.append({
            "study_id": f"s{i:04d}", "patient_key": f"p{i:04d}", "patient_id": f"p{i:04d}",
            "source": "PadChest-GR", "image_path": "x.png",
            "gt_findings": findings, "gt_is_normal": not findings,
        })
    return studies, np.asarray(rows)


class TestAmendment01OperatingRule(unittest.TestCase):
    def test_t_grid_fixed(self):
        g = build_t_grid()
        self.assertEqual(len(g), 56)
        self.assertAlmostEqual(float(g[0]), 0.5)
        self.assertAlmostEqual(float(g[-1]), 6.0)

    def test_max_z_thresholds_equal_study_max_z_rule(self):
        studies, probs = _synthetic_studies(40, 40, 3.0)
        ref = probs[:40]
        p = np.clip(ref, 1e-6, 1 - 1e-6)
        lg = np.log(p) - np.log1p(-p)
        mu, sd = lg.mean(0), lg.std(0, ddof=1)
        for t in (1.0, 2.0, 3.5):
            thr = compute_max_z_thresholds(ref, t)
            arr = np.array([thr[c] for c in FINDING_CLASSES])
            q = np.clip(probs, 1e-6, 1 - 1e-6)
            z = ((np.log(q) - np.log1p(-q)) - mu) / sd
            by_thr = (probs >= arr).any(axis=1)
            by_z = (z.max(axis=1) >= t - 1e-9)
            self.assertTrue(np.array_equal(by_thr, by_z), f"t={t}")

    def test_feasible_when_separable_and_chosen_on_out_of_fold_metrics(self):
        studies, probs = _synthetic_studies(120, 200, 6.0, seed=1)
        res = select_operating_point_crossfit(studies, probs, seed=42, n_resamples=200)
        self.assertTrue(res["feasible"], res.get("reason"))
        best = res["chosen_entry"]
        self.assertLessEqual(best["cross_fitted_false_alarm_rate"], 0.18)
        self.assertLessEqual(best["cross_fitted_normal_bias_rate"], 0.10)
        # Final thresholds are refitted on all normals at the chosen t.
        refit = compute_max_z_thresholds(probs[:120], res["chosen_t"])
        self.assertEqual(res["chosen_thresholds"], refit)
        # The OOF records returned are those of the chosen t.
        self.assertEqual(len(res["oof_scored_records"]), len(studies))

    def test_infeasible_when_not_separable(self):
        studies, probs = _synthetic_studies(60, 120, 0.0, seed=2)
        res = select_operating_point_crossfit(studies, probs, seed=42, n_resamples=200)
        self.assertFalse(res["feasible"])
        self.assertEqual(res["status"], "NO_FEASIBLE_OPERATING_POINT")
        self.assertIsNone(res["chosen_thresholds"])
        self.assertEqual(len(res["grid"]), 56)

    def test_order_independent(self):
        studies, probs = _synthetic_studies(80, 120, 4.0, seed=3)
        perm = np.random.default_rng(9).permutation(len(studies))
        r1 = select_operating_point_crossfit(studies, probs, seed=42, n_resamples=200)
        r2 = select_operating_point_crossfit([studies[i] for i in perm], probs[perm], seed=42, n_resamples=200)
        self.assertEqual(r1["chosen_t"], r2["chosen_t"])
        self.assertEqual(
            [e["cross_fitted_false_alarm_rate"] for e in r1["grid"]],
            [e["cross_fitted_false_alarm_rate"] for e in r2["grid"]],
        )

    def test_too_few_normals_per_fold_fails_closed(self):
        studies, probs = _synthetic_studies(4, 50, 6.0, seed=4)
        res = select_operating_point_crossfit(studies, probs, seed=42, n_resamples=50)
        self.assertFalse(res["feasible"])
        self.assertIn("normal reference studies", res["reason"])

    def test_source_diagnostics_detect_chance_labels(self):
        studies, probs = _synthetic_studies(60, 60, 5.0, seed=5)
        for st in studies[60:]:
            st["source"] = "CheXpert"
        rng = np.random.default_rng(0)
        shuffled = [dict(s) for s in studies]
        for st in shuffled:
            st["source"] = "ChestX-Det"
        perm = rng.permutation(len(shuffled))
        noise_labels = [shuffled[i]["gt_findings"] for i in perm]
        for st, gl in zip(shuffled, noise_labels):
            st["gt_findings"], st["gt_is_normal"] = gl, not gl
        d = build_source_auroc_diagnostics(shuffled, probs)
        a = d["sources"]["ChestX-Det"]["normal_vs_abnormal_auroc_max_prob"]
        self.assertTrue(0.35 < a < 0.65, a)
        d_ok = build_source_auroc_diagnostics([dict(s, source="PadChest-GR") for s in studies], probs)
        self.assertGreater(d_ok["sources"]["PadChest-GR"]["normal_vs_abnormal_auroc_max_prob"], 0.95)


    def test_judged_out_of_fold_not_in_sample(self):
        """Fold A normals score low, fold B normals score high; abnormals score very high in both folds.
        Fitted in-sample each fold looks perfect; out-of-fold, A's thresholds flag all of B's normals."""
        k = len(FINDING_CLASSES)
        rng = np.random.default_rng(11)
        studies, rows = [], []
        i = 0
        counts = {("A", True): 0, ("B", True): 0, ("A", False): 0, ("B", False): 0}
        while min(counts.values()) < 30:
            key = f"pk{i:05d}"
            i += 1
            fold = assign_calib_fold(key)
            normal = counts[(fold, True)] < 30
            if not normal and counts[(fold, False)] >= 30:
                continue
            counts[(fold, normal)] += 1
            base = -3.0 if fold == "A" else 0.0
            logit = rng.normal(base, 0.2, size=k)
            findings = []
            if not normal:
                logit[0] = 6.0
                findings = [FINDING_CLASSES[0]]
            rows.append(1.0 / (1.0 + np.exp(-logit)))
            studies.append({"study_id": key, "patient_key": key, "patient_id": key, "source": "PadChest-GR",
                            "image_path": "x.png", "gt_findings": findings, "gt_is_normal": not findings})
        res = select_operating_point_crossfit(studies, np.asarray(rows), seed=42, n_resamples=200)
        self.assertFalse(res["feasible"])
        fa = [e["cross_fitted_false_alarm_rate"] for e in res["grid"]]
        self.assertGreaterEqual(min(fa), 0.4)

    def test_per_source_fa_limit_blocks_a_source_with_high_false_alarms(self):
        """Pooled FA can look fine while one source's normals alarm often; the per-source limit must catch it."""
        studies, probs = _synthetic_studies(160, 200, 6.0, seed=21)
        rng = np.random.default_rng(3)
        for i, st in enumerate(studies):
            st["source"] = "CheXpert" if i % 2 else "PadChest-GR"
        # Make 40% of PadChest normals look abnormal on class 3 (logit +6).
        pad_norm = [i for i, st in enumerate(studies) if st["gt_is_normal"] and st["source"] == "PadChest-GR"]
        for i in pad_norm[: int(0.4 * len(pad_norm))]:
            lg = np.log(probs[i] / (1 - probs[i]))
            lg[3] += 6.0
            probs[i] = 1 / (1 + np.exp(-lg))
        pooled = select_operating_point_crossfit(studies, probs, seed=42, n_resamples=200)
        per_src = select_operating_point_crossfit(studies, probs, seed=42, n_resamples=200,
                                                  per_source_fa_sources=("CheXpert", "PadChest-GR"))
        for e in per_src["grid"]:
            if e["feasible"]:
                self.assertLessEqual(e["per_source_false_alarm"]["PadChest-GR"]["false_alarm_rate"], 0.18)
        if pooled["feasible"] and per_src["feasible"]:
            self.assertGreaterEqual(per_src["chosen_t"], pooled["chosen_t"])
        any_blocked = any(
            (not e2["feasible"]) and e1["feasible"] for e1, e2 in zip(pooled["grid"], per_src["grid"])
        )
        self.assertTrue(any_blocked)

    def test_e2e_operating_sources_cli(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            recs = [json.loads(l) for l in Path(d["train_dir"], "val_calib.jsonl").read_text().splitlines() if l.strip()]
            srcs = sorted({canonical_source(r["source"]) for r in recs})
            out_dir = root / "out_ops"
            with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                rc = calibrate_main(["--train-output-dir", str(d["train_dir"]), "--out-dir", str(out_dir),
                                     "--seed", "42", "--device", "cpu", "--operating-source", srcs[0],
                                     "--per-source-fa", srcs[0]])
            gng = json.loads((out_dir / "go_no_go_calibrated.json").read_text())
            self.assertIn(rc, (0, 1))
            self.assertEqual(gng["operating_sources"], [srcs[0]])
            self.assertEqual(gng["per_source_fa_sources"], [srcs[0]])
            self.assertEqual(sorted(gng["source_auroc_diagnostics"]["sources"]), srcs)  # diagnostics use all

    def test_e2e_test_aligned_gate_cli(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            out_dir = root / "out_ta"
            with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                rc = calibrate_main(["--train-output-dir", str(d["train_dir"]), "--out-dir", str(out_dir),
                                     "--seed", "42", "--device", "cpu", "--gate-rule", "test_aligned_v1",
                                     "--suppress-classes-below", "10"])
            gng = json.loads((out_dir / "go_no_go_calibrated.json").read_text())
            rep = json.loads((out_dir / "calibration_report.json").read_text())
            self.assertIn(rc, (0, 1))
            self.assertEqual(gng["gate_rule"], "test_aligned_v1")
            self.assertEqual(rep["gate_rule"], "test_aligned_v1")
            self.assertIs(gng["auroc_gate"]["binding"], False)
            self.assertIs(gng["sensitivity_gate"]["binding"], False)
            self.assertTrue(gng["test_aligned_gate"]["binding"])
            self.assertEqual(gng["overall"] == "PASS_VALIDATION", gng["test_aligned_gate"]["status"] == "PASS")
            sup = gng["decision_classes"]["suppressed"]
            self.assertTrue(sup)  # the tiny fixture has rare classes
            self.assertFalse(set(sup) & set(DECIDING_FINDINGS))
            for e in rep["cross_fitted_grid"]:
                self.assertIn("test_aligned", e)

    def test_e2e_test_aligned_pass_path_writes_null_thresholds(self):
        # Limits loosened so the tiny fixture is feasible: exercises the PASS path end to end.
        import execution.calibrate_vision_core as cvc_mod
        from execution.vision_inference import load_thresholds
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            out_dir = root / "out_ta_pass"
            with patch.object(cvc_mod, "TA_MIN_MACRO10", 0.0), patch.object(cvc_mod, "TA_MAX_FALSE_ALARM", 1.0), \
                    patch.object(cvc_mod, "TA_MAX_NORMAL_BIAS", 1.0), patch.object(cvc_mod, "TA_MIN_FINDING_SUPPORT", 0), \
                    patch.object(cvc_mod, "TA_MIN_NORMALS", {}), patch.object(cvc_mod, "TA_MIN_ABNORMALS", {}), \
                    patch.object(cvc_mod, "TEST_NORMAL_MIX", {"__any__": 1}), \
                    patch.object(cvc_mod, "TEST_ABNORMAL_MIX", {"__any__": 1}), \
                    patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                orig = cvc_mod.canonical_source
                with patch.object(cvc_mod, "canonical_source", lambda s: "__any__" if s is not None else orig(s)):
                    res = cvc_mod.run_calibration(d["train_dir"], out_dir, seed=42, device="cpu",
                                                  gate_rule="test_aligned_v1", suppress_min_positives=10)
            gng = res["go_no_go_calibrated"]
            self.assertEqual(gng["overall"], "PASS_VALIDATION", msg=json.dumps(gng.get("test_aligned_gate"))[:2000])
            self.assertTrue((out_dir / "thresholds.json").is_file())
            thr = load_thresholds(out_dir / "thresholds.json")  # the test stage's strict loader
            sup = gng["decision_classes"]["suppressed"]
            self.assertTrue(sup)
            self.assertTrue(all(thr[c] is None for c in sup))
            self.assertTrue(all(thr[c] is not None for c in DECIDING_FINDINGS))

if __name__ == "__main__":
    unittest.main(verbosity=2)
