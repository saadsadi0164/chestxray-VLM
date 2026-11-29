"""
Offline tests for Task 03 Vision Core trainer, data integrity checks, metrics, and resume parity.
Path: tests/test_train_vision_core.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from transformers import Dinov2Config, Dinov2Model

import execution.vision_data as vd
from execution.train_rulebook_vlm import AUX_CLASSES, AUX_CLASS_TO_IDX
from execution.train_vision_core import (
    DRY_RUN_VAL_MAX_ROWS,
    STAGE_A_EPOCHS,
    STAGE_B_EPOCHS,
    TOTAL_EPOCHS,
    TrainingAbortedError,
    build_stage_b_optimizer,
    main as trainer_main,
    run_accumulation_window,
    run_training,
)
from execution.vision_core import RAD_DINO_IMAGE_SIZE, RadDinoVisionCore, load_vision_core
from execution.vision_data import (
    load_strict_excluded_patient_ids,
    patient_split_bucket,
    split_val_by_patient,
    validate_and_split_inputs,
)
from execution.vision_loss import SourceMaskedAsymmetricLoss, combined_vision_loss
from execution.vision_metrics import (
    PRIORITY_GROUPS,
    InsufficientDataError,
    check_val_group_counts,
    evaluate_val_select,
    mann_whitney_auroc,
)


class _RandomWorkerDataset(torch.utils.data.Dataset):
    """Module-level dataset returning random.random() for num_workers>0 spawn tests."""

    def __init__(self, length: int = 8) -> None:
        self.length = int(length)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> float:
        return float(random.random())


def make_tiny_dinov2_backbone(seed: int = 123, patch_size: int = 74) -> Dinov2Model:
    """Builds an offline 8-layer DINOv2 model at image_size=518 with dropout=0."""
    torch.manual_seed(seed)
    cfg = Dinov2Config(
        hidden_size=16,
        num_hidden_layers=8,
        num_attention_heads=2,
        mlp_ratio=2,
        image_size=RAD_DINO_IMAGE_SIZE,
        patch_size=patch_size,
        num_channels=3,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return Dinov2Model(cfg)


def write_synthetic_png(
    path: Path,
    seed: int,
    size: tuple[int, int] = (512, 384),
    mode: str = "L",
    asymmetric: bool = False,
) -> Path:
    """Writes a synthetic 512px PNG with unique deterministic pixel values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    rng = np.random.default_rng(seed)

    if mode == "I;16":
        arr16 = rng.integers(1000, 50000, size=(h, w), dtype=np.uint16)
        arr16[0, 0] = (seed * 73 + 17) % 65535
        img = Image.fromarray(arr16)
    elif mode == "RGB":
        arr = rng.integers(20, 220, size=(h, w, 3), dtype=np.uint8)
        arr[0, 0, :] = (seed * 19 + 5) % 251
        if asymmetric:
            arr[:, : w // 4, :] = 240
            arr[:, (3 * w) // 4 :, :] = 15
        img = Image.fromarray(arr, mode="RGB")
    elif mode == "P":
        arr = rng.integers(0, 64, size=(h, w), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L").convert("P")
    else:
        arr = rng.integers(20, 220, size=(h, w), dtype=np.uint8)
        arr[0, 0] = (seed * 37 + 11) % 251
        arr[0, 1] = ((seed * 37 + 11) // 251) % 251
        if asymmetric:
            arr[:, : w // 4] = 245
            arr[:, (3 * w) // 4 :] = 10
        img = Image.fromarray(arr, mode="L")

    img.save(path, format="PNG")
    return path


def pick_patient_ids(target_bucket: str, count: int, prefix: str) -> list[str]:
    found: list[str] = []
    idx = 0
    while len(found) < count:
        cand = f"{prefix}_{idx:04d}"
        if patient_split_bucket(cand) == target_bucket:
            found.append(cand)
        idx += 1
    return found


def build_valid_dataset(
    root: Path,
    include_siim_in_val: bool = True,
) -> dict[str, Path]:
    """
    Creates valid non-overlapping train/val JSONLs + excluded IDs JSON with all 8
    priority groups present (positives & negatives) in both val_select and val_calib.
    """
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    seed_counter = 100

    def next_img(tag: str, mode: str = "L") -> str:
        nonlocal seed_counter
        seed_counter += 1
        p = img_dir / f"{tag}_{seed_counter}.png"
        write_synthetic_png(p, seed=seed_counter, size=(512, 384), mode=mode)
        return str(p)

    # All 8 priority groups: Pneumothorax, Effusion, Consolidation, Cardiomegaly, Edema, Nodule/Mass, Atelectasis, Fracture
    all_priority_pos = [
        "Pneumothorax",
        "Effusion",
        "Consolidation",
        "Cardiomegaly",
        "Edema",
        "Nodule",
        "Atelectasis",
        "Fracture",
    ]
    second_pos = [
        "Effusion",
        "Cardiomegaly",
        "Mass",
        "Fracture",
    ]

    train_records = [
        {
            "source": "ChestX-Det-train",
            "patient_id": "tr_cxd_01",
            "group_id": "tr_cxd_01",
            "image_path": next_img("tr_cxd_01", mode="L"),
            "labels": ["Pneumothorax", "Effusion"],
            "aug_variant": 0,
        },
        {
            "source": "CheXpert",
            "patient_id": "tr_chx_01",
            "group_id": "tr_chx_01",
            "image_path": next_img("tr_chx_01", mode="RGB"),
            "labels": ["Cardiomegaly", "Edema"],
            "uncertain_labels": ["Consolidation"],
            "aug_variant": 1,
        },
        {
            "source": "PadChest-GR-train",
            "patient_id": "tr_pad_01",
            "group_id": "tr_pad_01",
            "image_path": next_img("tr_pad_01", mode="L"),
            "labels": [],
            "aug_variant": 0,
        },
        {
            "source": "SIIM-Pneumothorax-train",
            "patient_id": "tr_siim_01",
            "group_id": "tr_siim_01",
            "image_path": next_img("tr_siim_01", mode="L"),
            "labels": ["Pneumothorax"],
            "aug_variant": 0,
        },
    ]

    sel_pids = pick_patient_ids("val_select", 5, "p_sel")
    cal_pids = pick_patient_ids("val_calib", 4, "p_cal")

    val_records: list[dict[str, Any]] = [
        # val_select: PadChest-GR positives & negatives + CheXpert + ChestX-Det + optional SIIM positive
        {
            "source": "PadChest-GR-val",
            "patient_id": sel_pids[0],
            "group_id": sel_pids[0],
            "image_path": next_img("vs_0"),
            "labels": list(all_priority_pos),
        },
        {
            "source": "PadChest-GR-val",
            "patient_id": sel_pids[1],
            "group_id": sel_pids[1],
            "image_path": next_img("vs_1"),
            "labels": list(second_pos),
        },
        {
            "source": "PadChest-GR-val",
            "patient_id": sel_pids[2],
            "group_id": sel_pids[2],
            "image_path": next_img("vs_2"),
            "labels": [],
        },
        {
            "source": "CheXpert",
            "patient_id": sel_pids[3],
            "group_id": sel_pids[3],
            "image_path": next_img("vs_3"),
            "labels": ["Effusion"],
            "uncertain_labels": ["Atelectasis"],
        },
        # val_calib: PadChest-GR positives & negatives
        {
            "source": "PadChest-GR-val",
            "patient_id": cal_pids[0],
            "group_id": cal_pids[0],
            "image_path": next_img("vc_0"),
            "labels": list(all_priority_pos),
        },
        {
            "source": "PadChest-GR-val",
            "patient_id": cal_pids[1],
            "group_id": cal_pids[1],
            "image_path": next_img("vc_1"),
            "labels": [],
        },
        {
            "source": "ChestX-Det-val",
            "patient_id": cal_pids[2],
            "group_id": cal_pids[2],
            "image_path": next_img("vc_2"),
            "labels": ["Cardiomegaly", "Mass"],
        },
        {
            "source": "CheXpert",
            "patient_id": cal_pids[3],
            "group_id": cal_pids[3],
            "image_path": next_img("vc_3"),
            "labels": [],
            "uncertain_labels": ["Edema"],
        },
    ]

    if include_siim_in_val:
        val_records.append(
            {
                "source": "SIIM-Pneumothorax-val",
                "patient_id": sel_pids[4],
                "group_id": sel_pids[4],
                "image_path": next_img("vs_siim"),
                "labels": ["Pneumothorax"],
            }
        )

    train_p = root / "train.jsonl"
    val_p = root / "val.jsonl"
    excl_p = root / "heldout_patient_ids.json"

    train_p.write_text("".join(json.dumps(r) + "\n" for r in train_records), encoding="utf-8")
    val_p.write_text("".join(json.dumps(r) + "\n" for r in val_records), encoding="utf-8")
    excl_p.write_text(json.dumps({"patient_ids": ["heldout_pat_999", "heldout_pat_998"]}), encoding="utf-8")

    return {
        "train_jsonl": train_p,
        "val_jsonl": val_p,
        "exclude_json": excl_p,
        "img_dir": img_dir,
    }


class TestVisionDataAndSplits(unittest.TestCase):
    def test_01_val_split_deterministic_and_disjoint(self) -> None:
        sel_ids = pick_patient_ids("val_select", 3, "split_s")
        cal_ids = pick_patient_ids("val_calib", 3, "split_c")
        rows = [
            {"patient_id": sel_ids[0], "row": 0},
            {"patient_id": cal_ids[0], "row": 1},
            {"patient_id": sel_ids[0], "row": 2},  # repeated patient stays in val_select
            {"patient_id": sel_ids[1], "row": 3},
            {"patient_id": cal_ids[1], "row": 4},
            {"patient_id": cal_ids[2], "row": 5},
            {"patient_id": sel_ids[2], "row": 6},
        ]
        sel_a, cal_a = split_val_by_patient(rows)
        rng = random.Random(77)
        shuffled = list(rows)
        rng.shuffle(shuffled)
        sel_b, cal_b = split_val_by_patient(shuffled)

        sel_p_a = {r["patient_id"] for r in sel_a}
        cal_p_a = {r["patient_id"] for r in cal_a}
        self.assertEqual(sel_p_a, {r["patient_id"] for r in sel_b})
        self.assertEqual(cal_p_a, {r["patient_id"] for r in cal_b})
        self.assertTrue(sel_p_a.isdisjoint(cal_p_a))
        for pid in sel_p_a:
            digest = hashlib.sha256(f"vision-val-v1:{pid}".encode("utf-8")).digest()
            self.assertEqual(digest[0] % 2, 0)
        for pid in cal_p_a:
            digest = hashlib.sha256(f"vision-val-v1:{pid}".encode("utf-8")).digest()
            self.assertEqual(digest[0] % 2, 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)
            out_dir = root / "split_out"
            res = validate_and_split_inputs(
                ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], output_dir=out_dir
            )
            self.assertTrue((out_dir / "val_select.jsonl").is_file())
            self.assertTrue((out_dir / "val_calib.jsonl").is_file())
            manifest = json.loads((out_dir / "data_split_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("sha256", manifest["inputs"]["train_jsonl"])
            self.assertIn("sha256", manifest["splits"]["val_select_jsonl"])
            self.assertIn("counts", manifest)
            self.assertEqual(manifest["counts"]["train"]["rows"], len(res["train_records"]))

    def test_02_fail_closed_input_checks_and_uncertain_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)

            # Check 1: excluded-ids strict schema rejections
            bad_manifest = root / "test_manifest.jsonl"
            bad_manifest.write_text('{"patient_id": "x"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_strict_excluded_patient_ids(bad_manifest)

            multi_jsonl = root / "multi.json"
            multi_jsonl.write_text('{"patient_id": "p1"}\n{"patient_id": "p2"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_strict_excluded_patient_ids(multi_jsonl)

            single_jsonl = root / "single_manifest.json"
            single_jsonl.write_text('{"patient_id": "p1", "image_path": "a.png"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_strict_excluded_patient_ids(single_jsonl)

            empty_excl = root / "empty.json"
            empty_excl.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_strict_excluded_patient_ids(empty_excl)

            list_excl = root / "list_excl.json"
            list_excl.write_text('["heldout_a", " heldout_b "]', encoding="utf-8")
            self.assertEqual(load_strict_excluded_patient_ids(list_excl), frozenset({"heldout_a", "heldout_b"}))

            base_train = [json.loads(line) for line in ds["train_jsonl"].read_text(encoding="utf-8").splitlines()]
            base_val = [json.loads(line) for line in ds["val_jsonl"].read_text(encoding="utf-8").splitlines()]

            def check_rejects(mut_train=None, mut_val=None, excl_path=None):
                tr_p = root / "mut_train.jsonl"
                va_p = root / "mut_val.jsonl"
                tr_p.write_text("".join(json.dumps(r) + "\n" for r in (mut_train or base_train)), encoding="utf-8")
                va_p.write_text("".join(json.dumps(r) + "\n" for r in (mut_val or base_val)), encoding="utf-8")
                with self.assertRaises((ValueError, FileNotFoundError)):
                    validate_and_split_inputs(tr_p, va_p, excl_path or ds["exclude_json"], write_outputs=False)

            # Check 2: missing/empty patient_id, excluded patient_id, excluded group_id
            bad = copy.deepcopy(base_train)
            bad[0]["patient_id"] = "   "
            check_rejects(mut_train=bad)

            bad = copy.deepcopy(base_train)
            bad[0]["patient_id"] = " heldout_pat_999 "
            check_rejects(mut_train=bad)

            bad = copy.deepcopy(base_train)
            bad[0]["group_id"] = "heldout_pat_998"
            check_rejects(mut_train=bad)

            # Check 3: patient overlap between train and val
            bad = copy.deepcopy(base_train)
            bad[0]["patient_id"] = base_val[0]["patient_id"]
            check_rejects(mut_train=bad)

            # Check 4: invalid source
            for bad_src in ("VinDr-CXR", "PadChest", "not_siim", ""):
                bad = copy.deepcopy(base_train)
                bad[0]["source"] = bad_src
                check_rejects(mut_train=bad)

            # Check 5: fallback IDs for ChestX-Det and CheXpert
            bad = copy.deepcopy(base_train)
            bad[0]["patient_id"] = "chestxdet_train_000123"
            check_rejects(mut_train=bad)

            bad = copy.deepcopy(base_train)
            bad[1]["patient_id"] = "chexpert_000042"
            check_rejects(mut_train=bad)

            # Check 6: CheXpert missing uncertain_labels key
            bad = copy.deepcopy(base_train)
            del bad[1]["uncertain_labels"]
            check_rejects(mut_train=bad)

            # Check 7: label not in AUX_CLASSES
            bad = copy.deepcopy(base_train)
            bad[0]["labels"] = ["UnknownPathology"]
            check_rejects(mut_train=bad)

            # Plan Addition 1: unknown uncertain_labels NOT rejected, counted in manifest
            good_unc = copy.deepcopy(base_train)
            good_unc[1]["uncertain_labels"] = ["Consolidation", "Support Devices Old", "CustomUncertain"]
            tr_ok = root / "unc_train.jsonl"
            tr_ok.write_text("".join(json.dumps(r) + "\n" for r in good_unc), encoding="utf-8")
            out_unc = root / "out_unc"
            res_unc = validate_and_split_inputs(tr_ok, ds["val_jsonl"], ds["exclude_json"], output_dir=out_unc)
            warnings_info = res_unc["manifest"]["unknown_uncertain_labels_warnings"]
            self.assertEqual(warnings_info["total_ignored"], 2)
            self.assertEqual(warnings_info["affected_records"], 1)
            self.assertEqual(
                warnings_info["by_label"],
                {"CustomUncertain": 1, "Support Devices Old": 1},
            )

            # Check 8: missing image, corrupt decode, palette mode 'P', wrong long side
            bad = copy.deepcopy(base_train)
            bad[0]["image_path"] = str(root / "does_not_exist.png")
            check_rejects(mut_train=bad)

            trunc_p = root / "truncated.png"
            valid_bytes = Path(base_train[0]["image_path"]).read_bytes()
            trunc_p.write_bytes(valid_bytes[: len(valid_bytes) // 3])
            bad = copy.deepcopy(base_train)
            bad[0]["image_path"] = str(trunc_p)
            check_rejects(mut_train=bad)

            pal_p = write_synthetic_png(root / "palette.png", seed=777, size=(512, 512), mode="P")
            bad = copy.deepcopy(base_train)
            bad[0]["image_path"] = str(pal_p)
            check_rejects(mut_train=bad)

            small_p = write_synthetic_png(root / "small256.png", seed=778, size=(256, 256), mode="L")
            bad = copy.deepcopy(base_train)
            bad[0]["image_path"] = str(small_p)
            check_rejects(mut_train=bad)

            # Check 8 accepts I;16 too
            i16_p = write_synthetic_png(root / "valid_i16.png", seed=779, size=(512, 384), mode="I;16")
            good_i16 = copy.deepcopy(base_train)
            good_i16[0]["image_path"] = str(i16_p)
            tr_i16 = root / "i16_train.jsonl"
            tr_i16.write_text("".join(json.dumps(r) + "\n" for r in good_i16), encoding="utf-8")
            validate_and_split_inputs(tr_i16, ds["val_jsonl"], ds["exclude_json"], write_outputs=False)

            # Check 9: identical decoded pixels across different patients (train vs val_calib) fails
            bad = copy.deepcopy(base_train)
            bad[0]["image_path"] = base_val[4]["image_path"]
            check_rejects(mut_train=bad)

            # Same patient reusing same image across two train rows is allowed
            dup_same_pat = copy.deepcopy(base_train)
            extra = copy.deepcopy(dup_same_pat[0])
            extra["aug_variant"] = 2
            dup_same_pat.append(extra)
            tr_same = root / "same_pat_train.jsonl"
            tr_same.write_text("".join(json.dumps(r) + "\n" for r in dup_same_pat), encoding="utf-8")
            validate_and_split_inputs(tr_same, ds["val_jsonl"], ds["exclude_json"], write_outputs=False)

            # Check 10: negative SIIM row in val fails (SIIM is positives-only)
            bad_v = copy.deepcopy(base_val)
            bad_v[-1]["labels"] = []
            check_rejects(mut_val=bad_v)

    def test_03_dataset_train_aug_val_identical_never_flipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asym_p = write_synthetic_png(root / "asym.png", seed=314, size=(512, 512), mode="L", asymmetric=True)
            recs = [
                {
                    "source": "ChestX-Det-train",
                    "patient_id": "p_aug",
                    "image_path": str(asym_p),
                    "labels": ["Pneumothorax"],
                    "aug_variant": 1,
                }
            ]
            tr_ds = vd.VisionCoreDataset(recs, image_size=RAD_DINO_IMAGE_SIZE, is_train=True)
            va_ds = vd.VisionCoreDataset(recs, image_size=RAD_DINO_IMAGE_SIZE, is_train=False)

            random.seed(1)
            t1 = tr_ds[0]["pixel_values"]
            random.seed(99999)
            t2 = tr_ds[0]["pixel_values"]
            self.assertEqual(tuple(t1.shape), (3, RAD_DINO_IMAGE_SIZE, RAD_DINO_IMAGE_SIZE))
            self.assertFalse(torch.equal(t1, t2))

            # Verify no horizontal flip: left border remains brighter than right border
            for s in range(10):
                random.seed(s)
                item = tr_ds[0]["pixel_values"]
                left_mean = float(item[:, :, :80].mean())
                right_mean = float(item[:, :, -80:].mean())
                self.assertGreater(left_mean, right_mean)

            v1 = va_ds[0]["pixel_values"]
            v2 = va_ds[0]["pixel_values"]
            self.assertTrue(torch.equal(v1, v2))

    def test_04_masks_use_uncertain_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_p = write_synthetic_png(root / "m.png", seed=44, size=(512, 512), mode="L")
            recs = [
                {
                    "source": "CheXpert",
                    "patient_id": "p_unc",
                    "image_path": str(img_p),
                    "labels": ["Effusion"],
                    "uncertain_labels": ["Edema", "Effusion", "UnknownExtraLabel"],
                },
                {
                    "source": "SIIM-Pneumothorax-train",
                    "patient_id": "p_siim",
                    "image_path": str(img_p),
                    "labels": ["Pneumothorax"],
                },
            ]
            ds = vd.VisionCoreDataset(recs, image_size=RAD_DINO_IMAGE_SIZE, is_train=False)
            it0 = ds[0]
            self.assertEqual(it0["mask"][AUX_CLASS_TO_IDX["Edema"]].item(), 0.0)
            self.assertEqual(it0["mask"][AUX_CLASS_TO_IDX["Effusion"]].item(), 1.0)
            self.assertEqual(it0["targets"][AUX_CLASS_TO_IDX["Effusion"]].item(), 1.0)
            self.assertEqual(it0["mask"][AUX_CLASS_TO_IDX["Cardiomegaly"]].item(), 1.0)
            self.assertEqual(it0["mask"][AUX_CLASS_TO_IDX["Nodule"]].item(), 0.0)

            it1 = ds[1]
            self.assertEqual(it1["mask"].sum().item(), 1.0)
            self.assertEqual(it1["mask"][AUX_CLASS_TO_IDX["Pneumothorax"]].item(), 1.0)


class TestVisionMetrics(unittest.TestCase):
    def test_05_auroc_ties_mask_siim_and_nodule_mass(self) -> None:
        # Exact hand-calculated Mann-Whitney AUROC with ties
        # scores: 0.1(y=0), 0.5(y=1), 0.5(y=0), 0.9(y=1) => U = 3.5 / 4 = 0.875
        self.assertAlmostEqual(
            mann_whitney_auroc([0, 1, 0, 1], [0.1, 0.5, 0.5, 0.9]),
            0.875,
            places=12,
        )
        self.assertAlmostEqual(mann_whitney_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=12)
        self.assertAlmostEqual(mann_whitney_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=12)
        self.assertAlmostEqual(mann_whitney_auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0, places=12)

        # Build records testing SIIM exclusion, uncertain masking, and all Nodule/Mass cases
        n_idx = AUX_CLASS_TO_IDX["Nodule"]
        m_idx = AUX_CLASS_TO_IDX["Mass"]
        records: list[dict[str, Any]] = [
            # Row 0: PadChest pos for all 8
            {"source": "PadChest-GR-val", "patient_id": "p0", "labels": [g if g != "Nodule/Mass" else "Nodule" for g in PRIORITY_GROUPS]},
            # Row 1: PadChest pos via Mass + other 7 negatives
            {"source": "PadChest-GR-val", "patient_id": "p1", "labels": ["Mass"]},
            # Row 2: PadChest all negatives (Nodule=0, Mass=0, both counted -> neg)
            {"source": "PadChest-GR-val", "patient_id": "p2", "labels": []},
            # Row 3: PadChest Nodule uncertain (masked) & Mass positive -> POSITIVE
            {"source": "PadChest-GR-val", "patient_id": "p3", "labels": ["Mass"], "uncertain_labels": ["Nodule"]},
            # Row 4: PadChest Nodule uncertain (masked) & Mass negative -> LEFT OUT of Nodule/Mass
            {"source": "PadChest-GR-val", "patient_id": "p4", "labels": [], "uncertain_labels": ["Nodule"]},
            # Row 5: CheXpert (Nodule=0, Mass=0 masked out by source; Effusion uncertain -> masked out; Cardiomegaly neg)
            {"source": "CheXpert", "patient_id": "p5", "labels": [], "uncertain_labels": ["Effusion"]},
            # Row 6: SIIM positive (must be excluded from selection_score, included in auroc_with_siim)
            {"source": "SIIM-Pneumothorax-val", "patient_id": "p6", "labels": ["Pneumothorax"]},
        ]

        logits = torch.zeros((len(records), len(AUX_CLASSES)), dtype=torch.float32)
        for cls in PRIORITY_GROUPS:
            if cls == "Nodule/Mass":
                continue
            ci = AUX_CLASS_TO_IDX[cls]
            logits[0, ci] = 2.0  # row 0 positive
            logits[1, ci] = -1.0
            logits[2, ci] = -2.0
            logits[3, ci] = -2.0
            logits[4, ci] = -2.0
            logits[5, ci] = 0.0

        # Pneumothorax: row 6 (SIIM, pos) given artificially terrible logit -10.0 so with_siim drops sharply
        ptx_idx = AUX_CLASS_TO_IDX["Pneumothorax"]
        logits[6, ptx_idx] = -10.0
        # Also set row 1..2 ptx lower than row 0 -> Pneumothorax without SIIM = 1.0, WITH SIIM < 1.0!
        # Effusion: row 5 had Effusion masked as uncertain -> even giving it logit +10.0 must not affect Effusion AUROC!
        eff_idx = AUX_CLASS_TO_IDX["Effusion"]
        logits[5, eff_idx] = 10.0

        # Nodule/Mass logits:
        # Row 0 (pos): Nodule=3.0, Mass=-5.0 -> max sig = sig(3.0)
        # Row 1 (pos): Nodule=-5.0, Mass=2.0 -> max sig = sig(2.0)
        # Row 2 (neg): Nodule=-3.0, Mass=-2.0 -> max sig = sig(-2.0)
        # Row 3 (pos via Mass while Nodule masked): Nodule=0.5, Mass=1.0 -> max sig = sig(1.0)
        # Row 4 (masked left out): Nodule=10.0, Mass=-10.0 (would ruin AUROC if not excluded!)
        logits[0, n_idx], logits[0, m_idx] = 3.0, -5.0
        logits[1, n_idx], logits[1, m_idx] = -5.0, 2.0
        logits[2, n_idx], logits[2, m_idx] = -3.0, -2.0
        logits[3, n_idx], logits[3, m_idx] = 0.5, 1.0
        logits[4, n_idx], logits[4, m_idx] = 10.0, -10.0

        res = evaluate_val_select(records, logits)
        self.assertAlmostEqual(res["groups"]["Pneumothorax"]["auroc"], 1.0, places=12)
        self.assertLess(res["auroc_with_siim"]["groups"]["Pneumothorax"]["auroc"], 1.0)
        self.assertAlmostEqual(res["groups"]["Effusion"]["auroc"], 1.0, places=12)
        # Nodule/Mass has 3 positives (rows 0, 1, 3) and 2 negatives: row 2, and row 5 (a CheXpert Normal study,
        # whose implied negatives (Amendment 01) supervise Nodule and Mass); rows 4/6 excluded; all pos > neg -> 1.0
        self.assertEqual(res["groups"]["Nodule/Mass"]["pos_rows"], 3)
        self.assertEqual(res["groups"]["Nodule/Mass"]["neg_rows"], 2)
        self.assertAlmostEqual(res["groups"]["Nodule/Mass"]["auroc"], 1.0, places=12)
        self.assertAlmostEqual(res["selection_score"], 1.0, places=12)
        self.assertIn("Nodule", res["member_aurocs"])
        self.assertIn("Mass", res["member_aurocs"])
        self.assertIn("PadChest-GR", res["per_source"])
        self.assertIsNotNone(res["source_stratified_auroc"]["mean_auroc"])


class TestTrainerMechanics(unittest.TestCase):
    def test_06_gradient_accumulation_matches_combined_batch(self) -> None:
        """
        Plan Addition 2: dropout=0, backbone in eval() mode, exact same fixed inputs for both
        paths; compares EVERY parameter gradient against combined batch with tolerance
        atol=1e-5, rtol=1e-4, including SIIM + PadChest-GR unequal mask sums and short window.
        """
        atol = 1e-5
        rtol = 1e-4
        criterion = SourceMaskedAsymmetricLoss()

        torch.manual_seed(11)
        x_siim = torch.randn(2, 3, RAD_DINO_IMAGE_SIZE, RAD_DINO_IMAGE_SIZE)
        y_siim = torch.zeros(2, len(AUX_CLASSES))
        y_siim[:, AUX_CLASS_TO_IDX["Pneumothorax"]] = 1.0
        m_siim = torch.zeros(2, len(AUX_CLASSES))
        m_siim[:, AUX_CLASS_TO_IDX["Pneumothorax"]] = 1.0  # n_0 = 2

        x_pad = torch.randn(2, 3, RAD_DINO_IMAGE_SIZE, RAD_DINO_IMAGE_SIZE)
        y_pad = torch.zeros(2, len(AUX_CLASSES))
        y_pad[0, AUX_CLASS_TO_IDX["Effusion"]] = 1.0
        y_pad[1, AUX_CLASS_TO_IDX["Normal"]] = 1.0
        m_pad = torch.ones(2, len(AUX_CLASSES))  # n_1 = 52

        b_siim = {"pixel_values": x_siim, "targets": y_siim, "mask": m_siim}
        b_pad = {"pixel_values": x_pad, "targets": y_pad, "mask": m_pad}

        bb_ref = make_tiny_dinov2_backbone(seed=77)
        bb_acc = copy.deepcopy(bb_ref)

        m_ref = RadDinoVisionCore(backbone=bb_ref, dropout_p=0.0)
        m_acc = RadDinoVisionCore(backbone=bb_acc, dropout_p=0.0)
        m_acc.load_state_dict(m_ref.state_dict())

        # Stage B unfreezing tests gradients across BOTH heads AND last 6 backbone blocks + layernorm.
        for mod in (m_ref, m_acc):
            mod.set_training_stage("B", 6)
            mod.train()
            mod.backbone.eval()

        # Combined single batch forward/backward reference
        m_ref.zero_grad(set_to_none=True)
        x_all = torch.cat([x_siim, x_pad], dim=0)
        y_all = torch.cat([y_siim, y_pad], dim=0)
        m_all = torch.cat([m_siim, m_pad], dim=0)
        loss_comb = combined_vision_loss(m_ref.forward_components(x_all), y_all, m_all, criterion)
        loss_comb.backward()

        # Accumulated window gradients WITHOUT stepping optimizer (capture raw .grad via clip_grad_norm huge)
        opt_acc = build_stage_b_optimizer(m_acc)
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(0.0)):
            with patch.object(opt_acc, "step", lambda: None):
                run_accumulation_window(
                    model=m_acc,
                    criterion=criterion,
                    optimizer=opt_acc,
                    window=[b_siim, b_pad],
                    device=torch.device("cpu"),
                )

        max_abs_diff = 0.0
        checked = 0
        for (name, p_ref), (_, p_acc) in zip(m_ref.named_parameters(), m_acc.named_parameters()):
            if not p_ref.requires_grad:
                self.assertIsNone(p_acc.grad)
                continue
            self.assertIsNotNone(p_ref.grad, f"Missing ref grad on {name}")
            self.assertIsNotNone(p_acc.grad, f"Missing acc grad on {name}")
            diff = float((p_ref.grad - p_acc.grad).abs().max().item())
            max_abs_diff = max(max_abs_diff, diff)
            checked += 1
            torch.testing.assert_close(
                p_acc.grad,
                p_ref.grad,
                atol=atol,
                rtol=rtol,
                msg=lambda msg, n=name, d=diff: f"Grad mismatch on {n} (max_diff={d:.6g}): {msg}",
            )
        self.assertGreater(checked, 0)

        # Short last window (1 batch when grad_accum=2) must match single batch directly
        x_short = torch.randn(1, 3, RAD_DINO_IMAGE_SIZE, RAD_DINO_IMAGE_SIZE)
        y_short = torch.zeros(1, len(AUX_CLASSES))
        y_short[0, AUX_CLASS_TO_IDX["Fracture"]] = 1.0
        m_short = torch.zeros(1, len(AUX_CLASSES))
        m_short[0, AUX_CLASS_TO_IDX["Fracture"]] = 1.0
        b_short = {"pixel_values": x_short, "targets": y_short, "mask": m_short}

        m_ref.zero_grad(set_to_none=True)
        loss_s = combined_vision_loss(m_ref.forward_components(x_short), y_short, m_short, criterion)
        loss_s.backward()

        m_acc.zero_grad(set_to_none=True)
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(0.0)):
            with patch.object(opt_acc, "step", lambda: None):
                run_accumulation_window(
                    model=m_acc,
                    criterion=criterion,
                    optimizer=opt_acc,
                    window=[b_short],
                    device=torch.device("cpu"),
                )
        for (name, p_ref), (_, p_acc) in zip(m_ref.named_parameters(), m_acc.named_parameters()):
            if p_ref.requires_grad:
                torch.testing.assert_close(
                    p_acc.grad, p_ref.grad, atol=atol, rtol=rtol,
                    msg=lambda msg, n=name: f"Short window mismatch on {n}: {msg}",
                )

    def test_07_stage_a_and_b_freezing_weight_decay_and_scheduler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)
            bb = make_tiny_dinov2_backbone(seed=17)
            init_bb_state = {k: v.clone() for k, v in bb.state_dict().items()}

            # Inspect optimizer weight decay rules directly on Stage B
            model_tmp = RadDinoVisionCore(backbone=make_tiny_dinov2_backbone(seed=17), dropout_p=0.0)
            model_tmp.set_training_stage("B", 6)
            opt_b = build_stage_b_optimizer(model_tmp)
            for pg in opt_b.param_groups:
                gname = pg["group_name"]
                wd = pg["weight_decay"]
                lr = pg["lr"]
                if "backbone" in gname:
                    self.assertAlmostEqual(lr, 2e-5)
                else:
                    self.assertAlmostEqual(lr, 3e-4)
                if "no_decay" in gname:
                    self.assertEqual(wd, 0.0)
                    for p in pg["params"]:
                        self.assertTrue(p.ndim <= 1)
                else:
                    self.assertAlmostEqual(wd, 1e-2)
                    for p in pg["params"]:
                        self.assertGreaterEqual(p.ndim, 2)

            # Confirm all LayerNorm / bias params landed in no_decay
            no_decay_ids = {id(p) for pg in opt_b.param_groups if pg["weight_decay"] == 0.0 for p in pg["params"]}
            for name, p in model_tmp.named_parameters():
                if not p.requires_grad:
                    continue
                if name.endswith(".bias") or p.ndim <= 1:
                    self.assertIn(id(p), no_decay_ids, f"Param {name} should have weight_decay=0.0")

            # Stop after Stage A (epoch 1) and verify backbone weights/buffers are untouched & backbone.eval()
            out_a = root / "stage_a"
            run_training(
                train_jsonl=ds["train_jsonl"],
                val_jsonl=ds["val_jsonl"],
                exclude_patients_json=ds["exclude_json"],
                output_dir=out_a,
                seed=42,
                batch_size=2,
                grad_accum=2,
                num_workers=0,
                device="cpu",
                backbone=bb,
                dropout_p=0.0,
                stop_after_epoch=STAGE_A_EPOCHS - 1,
            )
            self.assertFalse(bb.training)  # backbone remains in eval() after validation
            for k, v_init in init_bb_state.items():
                self.assertTrue(torch.equal(bb.state_dict()[k], v_init), f"Stage A modified backbone {k}")

            # Resume into Stage B and verify blocks 0..1 + embeddings NEVER change while last 6 + layernorm DO
            res_b = run_training(
                train_jsonl=ds["train_jsonl"],
                val_jsonl=ds["val_jsonl"],
                exclude_patients_json=ds["exclude_json"],
                output_dir=out_a,
                seed=42,
                resume=True,
                batch_size=2,
                grad_accum=2,
                num_workers=0,
                device="cpu",
                backbone=bb,
                dropout_p=0.0,
            )
            reloaded, _ = load_vision_core(out_a / "vision_core_last.pt", device="cpu")
            bb_end = reloaded.backbone.state_dict()
            for k, v_init in init_bb_state.items():
                if k.startswith("embeddings.") or k.startswith("encoder.layer.0.") or k.startswith("encoder.layer.1."):
                    self.assertTrue(torch.equal(bb_end[k], v_init), f"Frozen backbone param {k} changed in Stage B")

            changed_last6 = sum(
                1 for k, v_init in init_bb_state.items()
                if any(k.startswith(f"encoder.layer.{i}.") for i in range(2, 8))
                and not torch.equal(bb_end[k], v_init)
            )
            changed_ln = sum(
                1 for k, v_init in init_bb_state.items()
                if k.startswith("layernorm.") and not torch.equal(bb_end[k], v_init)
            )
            self.assertGreater(changed_last6, 0)
            self.assertGreater(changed_ln, 0)
            self.assertEqual(res_b["state_counters"]["scheduler_steps"], STAGE_B_EPOCHS * 1)

            # Scheduler step count stays exact when a step is skipped
            m_sched = RadDinoVisionCore(backbone=make_tiny_dinov2_backbone(seed=19), dropout_p=0.0)
            m_sched.set_training_stage("B", 6)
            opt_s = build_stage_b_optimizer(m_sched)
            from execution.train_vision_core import build_stage_b_scheduler

            sched_s = build_stage_b_scheduler(opt_s, total_steps=16)
            counters = {
                "non_finite_loss_events": 0,
                "non_finite_grad_events": 0,
                "consecutive_overflow_skips": 0,
                "optimizer_steps": 0,
                "scheduler_steps": 0,
            }
            criterion = SourceMaskedAsymmetricLoss()
            good_batch = {
                "pixel_values": torch.randn(2, 3, RAD_DINO_IMAGE_SIZE, RAD_DINO_IMAGE_SIZE),
                "targets": torch.zeros(2, len(AUX_CLASSES)),
                "mask": torch.ones(2, len(AUX_CLASSES)),
            }
            # 1 good step -> scheduler steps once
            run_accumulation_window(m_sched, criterion, opt_s, [good_batch], torch.device("cpu"), scheduler=sched_s, state_counters=counters)
            self.assertEqual(counters["optimizer_steps"], 1)
            self.assertEqual(counters["scheduler_steps"], 1)
            lr_after_1 = sched_s.get_last_lr()[0]

            # Skipped non-finite grad step -> scheduler must NOT step
            with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("inf"))):
                r_skip = run_accumulation_window(
                    m_sched, criterion, opt_s, [good_batch], torch.device("cpu"), scheduler=sched_s, state_counters=counters
                )
            self.assertEqual(r_skip["status"], "non_finite_grad")
            self.assertEqual(counters["optimizer_steps"], 1)
            self.assertEqual(counters["scheduler_steps"], 1)
            self.assertEqual(sched_s.get_last_lr()[0], lr_after_1)

    def test_08_non_finite_guards_loss_grad_scaler_and_val(self) -> None:
        criterion = SourceMaskedAsymmetricLoss()
        good_batch = {
            "pixel_values": torch.randn(2, 3, RAD_DINO_IMAGE_SIZE, RAD_DINO_IMAGE_SIZE),
            "targets": torch.zeros(2, len(AUX_CLASSES)),
            "mask": torch.ones(2, len(AUX_CLASSES)),
        }

        # 1. Non-finite training loss: 1st event drops window grads without step; 2nd event aborts
        m1 = RadDinoVisionCore(backbone=make_tiny_dinov2_backbone(seed=31), dropout_p=0.0)
        m1.set_training_stage("A")
        opt1 = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad], lr=1e-3)
        c1 = {
            "non_finite_loss_events": 0,
            "non_finite_grad_events": 0,
            "consecutive_overflow_skips": 0,
            "optimizer_steps": 0,
            "scheduler_steps": 0,
        }
        r1 = run_accumulation_window(
            m1,
            criterion,
            opt1,
            [good_batch, good_batch],
            torch.device("cpu"),
            state_counters=c1,
            batch_loss_override=lambda b_i, loss_i, b: (loss_i * float("nan")) if b_i == 1 else loss_i,
        )
        self.assertEqual(r1["status"], "non_finite_loss")
        self.assertFalse(r1["abort"])
        self.assertEqual(c1["optimizer_steps"], 0)
        for p in m1.parameters():
            self.assertIsNone(p.grad)  # window grads dropped after batch 0 succeeded and batch 1 was NaN

        r2 = run_accumulation_window(
            m1,
            criterion,
            opt1,
            [good_batch],
            torch.device("cpu"),
            state_counters=c1,
            batch_loss_override=lambda b_i, loss_i, b: loss_i * float("nan"),
        )
        self.assertEqual(r2["status"], "non_finite_loss")
        self.assertTrue(r2["abort"])

        # End-to-end loss abort -> non-zero return and NO go_no_go.json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)
            out_abort = root / "out_loss_abort"
            with self.assertRaises(TrainingAbortedError):
                run_training(
                    ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_abort,
                    seed=42, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                    backbone=make_tiny_dinov2_backbone(seed=31), dropout_p=0.0,
                    on_batch_loss_override=lambda ep, win, b_i, l_i, b: l_i * float("nan"),
                )
            self.assertFalse((out_abort / "go_no_go.json").exists())

        # 2. Non-finite gradient norm without scaler: aborts at 3rd event
        m2 = RadDinoVisionCore(backbone=make_tiny_dinov2_backbone(seed=32), dropout_p=0.0)
        m2.set_training_stage("A")
        opt2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=1e-3)
        c2 = {
            "non_finite_loss_events": 0,
            "non_finite_grad_events": 0,
            "consecutive_overflow_skips": 0,
            "optimizer_steps": 0,
            "scheduler_steps": 0,
        }
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("inf"))):
            g1 = run_accumulation_window(m2, criterion, opt2, [good_batch], torch.device("cpu"), state_counters=c2)
            g2 = run_accumulation_window(m2, criterion, opt2, [good_batch], torch.device("cpu"), state_counters=c2)
            g3 = run_accumulation_window(m2, criterion, opt2, [good_batch], torch.device("cpu"), state_counters=c2)
        self.assertFalse(g1["abort"])
        self.assertFalse(g2["abort"])
        self.assertTrue(g3["abort"])
        self.assertEqual(c2["non_finite_grad_events"], 3)
        self.assertEqual(c2["optimizer_steps"], 0)

        # 3. Overflow with GradScaler("cpu"): finite loss, scale drops, scheduler doesn't step, aborts at 20 consecutive
        m3 = RadDinoVisionCore(backbone=make_tiny_dinov2_backbone(seed=33), dropout_p=0.0)
        m3.set_training_stage("B", 6)
        opt3 = build_stage_b_optimizer(m3)
        from execution.train_vision_core import build_stage_b_scheduler

        sched3 = build_stage_b_scheduler(opt3, total_steps=30)
        scaler = torch.amp.GradScaler("cpu", init_scale=65536.0, enabled=True)
        self.assertTrue(scaler.is_enabled())
        c3 = {
            "non_finite_loss_events": 0,
            "non_finite_grad_events": 0,
            "consecutive_overflow_skips": 0,
            "optimizer_steps": 0,
            "scheduler_steps": 0,
        }
        overflow_active = {"on": True}

        def overflow_hook(grad: torch.Tensor) -> torch.Tensor:
            if overflow_active["on"]:
                return torch.full_like(grad, float("inf"))
            return grad

        handle = m3.global_head[2].weight.register_hook(overflow_hook)
        try:
            # Verify consecutive_overflow_skips resets after a non-skipped clean step
            res_reset = run_accumulation_window(
                m3, criterion, opt3, [good_batch], torch.device("cpu"),
                scaler=scaler, scheduler=sched3, state_counters=c3,
            )
            self.assertEqual(res_reset["status"], "scaler_overflow_skip")
            self.assertEqual(c3["consecutive_overflow_skips"], 1)
            overflow_active["on"] = False
            res_clean = run_accumulation_window(
                m3, criterion, opt3, [good_batch], torch.device("cpu"),
                scaler=scaler, scheduler=sched3, state_counters=c3,
            )
            self.assertEqual(res_clean["status"], "ok")
            self.assertEqual(c3["consecutive_overflow_skips"], 0)
            self.assertEqual(c3["scheduler_steps"], 1)

            overflow_active["on"] = True
            for k in range(19):
                res_k = run_accumulation_window(
                    m3, criterion, opt3, [good_batch], torch.device("cpu"),
                    scaler=scaler, scheduler=sched3, state_counters=c3,
                )
                self.assertEqual(res_k["status"], "scaler_overflow_skip")
                self.assertFalse(res_k["abort"])
                self.assertLess(res_k["scale_after"], res_k["scale_before"])
                self.assertEqual(c3["non_finite_loss_events"], 0)  # finite loss overflow is not a loss event
                self.assertEqual(c3["scheduler_steps"], 1)

            res_20 = run_accumulation_window(
                m3, criterion, opt3, [good_batch], torch.device("cpu"),
                scaler=scaler, scheduler=sched3, state_counters=c3,
            )
            self.assertEqual(res_20["status"], "scaler_overflow_skip")
            self.assertTrue(res_20["abort"])
            self.assertEqual(c3["consecutive_overflow_skips"], 20)

            # Verify N == 0 zero-mask window skips step without advancing optimizer/scheduler
            zero_batch = {
                "pixel_values": good_batch["pixel_values"],
                "targets": good_batch["targets"],
                "mask": torch.zeros_like(good_batch["mask"]),
            }
            res_zero = run_accumulation_window(
                m3, criterion, opt3, [zero_batch], torch.device("cpu"),
                scheduler=sched3, state_counters=c3,
            )
            self.assertEqual(res_zero["status"], "skipped_zero_mask")
            self.assertFalse(res_zero["stepped"])
        finally:
            handle.remove()

        # 4. Non-finite validation logits abort before scoring/saving
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)
            out_val_abort = root / "out_val_abort"
            bb_val = make_tiny_dinov2_backbone(seed=34)

            def corrupt_eval_forward(*args, **kwargs):
                raise AssertionError("Should not run")

            # Inject NaN in val_select output via hook that triggers only when not grad-enabled
            m_hook_handle = None

            orig_forward = RadDinoVisionCore.forward_components

            def nan_on_val_forward(self_m, pv):
                out = orig_forward(self_m, pv)
                if not torch.is_grad_enabled():
                    out["logits"] = out["logits"] * float("nan")
                return out

            with patch.object(RadDinoVisionCore, "forward_components", nan_on_val_forward):
                with self.assertRaises(TrainingAbortedError):
                    run_training(
                        ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_val_abort,
                        seed=42, batch_size=2, grad_accum=2, num_workers=0, device="cpu",
                        backbone=bb_val, dropout_p=0.0,
                    )
            self.assertFalse((out_val_abort / "vision_core.pt").exists())
            self.assertFalse((out_val_abort / "epoch_metrics.jsonl").exists())
            self.assertFalse((out_val_abort / "go_no_go.json").exists())

    def test_09_interrupt_and_resume_exact_parity_cpu(self) -> None:
        """
        Plan Addition 3: Interrupt at epoch boundary inside Stage A (epoch 0 -> 1) AND
        at Stage A -> Stage B boundary (epoch 1 -> 2). Both resumed runs match uninterrupted
        10-epoch CPU run within tol (atol=1e-6, rtol=1e-5).
        """
        tol_atol = 1e-6
        tol_rtol = 1e-5
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)

            # Uninterrupted reference
            out_full = root / "full"
            res_full = run_training(
                ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_full,
                seed=1234, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
            )

            # Case 1: Interrupt inside Stage A (after epoch 0) then resume
            out_res_a = root / "resume_in_stage_a"
            inter_a = run_training(
                ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_res_a,
                seed=1234, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
                stop_after_epoch=0,
            )
            self.assertTrue(inter_a["interrupted"])
            self.assertEqual(inter_a["next_epoch"], 1)

            res_a = run_training(
                ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_res_a,
                seed=1234, resume=True, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
            )

            # Case 2: Interrupt at Stage A -> Stage B boundary (after epoch 1) then resume
            out_res_b = root / "resume_at_stage_ab"
            inter_b = run_training(
                ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_res_b,
                seed=1234, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
                stop_after_epoch=1,
            )
            self.assertTrue(inter_b["interrupted"])
            self.assertEqual(inter_b["next_epoch"], 2)

            res_b = run_training(
                ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_res_b,
                seed=1234, resume=True, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
            )

            full_last, _ = load_vision_core(out_full / "vision_core_last.pt", device="cpu")
            for label, res_r, out_r in (
                ("StageA_boundary", res_a, out_res_a),
                ("StageAB_boundary", res_b, out_res_b),
            ):
                self.assertEqual(res_r["best_epoch"], res_full["best_epoch"], label)
                self.assertAlmostEqual(
                    res_r["best_selection_score"], res_full["best_selection_score"], places=6, msg=label
                )
                self.assertEqual(res_r["state_counters"], res_full["state_counters"], label)

                r_last, _ = load_vision_core(out_r / "vision_core_last.pt", device="cpu")
                for k, v_f in full_last.state_dict().items():
                    torch.testing.assert_close(
                        r_last.state_dict()[k], v_f, atol=tol_atol, rtol=tol_rtol,
                        msg=lambda msg, lbl=label, key=k: f"{lbl} weight mismatch {key}: {msg}",
                    )
                for e_f, e_r in zip(res_full["epoch_metrics"], res_r["epoch_metrics"]):
                    self.assertEqual(e_f["epoch"], e_r["epoch"])
                    self.assertAlmostEqual(e_f["selection_score"], e_r["selection_score"], places=6)
                    self.assertAlmostEqual(e_f["train_loss_mean"], e_r["train_loss_mean"], places=6)

                g_full = json.loads((out_full / "go_no_go.json").read_text(encoding="utf-8"))
                g_res = json.loads((out_r / "go_no_go.json").read_text(encoding="utf-8"))
                self.assertEqual(g_full["selected_epoch"], g_res["selected_epoch"])
                self.assertAlmostEqual(g_full["auroc_gate"]["value"], g_res["auroc_gate"]["value"], places=6)

            # Without --resume must refuse non-empty output_dir
            with self.assertRaises(FileExistsError):
                run_training(
                    ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_full,
                    seed=1234, resume=False, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                    backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
                )

            # --resume refuses mismatched seed or changed input hash
            with self.assertRaises(ValueError):
                run_training(
                    ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_res_b,
                    seed=9999, resume=True, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                    backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
                )

            bad_val = root / "changed_val.jsonl"
            bad_val.write_text(ds["val_jsonl"].read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                # Also alter a hash while keeping valid rows: clone ds['exclude_json'] with extra ID
                changed_excl = root / "changed_excl.json"
                changed_excl.write_text('["heldout_pat_999", "extra_excl"]', encoding="utf-8")
                run_training(
                    ds["train_jsonl"], ds["val_jsonl"], changed_excl, out_res_b,
                    seed=1234, resume=True, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                    backbone=make_tiny_dinov2_backbone(seed=55), dropout_p=0.0,
                )

    def test_10_end_to_end_outputs_dryrun_and_val_calib_unopened(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)
            out_dir = root / "e2e"

            # Precompute which image paths belong ONLY to val_calib so we can spy on Dataset opens
            cal_pids = {
                r["patient_id"]
                for r in [json.loads(l) for l in ds["val_jsonl"].read_text(encoding="utf-8").splitlines()]
                if patient_split_bucket(r["patient_id"]) == "val_calib"
            }
            cal_imgs = {
                str(r["image_path"])
                for r in [json.loads(l) for l in ds["val_jsonl"].read_text(encoding="utf-8").splitlines()]
                if r["patient_id"] in cal_pids
            }

            orig_preprocess = vd.preprocess_to_rgb_image
            opened_by_dataset: list[str] = []

            def spy_preprocess(path_or_img, image_size=RAD_DINO_IMAGE_SIZE):
                opened_by_dataset.append(str(path_or_img))
                return orig_preprocess(path_or_img, image_size=image_size)

            with patch.object(vd, "preprocess_to_rgb_image", side_effect=spy_preprocess):
                res = run_training(
                    ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_dir,
                    seed=42, batch_size=2, grad_accum=2, num_workers=0, device="cpu",
                    backbone=make_tiny_dinov2_backbone(seed=91), dropout_p=0.0,
                )

            self.assertGreater(len(opened_by_dataset), 0)
            self.assertTrue(
                cal_imgs.isdisjoint(set(opened_by_dataset)),
                f"val_calib image unexpectedly opened by dataset: {cal_imgs.intersection(opened_by_dataset)}",
            )

            expected_files = [
                "val_select.jsonl",
                "val_calib.jsonl",
                "data_split_manifest.json",
                "run_config.json",
                "train_vision_core_log.jsonl",
                "epoch_metrics.jsonl",
                "vision_core.pt",
                "vision_core_last.pt",
                "last_state.pt",
                "go_no_go.json",
            ]
            for fname in expected_files:
                self.assertTrue((out_dir / fname).is_file(), f"Missing output {fname}")

            reloaded_best, meta = load_vision_core(out_dir / "vision_core.pt", device="cpu")
            self.assertEqual(len(reloaded_best.classes), len(AUX_CLASSES))

            epochs = [json.loads(l) for l in (out_dir / "epoch_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(epochs), TOTAL_EPOCHS)
            max_score = max(e["selection_score"] for e in epochs)
            expected_best = next(e["epoch"] for e in epochs if e["selection_score"] == max_score)
            self.assertEqual(res["best_epoch"], expected_best)

            go_no_go = json.loads((out_dir / "go_no_go.json").read_text(encoding="utf-8"))
            self.assertIn(go_no_go["overall"], ("FAIL", "PENDING"))
            self.assertNotEqual(go_no_go["overall"], "PASS")
            self.assertEqual(go_no_go["sensitivity_gate"]["status"], "PENDING_TASK4")
            self.assertIn(go_no_go["auroc_gate"]["status"], ("FAIL", "PROVISIONAL_SELECTION_SPLIT"))
            self.assertTrue(go_no_go["low_count"])
            self.assertEqual(len(go_no_go["groups"]), len(PRIORITY_GROUPS))
            for g in PRIORITY_GROUPS:
                self.assertIn("patient_bootstrap_95_ci", go_no_go["groups"][g])

            run_cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
            self.assertFalse(run_cfg["dry_run"])
            self.assertEqual(len(run_cfg["limitations"]), 4)

            # Dry run checks: N Stage A + N Stage B, vision_core_DRYRUN.pt only, no go_no_go.json
            out_dry = root / "dry_run"
            dry_res = run_training(
                ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out_dry,
                seed=42, dry_run_steps=4, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                backbone=make_tiny_dinov2_backbone(seed=92), dropout_p=0.0,
            )
            self.assertTrue((out_dry / "vision_core_DRYRUN.pt").is_file())
            self.assertFalse((out_dry / "vision_core.pt").exists())
            self.assertFalse((out_dry / "go_no_go.json").exists())
            dry_cfg = json.loads((out_dry / "run_config.json").read_text(encoding="utf-8"))
            self.assertTrue(dry_cfg["dry_run"])
            self.assertEqual(dry_cfg["dry_run_steps"], 4)
            self.assertIn("stage_profiles", dry_cfg["dry_run_profile"])
            for st in ("A", "B"):
                prof = dry_cfg["dry_run_profile"]["stage_profiles"][st]
                self.assertEqual(prof["steps_executed"], 4)
                self.assertIn("data_seconds_per_step", prof)
                self.assertIn("compute_seconds_per_step", prof)
                self.assertIn("projected_stage_seconds", prof)
                self.assertIn("peak_gpu_memory_allocated_bytes", prof)
                self.assertIn("peak_gpu_memory_reserved_bytes", prof)
            self.assertLessEqual(dry_cfg["dry_run_profile"]["val_rows_evaluated"], DRY_RUN_VAL_MAX_ROWS)

    def test_11_insufficient_data_abort_and_low_count_marking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)

            # Remove Fracture positives from val_calib only -> pre-model abort INSUFFICIENT_DATA
            val_rows = [json.loads(l) for l in ds["val_jsonl"].read_text(encoding="utf-8").splitlines()]
            cal_pids = {
                r["patient_id"] for r in val_rows if patient_split_bucket(r["patient_id"]) == "val_calib"
            }
            for r in val_rows:
                if r["patient_id"] in cal_pids and "Fracture" in r["labels"]:
                    r["labels"] = [lbl for lbl in r["labels"] if lbl != "Fracture"]

            bad_val = root / "insuff_val.jsonl"
            bad_val.write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")
            out_insuff = root / "out_insuff"

            # Prove abort happens BEFORE loading RadDinoVisionCore
            with patch("execution.train_vision_core.RadDinoVisionCore", side_effect=AssertionError("Model loaded!")):
                with self.assertRaises(InsufficientDataError) as ctx:
                    run_training(
                        ds["train_jsonl"], bad_val, ds["exclude_json"], out_insuff,
                        seed=42, batch_size=2, grad_accum=2, num_workers=0, device="cpu",
                    )
            self.assertIn("INSUFFICIENT_DATA", str(ctx.exception))
            self.assertFalse((out_insuff / "go_no_go.json").exists())

            # Also verify CLI returns non-zero exit code on INSUFFICIENT_DATA
            rc = trainer_main([
                "--train-jsonl", str(ds["train_jsonl"]),
                "--val-jsonl", str(bad_val),
                "--exclude-patients-json", str(ds["exclude_json"]),
                "--output-dir", str(root / "out_insuff_cli"),
                "--batch-size", "2",
                "--grad-accum", "2",
                "--num-workers", "0",
                "--device", "cpu",
            ])
            self.assertNotEqual(rc, 0)

            # Verify LOW_COUNT propagated to split manifest on valid <20 patient dataset
            sel_recs = [r for r in [json.loads(l) for l in ds["val_jsonl"].read_text(encoding="utf-8").splitlines()] if patient_split_bucket(r["patient_id"]) == "val_select"]
            cal_recs = [r for r in [json.loads(l) for l in ds["val_jsonl"].read_text(encoding="utf-8").splitlines()] if patient_split_bucket(r["patient_id"]) == "val_calib"]
            gc = check_val_group_counts(sel_recs, cal_recs)
            self.assertTrue(gc["any_low_count"])
            self.assertEqual(gc["low_count_flag"], "LOW_COUNT")
            self.assertEqual(len(gc["low_count_groups"]), len(PRIORITY_GROUPS))

    def test_12_worker_init_fn_new_seed_per_epoch_and_reproducible(self) -> None:
        seed = 42
        ds = _RandomWorkerDataset(length=8)

        def collect_two_epochs(run_seed: int) -> tuple[list[float], list[float]]:
            gen = torch.Generator()
            gen.manual_seed(run_seed)
            loader = torch.utils.data.DataLoader(
                ds,
                batch_size=2,
                shuffle=False,
                num_workers=2,
                persistent_workers=False,
                generator=gen,
                worker_init_fn=vd._make_worker_init_fn(run_seed),
            )
            epoch0 = [float(x) for batch in loader for x in batch]
            epoch1 = [float(x) for batch in loader for x in batch]
            return epoch0, epoch1

        ep0_a, ep1_a = collect_two_epochs(seed)
        ep0_b, ep1_b = collect_two_epochs(seed)

        self.assertEqual(len(ep0_a), 8)
        self.assertEqual(len(ep1_a), 8)
        self.assertNotEqual(ep0_a, ep1_a)
        self.assertEqual(ep0_a, ep0_b)
        self.assertEqual(ep1_a, ep1_b)


if __name__ == "__main__":
    unittest.main()
