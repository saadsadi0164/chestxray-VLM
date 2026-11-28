"""
ChestXStudio-VLM: Automated Data Integrity Tests (Task 01)
Path: tests/test_data_integrity.py

All tests run 100% offline in temporary directories with zero HuggingFace downloads,
zero skips, and zero writes to `.tmp/`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution import build_rulebook_dataset as brd
from execution import verify_locked_testset as vlt
from execution.build_heldout_test_set import _save_raw_aspect_512
from execution.build_rulebook_dataset import (
    _save_resized_image,
    format_vlm_chat_sample,
    load_chestx_det_hf,
    load_chexpert_hf,
    load_padchest_gr_hf,
    load_siim_pneumo_hf,
    split_records_by_group,
)
from execution.preprocess import normalize_cxr_to_rgb, save_lossless_aspect_image
from execution.train_rulebook_vlm import (
    AUX_CLASS_TO_IDX,
    RulebookCXRDataset,
    _sample_to_aux_mask,
    _source_to_aux_mask,
)


class _FakeTokenizer:
    """Offline character-level tokenizer preserving exact offsets for v3 loss weighting."""

    def encode(self, text: str) -> list[int]:
        return [ord(ch) + 100 for ch in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(int(tid) - 100) for tid in token_ids if int(tid) >= 100)


class _FakeProcessor:
    """Minimal offline processor compatible with RulebookCXRDataset."""

    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()

    def apply_chat_template(
        self,
        messages: list[dict],
        add_generation_prompt: bool = False,
        tokenize: bool = False,
    ) -> str:
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            chunks = []
            for item in msg.get("content", []):
                if item.get("type") == "text":
                    chunks.append(str(item.get("text", "")))
                elif item.get("type") == "image":
                    chunks.append("<image>")
            parts.append(f"<{role}>{''.join(chunks)}")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def __call__(
        self,
        text: list[str],
        images: list[list[Image.Image]] | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        ids = self.tokenizer.encode(text[0])
        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if images:
            arr = np.asarray(images[0][0], dtype=np.float32) / 255.0
            pix = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            out["pixel_values"] = pix
        return out


def _make_synthetic_cxr_a(h: int = 600, w: int = 480) -> np.ndarray:
    """Creates a smooth asymmetric synthetic chest-like pattern for duplicate tests."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / max(1, h - 1)
    xn = xx / max(1, w - 1)
    left_lung = np.exp(-(((xn - 0.30) / 0.14) ** 2 + ((yn - 0.45) / 0.28) ** 2))
    right_lung = np.exp(-(((xn - 0.70) / 0.14) ** 2 + ((yn - 0.48) / 0.25) ** 2))
    spine = np.exp(-(((xn - 0.50) / 0.06) ** 2))
    field = 0.65 * spine + 0.35 * yn - 0.45 * left_lung - 0.40 * right_lung
    scaled = (field - field.min()) / max(1e-6, field.max() - field.min())
    return np.clip(np.round(scaled * 240.0 + 10.0), 0, 255).astype(np.uint8)


def _make_synthetic_cxr_b(h: int = 520, w: int = 520) -> np.ndarray:
    """Creates a strongly distinct synthetic pattern (orthogonal high-contrast structure)."""
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = (((xx // 32) + (yy // 48)) % 2 == 0).astype(np.float32) * 200.0
    diag = (np.abs((xx / max(1, w - 1)) - (1.0 - yy / max(1, h - 1))) < 0.12).astype(np.float32) * 50.0
    return np.clip(stripes + diag + 5.0, 0, 255).astype(np.uint8)


class TestDataIntegrity(unittest.TestCase):
    def test_chexpert_uncertain_labels_masked_offline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img = Image.fromarray(np.full((64, 48), 160, dtype=np.uint8), mode="L")
            fake_rows = [
                {
                    "Frontal/Lateral": 0,
                    "Path": "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg",
                    "image": img,
                    "Edema": 3,
                    "Atelectasis": 1,
                    "No Finding": 2,
                },
                {
                    "Frontal/Lateral": 0,
                    "Path": "CheXpert-v1.0-small/train/patient00002/study1/view1_frontal.jpg",
                    "image": img,
                    "Atelectasis": 3,
                    "Edema": 2,
                    "No Finding": 2,
                },
                {
                    "Frontal/Lateral": 0,
                    "Path": "CheXpert-v1.0-small/train/patient00003/study1/view1_frontal.jpg",
                    "image": img,
                    "No Finding": 3,
                },
                {
                    "Frontal/Lateral": 0,
                    "Path": "CheXpert-v1.0-small/train/patient00004/study1/view1_frontal.jpg",
                    "image": img,
                    "No Finding": 3,
                },
            ]
            fake_datasets = types.SimpleNamespace(load_dataset=lambda *_a, **_kw: fake_rows)
            with patch.dict(sys.modules, {"datasets": fake_datasets}):
                records = load_chexpert_hf(
                    max_samples=10,
                    img_cache_dir=str(tmp / "cache"),
                    image_size=64,
                    streaming=True,
                )

            self.assertEqual(len(records), 4)
            self.assertEqual(records[0]["uncertain_labels"], ["Atelectasis"])
            samples = [format_vlm_chat_sample(rec, mode="pure", format_version="v3") for rec in records]
            self.assertEqual(samples[0]["uncertain_labels"], ["Atelectasis"])

            # Positive label takes precedence if duplicated in uncertain_labels
            overlap_rec = dict(records[0])
            overlap_rec["uncertain_labels"] = ["Edema", "Atelectasis"]
            overlap_sample = format_vlm_chat_sample(overlap_rec, mode="pure", format_version="v3")
            self.assertEqual(overlap_sample["uncertain_labels"], ["Atelectasis"])

            # Legacy record without uncertain_labels retains exact keys and behavior
            legacy_sample = {
                "source": "CheXpert",
                "patient_id": "legacy_pat",
                "group_id": "legacy_pat",
                "image_path": records[2]["image_path"],
                "labels": [],
                "mode": "pure",
                "rejection_subtype": None,
                "cad_conditioned": False,
                "format_version": "v3",
                "aug_variant": 0,
                "findings_span": samples[2]["findings_span"],
                "messages": samples[2]["messages"],
            }

            jsonl_path = tmp / "train.jsonl"
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for s in samples + [legacy_sample]:
                    f.write(json.dumps(s) + "\n")

            ds = RulebookCXRDataset(str(jsonl_path), processor=_FakeProcessor(), image_size=64, augment=False)
            item0 = ds[0]
            atelectasis_idx = AUX_CLASS_TO_IDX["Atelectasis"]
            edema_idx = AUX_CLASS_TO_IDX["Edema"]

            self.assertEqual(float(item0["aux_mask"][atelectasis_idx].item()), 0.0)
            self.assertEqual(float(item0["aux_mask"][edema_idx].item()), 1.0)
            self.assertEqual(float(item0["aux_targets"][edema_idx].item()), 1.0)

            # _source_to_aux_mask stays backward-compatible while _sample_to_aux_mask respects positives
            base_mask = _source_to_aux_mask("CheXpert")
            self.assertEqual(float(base_mask[atelectasis_idx].item()), 1.0)
            helper_mask = _sample_to_aux_mask(
                "CheXpert",
                uncertain_labels=["Edema", "Atelectasis"],
                positive_labels=["Edema"],
            )
            self.assertEqual(float(helper_mask[edema_idx].item()), 1.0)
            self.assertEqual(float(helper_mask[atelectasis_idx].item()), 0.0)

            item_legacy = ds[4]
            self.assertTrue(torch.equal(item_legacy["aux_mask"], _source_to_aux_mask("CheXpert")))

            pos_weights = ds.compute_aux_pos_weights(max_weight=6.0)
            self.assertAlmostEqual(float(pos_weights[atelectasis_idx].item()), 3.0, places=5)

    def test_vision_cache_flag_behavior_16bit_image_size_invariance_and_raw_aspect_parity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Default vision_cache=False writes 512x512 8-bit RGB JPEG unchanged
            (tmp / "off").mkdir(parents=True, exist_ok=True)
            arr8_nonsquare = np.tile(np.linspace(20, 230, 800, dtype=np.uint8), (600, 1))
            pil8 = Image.fromarray(arr8_nonsquare, mode="L")
            jpg_out = _save_resized_image(pil8, tmp / "off" / "sample.jpg", image_size=512, vision_cache=False)
            self.assertTrue(jpg_out.endswith(".jpg"))
            with Image.open(jpg_out) as saved_jpg:
                self.assertEqual(saved_jpg.format, "JPEG")
                self.assertEqual(saved_jpg.size, (512, 512))
                self.assertEqual(saved_jpg.mode, "RGB")

            # 2. vision_cache=True ignores image_size=518 and always caps long side at 512
            large_arr = np.tile(np.linspace(10, 245, 1024, dtype=np.uint8), (768, 1))
            large_pil = Image.fromarray(large_arr, mode="L")
            cached_518 = _save_resized_image(
                large_pil,
                tmp / "on_518" / "sample.jpg",
                image_size=518,
                vision_cache=True,
            )
            self.assertTrue(cached_518.endswith(".png"))
            with Image.open(cached_518) as cached_im:
                self.assertEqual(cached_im.format, "PNG")
                self.assertEqual(max(cached_im.size), 512)
                self.assertEqual(cached_im.size, (512, 384))

            # Also verify via loader + CLI flag --image-size 518 --vision-cache
            fake_rows = [
                {"Frontal/Lateral": 0, "Path": "patient1/study1", "image": large_pil, "No Finding": 3},
                {"Frontal/Lateral": 0, "Path": "patient2/study1", "image": large_pil, "Edema": 3, "No Finding": 2},
                {"Frontal/Lateral": 0, "Path": "patient3/study1", "image": large_pil, "Edema": 3, "No Finding": 2},
            ]
            fake_datasets = types.SimpleNamespace(load_dataset=lambda *_a, **_kw: fake_rows)
            with patch.dict(sys.modules, {"datasets": fake_datasets}):
                recs_518 = load_chexpert_hf(
                    max_samples=1,
                    img_cache_dir=str(tmp / "loader_518"),
                    image_size=518,
                    streaming=True,
                    vision_cache=True,
                )
            with Image.open(recs_518[0]["image_path"]) as loader_im:
                self.assertEqual(max(loader_im.size), 512)
                self.assertEqual(loader_im.size, (512, 384))

            cli_cache_dir = tmp / "cli_cache_518"
            cli_out_dir = tmp / "cli_out_518"
            with patch.dict(sys.modules, {"datasets": fake_datasets}), patch.object(
                sys,
                "argv",
                [
                    "build_rulebook_dataset.py",
                    "--chexpert-hf",
                    "--image-size",
                    "518",
                    "--vision-cache",
                    "--no-strict-min-class",
                    "--min-class-count",
                    "1",
                    "--img-cache-dir",
                    str(cli_cache_dir),
                    "--out-dir",
                    str(cli_out_dir),
                ],
            ):
                brd.main()
            cli_samples = [
                json.loads(line)
                for p in (cli_out_dir / "train.jsonl", cli_out_dir / "val.jsonl")
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(cli_samples), 2)
            for sample in cli_samples:
                self.assertTrue(sample["image_path"].endswith(".png"))
                with Image.open(sample["image_path"]) as cli_im:
                    self.assertEqual(max(cli_im.size), 512)
                    self.assertEqual(cli_im.size, (512, 384))

            # 3. Non-square 16-bit PNG preserves aspect ratio and uint16 depth
            arr16 = np.linspace(100, 50000, 640 * 960, dtype=np.uint16).reshape(640, 960)
            pil16 = Image.fromarray(arr16)
            out16_path = _save_resized_image(
                pil16,
                tmp / "on_16bit" / "study16.jpg",
                image_size=518,
                vision_cache=True,
            )
            self.assertTrue(out16_path.endswith(".png"))
            with Image.open(out16_path) as im16:
                arr16_saved = np.asarray(im16)
                self.assertEqual(im16.format, "PNG")
                self.assertEqual(arr16_saved.dtype, np.uint16)
                self.assertEqual(arr16_saved.shape, (341, 512))

            # 4. Zero-tolerance parity against _save_raw_aspect_512 on 8-bit, 16-bit, and <512 inputs
            small_arr = np.linspace(15, 220, 240 * 360, dtype=np.uint8).reshape(240, 360)
            cases = [
                ("nonsquare_8bit", pil8),
                ("nonsquare_16bit", pil16),
                ("small_under_512", Image.fromarray(small_arr, mode="L")),
            ]
            for name, src_img in cases:
                p_train = tmp / f"{name}_train.png"
                p_test = tmp / f"{name}_test.png"
                _, w_tr, h_tr = save_lossless_aspect_image(src_img, p_train, max_dim=512)
                _, w_te, h_te = _save_raw_aspect_512(src_img, p_test, max_dim=512)
                self.assertEqual((w_tr, h_tr), (w_te, h_te))
                with Image.open(p_train) as im_tr, Image.open(p_test) as im_te:
                    arr_tr = np.asarray(im_tr)
                    arr_te = np.asarray(im_te)
                    self.assertEqual(arr_tr.dtype, arr_te.dtype)
                    self.assertEqual(arr_tr.shape, arr_te.shape)
                    self.assertTrue(np.array_equal(arr_tr, arr_te), f"Pixel mismatch on {name}")
                norm_tr = np.asarray(normalize_cxr_to_rgb(p_train, image_size=518))
                norm_te = np.asarray(normalize_cxr_to_rgb(p_test, image_size=518))
                self.assertTrue(np.array_equal(norm_tr, norm_te), f"Normalized 518 mismatch on {name}")

    def test_vision_cache_invariance_on_records_and_splits(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_wide = Image.fromarray(_make_synthetic_cxr_a(420, 620), mode="L")
            img_tall = Image.fromarray(_make_synthetic_cxr_b(620, 420), mode="L")
            lbl_empty = Image.fromarray(np.zeros((420, 620), dtype=np.uint8), mode="L")
            lbl_eff = Image.fromarray(np.full((420, 620), 5, dtype=np.uint8), mode="L")
            mask_ptx = Image.fromarray(np.full((620, 420), 255, dtype=np.uint8), mode="L")

            def _fake_load_dataset(name: str, split: str = "train", streaming: bool = True):
                if "ChestX-Det" in name:
                    return [
                        {"image": img_wide, "label": lbl_empty},
                        {"image": img_wide, "label": lbl_eff},
                    ]
                if "chexpert" in name:
                    return [
                        {"Frontal/Lateral": 0, "Path": "patient001/study1", "image": img_tall, "No Finding": 3},
                        {"Frontal/Lateral": 0, "Path": "patient002/study1", "image": img_tall, "Edema": 3, "Atelectasis": 1},
                    ]
                if "PadChest-GR" in name:
                    return [
                        {"PatientID": "pc1", "image": img_wide, "label": ["normal"]},
                        {"PatientID": "pc2", "image": img_tall, "label": ["cardiomegaly"], "locations": ["central"]},
                    ]
                if "siim-pneumothorax" in name:
                    return [
                        {"image_id": "s1", "has_pneumo": 1, "image": img_tall, "mask": mask_ptx},
                        {"image_id": "s2", "has_pneumo": 0, "image": img_wide, "mask": lbl_empty},
                    ]
                raise AssertionError(f"Unexpected dataset: {name}")

            fake_datasets = types.SimpleNamespace(load_dataset=_fake_load_dataset)
            with patch.dict(sys.modules, {"datasets": fake_datasets}), patch.object(
                brd, "_fetch_official_chestx_det_json", return_value=None
            ):
                recs_off: list[dict] = []
                recs_off.extend(load_chestx_det_hf(img_cache_dir=str(tmp / "off"), vision_cache=False))
                recs_off.extend(load_chexpert_hf(img_cache_dir=str(tmp / "off"), vision_cache=False))
                recs_off.extend(load_padchest_gr_hf(img_cache_dir=str(tmp / "off"), vision_cache=False))
                recs_off.extend(load_siim_pneumo_hf(img_cache_dir=str(tmp / "off"), positives_only=True, vision_cache=False))

                recs_on: list[dict] = []
                recs_on.extend(load_chestx_det_hf(img_cache_dir=str(tmp / "on"), image_size=518, vision_cache=True))
                recs_on.extend(load_chexpert_hf(img_cache_dir=str(tmp / "on"), image_size=518, vision_cache=True))
                recs_on.extend(load_padchest_gr_hf(img_cache_dir=str(tmp / "on"), image_size=518, vision_cache=True))
                recs_on.extend(load_siim_pneumo_hf(img_cache_dir=str(tmp / "on"), image_size=518, positives_only=True, vision_cache=True))

            self.assertEqual(len(recs_off), len(recs_on))
            for r_off, r_on in zip(recs_off, recs_on):
                self.assertTrue(r_off["image_path"].endswith(".jpg"))
                self.assertTrue(r_on["image_path"].endswith(".png"))
                cmp_off = {k: v for k, v in r_off.items() if k != "image_path"}
                cmp_on = {k: v for k, v in r_on.items() if k != "image_path"}
                self.assertEqual(cmp_off, cmp_on)

            tr_off, va_off = split_records_by_group(recs_off, val_ratio=0.25, seed=42)
            tr_on, va_on = split_records_by_group(recs_on, val_ratio=0.25, seed=42)
            self.assertEqual([r["group_id"] for r in tr_off], [r["group_id"] for r in tr_on])
            self.assertEqual([r["group_id"] for r in va_off], [r["group_id"] for r in va_on])

    def _create_locked_fixture(self, root: Path, path_prefix: str | None = None) -> tuple[Path, Path, Path]:
        img_dir = root / "test_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        pids = []
        for idx, (arr, lbls) in enumerate(
            [
                (_make_synthetic_cxr_a(320, 400), []),
                (_make_synthetic_cxr_b(360, 300), ["Effusion"]),
            ],
            start=1,
        ):
            fname = f"test_{idx:04d}_study.png"
            img_p = img_dir / fname
            Image.fromarray(arr, mode="L").save(img_p, format="PNG")
            pid = f"pat_{idx:03d}"
            pids.append(pid)
            stored_path = f"{path_prefix}/{fname}" if path_prefix else str(img_p)
            rows.append({
                "study_id": f"study_{idx:04d}",
                "patient_id": pid,
                "source": "CheXpert-val",
                "image_path": stored_path,
                "gt_findings": lbls,
                "gt_is_normal": len(lbls) == 0,
            })
        manifest_p = root / "test_manifest.jsonl"
        manifest_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        pids_p = root / "heldout_patient_ids.json"
        pids_p.write_text(json.dumps(pids, indent=2), encoding="utf-8")
        return manifest_p, pids_p, img_dir

    def test_locked_testset_portable_sha256_and_tamper_checks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_dir = tmp / "locked_mac"
            manifest_p, pids_p, img_dir = self._create_locked_fixture(src_dir)
            hash_p = src_dir / "locked_testset_sha256.json"

            # --write succeeds once, refuses overwrite on second attempt
            rc_write = vlt.main([
                "--manifest", str(manifest_p),
                "--patient-ids", str(pids_p),
                "--hash-file", str(hash_p),
                "--write",
            ])
            self.assertEqual(rc_write, 0)
            self.assertTrue(hash_p.is_file())
            orig_hash_bytes = hash_p.read_bytes()

            rc_overwrite = vlt.main([
                "--manifest", str(manifest_p),
                "--patient-ids", str(pids_p),
                "--hash-file", str(hash_p),
                "--write",
            ])
            self.assertNotEqual(rc_overwrite, 0)
            self.assertEqual(hash_p.read_bytes(), orig_hash_bytes)

            # --verify passes on original directory
            rc_verify = vlt.main([
                "--manifest", str(manifest_p),
                "--patient-ids", str(pids_p),
                "--hash-file", str(hash_p),
                "--verify",
            ])
            self.assertEqual(rc_verify, 0)

            # Whole folder copied elsewhere still verifies cleanly
            copied_dir = tmp / "copied_location"
            shutil.copytree(src_dir, copied_dir)
            ok_copy, errs_copy, _ = vlt.verify_locked_hashes(
                copied_dir / "test_manifest.jsonl",
                copied_dir / "heldout_patient_ids.json",
                copied_dir / "locked_testset_sha256.json",
            )
            self.assertTrue(ok_copy, f"Copied folder failed verification: {errs_copy}")

            # Different image_path folder prefix -> raw manifest hash differs, path-independent matches
            kaggle_dir = tmp / "kaggle_copy"
            k_manifest, k_pids, _ = self._create_locked_fixture(kaggle_dir, path_prefix="/kaggle/input/locked/test_images")
            # Copy exact image bytes so only manifest image_path prefix differs
            for p in (src_dir / "test_images").iterdir():
                shutil.copy2(p, kaggle_dir / "test_images" / p.name)
            mac_rec = json.loads(hash_p.read_text(encoding="utf-8"))
            k_hash_p = kaggle_dir / "locked_testset_sha256.json"
            k_rec = vlt.write_locked_hashes(k_manifest, k_pids, k_hash_p)
            self.assertNotEqual(mac_rec["manifest_sha256"], k_rec["manifest_sha256"])
            self.assertEqual(
                mac_rec["manifest_path_independent_sha256"],
                k_rec["manifest_path_independent_sha256"],
            )

            # Tamper 1: change one byte in an image -> fails non-zero
            bad_img_dir = tmp / "tamper_byte"
            shutil.copytree(src_dir, bad_img_dir)
            target_img = bad_img_dir / "test_images" / "test_0001_study.png"
            data = bytearray(target_img.read_bytes())
            data[-1] ^= 0x01
            target_img.write_bytes(bytes(data))
            self.assertNotEqual(
                vlt.main([
                    "--manifest", str(bad_img_dir / "test_manifest.jsonl"),
                    "--patient-ids", str(bad_img_dir / "heldout_patient_ids.json"),
                    "--hash-file", str(bad_img_dir / "locked_testset_sha256.json"),
                    "--verify",
                ]),
                0,
            )

            # Tamper 2: missing image -> fails non-zero
            missing_img_dir = tmp / "tamper_missing"
            shutil.copytree(src_dir, missing_img_dir)
            (missing_img_dir / "test_images" / "test_0002_study.png").unlink()
            self.assertNotEqual(
                vlt.main([
                    "--manifest", str(missing_img_dir / "test_manifest.jsonl"),
                    "--patient-ids", str(missing_img_dir / "heldout_patient_ids.json"),
                    "--hash-file", str(missing_img_dir / "locked_testset_sha256.json"),
                    "--verify",
                ]),
                0,
            )

            # Tamper 3: extra unlisted image in test_images/ -> fails non-zero
            extra_img_dir = tmp / "tamper_extra"
            shutil.copytree(src_dir, extra_img_dir)
            (extra_img_dir / "test_images" / "sneaky_extra.png").write_bytes(target_img.read_bytes())
            ok_extra, errs_extra, _ = vlt.verify_locked_hashes(
                extra_img_dir / "test_manifest.jsonl",
                extra_img_dir / "heldout_patient_ids.json",
                extra_img_dir / "locked_testset_sha256.json",
            )
            self.assertFalse(ok_extra)
            self.assertTrue(any("extra" in e.lower() for e in errs_extra))

            # Tamper 4: duplicate image filename across manifest rows -> fails
            dup_dir = tmp / "tamper_dup"
            dup_dir.mkdir(parents=True, exist_ok=True)
            (dup_dir / "test_images").mkdir()
            shutil.copy2(img_dir / "test_0001_study.png", dup_dir / "test_images" / "test_0001_study.png")
            dup_manifest = dup_dir / "test_manifest.jsonl"
            dup_row = json.dumps({"study_id": "s1", "patient_id": "p1", "image_path": "/a/test_0001_study.png"})
            dup_row2 = json.dumps({"study_id": "s2", "patient_id": "p2", "image_path": "/b/test_0001_study.png"})
            dup_manifest.write_text(f"{dup_row}\n{dup_row2}\n", encoding="utf-8")
            dup_pids = dup_dir / "heldout_patient_ids.json"
            dup_pids.write_text('["p1", "p2"]', encoding="utf-8")
            with self.assertRaises(ValueError):
                vlt.write_locked_hashes(dup_manifest, dup_pids, dup_dir / "hashes.json")

            # Missing hash file -> fails non-zero
            self.assertNotEqual(
                vlt.main([
                    "--manifest", str(manifest_p),
                    "--patient-ids", str(pids_p),
                    "--hash-file", str(tmp / "nonexistent.json"),
                    "--verify",
                ]),
                0,
            )

    def test_locked_testset_ignores_ds_store_only_not_other_extra_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. verify_locked_hashes must tolerate a regular .DS_Store without deleting it
            verify_dir = tmp / "verify_ds"
            v_manifest, v_pids, v_img_dir = self._create_locked_fixture(verify_dir)
            v_hash = verify_dir / "locked_testset_sha256.json"
            vlt.write_locked_hashes(v_manifest, v_pids, v_hash)
            v_ds_store = v_img_dir / ".DS_Store"
            v_ds_store.write_bytes(b"\x00\x00\x00\x01Bud1")

            with self.subTest("verify_with_ds_store"):
                ok_ds, errs_ds, _ = vlt.verify_locked_hashes(v_manifest, v_pids, v_hash)
                self.assertTrue(ok_ds, f"verify_locked_hashes failed with .DS_Store: {errs_ds}")
                self.assertEqual(errs_ds, [])
                self.assertTrue(v_ds_store.is_file(), ".DS_Store must not be deleted")

            # 2. write_locked_hashes must ignore a regular .DS_Store without deleting or hashing it
            write_dir = tmp / "write_ds"
            w_manifest, w_pids, w_img_dir = self._create_locked_fixture(write_dir)
            w_hash = write_dir / "locked_testset_sha256.json"
            w_ds_store = w_img_dir / ".DS_Store"
            w_ds_store.write_bytes(b"\x00\x00\x00\x01Bud1")

            with self.subTest("write_with_ds_store"):
                rec = vlt.write_locked_hashes(w_manifest, w_pids, w_hash)
                self.assertNotIn(".DS_Store", rec["images"])
                self.assertTrue(w_ds_store.is_file(), ".DS_Store must not be deleted")

            # 3. Other extra files (hidden or non-hidden) and non-regular .DS_Store still fail
            with self.subTest("other_extra_files_still_fail"):
                hidden_extra = v_img_dir / ".hidden.png"
                hidden_extra.write_bytes(b"extra-hidden")
                ok_hidden, errs_hidden, _ = vlt.verify_locked_hashes(v_manifest, v_pids, v_hash)
                self.assertFalse(ok_hidden)
                self.assertTrue(any(".hidden.png" in e for e in errs_hidden))
                hidden_extra.unlink()

                plain_extra = v_img_dir / "extra.png"
                plain_extra.write_bytes(b"extra-plain")
                ok_extra, errs_extra, _ = vlt.verify_locked_hashes(v_manifest, v_pids, v_hash)
                self.assertFalse(ok_extra)
                self.assertTrue(any("extra.png" in e for e in errs_extra))
                plain_extra.unlink()

                # Write also still rejects other hidden extra files
                write_hidden_dir = tmp / "write_hidden_extra"
                wh_manifest, wh_pids, wh_img_dir = self._create_locked_fixture(write_hidden_dir)
                (wh_img_dir / ".hidden.png").write_bytes(b"extra-hidden")
                with self.assertRaises(ValueError):
                    vlt.write_locked_hashes(wh_manifest, wh_pids, write_hidden_dir / "hashes.json")

                # A directory named .DS_Store (not a regular file) is not ignored
                v_ds_store.unlink()
                ds_dir = v_img_dir / ".DS_Store"
                ds_dir.mkdir()
                ok_dir, errs_dir, _ = vlt.verify_locked_hashes(v_manifest, v_pids, v_hash)
                self.assertFalse(ok_dir)
                self.assertTrue(any(".DS_Store" in e for e in errs_dir))

    def test_cross_split_duplicate_check_and_strict_fail_closed_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest_p, _, img_dir = self._create_locked_fixture(tmp / "locked")

            # Plant exact copy of test_0001_study.png into train, and resized/JPEG re-encoded copy into val
            train_dir = tmp / "train_imgs"
            val_dir = tmp / "val_imgs"
            train_dir.mkdir()
            val_dir.mkdir()

            exact_copy_p = train_dir / "train_exact_dup.png"
            shutil.copy2(img_dir / "test_0001_study.png", exact_copy_p)

            reencoded_p = val_dir / "val_reencoded_dup.jpg"
            with Image.open(img_dir / "test_0001_study.png") as orig_im:
                orig_im.resize((200, 160), Image.Resampling.BILINEAR).convert("RGB").save(
                    reencoded_p, format="JPEG", quality=80
                )

            distinct_train_p = train_dir / "train_distinct.png"
            # Distinct asymmetric synthetic gradient != test_0001 or test_0002
            yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
            distinct_arr = np.clip(np.sin(xx / 9.0) * 100.0 + np.cos(yy / 11.0) * 100.0 + 127.0, 0, 255).astype(np.uint8)
            Image.fromarray(distinct_arr, mode="L").save(distinct_train_p, format="PNG")

            train_jsonl = tmp / "train.jsonl"
            val_jsonl = tmp / "val.jsonl"
            train_jsonl.write_text(
                "\n".join([
                    json.dumps({"patient_id": "tr_1", "source": "ChestX-Det", "image_path": str(exact_copy_p)}),
                    json.dumps({"patient_id": "tr_2", "source": "CheXpert", "image_path": str(distinct_train_p)}),
                ]) + "\n",
                encoding="utf-8",
            )
            val_jsonl.write_text(
                json.dumps({"patient_id": "va_1", "source": "CheXpert", "image_path": str(reencoded_p)}) + "\n",
                encoding="utf-8",
            )

            report_json = tmp / "dup_report.json"
            rc = vlt.main([
                "--manifest", str(manifest_p),
                "--check-duplicates",
                "--compare-jsonl", str(train_jsonl), str(val_jsonl),
                "--dup-report-json", str(report_json),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(report_json.is_file())
            report = json.loads(report_json.read_text(encoding="utf-8"))

            self.assertEqual(report["deleted_files"], 0)
            self.assertEqual(report["candidates_label"], "candidates for manual review")
            self.assertIn("unvalidated on real chest x-rays", report["threshold_notice"].lower())
            self.assertIn("not proof of patient separation", report["patient_separation_notice"].lower())

            # Exact copy found
            self.assertEqual(report["exact_match_count"], 1)
            self.assertEqual(report["exact_matches"][0]["compare_image_path"], str(exact_copy_p))
            self.assertEqual(report["exact_matches"][0]["distance"], 0)
            self.assertEqual(report["exact_matches"][0]["label"], "candidates for manual review")

            # Both exact and re-encoded copies caught under perceptual check; distinct images do not match
            matched_cmp_paths = {m["compare_image_path"] for m in report["perceptual_matches"]}
            self.assertIn(str(exact_copy_p), matched_cmp_paths)
            self.assertIn(str(reencoded_p), matched_cmp_paths)
            self.assertNotIn(str(distinct_train_p), matched_cmp_paths)
            self.assertTrue(all(m["distance"] <= 6 for m in report["perceptual_matches"]))
            self.assertTrue(all(m["label"] == "candidates for manual review" for m in report["perceptual_matches"]))

            # Verify zero files deleted
            self.assertTrue(exact_copy_p.is_file())
            self.assertTrue(reencoded_p.is_file())
            self.assertTrue((img_dir / "test_0001_study.png").is_file())

            # Fail-closed check 1: empty compare JSONL -> non-zero exit
            empty_jsonl = tmp / "empty.jsonl"
            empty_jsonl.write_text("", encoding="utf-8")
            self.assertNotEqual(
                vlt.main([
                    "--manifest", str(manifest_p),
                    "--check-duplicates",
                    "--compare-jsonl", str(empty_jsonl),
                ]),
                0,
            )

            # Fail-closed check 2: missing image listed in compare JSONL -> non-zero exit
            missing_img_jsonl = tmp / "missing_img.jsonl"
            missing_img_jsonl.write_text(
                json.dumps({"patient_id": "p_miss", "image_path": str(tmp / "does_not_exist.png")}) + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                vlt.main([
                    "--manifest", str(manifest_p),
                    "--check-duplicates",
                    "--compare-jsonl", str(missing_img_jsonl),
                ]),
                0,
            )

            # Fail-closed check 3: corrupt/unreadable image -> non-zero exit
            corrupt_p = tmp / "corrupt.png"
            corrupt_p.write_bytes(b"not-a-valid-png")
            corrupt_jsonl = tmp / "corrupt.jsonl"
            corrupt_jsonl.write_text(
                json.dumps({"patient_id": "p_bad", "image_path": str(corrupt_p)}) + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                vlt.main([
                    "--manifest", str(manifest_p),
                    "--check-duplicates",
                    "--compare-jsonl", str(corrupt_jsonl),
                ]),
                0,
            )
