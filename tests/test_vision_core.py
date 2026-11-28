"""
ChestXStudio-VLM: Automated Offline Tests for Vision Core & Masked ASL (Task 02)
Path: tests/test_vision_core.py

All tests run 100% offline in temporary directories with zero weight downloads,
zero network access, and zero skips.
"""

from __future__ import annotations

import math
import os
import socket
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import Dinov2Config, Dinov2Model

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.preprocess import (
    resize_dicom_float32_aspect,
    save_lossless_aspect_image,
)
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX, AUX_CLASSES, _sample_to_aux_mask
from execution.vision_core import (
    BACKBONE_ID,
    BACKBONE_REVISION,
    RAD_DINO_NORM_MEAN,
    RAD_DINO_NORM_STD,
    RESEARCH_ONLY_NOTICE,
    VISION_CORE_FORMAT_VERSION,
    RadDinoVisionCore,
    get_letterbox_meta,
    load_vision_core,
    localize_spatial_map,
    preprocess_for_vision_core,
    preprocess_to_rgb_image,
    rgb_image_to_tensor,
    save_vision_core,
)
from execution.vision_loss import SourceMaskedAsymmetricLoss, combined_vision_loss


def _build_tiny_dinov2(hidden_size: int = 32, num_hidden_layers: int = 8) -> Dinov2Model:
    cfg = Dinov2Config(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        mlp_ratio=2,
        patch_size=14,
        image_size=518,
        num_channels=3,
    )
    return Dinov2Model(cfg)


class _RegisterStubBackbone(nn.Module):
    """Minimal stub emitting [CLS] + 4 register tokens + 1369 patch tokens (1374 total)."""

    def __init__(self, reg_fill: float = -1000.0, hidden_size: int = 16) -> None:
        super().__init__()
        self.reg_fill = float(reg_fill)
        self.config = Dinov2Config(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_attention_heads=2,
            patch_size=14,
            image_size=518,
            num_channels=3,
        )
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, pixel_values: torch.Tensor):
        bsz, _, h, w = pixel_values.shape
        grid = h // self.config.patch_size
        n_patches = grid * grid
        cls_tok = torch.full((bsz, 1, self.config.hidden_size), 1.5, dtype=pixel_values.dtype) * self.scale
        reg_toks = torch.full((bsz, 4, self.config.hidden_size), self.reg_fill, dtype=pixel_values.dtype)
        patch_vals = (
            torch.arange(n_patches, dtype=pixel_values.dtype)
            .view(1, n_patches, 1)
            .expand(bsz, n_patches, self.config.hidden_size)
            * 0.01
        )
        return types.SimpleNamespace(last_hidden_state=torch.cat([cls_tok, reg_toks, patch_vals], dim=1))


def _make_hotspot_37x37(center_row: int, center_col: int, peak: float = 4.0, bg: float = -6.0) -> torch.Tensor:
    grid = torch.full((37, 37), bg, dtype=torch.float32)
    r0, r1 = max(0, center_row - 1), min(37, center_row + 2)
    c0, c1 = max(0, center_col - 1), min(37, center_col + 2)
    grid[r0:r1, c0:c1] = peak
    return grid


class TestVisionCore(unittest.TestCase):
    def test_01_preprocessing_512_step_16bit_parity_and_normalization_numbers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Non-square 16-bit PNG (600x900 -> 512x341 after 512 step)
            arr16 = np.linspace(120, 48000, 600 * 900, dtype=np.uint16).reshape(600, 900)
            raw_path = tmp / "raw_16bit.png"
            cached_path = tmp / "cached_512.png"
            raw_pil = Image.fromarray(arr16)
            raw_pil.save(raw_path, format="PNG")
            save_lossless_aspect_image(raw_pil, cached_path, max_dim=512)

            meta = get_letterbox_meta(raw_path)
            self.assertEqual(meta, {"width": 512, "height": 341})
            self.assertEqual(get_letterbox_meta(cached_path), meta)

            rgb_raw = preprocess_to_rgb_image(raw_path, image_size=518)
            rgb_cached = preprocess_to_rgb_image(cached_path, image_size=518)
            self.assertEqual(rgb_raw.size, (518, 518))
            self.assertTrue(np.array_equal(np.asarray(rgb_raw), np.asarray(rgb_cached)))

            t_raw = preprocess_for_vision_core(raw_path, image_size=518)
            t_cached = preprocess_for_vision_core(cached_path, image_size=518)
            self.assertEqual(tuple(t_raw.shape), (3, 518, 518))
            self.assertEqual(t_raw.dtype, torch.float32)
            self.assertTrue(torch.equal(t_raw, t_cached))

            # Verify aspect-kept padding & exact normalization arithmetic (x/255 - 0.5307) / 0.2583
            rgb_arr = np.asarray(rgb_raw)
            self.assertEqual(int(rgb_arr[:60, :, :].max()), 0)
            self.assertEqual(int(rgb_arr[-60:, :, :].max()), 0)
            expected_pad_val = (0.0 - RAD_DINO_NORM_MEAN[0]) / RAD_DINO_NORM_STD[0]
            self.assertAlmostEqual(float(t_raw[0, 0, 0].item()), expected_pad_val, places=5)
            center_pix = float(rgb_arr[259, 259, 0]) / 255.0
            expected_center_val = (center_pix - RAD_DINO_NORM_MEAN[0]) / RAD_DINO_NORM_STD[0]
            self.assertAlmostEqual(float(t_raw[0, 259, 259].item()), expected_center_val, places=5)

            # Check manual tensor conversion on known solid RGB image
            solid = Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8), mode="RGB")
            t_solid = rgb_image_to_tensor(solid)
            self.assertAlmostEqual(
                float(t_solid[0, 0, 0].item()),
                ((128.0 / 255.0) - 0.5307) / 0.2583,
                places=5,
            )

            # DICOM path: float32 resize without rounding to integers
            dcm_pixels = np.linspace(100, 3000, 600 * 900, dtype=np.uint16).reshape(600, 900)
            fake_ds = types.SimpleNamespace(
                pixel_array=dcm_pixels,
                RescaleSlope=1.0,
                RescaleIntercept=-50.5,
                PhotometricInterpretation="MONOCHROME2",
            )
            fake_pydicom = types.SimpleNamespace(dcmread=lambda _p: fake_ds)
            dcm_path = tmp / "study.dcm"
            dcm_path.write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 16)
            orig_pydicom = sys.modules.get("pydicom")
            try:
                sys.modules["pydicom"] = fake_pydicom
                f32_img, dw, dh = resize_dicom_float32_aspect(dcm_path, max_dim=512)
                self.assertEqual((dw, dh), (512, 341))
                f32_arr = np.asarray(f32_img, dtype=np.float32)
                self.assertTrue(np.any(np.abs(f32_arr - np.round(f32_arr)) > 1e-3))
                t_dcm = preprocess_for_vision_core(dcm_path, image_size=518)
                self.assertEqual(tuple(t_dcm.shape), (3, 518, 518))
                self.assertEqual(t_dcm.dtype, torch.float32)
            finally:
                if orig_pydicom is None:
                    sys.modules.pop("pydicom", None)
                else:
                    sys.modules["pydicom"] = orig_pydicom

    def test_02_forward_backward_fusion_provenance_and_register_tokens(self):
        torch.manual_seed(7)
        tiny_bb = _build_tiny_dinov2(hidden_size=32, num_hidden_layers=8)
        model = RadDinoVisionCore(backbone=tiny_bb)
        self.assertEqual(len(model.classes), 26)
        self.assertEqual(model.classes, AUX_CLASSES)
        # Injected backbone provenance must default to ("injected", None)
        self.assertEqual(model.backbone_id, "injected")
        self.assertIsNone(model.backbone_revision)

        model.eval()
        x = torch.randn(2, 3, 518, 518)
        comps = model.forward_components(x)
        logits, spatial_maps = model(x)

        self.assertEqual(tuple(comps["logits"].shape), (2, 26))
        self.assertEqual(tuple(comps["global_logits"].shape), (2, 26))
        self.assertEqual(tuple(comps["spatial_logits"].shape), (2, 26))
        self.assertEqual(tuple(comps["spatial_maps"].shape), (2, 26, 37, 37))

        expected_spatial_logits = torch.logsumexp(comps["spatial_maps"].flatten(2), dim=-1) - math.log(1369.0)
        self.assertTrue(torch.allclose(comps["spatial_logits"], expected_spatial_logits, atol=1e-6))
        expected_logits = 0.7 * comps["global_logits"] + 0.3 * comps["spatial_logits"]
        self.assertTrue(torch.allclose(comps["logits"], expected_logits, atol=1e-6))
        self.assertTrue(torch.equal(logits, comps["logits"]))
        self.assertTrue(torch.equal(spatial_maps, comps["spatial_maps"]))

        # Backward check
        model.train()
        logits_tr, s_maps_tr = model(x)
        (logits_tr.sum() + s_maps_tr.sum()).backward()
        self.assertIsNotNone(model.global_head[-1].weight.grad)
        self.assertGreater(float(model.global_head[-1].weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(model.spatial_head.weight.grad.abs().sum().item()), 0.0)

        # Invalid image dimensions fail loudly
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 512, 512))

        # Register tokens: 1 + 4 + 1369 = 1374 tokens -> last 1369 tokens used (values invariant to register fill)
        stub_neg = _RegisterStubBackbone(reg_fill=-1000.0, hidden_size=16)
        stub_pos = _RegisterStubBackbone(reg_fill=+1000.0, hidden_size=16)
        m_neg = RadDinoVisionCore(backbone=stub_neg)
        m_pos = RadDinoVisionCore(backbone=stub_pos)
        m_pos.load_state_dict(m_neg.state_dict())
        m_neg.eval()
        m_pos.eval()
        x_one = torch.randn(1, 3, 518, 518)
        c_neg = m_neg.forward_components(x_one)
        c_pos = m_pos.forward_components(x_one)
        self.assertTrue(torch.equal(c_neg["global_logits"], c_pos["global_logits"]))
        self.assertTrue(torch.equal(c_neg["spatial_logits"], c_pos["spatial_logits"]))
        self.assertTrue(torch.equal(c_neg["spatial_maps"], c_pos["spatial_maps"]))

    def test_03_training_stages_and_invalid_stage_errors(self):
        tiny_bb = _build_tiny_dinov2(hidden_size=32, num_hidden_layers=8)
        model = RadDinoVisionCore(backbone=tiny_bb)

        # Stage A: 100% backbone frozen, heads trainable
        model.set_training_stage("A")
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.global_head.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.spatial_head.parameters()))

        # Stage B: only last k blocks + layernorm unfrozen; embeddings stay frozen
        model.set_training_stage("B", unfreeze_blocks=3)
        self.assertTrue(all(not p.requires_grad for p in model.backbone.embeddings.parameters()))
        for blk in model.backbone.encoder.layer[:5]:
            self.assertTrue(all(not p.requires_grad for p in blk.parameters()))
        for blk in model.backbone.encoder.layer[5:]:
            self.assertTrue(all(p.requires_grad for p in blk.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.backbone.layernorm.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.global_head.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.spatial_head.parameters()))

        # Switching B -> A refreezes 100% of backbone
        model.set_training_stage("A")
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))

        # Bad stage / unfreeze_blocks / missing modules raise
        with self.assertRaises(ValueError):
            model.set_training_stage("C")
        with self.assertRaises(ValueError):
            model.set_training_stage("B", unfreeze_blocks=0)
        with self.assertRaises(ValueError):
            model.set_training_stage("B", unfreeze_blocks=9)
        with self.assertRaises(ValueError):
            model.set_training_stage("B", unfreeze_blocks=True)  # type: ignore[arg-type]

        # Backbone missing encoder.layer / layernorm raises
        bad_bb = nn.Sequential(nn.Conv2d(3, 16, 1))
        bad_bb.config = Dinov2Config(hidden_size=16, patch_size=14, image_size=518)  # type: ignore[attr-defined]
        bad_model = RadDinoVisionCore(backbone=bad_bb)
        with self.assertRaises(ValueError):
            bad_model.set_training_stage("B", unfreeze_blocks=1)

    def test_04_asl_hand_calc_source_masking_gradients_and_extreme_logits(self):
        crit = SourceMaskedAsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-8)

        # 1. Exact hand calculation on small 2x3 tensor
        logits_np = [[1.2, -0.8, 0.3], [-1.5, 0.5, 2.0]]
        targets_np = [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
        mask_np = [[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]

        def _hand_asl(x: float, y: float) -> float:
            p = 1.0 / (1.0 + math.exp(-x))
            p_neg = max(0.0, p - 0.05)
            return -(
                y * ((1.0 - p) ** 1.0) * math.log(max(p, 1e-8))
                + (1.0 - y) * (p_neg ** 4.0) * math.log(max(1.0 - p_neg, 1e-8))
            )

        total_hand = sum(
            _hand_asl(logits_np[i][j], targets_np[i][j]) * mask_np[i][j]
            for i in range(2)
            for j in range(3)
        )
        expected_hand = total_hand / 4.0
        actual_hand = crit(
            torch.tensor(logits_np, dtype=torch.float32),
            torch.tensor(targets_np, dtype=torch.float32),
            torch.tensor(mask_np, dtype=torch.float32),
        )
        self.assertAlmostEqual(float(actual_hand.item()), expected_hand, places=5)

        # 2. Source & uncertain masking yields exact 0.0 gradient on logits AND final Linear/Conv2d rows
        tiny_bb = _build_tiny_dinov2(hidden_size=32, num_hidden_layers=2)
        model = RadDinoVisionCore(backbone=tiny_bb)
        model.eval()

        edema_idx = AUX_CLASS_TO_IDX["Edema"]
        ptx_idx = AUX_CLASS_TO_IDX["Pneumothorax"]
        atel_idx = AUX_CLASS_TO_IDX["Atelectasis"]

        mask_chestx = _sample_to_aux_mask("ChestX-Det-train")
        mask_siim = _sample_to_aux_mask("SIIM-Pneumothorax-train")
        mask_chex_unc = _sample_to_aux_mask(
            "CheXpert",
            uncertain_labels=["Atelectasis"],
            positive_labels=["Edema"],
        )

        # Check logit-level gradient masking directly
        raw_logits = torch.randn(3, 26, requires_grad=True)
        targs = torch.ones(3, 26)
        batch_mask = torch.stack([mask_chestx, mask_siim, mask_chex_unc], dim=0)
        loss_l = crit(raw_logits, targs, batch_mask)
        loss_l.backward()
        self.assertEqual(float(raw_logits.grad[0, edema_idx].item()), 0.0)
        for c_idx in range(26):
            if c_idx != ptx_idx:
                self.assertEqual(float(raw_logits.grad[1, c_idx].item()), 0.0)
        self.assertEqual(float(raw_logits.grad[2, atel_idx].item()), 0.0)
        self.assertGreater(abs(float(raw_logits.grad[2, edema_idx].item())), 0.0)

        # Check final Linear & Conv2d row gradients are exact 0.0 when class is masked across batch
        for case_mask, unannotated_indices in [
            (mask_chestx.unsqueeze(0), [edema_idx]),
            (mask_siim.unsqueeze(0), [i for i in range(26) if i != ptx_idx]),
            (mask_chex_unc.unsqueeze(0), [atel_idx]),
        ]:
            model.zero_grad()
            x_in = torch.randn(1, 3, 518, 518)
            comps = model.forward_components(x_in)
            loss_m = combined_vision_loss(comps, torch.ones(1, 26), case_mask, crit)
            loss_m.backward()
            g_w_grad = model.global_head[-1].weight.grad
            s_w_grad = model.spatial_head.weight.grad
            for c_idx in unannotated_indices:
                self.assertEqual(float(g_w_grad[c_idx].abs().max().item()), 0.0)
                self.assertEqual(float(s_w_grad[c_idx].abs().max().item()), 0.0)

        # 3. All-zero mask gives finite 0.0
        zero_out = crit(torch.randn(2, 26), torch.ones(2, 26), torch.zeros(2, 26))
        self.assertTrue(torch.isfinite(zero_out))
        self.assertEqual(float(zero_out.item()), 0.0)

        # 4. Extreme logits give finite values and finite gradients
        ext_logits = torch.tensor(
            [[-1000.0, -100.0, 0.0, 100.0, 1000.0], [1000.0, 100.0, 0.0, -100.0, -1000.0]],
            dtype=torch.float32,
            requires_grad=True,
        )
        ext_targets = torch.tensor([[1.0, 0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        ext_mask = torch.ones_like(ext_targets)
        ext_loss = crit(ext_logits, ext_targets, ext_mask)
        self.assertTrue(torch.isfinite(ext_loss))
        ext_loss.backward()
        self.assertTrue(torch.isfinite(ext_logits.grad).all())

    def test_05_fp32_under_cpu_autocast_and_fp16_logits(self):
        crit = SourceMaskedAsymmetricLoss()
        logits_fp16 = torch.randn(2, 26, dtype=torch.float16, requires_grad=True)
        targets = torch.randint(0, 2, (2, 26), dtype=torch.float16)
        mask = torch.ones(2, 26, dtype=torch.float16)

        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            loss = crit(logits_fp16, targets, mask)

        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits_fp16.grad)
        self.assertTrue(torch.isfinite(logits_fp16.grad).all())

    def test_06_localization_hotspots_letterbox_512x256_flat_shift_and_invalid_labels(self):
        self.assertEqual(
            localize_spatial_map(_make_hotspot_37x37(8, 8), "Pneumothorax"),
            "Right apical pleural space",
        )
        self.assertEqual(
            localize_spatial_map(_make_hotspot_37x37(29, 28), "Effusion"),
            "Left costophrenic angle and lower pleural space",
        )
        self.assertEqual(
            localize_spatial_map(_make_hotspot_37x37(24, 18), "Cardiomegaly"),
            "Central mediastinum and cardiac silhouette",
        )

        # (15, 8) Pneumothorax on a 512x256 wide image: with meta vs without meta
        hotspot_15_8 = _make_hotspot_37x37(15, 8)
        self.assertEqual(
            localize_spatial_map(hotspot_15_8, "Pneumothorax", letterbox_meta=None),
            "Right apicolateral pleural space",
        )
        self.assertEqual(
            localize_spatial_map(hotspot_15_8, "Pneumothorax", letterbox_meta={"width": 512, "height": 256}),
            "Right apical pleural space",
        )

        # Flat map
        flat_map = torch.full((37, 37), -6.0, dtype=torch.float32)
        self.assertEqual(
            localize_spatial_map(flat_map, "Pneumothorax"),
            "Bilateral lung parenchyma and thoracic cavity",
        )

        # Shifting all logits by -8 preserves apical localization
        shifted = _make_hotspot_37x37(8, 8) - 8.0
        self.assertEqual(
            localize_spatial_map(shifted, "Pneumothorax"),
            "Right apical pleural space",
        )

        # Normal and unknown labels raise
        with self.assertRaises(ValueError):
            localize_spatial_map(flat_map, "Normal")
        with self.assertRaises(ValueError):
            localize_spatial_map(flat_map, "Unknown Finding")

    def test_07_offline_save_load_roundtrip_provenance_and_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            x = torch.randn(1, 3, 518, 518)

            # 1. Injected default provenance + fp16 save -> float32 offline reload
            model_inj = RadDinoVisionCore(backbone=_build_tiny_dinov2(hidden_size=32, num_hidden_layers=2))
            model_inj.eval()
            with torch.no_grad():
                ref_logits_f32, ref_maps_f32 = model_inj(x)

            ckpt_fp16_path = tmp / "vision_core_fp16.pt"
            model_fp16 = model_inj.half()
            save_vision_core(
                model_fp16,
                ckpt_fp16_path,
                temperatures=1.25,
                thresholds_path=str(tmp / "thresholds.json"),
            )

            with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                loaded_inj, meta_inj = load_vision_core(ckpt_fp16_path, device="cpu")

            self.assertFalse(loaded_inj.training)
            self.assertEqual(loaded_inj.backbone_id, "injected")
            self.assertIsNone(loaded_inj.backbone_revision)
            self.assertEqual(meta_inj["backbone_id"], "injected")
            self.assertIsNone(meta_inj["backbone_revision"])
            self.assertEqual(meta_inj["format_version"], VISION_CORE_FORMAT_VERSION)
            self.assertEqual(meta_inj["notice"], RESEARCH_ONLY_NOTICE)
            self.assertEqual(meta_inj["temperatures"], 1.25)
            self.assertEqual(meta_inj["thresholds_path"], str(tmp / "thresholds.json"))
            self.assertTrue(all(p.dtype == torch.float32 for p in loaded_inj.parameters()))

            with torch.no_grad():
                loaded_logits, loaded_maps = loaded_inj(x)
            self.assertTrue(torch.allclose(loaded_logits, ref_logits_f32, atol=2e-2))
            self.assertTrue(torch.allclose(loaded_maps, ref_maps_f32, atol=2e-2))

            # 2. Explicit provenance round-trip + exact fp32 output parity
            model_exp = RadDinoVisionCore(
                backbone=_build_tiny_dinov2(hidden_size=32, num_hidden_layers=2),
                backbone_id=BACKBONE_ID,
                backbone_revision=BACKBONE_REVISION,
            )
            model_exp.eval()
            with torch.no_grad():
                exp_logits, exp_maps = model_exp(x)
            ckpt_exp_path = tmp / "vision_core_explicit.pt"
            save_vision_core(model_exp, ckpt_exp_path)

            with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                loaded_exp, meta_exp = load_vision_core(ckpt_exp_path)
            self.assertEqual(loaded_exp.backbone_id, BACKBONE_ID)
            self.assertEqual(loaded_exp.backbone_revision, BACKBONE_REVISION)
            self.assertEqual(meta_exp["backbone_id"], BACKBONE_ID)
            self.assertEqual(meta_exp["backbone_revision"], BACKBONE_REVISION)
            with torch.no_grad():
                re_logits, re_maps = loaded_exp(x)
            self.assertTrue(torch.equal(re_logits, exp_logits))
            self.assertTrue(torch.equal(re_maps, exp_maps))

            # 3. Tampered classes, norm, format_version, and unsupported model_type raise
            base_ckpt = torch.load(ckpt_exp_path, map_location="cpu", weights_only=True)

            bad_cls_path = tmp / "bad_cls.pt"
            bad_cls = dict(base_ckpt)
            bad_cls["classes"] = list(AUX_CLASSES[:-1])
            torch.save(bad_cls, bad_cls_path)
            with self.assertRaises(ValueError):
                load_vision_core(bad_cls_path)

            bad_type_path = tmp / "bad_type.pt"
            bad_type = dict(base_ckpt)
            bad_type["backbone_config"] = dict(base_ckpt["backbone_config"], model_type="vit")
            torch.save(bad_type, bad_type_path)
            with self.assertRaises(ValueError):
                load_vision_core(bad_type_path)

            bad_norm_path = tmp / "bad_norm.pt"
            bad_norm = dict(base_ckpt)
            bad_norm["norm_mean"] = [0.5, 0.5, 0.5]
            torch.save(bad_norm, bad_norm_path)
            with self.assertRaises(ValueError):
                load_vision_core(bad_norm_path)

            bad_fmt_path = tmp / "bad_fmt.pt"
            bad_fmt = dict(base_ckpt)
            bad_fmt["format_version"] = "vision_core_v999"
            torch.save(bad_fmt, bad_fmt_path)
            with self.assertRaises(ValueError):
                load_vision_core(bad_fmt_path)

    def test_08_torch_jit_trace_forward_reproduces_outputs(self):
        tiny_bb = _build_tiny_dinov2(hidden_size=32, num_hidden_layers=2)
        model = RadDinoVisionCore(backbone=tiny_bb)
        model.eval()
        x1 = torch.randn(2, 3, 518, 518)
        x2 = torch.randn(2, 3, 518, 518)

        with torch.no_grad():
            traced = torch.jit.trace(model, (x1,))
            ref_logits, ref_maps = model(x2)
            traced_logits, traced_maps = traced(x2)

        self.assertTrue(torch.allclose(traced_logits, ref_logits, atol=1e-5))
        self.assertTrue(torch.allclose(traced_maps, ref_maps, atol=1e-5))

    def test_09_localize_spatial_map_rejects_nonfinite_inputs(self):
        single_nan_np = np.full((37, 37), -6.0, dtype=np.float32)
        single_nan_np[10, 12] = np.nan

        pos_inf_np = np.full((37, 37), -6.0, dtype=np.float32)
        pos_inf_np[4, 4] = np.inf

        neg_inf_np = np.full((37, 37), -6.0, dtype=np.float32)
        neg_inf_np[20, 20] = -np.inf

        cases = [
            ("all_nan_np", np.full((37, 37), np.nan, dtype=np.float32), "Mass"),
            ("all_nan_torch", torch.full((37, 37), float("nan"), dtype=torch.float32), "Mass"),
            ("single_nan_np", single_nan_np, "Pneumothorax"),
            ("single_nan_torch", torch.from_numpy(single_nan_np.copy()), "Pneumothorax"),
            ("pos_inf_np", pos_inf_np, "Effusion"),
            ("pos_inf_torch", torch.from_numpy(pos_inf_np.copy()), "Effusion"),
            ("neg_inf_np", neg_inf_np, "Atelectasis"),
            ("neg_inf_torch", torch.from_numpy(neg_inf_np.copy()), "Atelectasis"),
        ]
        for case_name, bad_map, label in cases:
            with self.subTest(case=case_name):
                with self.assertRaises(ValueError):
                    localize_spatial_map(bad_map, label)

    def test_10_save_vision_core_temperatures_validation_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model = RadDinoVisionCore(backbone=_build_tiny_dinov2(hidden_size=32, num_hidden_layers=2))
            model.eval()

            accepted_cases = [
                ("none", None, lambda v: v is None),
                ("py_int", 2, lambda v: type(v) is float and math.isclose(v, 2.0, abs_tol=1e-6)),
                ("py_float", 1.25, lambda v: type(v) is float and math.isclose(v, 1.25, abs_tol=1e-6)),
                ("np_scalar_f32", np.float32(1.4), lambda v: type(v) is float and math.isclose(v, float(np.float32(1.4)), abs_tol=1e-6)),
                ("np_scalar_i64", np.int64(3), lambda v: type(v) is float and math.isclose(v, 3.0, abs_tol=1e-6)),
                ("np_0d", np.array(1.3, dtype=np.float32), lambda v: type(v) is float and math.isclose(v, float(np.float32(1.3)), abs_tol=1e-6)),
                (
                    "np_1d_26",
                    np.linspace(0.8, 1.5, 26, dtype=np.float32),
                    lambda v: type(v) is list and len(v) == 26 and all(type(x) is float for x in v),
                ),
                ("torch_0d", torch.tensor(1.15), lambda v: type(v) is float and math.isclose(v, float(torch.tensor(1.15)), abs_tol=1e-6)),
                (
                    "torch_1d_26",
                    torch.linspace(0.9, 1.8, 26),
                    lambda v: type(v) is list and len(v) == 26 and all(type(x) is float for x in v),
                ),
                (
                    "list_np_scalars",
                    [np.float32(1.2) for _ in range(26)],
                    lambda v: type(v) is list and len(v) == 26 and all(type(x) is float for x in v),
                ),
                (
                    "tuple_26",
                    tuple(np.float64(1.1) for _ in range(26)),
                    lambda v: type(v) is list and len(v) == 26 and all(type(x) is float for x in v),
                ),
                (
                    "dict_mixed",
                    {
                        "Pneumothorax": np.float32(1.3),
                        "Effusion": torch.tensor(0.9),
                        "Edema": 2,
                        "Normal": 1.05,
                    },
                    lambda v: (
                        type(v) is dict
                        and set(v.keys()) == {"Pneumothorax", "Effusion", "Edema", "Normal"}
                        and all(type(k) is str and type(val) is float for k, val in v.items())
                    ),
                ),
            ]
            for idx, (case_name, temps, validator) in enumerate(accepted_cases):
                with self.subTest(accepted=case_name):
                    ckpt_p = tmp / f"valid_{idx}.pt"
                    save_vision_core(model, ckpt_p, temperatures=temps)
                    _, meta = load_vision_core(ckpt_p)
                    self.assertTrue(validator(meta["temperatures"]), f"Unexpected loaded temperatures: {meta['temperatures']!r}")

            # Invalid temperatures must raise ValueError or TypeError before touching an existing file
            sentinel_p = tmp / "existing_sentinel.pt"
            save_vision_core(model, sentinel_p, temperatures=1.0)
            orig_bytes = sentinel_p.read_bytes()

            invalid_cases = [
                ("bool_true", True),
                ("bool_false", False),
                ("np_bool", np.bool_(True)),
                ("torch_bool", torch.tensor(False)),
                ("list_with_bool", [1.0] * 25 + [True]),
                ("dict_with_bool", {"Pneumothorax": False}),
                ("zero_int", 0),
                ("zero_float", 0.0),
                ("negative_float", -0.5),
                ("list_with_zero", [1.0] * 25 + [0.0]),
                ("np_1d_negative", np.full((26,), -0.25, dtype=np.float32)),
                ("torch_1d_zero", torch.zeros((26,), dtype=torch.float32)),
                ("dict_negative", {"Pneumothorax": -1.2}),
                ("nan_float", float("nan")),
                ("pos_inf_float", float("inf")),
                ("neg_inf_float", float("-inf")),
                ("list_with_nan", [1.0] * 25 + [float("nan")]),
                ("np_1d_inf", np.full((26,), np.inf, dtype=np.float32)),
                ("torch_0d_neg_inf", torch.tensor(float("-inf"))),
                ("dict_nan", {"Pneumothorax": float("nan")}),
                ("list_len_25", [1.0] * 25),
                ("list_len_27", [1.0] * 27),
                ("tuple_len_3", (1.0, 1.0, 1.0)),
                ("np_1d_len_5", np.ones((5,), dtype=np.float32)),
                ("torch_1d_len_10", torch.ones((10,), dtype=torch.float32)),
                ("np_2d", np.ones((2, 13), dtype=np.float32)),
                ("torch_2d", torch.ones((1, 26), dtype=torch.float32)),
                ("empty_list", []),
                ("empty_tuple", ()),
                ("empty_dict", {}),
                ("empty_np", np.array([], dtype=np.float32)),
                ("empty_torch", torch.tensor([], dtype=torch.float32)),
                ("dict_non_str_key", {1: 1.0}),
                ("dict_unknown_class", {"NotAClass": 1.0}),
                ("str_value", "1.5"),
                ("complex_value", 1.0 + 2.0j),
                ("set_value", {1.0}),
            ]
            for case_name, bad_temps in invalid_cases:
                with self.subTest(invalid=case_name):
                    with self.assertRaises((ValueError, TypeError)):
                        save_vision_core(model, sentinel_p, temperatures=bad_temps)
                    self.assertEqual(
                        sentinel_p.read_bytes(),
                        orig_bytes,
                        f"Sentinel checkpoint was modified on invalid temperatures={case_name}",
                    )
