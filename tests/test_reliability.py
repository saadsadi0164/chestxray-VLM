"""Regression tests for the reliability/UX audit (imaging, report parsing, v2 CAD-authenticator, trainer)."""

from __future__ import annotations

import os
import pickle
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import execution.analyze_xray as ax  # noqa: E402
from execution.build_rulebook_dataset import (  # noqa: E402
    PATHOLOGY_ONTOLOGY,
    _zone_for_box,
    build_rulebook_target,
    extract_cad_prompt_labels,
    format_cad_summary,
    format_vlm_chat_sample,
    parse_report_findings,
)
from execution.ensemble_cad import render_cam_heatmap_overlay, resolve_sensitivity_offset  # noqa: E402
from execution.imaging import normalize_cxr_to_rgb, to_grayscale_float32  # noqa: E402
from execution.train_rulebook_vlm import (  # noqa: E402
    RulebookCXRDataset,
    _reload_best_adapter,
    _report_label_metrics,
    collate_single_or_padded,
)


class TestImaging(unittest.TestCase):
    def test_la_and_palette_modes_use_intensity_not_alpha_or_index(self):
        gray = np.tile(np.arange(0, 256, dtype=np.uint8), (8, 1))
        la = Image.merge("LA", (Image.fromarray(gray), Image.new("L", (256, 8), 255)))
        np.testing.assert_array_equal(to_grayscale_float32(la), gray.astype(np.float32))

        pal = Image.fromarray(gray).convert("P")
        out = to_grayscale_float32(pal)
        self.assertGreater(float(np.corrcoef(out.ravel(), gray.ravel())[0, 1]), 0.99)

    def test_16bit_normalization_is_not_saturated(self):
        arr16 = np.linspace(0, 4095, 128 * 128).astype(np.uint16).reshape(128, 128)
        out = np.asarray(normalize_cxr_to_rgb(Image.fromarray(arr16), 64))
        self.assertEqual(out.shape, (64, 64, 3))
        self.assertLess(float((out == 255).mean()), 0.05)


class TestReportParsing(unittest.TestCase):
    def test_every_ontology_label_round_trips_through_a_target_report(self):
        for canon in PATHOLOGY_ONTOLOGY:
            report = build_rulebook_target([{"label": canon, "zone": PATHOLOGY_ONTOLOGY[canon]["default_zone"]}])
            self.assertEqual(set(parse_report_findings(report)), {canon}, canon)

    def test_normal_report_and_refutations_assert_nothing(self):
        self.assertEqual(parse_report_findings(build_rulebook_target([])), {})
        rng = random.Random(0)
        for _ in range(20):
            rec = {"source": "t", "group_id": "g", "image_path": "x.jpg", "findings": []}
            sample = format_vlm_chat_sample(rec, mode="cad_reject", rng=rng)
            target = sample["messages"][2]["content"][0]["text"]
            self.assertIn("CAD flagged suspected", target)
            self.assertEqual(parse_report_findings(target), {})
            user_text = sample["messages"][1]["content"][1]["text"]
            self.assertTrue(extract_cad_prompt_labels(user_text))

    def test_multi_finding_report_with_zones(self):
        report = build_rulebook_target([
            {"label": "Effusion", "zone": "left costophrenic angle and lower pleural space"},
            {"label": "Cardiomegaly", "zone": "central mediastinum and cardiac silhouette"},
        ])
        parsed = parse_report_findings(report)
        self.assertEqual(set(parsed), {"Effusion", "Cardiomegaly"})
        self.assertEqual(parsed["Effusion"], "left costophrenic angle and lower pleural space")

    def test_cad_summary_matches_training_vocabulary(self):
        summary = format_cad_summary([
            {"label": "Pleural_Thickening", "zone": "Right apical pleural margin"},
            {"label": "Effusion", "zone": "Left costophrenic angle and lower pleural space"},
        ])
        self.assertEqual(
            summary,
            "pleural thickening at right apical pleural margin; "
            "pleural effusion at left costophrenic angle and lower pleural space",
        )
        self.assertEqual(format_cad_summary([]), "No acute cardiopulmonary pathology detected above Dual-Gate threshold")

    def test_pixel_boxes_need_real_image_size(self):
        self.assertEqual(_zone_for_box([100, 100, 300, 300], "Nodule", (1000, 1000)), "right upper lung zone (apical)")
        self.assertEqual(_zone_for_box([100, 100, 300, 300], "Nodule", None), PATHOLOGY_ONTOLOGY["Nodule"]["default_zone"])
        # Box larger than the (resized) image on disk -> do not guess a side
        self.assertEqual(_zone_for_box([100, 100, 3000, 3000], "Nodule", (1024, 1024)), PATHOLOGY_ONTOLOGY["Nodule"]["default_zone"])


def _fake_cad_result(labels: list[str]) -> dict:
    from execution.ensemble_cad import CLASS_CALIBRATION_GATES

    findings = []
    for lbl in labels:
        g = CLASS_CALIBRATION_GATES[lbl]
        findings.append({
            "raw_label": lbl, "clinical_name": g["clinical_name"], "observation": g["observation"],
            "location": "Right lower lung zone / lung base", "cal_prob": 0.80, "raw_prob": 0.50,
            "min_cal": 0.55, "min_raw": 0.2, "quorum_str": "3/3", "passed_gate": True, "status": "DETECTED",
        })
    rows = [[f["clinical_name"].title(), "80.0%", "50.0%", "3/3", "DETECTED", f["location"]] for f in findings]
    return {"top_findings": findings, "near_misses": [], "telemetry_rows": rows,
            "overlay_img": Image.new("RGB", (8, 8)), "composite_cam": np.zeros((16, 16)), "pad_meta": {}}


def _bare_pipeline(v2: bool = True) -> ax.ChestXRayPipeline:
    p = ax.ChestXRayPipeline.__new__(ax.ChestXRayPipeline)
    p.ensemble_224 = [object()]
    p.resnet_512 = object()
    p.llm_model = object()
    p.is_rulebook_v2 = v2
    p.use_lora = True
    p.cnn_device = "cpu"
    p.llm_device = "cpu"
    p.adapter_path = "adapter"
    return p


class TestV2AuthenticatorIntegration(unittest.TestCase):
    def test_vlm_verdict_is_attached_to_each_cad_finding(self):
        vlm_report = build_rulebook_target([
            {"label": "Atelectasis", "zone": "right lower lung zone / lung base"},
            {"label": "Support Devices", "zone": "mediastinum / thoracic wall"},
        ])
        p = _bare_pipeline(v2=True)
        with mock.patch.object(ax, "evaluate_single_image", return_value=_fake_cad_result(["Atelectasis", "Effusion"])), \
                mock.patch.object(ax.ChestXRayPipeline, "_generate_vlm_text", return_value=vlm_report) as gen:
            res = p.analyze(Image.new("L", (64, 64), 128), mode="audited")

        prompt = gen.call_args[0][1]
        self.assertIn("Candidate Ensemble CAD findings: atelectasis at right lower lung zone / lung base", prompt)
        checks = {d["raw_label"]: d["vlm_check"] for d in res["cad_findings"]}
        self.assertEqual(checks, {"Atelectasis": "confirmed", "Effusion": "not confirmed"})
        self.assertIn("VLM visual check: not confirmed", res["report"])
        # Not-confirmed finding is downgraded one Rule-5 level (strongly -> consistent)
        self.assertIn("Radiographic appearance is consistent with pleural effusion", res["report"])
        self.assertIn("Findings are strongly consistent with atelectasis", res["report"])
        self.assertIn("NOT verified by the CAD ensemble", res["report"])
        self.assertIn("thoracic support device", res["report"])
        self.assertEqual(len(res["telemetry_rows"][0]), 7)
        self.assertTrue(res["format_ok"])

    def test_every_cad_label_maps_into_the_vlm_ontology(self):
        from execution.ensemble_cad import CLASS_CALIBRATION_GATES

        for raw in CLASS_CALIBRATION_GATES:
            self.assertIn(ax._cad_canonical_label(raw), PATHOLOGY_ONTOLOGY, raw)

    def test_related_labels_count_as_agreement(self):
        vlm_report = build_rulebook_target([{"label": "Consolidation", "zone": "right lower lung zone / lung base"}])
        p = _bare_pipeline(v2=True)
        with mock.patch.object(ax, "evaluate_single_image", return_value=_fake_cad_result(["Lung Opacity"])), \
                mock.patch.object(ax.ChestXRayPipeline, "_generate_vlm_text", return_value=vlm_report):
            res = p.analyze(Image.new("L", (64, 64), 128), mode="audited")
        self.assertEqual(res["cad_findings"][0]["vlm_check"], "confirmed")
        self.assertNotIn("NOT verified by the CAD ensemble", res["report"])

    def test_cad_report_survives_vlm_failure(self):
        p = _bare_pipeline(v2=True)
        with mock.patch.object(ax, "evaluate_single_image", return_value=_fake_cad_result(["Effusion"])), \
                mock.patch.object(ax.ChestXRayPipeline, "_generate_vlm_text", side_effect=RuntimeError("CUDA OOM")):
            res = p.analyze(Image.new("L", (64, 64), 128), mode="audited")
        self.assertIn("pleural effusion", res["report"])
        self.assertTrue(any("VLM generation failed" in w for w in res["warnings"]))

    def test_garbage_generation_never_reaches_the_report(self):
        junk = "flush shortructions imbalances eyew Prioritize negativesediat diagonal clerk encounter easiestidentally."
        self.assertEqual(ax.filter_unverified_vlm_sentences(junk + " The trachea is midline and patent today.", set()),
                         ["The trachea is midline and patent today"])


class TestEnsembleHelpers(unittest.TestCase):
    def test_sensitivity_aliases(self):
        self.assertEqual(resolve_sensitivity_offset("High Sensitivity (Screening)"), 0.04)
        self.assertEqual(resolve_sensitivity_offset("specific"), -0.05)
        self.assertEqual(resolve_sensitivity_offset("Balanced Clinical (Recommended)"), 0.0)
        self.assertEqual(resolve_sensitivity_offset(0.1), 0.1)

    def test_cam_overlay_matches_original_size(self):
        grid = np.zeros((16, 16), dtype=np.float32)
        grid[5, 4] = 1.0
        meta = {"display_uint8": np.full((90, 120), 100, dtype=np.uint8), "max_dim": 120, "pad_top": 15, "pad_left": 0}
        out = render_cam_heatmap_overlay(grid, meta)
        self.assertEqual(out.size, (120, 90))
        self.assertEqual(out.mode, "RGB")


class TestTrainerReliability(unittest.TestCase):
    def test_collate_is_picklable_for_worker_processes(self):
        import functools

        pickle.dumps(functools.partial(collate_single_or_padded, pad_token_id=0))

    def test_dataset_skips_unreadable_samples(self):
        ds = RulebookCXRDataset.__new__(RulebookCXRDataset)
        ds.samples = [{"image_path": "missing.jpg"}, {"image_path": "ok.jpg"}]
        ds._bad_indices = set()

        def build(item):
            if item["image_path"] == "missing.jpg":
                raise OSError("cannot identify image file")
            return {"ok": item["image_path"]}

        ds._build_item = build
        self.assertEqual(ds[0], {"ok": "ok.jpg"})
        self.assertEqual(ds._bad_indices, {0})

    def test_label_metrics(self):
        m = _report_label_metrics([
            {"gt": {"Effusion"}, "pred": {"Effusion", "Mass"}},
            {"gt": {"Pneumothorax"}, "pred": set()},
            {"gt": set(), "pred": set()},
        ])
        self.assertAlmostEqual(m["label_precision"], 0.5)
        self.assertAlmostEqual(m["label_recall"], 0.5)
        self.assertAlmostEqual(m["abnormal_sensitivity"], 0.5)
        self.assertAlmostEqual(m["abnormal_normal_bias"], 0.5)
        self.assertAlmostEqual(m["normal_specificity"], 1.0)

    def test_best_adapter_reload_restores_saved_weights(self):
        from peft import LoraConfig, get_peft_model

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(8, 8)

            def forward(self, x):
                return self.q_proj(x)

        torch.manual_seed(0)
        model = get_peft_model(Tiny(), LoraConfig(r=2, target_modules=["q_proj"], init_lora_weights=False))
        lora_b = next(p for n, p in model.named_parameters() if "lora_B" in n)
        saved = lora_b.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            with torch.no_grad():
                lora_b.add_(1.0)
            self.assertTrue(_reload_best_adapter(model, __import__("pathlib").Path(tmp)))
        torch.testing.assert_close(lora_b.detach(), saved)


class TestAppBuilds(unittest.TestCase):
    def test_interface_builds_without_models(self):
        import app

        stub = _bare_pipeline(v2=True)
        stub.describe = lambda: "stub"
        demo = app.build_interface(stub)
        self.assertIsNotNone(demo)
        md = app._summary_markdown({
            "mode": "audited", "cad_findings": _fake_cad_result(["Effusion"])["top_findings"],
            "near_misses": [], "warnings": ["x"], "latency_seconds": 1.0,
        })
        self.assertIn("Pleural effusion", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
