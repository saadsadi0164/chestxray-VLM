"""
ChestXStudio-VLM: Offline Tests for Backup Report Writer & Vision Inference (Task 04)
Path: tests/test_report_writer.py
"""

from __future__ import annotations

import ast
import itertools
import json
import os
import random
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from transformers import Dinov2Config, Dinov2Model

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.build_rulebook_dataset import PATHOLOGY_ONTOLOGY
from execution.ensemble_cad import localize_from_cam_grid
from execution.report_parser import (
    _CLAUSE_NEG_RE,
    _HEDGE_RE,
    parse_report_findings,
    report_has_normal_claim,
)
from execution.report_writer import (
    BANNED_PATTERNS,
    DISPLAY_NAMES,
    URGENCY,
    validate_backup_report,
    write_report,
)
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX, AUX_CLASSES
from execution.vision_core import RAD_DINO_IMAGE_SIZE, RadDinoVisionCore, load_vision_core, save_vision_core
from execution.vision_inference import (
    FINDING_CLASSES,
    detect_findings,
    load_thresholds,
    run_backup_on_manifest,
)


def _collect_all_cam_zones() -> list[str]:
    """
    Collects every distinct anatomical zone string that `localize_from_cam_grid`
    can return across all label categories and peak locations.
    """
    zones: set[str] = set()
    n = 16

    # Flat/zero grid
    flat = np.zeros((n, n), dtype=np.float32)
    zones.add(localize_from_cam_grid(flat, "Pneumothorax"))

    # Mediastinal & diffuse bilateral label branches
    zones.add(localize_from_cam_grid(flat, "Cardiomegaly"))
    zones.add(localize_from_cam_grid(flat, "Edema"))

    def _peak_grid(rows: list[int], cols: list[int]) -> np.ndarray:
        g = np.zeros((n, n), dtype=np.float32)
        for r in rows:
            for c in cols:
                g[r, c] = 1.0
        return g

    # Right (cols 0..6), Left (cols 9..15), Bilateral (both) across vertical thirds
    # r_start=2, r_end=14 -> upper (r=2), mid (r=7), lower (r=13)
    side_cols = [
        [2],          # Right
        [13],         # Left
        [2, 13],      # Bilateral
    ]
    row_positions = [2, 7, 13]
    sample_labels = ["Pneumothorax", "Effusion", "Consolidation", "Nodule"]

    for cols in side_cols:
        for r in row_positions:
            g = _peak_grid([r], cols)
            for lbl in sample_labels:
                zones.add(localize_from_cam_grid(g, lbl))

    expected_all = {
        "Central mediastinum and cardiac silhouette",
        "Bilateral lung fields and perihilar regions",
        "Bilateral lung parenchyma and thoracic cavity",
        "Bilateral costophrenic angles and lower pleural spaces",
        "Right costophrenic angle and lower pleural space",
        "Left costophrenic angle and lower pleural space",
        "Right apical pleural space",
        "Left apical pleural space",
        "Bilateral apical pleural space",
        "Right apicolateral pleural space",
        "Left apicolateral pleural space",
        "Bilateral apicolateral pleural space",
        "Right lateral and basilar pleural space",
        "Left lateral and basilar pleural space",
        "Bilateral lateral and basilar pleural space",
        "Right upper lung zone (apical)",
        "Left upper lung zone (apical)",
        "Bilateral upper lung zone (apical)",
        "Right mid lung zone",
        "Left mid lung zone",
        "Bilateral mid lung zone",
        "Bibasilar lower lung zones",
        "Right lower lung zone / lung base",
        "Left lower lung zone / lung base",
        "Bilateral lower lung zone / lung base",
    }
    assert zones == expected_all, f"Zone mismatch: extra={zones - expected_all}, missing={expected_all - zones}"
    return sorted(zones)


def _build_tiny_vision_core(seed: int = 17) -> RadDinoVisionCore:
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


def _valid_thresholds(default: float | None = 0.5) -> dict[str, float | None]:
    return {cls: default for cls in FINDING_CLASSES}


class TestReportWriterAndVisionInference(unittest.TestCase):
    def test_01_exhaustive_roundtrip_singles_pairs_and_random_subsets(self):
        all_classes = list(FINDING_CLASSES)
        self.assertEqual(len(all_classes), 25)
        all_zones = _collect_all_cam_zones()
        self.assertEqual(len(all_zones), 25)

        failures: list[str] = []
        total_cases = 0

        def _check_case(tag: str, findings: list[dict[str, str | None]]) -> None:
            nonlocal total_cases
            total_cases += 1
            expected_present = {item["label"] for item in findings}
            report = write_report(findings)
            parsed = parse_report_findings(report)
            actual_present = {cls for cls, st in parsed.items() if st == "present"}
            non_absent = {cls: st for cls, st in parsed.items() if st != "absent" and cls not in expected_present}
            val_errs = validate_backup_report(report, expected_present)
            if actual_present != expected_present or non_absent or val_errs:
                failures.append(
                    f"{tag}: expected={sorted(expected_present)}, actual_present={sorted(actual_present)}, "
                    f"non_absent={non_absent}, val_errs={val_errs}, report={report!r}"
                )

        # 1a. Every single class with every zone string (plus None zone)
        for cls in all_classes:
            for z in all_zones:
                _check_case(f"single:{cls}:{z}", [{"label": cls, "zone": z}])
            _check_case(f"single:{cls}:None", [{"label": cls, "zone": None}])

        # 1b. Every pair of classes (300 pairs) with every zone string for every class
        n_zones = len(all_zones)
        for cls_a, cls_b in itertools.combinations(all_classes, 2):
            for z_idx, z_a in enumerate(all_zones):
                # gcd(7, 25) == 1 so z_b also cycles through all 25 zones across the 25 steps
                z_b = all_zones[(z_idx + 7) % n_zones]
                _check_case(
                    f"pair:{cls_a}+{cls_b}:z{z_idx}",
                    [{"label": cls_a, "zone": z_a}, {"label": cls_b, "zone": z_b}],
                )

        # 1c. 3000 random subsets (fixed seed) with zones sampled from all_zones + [None]
        rng = random.Random(20261129)
        zone_pool: list[str | None] = list(all_zones) + [None]
        for trial in range(3000):
            k = rng.randint(1, len(all_classes))
            chosen = rng.sample(all_classes, k)
            findings = [{"label": cls, "zone": rng.choice(zone_pool)} for cls in chosen]
            _check_case(f"rand:{trial}", findings)

        print(f"\n[Test 01 Round-Trip] Checked {total_cases} cases | Failures: {len(failures)}")
        self.assertEqual(total_cases, 25 * 26 + 300 * 25 + 3000)
        self.assertEqual(failures, [], "\n".join(failures[:10]))

    def test_02_normal_report_and_claim_detection(self):
        norm_report = write_report([])
        self.assertEqual(
            norm_report,
            "FINDINGS: NONE\nIMPRESSION: No acute cardiopulmonary abnormality detected among evaluated findings.",
        )
        parsed = parse_report_findings(norm_report)
        self.assertTrue(all(v == "absent" for v in parsed.values()))
        self.assertTrue(report_has_normal_claim(norm_report))
        self.assertEqual(validate_backup_report(norm_report, []), [])

        for cls in FINDING_CLASSES:
            rep = write_report([{"label": cls, "zone": "Right mid lung zone"}])
            self.assertFalse(
                report_has_normal_claim(rep),
                f"Non-empty report for {cls!r} triggered report_has_normal_claim: {rep!r}",
            )

    def test_03_display_names_and_banned_patterns(self):
        # execution/report_writer.py must be pure text with zero torch imports
        rw_path = Path(__file__).resolve().parent.parent / "execution" / "report_writer.py"
        rw_tree = ast.parse(rw_path.read_text(encoding="utf-8"))
        for node in ast.walk(rw_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("torch", alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("torch", node.module)
        for top_node in rw_tree.body:
            if isinstance(top_node, ast.ImportFrom) and top_node.module:
                self.assertFalse(top_node.module.startswith("execution."), f"Unexpected top-level execution import: {top_node.module}")

        self.assertEqual(set(DISPLAY_NAMES.keys()), set(PATHOLOGY_ONTOLOGY.keys()))
        self.assertEqual(set(URGENCY.keys()), set(PATHOLOGY_ONTOLOGY.keys()))
        self.assertNotIn("Normal", DISPLAY_NAMES)

        for cls, name in DISPLAY_NAMES.items():
            self.assertIsNone(_HEDGE_RE.search(name), f"DISPLAY_NAMES[{cls!r}] contains hedge: {name!r}")
            self.assertIsNone(_CLAUSE_NEG_RE.search(name), f"DISPLAY_NAMES[{cls!r}] contains negation: {name!r}")
            for cat, pat in BANNED_PATTERNS:
                self.assertIsNone(pat.search(name), f"DISPLAY_NAMES[{cls!r}] matched banned {cat}: {name!r}")

            parsed_single = parse_report_findings(f"FINDINGS: {name[0].upper() + name[1:]}\nIMPRESSION: Detected: {name}.")
            present = {k for k, v in parsed_single.items() if v == "present"}
            self.assertEqual(present, {cls}, f"DISPLAY_NAMES[{cls!r}]={name!r} parsed to {present}")

        banned_samples = [
            "possible pneumothorax",
            "suspicious for pneumonia",
            "small pleural effusion",
            "large pulmonary mass",
            "tiny pulmonary nodule",
            "mild pulmonary edema",
            "moderate pleural effusion",
            "severe emphysema",
            "massive consolidation",
            "extensive fibrosis",
            "minimal atelectasis",
            "trace pleural effusion",
            "new pneumothorax",
            "worsening pulmonary edema",
            "worsened consolidation",
            "improved pleural effusion",
            "improving pneumonia",
            "unchanged cardiomegaly",
            "stable nodule",
            "resolved pneumothorax",
            "interval consolidation",
            "prior fracture",
            "malignant pulmonary mass",
            "malignancy suspected",
            "lung cancer",
            "bronchogenic carcinoma",
            "metastatic nodule",
            "metastasis",
            "tuberculosis",
            "active TB",
            "bacterial infection",
            "infectious process",
            "heart failure",
            "congestive CHF",
            "COVID pneumonia",
            "sepsis",
            "endotracheal tube",
            "ETT in place",
            "line tip noted",
            "catheter tip seen",
            "malpositioned support device",
            "appropriately positioned support device",
            "antibiotic therapy",
            "chest drain",
            "drainage catheter",
            "prior surgery",
            "needs biopsy",
            "recommend treatment",
            "tension pneumothorax",
            "normal chest",
            "measuring 3 cm",
            "measuring 5mm",
            "cardiothoracic ratio",
            "CTR elevated",
            "50% opacity",
        ]
        for phrase in banned_samples:
            rep = f"FINDINGS: Pneumothorax (Right apical pleural space)\nIMPRESSION: Detected: pneumothorax; {phrase}."
            errs = validate_backup_report(rep, ["Pneumothorax"])
            self.assertTrue(errs, f"Banned phrase was NOT caught: {phrase!r}")

        # Allowed anatomical/report terms must NOT trip any banned pattern
        safe_words = [
            "pleural",
            "mediastinal",
            "lateral",
            "basilar",
            "bilateral",
            "aeration",
            "enlarged",
            "inflammation",
        ]
        for word in safe_words:
            for cat, pat in BANNED_PATTERNS:
                self.assertIsNone(pat.search(word), f"Allowed word {word!r} tripped banned pattern {cat}")
            self.assertIsNone(_HEDGE_RE.search(word), f"Allowed word {word!r} tripped _HEDGE_RE")

    def test_04_ordering_cap_urgent_combined_support_only_and_duplicate_merging(self):
        # Enlarged Cardiomediastinum urgency overridden to 2 (before Cardiomegaly=4, Consolidation=3),
        # and alphabetical tie-breaking among urgency=2: Effusion < Enlarged Cardiomediastinum < Lung Cavity < Mass
        rep_order = write_report([
            {"label": "Cardiomegaly", "zone": "Central mediastinum and cardiac silhouette"},
            {"label": "Mass", "zone": "Left mid lung zone"},
            {"label": "Enlarged Cardiomediastinum", "zone": "Central mediastinum and cardiac silhouette"},
            {"label": "Consolidation", "zone": "Right lower lung zone / lung base"},
            {"label": "Effusion", "zone": "Right costophrenic angle and lower pleural space"},
        ])
        self.assertEqual(
            rep_order,
            "FINDINGS: Pleural effusion (Right costophrenic angle and lower pleural space); "
            "Enlarged cardiomediastinal silhouette (Central mediastinum and cardiac silhouette); "
            "Pulmonary mass (Left mid lung zone); Consolidation (Right lower lung zone / lung base); "
            "Cardiomegaly (Central mediastinum and cardiac silhouette)\n"
            "IMPRESSION: Urgent clinical review recommended. Detected: pleural effusion, "
            "enlarged cardiomediastinal silhouette and pulmonary mass. 2 additional findings listed above.",
        )

        # 4 non-urgent findings -> 1 additional finding (singular)
        rep_4 = write_report([
            {"label": "Calcification", "zone": "Right upper lung zone (apical)"},
            {"label": "Atelectasis", "zone": "Left lower lung zone / lung base"},
            {"label": "Consolidation", "zone": "Right mid lung zone"},
            {"label": "Cardiomegaly", "zone": "Central mediastinum and cardiac silhouette"},
        ])
        self.assertIn("1 additional finding listed above.", rep_4)
        self.assertNotIn("Urgent clinical review recommended.", rep_4)

        # Pneumothorax + Mediastinal Shift combined as one item, never "tension"
        rep_ptx_shift = write_report([
            {"label": "Pneumothorax", "zone": "Right apical pleural space"},
            {"label": "Mediastinal Shift", "zone": "Central mediastinum and cardiac silhouette"},
            {"label": "Effusion", "zone": "Right costophrenic angle and lower pleural space"},
        ])
        self.assertEqual(
            rep_ptx_shift,
            "FINDINGS: Mediastinal shift (Central mediastinum and cardiac silhouette); "
            "Pneumothorax (Right apical pleural space); "
            "Pleural effusion (Right costophrenic angle and lower pleural space)\n"
            "IMPRESSION: Urgent clinical review recommended. Detected: pneumothorax with mediastinal shift and pleural effusion.",
        )
        self.assertNotIn("tension", rep_ptx_shift.lower())

        # Support Devices only
        rep_dev = write_report([{"label": "Support Devices", "zone": "Right upper lung zone (apical)"}])
        self.assertEqual(
            rep_dev,
            "FINDINGS: Support device (Right upper lung zone (apical))\n"
            "IMPRESSION: Support device present. Device type and position are outside this analysis.",
        )

        # Duplicate merging: keep first two distinct zones, ignore third and duplicate
        rep_dup = write_report([
            {"label": "Effusion", "zone": "Right costophrenic angle and lower pleural space"},
            {"label": "Effusion", "zone": "Right costophrenic angle and lower pleural space"},
            {"label": "Effusion", "zone": "Left costophrenic angle and lower pleural space"},
            {"label": "Effusion", "zone": "Bilateral costophrenic angles and lower pleural spaces"},
        ])
        self.assertEqual(
            rep_dup,
            "FINDINGS: Pleural effusion (Right costophrenic angle and lower pleural space and Left costophrenic angle and lower pleural space)\n"
            "IMPRESSION: Detected: pleural effusion.",
        )

        # Invalid / Normal labels raise ValueError
        with self.assertRaises(ValueError):
            write_report([{"label": "Normal", "zone": None}])
        with self.assertRaises(ValueError):
            write_report([{"label": "Unknown Condition", "zone": None}])

    def test_05_validate_backup_report_failure_cases(self):
        cases = [
            (
                "hedge_word",
                "FINDINGS: Pneumothorax (Right apical pleural space)\nIMPRESSION: Possible pneumothorax.",
                ["Pneumothorax"],
            ),
            (
                "severity_word",
                "FINDINGS: Pleural effusion (Right costophrenic angle and lower pleural space)\nIMPRESSION: Detected: small pleural effusion.",
                ["Effusion"],
            ),
            (
                "extra_class_in_impression",
                "FINDINGS: Pneumothorax (Right apical pleural space)\nIMPRESSION: Detected: pneumothorax and pleural effusion.",
                ["Pneumothorax"],
            ),
            (
                "missing_header",
                "Pneumothorax (Right apical pleural space)\nIMPRESSION: Detected: pneumothorax.",
                ["Pneumothorax"],
            ),
            (
                "normal_sentence_with_findings",
                "FINDINGS: Pneumothorax (Right apical pleural space)\nIMPRESSION: No acute cardiopulmonary abnormality detected among evaluated findings.",
                ["Pneumothorax"],
            ),
        ]
        for name, rep, labels in cases:
            with self.subTest(case=name):
                errs = validate_backup_report(rep, labels)
                self.assertTrue(errs, f"Expected validation failure for {name}")

    def test_06_load_thresholds_validation_and_null_disabling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            valid = _valid_thresholds(0.5)
            valid["Pneumothorax"] = 0.25
            valid["Hernia"] = None
            p_ok = tmp / "thresholds_ok.json"
            p_ok.write_text(json.dumps(valid), encoding="utf-8")
            loaded = load_thresholds(p_ok)
            self.assertEqual(loaded["Pneumothorax"], 0.25)
            self.assertIsNone(loaded["Hernia"])

            bad_payloads: list[tuple[str, object]] = [
                ("not_a_dict", [0.5] * 25),
                ("missing_class", {k: v for k, v in valid.items() if k != "Pneumothorax"}),
                ("extra_class", {**valid, "Bogus": 0.5}),
                ("includes_normal", {**valid, "Normal": 0.5}),
                ("zero_threshold", {**valid, "Effusion": 0.0}),
                ("one_threshold", {**valid, "Effusion": 1.0}),
                ("negative_threshold", {**valid, "Effusion": -0.1}),
                ("above_one_threshold", {**valid, "Effusion": 1.1}),
                ("bool_threshold", {**valid, "Effusion": True}),
                ("str_threshold", {**valid, "Effusion": "0.5"}),
            ]
            for idx, (name, payload) in enumerate(bad_payloads):
                with self.subTest(bad=name):
                    p_bad = tmp / f"bad_{idx}.json"
                    p_bad.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_thresholds(p_bad)

            # NaN and Inf (explicit JSON text)
            for name, bad_token in [("nan", "NaN"), ("inf", "Infinity"), ("neg_inf", "-Infinity")]:
                with self.subTest(bad=name):
                    txt = json.dumps(valid).replace("0.25", bad_token)
                    p_nan = tmp / f"bad_{name}.json"
                    p_nan.write_text(txt, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_thresholds(p_nan)

    def test_07_detect_findings_tiny_dinov2_offline_disabled_and_normal_ignored(self):
        model = _build_tiny_vision_core()
        with torch.no_grad():
            for param in model.global_head.parameters():
                param.zero_()
            model.spatial_head.weight.zero_()
            model.spatial_head.bias.zero_()

            # Force fused logits:
            # - Pneumothorax: +10.0 (prob ~ 1.0, enabled -> detected)
            # - Effusion: +10.0 (prob ~ 1.0, disabled via None -> never reported)
            # - Normal: +10.0 (prob ~ 1.0 -> ignored, never suppresses or appears)
            # - Others: -10.0 (prob ~ 0.0 -> absent)
            model.global_head[-1].bias.fill_(-10.0)
            model.spatial_head.bias.fill_(-10.0)
            for cls in ("Pneumothorax", "Effusion", "Normal"):
                c_idx = AUX_CLASS_TO_IDX[cls]
                model.global_head[-1].bias[c_idx] = 10.0
                model.spatial_head.bias[c_idx] = 10.0

        thresholds = _valid_thresholds(0.5)
        thresholds["Effusion"] = None

        img = Image.fromarray(np.full((400, 600), 120, dtype=np.uint8), mode="L")
        with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
            out = detect_findings(model, img, thresholds, device="cpu")

        detected_labels = [f["label"] for f in out["findings"]]
        self.assertEqual(detected_labels, ["Pneumothorax"])
        self.assertNotIn("Normal", out["probabilities"])
        self.assertGreater(out["probabilities"]["Pneumothorax"], 0.99)
        self.assertGreater(out["probabilities"]["Effusion"], 0.99)
        self.assertNotIn("Normal", out["report"])
        self.assertNotIn("effusion", out["report"].lower())
        parsed = parse_report_findings(out["report"])
        present = {k for k, v in parsed.items() if v == "present"}
        self.assertEqual(present, {"Pneumothorax"})
        self.assertEqual(validate_backup_report(out["report"], ["Pneumothorax"]), [])

    def test_08_run_backup_on_manifest_writes_only_study_id_and_report_and_refuses_overwrite(self):
        model = _build_tiny_vision_core()
        with torch.no_grad():
            model.global_head[-1].weight.zero_()
            model.spatial_head.weight.zero_()
            model.global_head[-1].bias.fill_(-8.0)
            model.spatial_head.bias.fill_(-8.0)
            ptx_idx = AUX_CLASS_TO_IDX["Pneumothorax"]
            model.global_head[-1].bias[ptx_idx] = 8.0
            model.spatial_head.bias[ptx_idx] = 8.0

        thresholds = _valid_thresholds(0.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_p = tmp / "cxr_1.png"
            Image.fromarray(np.full((128, 128), 100, dtype=np.uint8), mode="L").save(img_p)

            manifest_p = tmp / "manifest.jsonl"
            manifest_p.write_text(
                json.dumps({"study_id": "s_001", "image_path": str(img_p), "gt_findings": ["Pneumothorax"]}) + "\n"
                + json.dumps({"study_id": "s_002", "image_path": str(img_p), "gt_findings": []}) + "\n",
                encoding="utf-8",
            )
            out_p = tmp / "backup_preds.jsonl"

            with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network blocked")):
                written = run_backup_on_manifest(model, thresholds, manifest_p, out_p, device="cpu")

            self.assertEqual(written, out_p)
            rows = [json.loads(line) for line in out_p.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 2)
            for row, expected_id in zip(rows, ["s_001", "s_002"]):
                self.assertEqual(set(row.keys()), {"study_id", "report"})
                self.assertEqual(row["study_id"], expected_id)
                self.assertNotIn("pred_status", row)
                self.assertNotIn("rulebook_compliant", row)
                self.assertIn("FINDINGS:", row["report"])

            with self.assertRaises(FileExistsError):
                run_backup_on_manifest(model, thresholds, manifest_p, out_p, device="cpu")

    def test_09_notice_removed_from_new_checkpoints_and_old_notice_checkpoints_still_load(self):
        model = _build_tiny_vision_core()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            new_ckpt = tmp / "new_ckpt.pt"
            save_vision_core(model, new_ckpt)
            _, new_meta = load_vision_core(new_ckpt)
            self.assertNotIn("notice", new_meta)

            # Simulate an older checkpoint saved with a "notice" field
            old_ckpt = tmp / "old_ckpt.pt"
            payload = torch.load(new_ckpt, map_location="cpu", weights_only=True)
            payload["notice"] = "Research and education only. Not a medical device, not a diagnosis."
            torch.save(payload, old_ckpt)
            loaded_old, old_meta = load_vision_core(old_ckpt)
            self.assertEqual(old_meta["notice"], payload["notice"])
            self.assertFalse(loaded_old.training)


if __name__ == "__main__":
    unittest.main(verbosity=2)
