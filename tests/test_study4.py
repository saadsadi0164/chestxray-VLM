"""Study 4 rules (directives/STUDY4_PREREG.md): Rule 1 report parents, Rule 2 ECM parent label, recalibration."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from execution import two_stage as ts
from execution.build_rulebook_dataset import apply_parent_ecm
from execution.calibrate_vision_core import DECIDING_FINDINGS, FINDING_CLASSES
from execution.report_parents import add_report_parents
from execution.vision_inference import _validate_any_thresholds, select_reported_classes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _rec(findings, unc=()):
    return {"findings": [{"label": f, "zone": None} for f in findings], "uncertain_labels": list(unc)}


class TestRule2ParentLabel(unittest.TestCase):
    def test_parent_label_added_uncertain_kept_uncertain(self):
        recs = [_rec(["Cardiomegaly"]), _rec([], ["Cardiomegaly"]), _rec(["Cardiomegaly", "Enlarged Cardiomediastinum"]),
                _rec(["Cardiomegaly"], ["Enlarged Cardiomediastinum"]), _rec(["Edema"])]
        stats = apply_parent_ecm(recs)
        labels = [{f["label"] for f in r["findings"]} for r in recs]
        self.assertEqual(labels[0], {"Cardiomegaly", "Enlarged Cardiomediastinum"})
        self.assertEqual(labels[1], set())  # uncertain child never makes a positive parent
        self.assertEqual(recs[1]["uncertain_labels"], ["Cardiomegaly", "Enlarged Cardiomediastinum"])
        self.assertEqual(labels[2], {"Cardiomegaly", "Enlarged Cardiomediastinum"})
        self.assertEqual(recs[3]["uncertain_labels"], [])  # now certain positive
        self.assertEqual(labels[4], {"Edema"})
        self.assertEqual(stats, {"parent_added": 2, "parent_uncertain_added": 1})
        # Normal studies stay normal: the rule never creates findings from nothing.
        normal = [_rec([])]
        apply_parent_ecm(normal)
        self.assertEqual(normal[0]["findings"], [])


class TestRule1ReportParents(unittest.TestCase):
    def test_parents_added_only_to_reported_children(self):
        self.assertEqual(add_report_parents(["Cardiomegaly"]), ["Cardiomegaly", "Enlarged Cardiomediastinum"])
        self.assertEqual(add_report_parents(["Atelectasis", "Effusion"]), ["Atelectasis", "Effusion", "Lung Opacity"])
        self.assertEqual(add_report_parents([]), [])
        self.assertEqual(add_report_parents(["Effusion"]), ["Effusion"])
        gate = {c: 0.5 for c in FINDING_CLASSES}
        gate["Lung Opacity"] = None  # suppressed parent is never listed
        self.assertEqual(add_report_parents(["Edema"], gate), ["Edema"])

    def test_inference_and_calibration_apply_the_same_rule(self):
        gate = {c: 0.9 for c in FINDING_CLASSES}
        finding = {c: 0.5 for c in FINDING_CLASSES}
        p = {c: 0.1 for c in FINDING_CLASSES}
        p["Cardiomegaly"] = 0.95
        flat = [p[c] for c in FINDING_CLASSES]
        for rule, expect in (("two_stage_f1_v1", ["Cardiomegaly"]),
                             ("two_stage_f1_parent_v1", ["Cardiomegaly", "Enlarged Cardiomediastinum"])):
            thr = _validate_any_thresholds({"rule": rule, "gate": gate, "finding": finding})
            self.assertEqual(select_reported_classes(p, thr), expect)
            self.assertEqual(ts.two_stage_labels(flat, gate, finding, parents=rule.endswith("parent_v1")), expect)
        p["Cardiomegaly"] = 0.6  # gate not crossed: still normal, no parents
        thr = _validate_any_thresholds({"rule": "two_stage_f1_parent_v1", "gate": gate, "finding": finding})
        self.assertEqual(select_reported_classes(p, thr), [])
        with self.assertRaises(ValueError):
            _validate_any_thresholds({"rule": "two_stage_f1_parent_v2", "gate": gate, "finding": finding})


class TestCrossfitWithParents(unittest.TestCase):
    def test_parents_raise_ecm_sensitivity_and_leave_false_alarm_unchanged(self):
        rng = np.random.default_rng(0)
        studies, rows, k = [], [], 0

        def add(src, gt, strong=()):
            nonlocal k
            studies.append({"study_id": f"s{k}", "patient_key": f"{src}_{k}", "patient_id": f"{src}_{k}", "source": src,
                            "image_path": "x", "gt_findings": list(gt),
                            "gt_is_normal": not gt, "gt_zones": []})
            k += 1
            p = rng.uniform(0.01, 0.05, len(FINDING_CLASSES))
            for f in strong:
                p[FINDING_CLASSES.index(f)] = 0.95
            rows.append(p)
        for _ in range(240):
            add("CheXpert", [])
        for _ in range(130):
            add("PadChest-GR", [])
        for f in DECIDING_FINDINGS:
            for _ in range(14):
                add("CheXpert", [f], strong=[f])
        for _ in range(30):  # test convention: enlarged heart labelled as both; the model only sees the heart
            add("CheXpert", ["Cardiomegaly", "Enlarged Cardiomediastinum"], strong=["Cardiomegaly"])
        for _ in range(15):
            add("PadChest-GR", ["Effusion"], strong=["Effusion"])
            add("SIIM", ["Pneumothorax"], strong=["Pneumothorax"])
        P = np.vstack(rows)
        base = ts.select_two_stage_crossfit(studies, P, t_grid=[3.0])
        par = ts.select_two_stage_crossfit(studies, P, t_grid=[3.0], report_rule="two_stage_f1_parent_v1")
        self.assertEqual(par["report_rule"], "two_stage_f1_parent_v1")
        b, q = base["grid"][0]["test_aligned"], par["grid"][0]["test_aligned"]
        self.assertGreater(q["macro_sensitivity_10"], b["macro_sensitivity_10"])
        self.assertEqual(q["false_alarm_test_mix"], b["false_alarm_test_mix"])
        self.assertEqual(q["normal_bias_test_mix"], b["normal_bias_test_mix"])
        with self.assertRaises(ValueError):
            ts.select_two_stage_crossfit(studies, P, t_grid=[3.0], report_rule="list_everything")


class TestRecalibrationRule(unittest.TestCase):
    def test_cli_writes_parent_rule(self):
        from unittest.mock import patch
        import execution.calibrate_vision_core as cvc
        import execution.recalibrate_two_stage as rts
        from execution.vision_inference import load_thresholds
        from test_calibrate_vision_core import _build_fake_trainer_dir
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            calib = root / "vision_calib"
            cvc.run_calibration(d["train_dir"], calib, seed=42, device="cpu", gate_rule="test_aligned_v1",
                                suppress_min_positives=10)
            # The Kaggle cleanup stage deletes the image cache; re-calibration must work without it.
            for line in (Path(d["train_dir"]) / "val_calib.jsonl").read_text().splitlines():
                Path(json.loads(line)["image_path"]).unlink(missing_ok=True)
            loose = dict(TA_MIN_MACRO10=0.0, TA_MAX_FALSE_ALARM=1.0, TA_MAX_NORMAL_BIAS=1.0,
                         TA_MIN_FINDING_SUPPORT=0, TA_MIN_NORMALS={}, TA_MIN_ABNORMALS={},
                         TEST_NORMAL_MIX={"__any__": 1}, TEST_ABNORMAL_MIX={"__any__": 1})
            patches = [patch.object(cvc, k, v) for k, v in loose.items()]
            patches.append(patch.object(cvc, "canonical_source", lambda s: "__any__"))
            for p in patches:
                p.start()
            try:
                out = root / "vision_calib_2s"
                rc = rts.main(["--train-output-dir", str(d["train_dir"]), "--calib-dir", str(calib),
                               "--out-dir", str(out), "--report-rule", "two_stage_f1_parent_v1"])
            finally:
                for p in patches:
                    p.stop()
            self.assertEqual(rc, 0)
            self.assertEqual(load_thresholds(out / "thresholds.json")["rule"], "two_stage_f1_parent_v1")
            g = json.loads((out / "go_no_go_calibrated.json").read_text())
            self.assertEqual((g["report_rule"], g["amendment"]), ("two_stage_f1_parent_v1", "STUDY4_PREREG.md"))
            with self.assertRaises(rts.RecalibrationError):
                rts.run_recalibration(d["train_dir"], calib, root / "x", report_rule="nope")


if __name__ == "__main__":
    unittest.main()


class TestFindingConfidence(unittest.TestCase):
    def test_confidence_tiers_and_precision_report(self):
        from execution.backup_app import confidence_tier
        self.assertEqual(confidence_tier(0.9, 0.8, 0.3), "high")
        self.assertEqual(confidence_tier(0.5, 0.8, 0.3), "moderate")
        self.assertEqual(confidence_tier(0.1, 0.8, 0.3), "implied")
        studies = [{"gt_is_normal": False, "gt_findings": ["Edema"]}, {"gt_is_normal": True, "gt_findings": []}]
        scored = [{"pred_findings": ["Edema", "Pneumonia"]}, {"pred_findings": ["Edema"]}]
        st = ts._listing_stats(scored, studies)
        self.assertEqual(st["precision_per_finding"]["Edema"], 1.0)
        self.assertEqual(st["precision_per_finding"]["Pneumonia"], 0.0)
        self.assertEqual(st["precision_listed_deciding_findings"], 0.5)


class TestAppNonDiagnostic(unittest.TestCase):
    def test_blank_or_broken_uploads_are_refused(self):
        from PIL import Image as _Image
        from execution.backup_app import non_diagnostic_reason
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _Image.fromarray(np.full((64, 64), 128, np.uint8)).save(d / "blank.png")
            (d / "broken.png").write_bytes(b"x")
            a16 = np.random.default_rng(1).integers(2000, 60000, (64, 64)).astype(np.uint16)
            _Image.fromarray(a16).save(d / "xray16.png")
            self.assertEqual(non_diagnostic_reason(str(d / "blank.png")), "blank_low_std")
            self.assertEqual(non_diagnostic_reason(d / "broken.png"), "unreadable")
            self.assertIsNone(non_diagnostic_reason(str(d / "xray16.png")))


class TestAppSafetySections(unittest.TestCase):
    """MedGemma review items C11/C15/C16/V7: display-only additions around an unchanged template report."""

    def test_critical_certainty_and_normal_guard(self):
        from execution.backup_app import PRELIMINARY_NOTE, safety_sections
        top, bottom = safety_sections(["Pneumothorax", "Effusion"], {"Pneumothorax": "high", "Effusion": "moderate"},
                                      ["Hernia"])
        self.assertEqual(len(top), 1)
        self.assertTrue(top[0].startswith("CRITICAL: possible pneumothorax"))
        self.assertIn("Pneumothorax: possible, above the strict threshold", bottom[0])
        self.assertIn("Effusion: possible, above the listing threshold", bottom[0])
        self.assertTrue(any("Hernia" in x for x in bottom))
        self.assertEqual(bottom[-1], PRELIMINARY_NOTE)
        top, bottom = safety_sections([], {}, [])
        self.assertEqual(top, [])
        self.assertIn("within the limitations", bottom[0])
        self.assertIn("does not exclude disease", bottom[0])
        self.assertTrue(any("does not rule out pneumothorax" in x for x in bottom))

    def test_scored_report_text_is_unchanged(self):
        from unittest import mock
        from execution import backup_app
        rep = backup_app.BackupVisionReporter.__new__(backup_app.BackupVisionReporter)
        rep.model, rep.device, rep.validated, rep.research_point, rep.research_macro = None, "cpu", False, False, None
        rep.reliability = {}
        rep.thresholds = {"rule": "two_stage_f1_parent_v1", "gate": {"Pneumothorax": 0.8, "Hernia": None},
                          "finding": {"Pneumothorax": 0.3, "Hernia": None}}
        res = {"findings": [{"label": "Pneumothorax", "zone": "right upper zone"}],
               "probabilities": {"Pneumothorax": 0.9, "Hernia": 0.1}, "report": "FINDINGS: x\nIMPRESSION: y"}
        with mock.patch.object(backup_app, "detect_findings", return_value=res), \
             mock.patch.object(backup_app, "non_diagnostic_reason", return_value=None):
            text, rows = rep.analyze("img.png")
        self.assertIn("\nFINDINGS: x\nIMPRESSION: y\n", text)
        self.assertTrue(text.startswith("[NOT VALIDATED"))
        self.assertIn("CRITICAL: possible pneumothorax", text)
        self.assertIn("Not assessed by this model (too few validation examples): Hernia.", text)
        self.assertEqual(len(rows), 2)


class TestAppReviewFixes(unittest.TestCase):
    def test_listed_parent_is_not_also_not_assessed_and_research_header(self):
        from unittest import mock
        from execution import backup_app
        rep = backup_app.BackupVisionReporter.__new__(backup_app.BackupVisionReporter)
        rep.model, rep.device, rep.validated, rep.research_point, rep.research_macro = None, "cpu", False, True, 0.6339
        rep.reliability = {}
        rep.thresholds = {"rule": "two_stage_f1_parent_v1", "gate": {"Cardiomegaly": 0.5, "Enlarged Cardiomediastinum": None},
                          "finding": {"Cardiomegaly": 0.3, "Enlarged Cardiomediastinum": None}}
        res = {"findings": [{"label": "Cardiomegaly", "zone": "z"}, {"label": "Enlarged Cardiomediastinum", "zone": "z"}],
               "probabilities": {"Cardiomegaly": 0.9, "Enlarged Cardiomediastinum": 0.2}, "report": "R"}
        with mock.patch.object(backup_app, "detect_findings", return_value=res), \
             mock.patch.object(backup_app, "non_diagnostic_reason", return_value=None):
            text, _ = rep.analyze("img.png")
        self.assertIn("Enlarged Cardiomediastinum: possible, implied by a related finding", text)
        self.assertNotIn("Not assessed", text)
        self.assertIn("(0.63 vs 0.67 over 10 findings)", text)


class TestHeatmapAndUiParts(unittest.TestCase):
    def test_overlay_peak_lands_on_marked_spot_in_non_square_image(self):
        import tempfile
        import numpy as np
        from PIL import Image
        from execution.backup_app import heatmap_overlay
        from execution.vision_core import get_letterbox_meta, letterbox_crop_box, preprocess_to_rgb_image
        with tempfile.TemporaryDirectory() as tmp:
            p = f"{tmp}/x.png"
            Image.fromarray(np.full((560, 420), 120, np.uint8)).save(p)
            rgb, m = preprocess_to_rgb_image(p), get_letterbox_meta(p)
            S = rgb.size[0]
            t, b, l, r = letterbox_crop_box(m["width"], m["height"], S)
            px, py = (l + 0.7 * (r - l)) / S * 37, (t + 0.3 * (b - t)) / S * 37
            yy, xx = np.mgrid[0:37, 0:37]
            ov = np.asarray(heatmap_overlay(rgb, -3 + 6 * np.exp(-((xx + .5 - px) ** 2 + (yy + .5 - py) ** 2) / 4.5),
                                            (m["width"], m["height"])), dtype=float)
            self.assertEqual(ov.shape[:2], (b - t, r - l))
            red = ov[..., 0] - ov[..., 2]
            y, x = np.unravel_index(np.argmax(red), red.shape)
            self.assertAlmostEqual(x / ov.shape[1], 0.7, delta=0.05)
            self.assertAlmostEqual(y / ov.shape[0], 0.3, delta=0.05)

    def test_low_reliability_split_and_zone_wording(self):
        from unittest import mock
        import numpy as np
        from execution import backup_app
        rep = backup_app.BackupVisionReporter.__new__(backup_app.BackupVisionReporter)
        rep.model, rep.device, rep.validated, rep.research_point, rep.research_macro = None, "cpu", False, True, 0.63
        rep.thresholds = {"rule": "two_stage_f1_parent_v1", "gate": {"Pneumonia": 0.3, "Support Devices": 0.5},
                          "finding": {"Pneumonia": 0.4, "Support Devices": 0.5}}
        rep.reliability = {"per_finding": {"Pneumonia": {"sensitivity": 0.17, "precision": 0.11},
                                           "Support Devices": {"sensitivity": 0.91, "precision": 0.79}}}
        res = {"findings": [{"label": "Pneumonia", "zone": "left lower zone"},
                            {"label": "Support Devices", "zone": "mid lung"}],
               "probabilities": {"Pneumonia": 0.47, "Support Devices": 0.78}, "report": "R"}
        with mock.patch.object(backup_app, "detect_findings", return_value=res), \
             mock.patch.object(backup_app, "non_diagnostic_reason", return_value=None):
            full = rep.analyze_full("img.png")
        self.assertEqual([i["label"] for i in full["findings"]], ["Support Devices"])
        self.assertEqual(full["findings"][0]["zone"], "device position not assessed")
        self.assertEqual([i["label"] for i in full["low_reliability"]], ["Pneumonia"])
        self.assertEqual(full["overlays"], [])
        self.assertIn("\nR\n", full["text"])


class TestEvidenceOutline(unittest.TestCase):
    """Outline = fewest patches carrying half the LSE spatial score; none when evidence is spread or scattered."""

    def _maps(self):
        import numpy as np
        yy, xx = np.mgrid[0:37, 0:37]
        rng = np.random.default_rng(1)
        blob = lambda x, y, a, s: a * np.exp(-((xx + .5 - x) ** 2 + (yy + .5 - y) ** 2) / (2 * s * s))  # noqa: E731
        return {"focal": -2 + blob(25, 11, 5, 1.5) + rng.normal(0, .3, (37, 37)),
                "bilateral": -2 + blob(12, 20, 4, 2) + blob(25, 20, 4, 2) + rng.normal(0, .3, (37, 37)),
                "flat": rng.normal(0, .3, (37, 37))}

    def test_region_rules(self):
        from execution.backup_app import SPREAD_FRACTION, evidence_region
        m = self._maps()
        _, reg, frac = evidence_region(m["focal"])
        self.assertLessEqual(frac, SPREAD_FRACTION)
        self.assertTrue(reg[11, 25])
        _, reg, frac = evidence_region(m["bilateral"])
        self.assertLessEqual(frac, SPREAD_FRACTION)
        self.assertTrue(reg[20, 12] and reg[20, 25])  # both sides kept
        self.assertGreater(evidence_region(m["flat"])[2], SPREAD_FRACTION)

    def test_outline_none_when_spread_and_padding_excluded(self):
        import numpy as np
        from PIL import Image
        from execution.backup_app import evidence_outline
        rgb = Image.new("RGB", (518, 518), (90, 90, 90))
        m = self._maps()
        base, ov, spread = evidence_outline(rgb, m["flat"], (384, 512))
        self.assertIsNone(ov)
        self.assertTrue(spread)
        big = np.full((37, 37), -5.0)
        big[:, :3] = 8.0  # all evidence in the left padding columns
        _, ov, spread = evidence_outline(rgb, big + np.random.default_rng(0).normal(0, .01, (37, 37)), (384, 512))
        if ov is not None:  # must not draw in padding; the crop removes padding columns
            self.assertEqual(ov.size, base.size)
        _, ov, spread = evidence_outline(rgb, m["focal"], (384, 512))
        self.assertIsNotNone(ov)
        self.assertFalse(spread)


class TestEvidenceOutlineReviewFixes(unittest.TestCase):
    def test_many_equal_peaks_is_spread_and_single_patch_focus_is_drawn(self):
        import numpy as np
        from PIL import Image
        from execution.backup_app import evidence_outline, evidence_region
        m = np.full((37, 37), -4.0)
        for y in range(4, 37, 9):
            for x in range(4, 37, 9):
                m[y, x] = 3.0
        self.assertEqual(evidence_region(m)[2], 1.0)
        rgb = Image.new("RGB", (518, 518), (90, 90, 90))
        one = np.full((37, 37), -4.0)
        one[18, 18] = 9.0
        base, ov, spread = evidence_outline(rgb, one, (512, 512))
        self.assertFalse(spread)
        self.assertGreater(int((np.asarray(ov) != np.asarray(base)).any(axis=-1).sum()), 0)

    def test_in_ten_never_says_ten_in_ten(self):
        import app_backup
        self.assertEqual(app_backup.in_ten(0.96), "about 9 in 10")
        self.assertIsNone(app_backup.in_ten(None))
