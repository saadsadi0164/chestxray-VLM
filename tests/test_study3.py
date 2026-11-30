"""Study 3 (STUDY3_PREREG.md): deferred CheXpert U-Ones, fresh validation cohort, explicit val roles,
source-aware NIH twin exclusion, suppressed decision classes and the test-aligned calibration gate."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from execution import build_rulebook_dataset as brd
from execution import calibrate_vision_core as cvc
from execution import nih_test_twins as ntt
from execution.vision_data import split_val_by_patient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CHEX_COLS = ("Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
             "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
             "Support Devices")


def _chex_row(patient: int, **labels):
    row = {"Frontal/Lateral": 0, "No Finding": 0, "image": Image.new("L", (64, 64), 90),
           "Path": f"CheXpert/train/patient{patient:05d}/study1/view1_frontal.jpg"}
    for c in CHEX_COLS:
        row[c] = 0
    row.update(labels)
    return row


def _load_chex(rows, **kw):
    fake = types.ModuleType("datasets")

    class _DS(list):
        def skip(self, n):
            return _DS(self[n:])

    fake.load_dataset = lambda *a, **k: _DS(rows)
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"datasets": fake}):
        return brd.load_chexpert_hf(img_cache_dir=tmp, vision_cache=True, u_ones=("Atelectasis", "Edema"), **kw)


class TestDeferredUOnesAndCohorts(unittest.TestCase):
    def test_loader_defers_u_ones_and_tags_cohort(self):
        rows = [_chex_row(3, Atelectasis=1, Consolidation=1),          # U-One only (+ uncertain Consolidation)
                _chex_row(9000, Edema=1, Effusion_dummy=0, **{"Pleural Effusion": 3}),  # certain + U-One
                _chex_row(9001, **{"No Finding": 3})]                   # normal
        recs = _load_chex(rows, defer_u_ones=True, fresh_after_patient=8024)
        self.assertEqual(len(recs), 3)
        r0, r1, r2 = recs
        self.assertEqual(r0["findings"], [])
        self.assertEqual(r0["u_one_labels"], ["Atelectasis"])
        self.assertEqual(r0["uncertain_labels"], ["Consolidation"])
        self.assertEqual(r0["val_cohort"], "prior")
        self.assertEqual([f["label"] for f in r1["findings"]], ["Effusion"])
        self.assertEqual(r1["u_one_labels"], ["Edema"])
        self.assertEqual((r1["val_cohort"], r2["val_cohort"]), ("fresh", "fresh"))
        self.assertEqual((r2["findings"], r2["u_one_labels"]), ([], []))
        # Without deferral, the Study 2 behaviour is unchanged.
        old = _load_chex(rows)
        self.assertEqual([f["label"] for f in old[0]["findings"]], ["Atelectasis"])
        self.assertNotIn("u_one_labels", old[0])
        self.assertNotIn("val_cohort", old[0])

    def test_resolve_positive_in_train_masked_in_val(self):
        def rec(pid, findings, u, unc=()):
            return {"source": "CheXpert", "patient_id": pid, "group_id": pid, "image_path": f"/{pid}.png",
                    "findings": [{"label": f, "zone": "z"} for f in findings], "u_one_labels": list(u),
                    "uncertain_labels": list(unc)}
        train = [rec("a", [], ["Atelectasis"]), rec("b", ["Effusion"], ["Edema"])]
        val = [rec("c", [], ["Atelectasis"], ["Consolidation"]), rec("d", ["Effusion"], ["Edema"]),
               rec("e", [], [])]
        tr, va, st = brd.resolve_deferred_u_ones(train, val)
        self.assertEqual([sorted(f["label"] for f in r["findings"]) for r in tr], [["Atelectasis"], ["Edema", "Effusion"]])
        self.assertTrue(all("u_one_labels" not in r for r in tr + va))
        self.assertEqual([r["patient_id"] for r in va], ["d", "e"])  # U-One-only study dropped from validation
        self.assertEqual(va[0]["uncertain_labels"], ["Edema"])
        self.assertEqual([f["label"] for f in va[0]["findings"]], ["Effusion"])
        self.assertEqual(st, {"train_u_one_findings": 2, "val_u_one_masked": 2, "val_dropped_u_one_only": 1})

    def test_fresh_cohort_split_and_roles(self):
        recs = []
        for i in range(400):
            cohort = "fresh" if i >= 200 else "prior"
            recs.append({"source": "CheXpert", "patient_id": f"chexpert_patient{i:05d}",
                         "group_id": f"chexpert_patient{i:05d}", "image_path": f"/{i}.png", "findings": [],
                         "val_cohort": cohort})
        for i in range(100):
            recs.append({"source": "PadChest-GR-train", "patient_id": f"padchest_{i}", "group_id": f"pc_{i}",
                         "image_path": f"/p{i}.png", "findings": []})
        tr, va = brd.split_records_by_group(recs, val_ratio=0.10, seed=42,
                                            source_val_ratio={"chexpert-fresh": 0.15, "padchest": 0.25})
        fresh_val = [r for r in va if r.get("val_cohort") == "fresh"]
        prior_val = [r for r in va if r.get("val_cohort") == "prior"]
        self.assertEqual((len(fresh_val), len(prior_val)), (30, 20))
        self.assertEqual(sum(1 for r in va if "padchest" in r["patient_id"]), 25)
        roles = brd.assign_val_roles(va)
        self.assertEqual(roles, {"calib": 30, "select": 20, "hash": 25})
        sel, cal = split_val_by_patient(va)
        self.assertTrue(all(r.get("val_cohort") != "fresh" for r in sel))
        self.assertTrue(all(r.get("val_cohort") != "prior" for r in cal))
        self.assertEqual(sum(1 for r in cal if r.get("val_cohort") == "fresh"), 30)

    def test_val_role_survives_sample_emission(self):
        rec = {"source": "CheXpert", "patient_id": "chexpert_patient09000", "group_id": "chexpert_patient09000",
               "image_path": "/x.png", "findings": [{"label": "Effusion", "zone": "left lower lung zone"}],
               "uncertain_labels": [], "val_role": "calib", "val_cohort": "fresh"}
        out = brd.format_vlm_chat_sample(rec, mode="pure", rng=random.Random(0), format_version="v3")
        self.assertEqual(out["val_role"], "calib")

    def test_split_val_by_patient_role_errors(self):
        a = {"patient_id": "p1", "val_role": "calib"}
        with self.assertRaises(ValueError):
            split_val_by_patient([a, {"patient_id": "p1", "val_role": "select"}])
        with self.assertRaises(ValueError):
            split_val_by_patient([{"patient_id": "p2", "val_role": "test"}])


class TestSourceAwareTwins(unittest.TestCase):
    def test_threshold_parsing(self):
        self.assertEqual(ntt.parse_source_thresholds(["chexpert=none", "ChestX-Det=2", "siim=6"]),
                         {"chexpert": None, "chestx-det": 2, "siim": 6})
        for bad in (["siim=3"], ["siim"], ["mars=2"], ["siim=-2"]):
            with self.assertRaises(ValueError):
                ntt.parse_source_thresholds(bad)

    def test_cross_hospital_match_reported_not_excluded(self):
        from test_study2_robustness import _locked, _nih_tree
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [("00000007_000.png", "7", 1001), ("00000008_000.png", "8", 1002)]
            _nih_tree(root / "nih", entries, {e[0] for e in entries})
            man, imgs, held = _locked(root / "locked", [1001, 1002])
            rows = [json.loads(x) for x in man.read_text().splitlines()]
            rows[0]["source"] = "CheXpert-val"  # impossible twin: different hospital
            man.write_text("".join(json.dumps(r) + "\n" for r in rows))
            rep = ntt.find_nih_test_twins(root / "nih", man, imgs, workers=1,
                                          source_thresholds={"chexpert": None, "siim": 6})
            self.assertEqual(rep["matched_nih_patients"], ["nih_7", "nih_8"])
            self.assertEqual(rep["excluded_nih_patients"], ["nih_8"])
            self.assertEqual(rep["excluding_test_studies_by_source"], {"SIIM-Pneumothorax-test": 1})
            with self.assertRaises(ValueError):
                ntt.find_nih_test_twins(root / "nih", man, imgs, workers=1, phash_threshold=5)
            with self.assertRaises(ValueError):
                ntt.find_nih_test_twins(root / "nih", man, imgs, workers=1, source_thresholds={"siim": 8})


def _study(i, src, gt):
    return {"study_id": f"s{i}", "patient_key": f"{src}_{i}", "patient_id": f"{src}_{i}", "source": src,
            "gt_findings": list(gt), "gt_is_normal": not gt, "gt_zones": [], "image_path": "x"}


class TestTestAlignedGate(unittest.TestCase):
    def test_suppression_rule_never_touches_deciding_findings(self):
        studies = [_study(i, "CheXpert", ["Hernia"] if i < 3 else []) for i in range(20)]
        sup = cvc.choose_suppressed_classes(studies, 10)
        self.assertIn("Hernia", sup)
        self.assertFalse(set(sup) & set(cvc.DECIDING_FINDINGS))
        thr = cvc.apply_suppression({c: 0.5 for c in cvc.FINDING_CLASSES}, sup)
        self.assertIsNone(thr["Hernia"])
        probs = np.full((1, len(cvc.FINDING_CLASSES)), 0.99)
        scored, _, _ = cvc.score_studies_with_thresholds([_study(0, "CheXpert", [])], probs, thr)
        self.assertNotIn("Hernia", scored[0]["pred_findings"])
        self.assertIn("Effusion", scored[0]["pred_findings"])

    def test_metrics_are_weighted_to_the_test_mix(self):
        studies, recs = [], []
        # CheXpert normals: FA 0.5; PadChest normals: FA 0.0
        for i in range(100):
            studies.append(_study(i, "CheXpert", [])); recs.append({"false_alarm": i < 50, "pred_findings": []})
        for i in range(100, 150):
            studies.append(_study(i, "PadChest-GR", [])); recs.append({"false_alarm": False, "pred_findings": []})
        # Abnormal: CheXpert NB 0.1 (all findings), PadChest NB 0.0, SIIM NB 0.5
        for j, f in enumerate(cvc.DECIDING_FINDINGS * 10):
            missed = j % 10 == 0
            studies.append(_study(200 + j, "CheXpert", [f]))
            recs.append({"false_alarm": False, "pred_findings": [] if missed else [f]})
        for j in range(10):
            studies.append(_study(400 + j, "PadChest-GR", ["Effusion"]))
            recs.append({"false_alarm": False, "pred_findings": ["Effusion"]})
            studies.append(_study(500 + j, "SIIM", ["Pneumothorax"]))
            recs.append({"false_alarm": False, "pred_findings": [] if j < 5 else ["Pneumothorax"]})
        ta = cvc.test_aligned_metrics(recs, studies)
        self.assertAlmostEqual(ta["false_alarm_test_mix"], 26 / 63 * 0.5 + 37 / 63 * 0.0)
        self.assertAlmostEqual(ta["normal_bias_test_mix"], 67 / 112 * 0.1 + 9 / 112 * 0.0 + 36 / 112 * 0.5)
        self.assertEqual(ta["data_problems"], [])
        self.assertIsNotNone(ta["macro_sensitivity_10"])
        reasons = cvc._test_aligned_reasons(ta)
        self.assertTrue(any("false alarm" in r for r in reasons))
        # Too few CheXpert normals -> data problem, gate cannot pass
        ta2 = cvc.test_aligned_metrics(recs[50:], studies[50:])
        self.assertTrue(any("CheXpert has 50" in p for p in ta2["data_problems"]))

    def test_crossfit_with_test_aligned_rule_passes_a_good_model_and_ignores_per_source(self):
        rng = np.random.default_rng(0)
        studies, rows = [], []
        k = 0
        def add(src, gt):
            nonlocal k
            studies.append(_study(k, src, gt)); k += 1
            p = rng.uniform(0.01, 0.05, len(cvc.FINDING_CLASSES))
            for f in gt:
                p[cvc.FINDING_CLASSES.index(f)] = 0.95
            rows.append(p)
        for _ in range(240):
            add("CheXpert", [])
        for _ in range(130):
            add("PadChest-GR", [])
        for f in cvc.DECIDING_FINDINGS:
            for _ in range(12):
                add("CheXpert", [f])
        for _ in range(15):
            add("PadChest-GR", ["Effusion"])
            add("SIIM", ["Pneumothorax"])
        P = np.vstack(rows)
        res = cvc.select_operating_point_crossfit(studies, P, n_resamples=50, gate_rule="test_aligned_v1",
                                                  per_source_fa_sources=("CheXpert",),
                                                  suppressed_classes=("Hernia",))
        self.assertTrue(res["feasible"], msg=res.get("reason"))
        self.assertIsNone(res["chosen_thresholds"]["Hernia"])
        e = res["chosen_entry"]
        self.assertGreaterEqual(e["test_aligned"]["macro_sensitivity_10"], cvc.TA_MIN_MACRO10)
        # Under the Amendment 01 rule, the same data still works with the original selection.
        res_a01 = cvc.select_operating_point_crossfit(studies, P, n_resamples=50)
        self.assertEqual(res_a01["gate_rule"], "amendment01")
        with self.assertRaises(ValueError):
            cvc.select_operating_point_crossfit(studies, P, gate_rule="lenient")


class TestStudy3TestRule(unittest.TestCase):
    def test_study3_prereg_accepted_for_the_deciding_subset(self):
        from test_run_backup_test import _build_fake_locked_setup
        from execution.run_backup_test import run_backup_test
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_locked_setup(root)
            ids = ["st_001", "st_003", "st_004"]
            ids_file = root / "ids.json"
            ids_file.write_text(json.dumps({"exclude_sources": ["ChestX-Det"], "count": 3, "study_ids": ids,
                                            "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}))
            prereg = root / "STUDY3_PREREG.md"
            prereg.write_text("# Study 3\n")
            common = [d["calib_dir"], d["train_dir"], d["reports_dir"], d["hash_file_path"]]
            with self.assertRaises(ValueError):
                run_backup_test(*common, prereg, d["v31_path"], root / "bad", device="cpu")
            out = root / "out"
            run_backup_test(*common, prereg, d["v31_path"], out, device="cpu",
                            deciding_exclude_sources=("ChestX-Det",), deciding_ids_file=ids_file)
            dec = json.loads((out / "decision.json").read_text())
            self.assertEqual(dec["decision_rule"], "STUDY3_PREREG.md")
            self.assertEqual(dec["deciding_set"]["studies"], 3)


if __name__ == "__main__":
    unittest.main()
