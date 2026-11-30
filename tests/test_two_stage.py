"""Study 3 Amendment A: two-stage reporting (gate, then F1-optimal per-finding listing thresholds)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from execution import two_stage as ts
from execution.calibrate_vision_core import FINDING_CLASSES
from execution.vision_inference import _validate_any_thresholds, load_thresholds, select_reported_classes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _study(i, src, gt):
    return {"study_id": f"s{i}", "patient_key": f"{src}_{i}", "patient_id": f"{src}_{i}", "source": src,
            "gt_findings": list(gt), "gt_is_normal": not gt, "gt_zones": [], "image_path": "x"}


def _flat(v):
    return {c: v for c in FINDING_CLASSES}


class TestReportedClasses(unittest.TestCase):
    def test_gate_then_listing(self):
        gate, finding = _flat(0.9), _flat(0.5)
        thr = {"rule": "two_stage_f1_v1", "gate": gate, "finding": finding}
        p = {c: 0.1 for c in FINDING_CLASSES}
        self.assertEqual(select_reported_classes(p, thr), [])  # nothing crosses the gate -> normal
        p["Effusion"] = 0.6  # above listing threshold but study not abnormal -> still normal
        self.assertEqual(select_reported_classes(p, thr), [])
        p["Edema"] = 0.95  # gate crossed -> list everything above listing thresholds
        self.assertEqual(sorted(select_reported_classes(p, thr)), ["Edema", "Effusion"])
        # listing thresholds above the gate: falls back to the classes that crossed the gate
        thr2 = {"rule": "two_stage_f1_v1", "gate": gate, "finding": _flat(0.99)}
        self.assertEqual(select_reported_classes(p, thr2), ["Edema"])
        self.assertEqual(sorted(select_reported_classes(p, _flat(0.5))), ["Edema", "Effusion"])  # flat rule

    def test_strict_validation(self):
        good = {"rule": "two_stage_f1_v1", "gate": _flat(0.5), "finding": _flat(0.4)}
        self.assertEqual(_validate_any_thresholds(good)["rule"], "two_stage_f1_v1")
        bad_rule = dict(good, rule="list_everything")
        extra = dict(good, extra=1)
        one_null = {"rule": "two_stage_f1_v1", "gate": dict(_flat(0.5), Hernia=None), "finding": _flat(0.4)}
        out_of_range = {"rule": "two_stage_f1_v1", "gate": _flat(0.5), "finding": _flat(1.5)}
        for bad in (bad_rule, extra, one_null, out_of_range):
            with self.assertRaises(ValueError):
                _validate_any_thresholds(bad)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps(good))
            self.assertEqual(load_thresholds(p)["gate"]["Edema"], 0.5)


class TestFitAndSelect(unittest.TestCase):
    def _data(self, seed=0):
        rng = np.random.default_rng(seed)
        studies, rows, k = [], [], 0

        def add(src, gt, strength=0.95):
            nonlocal k
            studies.append(_study(k, src, gt)); k += 1
            p = rng.uniform(0.01, 0.05, len(FINDING_CLASSES))
            for f in gt:
                p[FINDING_CLASSES.index(f)] = strength
            rows.append(p)
        for _ in range(240):
            add("CheXpert", [])
        for _ in range(130):
            add("PadChest-GR", [])
        from execution.calibrate_vision_core import DECIDING_FINDINGS
        for f in DECIDING_FINDINGS:
            for i in range(14):
                # a strong co-finding opens the gate; the deciding finding itself is only moderately scored
                add("CheXpert", [f, "Effusion"] if f != "Effusion" else [f], strength=0.95)
                rows[-1][FINDING_CLASSES.index(f)] = 0.06 + 0.002 * i
        for _ in range(15):
            add("PadChest-GR", ["Effusion"])
            add("SIIM", ["Pneumothorax"])
        return studies, np.vstack(rows)

    def test_listing_thresholds_are_f1_optimal_and_never_null_mismatched(self):
        studies, P = self._data()
        ref = P[[s["gt_is_normal"] for s in studies]]
        from execution.calibrate_vision_core import apply_suppression, compute_max_z_thresholds
        gate = apply_suppression(compute_max_z_thresholds(ref, 3.0), ["Hernia"])
        fin = ts.fit_finding_thresholds(studies, P, ref, gate)
        self.assertIsNone(fin["Hernia"])
        self.assertTrue(all((gate[c] is None) == (fin[c] is None) for c in FINDING_CLASSES))
        # Moderately scored findings (0.06-0.086) are listed: threshold below them, unlike the gate.
        self.assertLess(fin["Atelectasis"], 0.06)
        self.assertGreater(gate["Atelectasis"], 0.09)
        # Classes with < 5 flagged positives keep the gate threshold.
        self.assertEqual(fin["Mass"], gate["Mass"])

    def test_crossfit_selection_and_scoring_path(self):
        studies, P = self._data()
        res = ts.select_two_stage_crossfit(studies, P, suppressed=["Hernia"], t_grid=[2.5, 3.0, 3.5])
        self.assertEqual(res["report_rule"], "two_stage_f1_v1")
        self.assertTrue(res["feasible"], msg=[e["infeasibility_reasons"] for e in res["grid"]])
        e = res["chosen_entry"]
        self.assertGreaterEqual(e["test_aligned"]["macro_sensitivity_10"], 0.67)
        self.assertIsNotNone(e["listing"]["precision_listed_deciding_findings"])
        self.assertIsNone(res["gate_thresholds"]["Hernia"])
        # same data, single-threshold reports miss the moderately scored findings
        from execution.calibrate_vision_core import apply_suppression, compute_max_z_thresholds, \
            score_studies_with_thresholds, test_aligned_metrics
        ref = P[[s["gt_is_normal"] for s in studies]]
        thr = apply_suppression(compute_max_z_thresholds(ref, res["chosen_t"]), ["Hernia"])
        single, _, _ = score_studies_with_thresholds(studies, P, thr)
        self.assertLess(test_aligned_metrics(single, studies)["macro_sensitivity_10"],
                        e["test_aligned"]["macro_sensitivity_10"])

    def test_infeasible_reports_no_thresholds(self):
        studies, P = self._data()
        res = ts.select_two_stage_crossfit(studies[:300], P[:300], t_grid=[3.0])  # normals only
        self.assertFalse(res["feasible"])
        self.assertIsNone(res["gate_thresholds"])


class TestRecalibrationCli(unittest.TestCase):
    def test_end_to_end_folder_is_accepted_by_the_test_stage(self):
        from unittest.mock import patch
        import execution.calibrate_vision_core as cvc
        import execution.recalibrate_two_stage as rts
        from test_calibrate_vision_core import _build_fake_trainer_dir
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d = _build_fake_trainer_dir(root, val_select_auroc=0.92, make_separable=True)
            calib = root / "vision_calib"
            cvc.run_calibration(d["train_dir"], calib, seed=42, device="cpu", gate_rule="test_aligned_v1",
                                suppress_min_positives=10)
            out = root / "vision_calib_2s"
            loose = dict(TA_MIN_MACRO10=0.0, TA_MAX_FALSE_ALARM=1.0, TA_MAX_NORMAL_BIAS=1.0,
                         TA_MIN_FINDING_SUPPORT=0, TA_MIN_NORMALS={}, TA_MIN_ABNORMALS={},
                         TEST_NORMAL_MIX={"__any__": 1}, TEST_ABNORMAL_MIX={"__any__": 1})
            patches = [patch.object(cvc, k, v) for k, v in loose.items()]
            patches.append(patch.object(cvc, "canonical_source", lambda s: "__any__"))
            for p in patches:
                p.start()
            try:
                res = rts.run_recalibration(d["train_dir"], calib, out, suppress_min_positives=10, t_grid=[1.0, 2.0])
            finally:
                for p in patches:
                    p.stop()
            g = res["go_no_go_calibrated"]
            self.assertEqual(g["overall"], "PASS_VALIDATION")
            self.assertEqual(g["report_rule"], "two_stage_f1_v1")
            thr = load_thresholds(out / "thresholds.json")
            self.assertEqual(thr["rule"], "two_stage_f1_v1")
            # The hashes the test stage checks are consistent.
            from execution.vision_data import sha256_file
            rep = json.loads((out / "calibration_report.json").read_text())
            self.assertEqual(rep["hashes"]["thresholds_json_sha256"], sha256_file(out / "thresholds.json").lower())
            self.assertEqual(g["hashes"]["thresholds_json_sha256"], rep["hashes"]["thresholds_json_sha256"])
            self.assertEqual(g["hashes"]["vision_core_pt_sha256"],
                             sha256_file(Path(d["train_dir"]) / "vision_core.pt").lower())
            # Refuses a probabilities file that does not match val_calib, and a non-empty out dir.
            with self.assertRaises(FileExistsError):
                rts.run_recalibration(d["train_dir"], calib, out)
            bad = root / "calib_bad"
            bad.mkdir()
            (bad / "go_no_go_calibrated.json").write_text((calib / "go_no_go_calibrated.json").read_text())
            lines = (calib / "val_calib_probabilities.jsonl").read_text().splitlines()
            (bad / "val_calib_probabilities.jsonl").write_text("\n".join(lines[1:]) + "\n")
            with self.assertRaises(rts.RecalibrationError):
                rts.run_recalibration(d["train_dir"], bad, root / "out_bad")


if __name__ == "__main__":
    unittest.main()
