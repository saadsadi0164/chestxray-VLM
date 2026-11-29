"""Amendment 01: pre-registered, non-deciding secondary analysis on non-ChestX-Det test studies."""

import unittest

import execution.benchmark_baseline as benchmark_baseline
from execution.report_writer import write_report
from execution.run_backup_test import compute_secondary_non_chestxdet, evaluate_decision


def _payload(spec):
    recs = []
    for i, (src, gt, pred) in enumerate(spec):
        study = {"study_id": f"s{i}", "patient_id": f"p{i}", "source": src, "image_path": f"/x/{i}.png",
                 "gt_findings": gt}
        report = write_report([{"label": c, "zone": None} for c in pred])
        recs.append(benchmark_baseline._score_record(study, report, 0.0))
    return {"metadata": {}, "summary": benchmark_baseline.compute_summary(recs), "records": recs}


class TestSecondary(unittest.TestCase):
    def setUp(self):
        good = [("PadChest-GR-test", ["Effusion"], ["Effusion"]), ("PadChest-GR-test", [], []),
                ("CheXpert-val", ["Edema"], ["Edema"]), ("CheXpert-val", [], [])]
        # ChestX-Det studies: the system raises false alarms on all of them.
        cxd = [("ChestX-Det-test", [], ["Effusion"]) for _ in range(4)]
        self.v31 = _payload(good + cxd)
        self.bak = _payload(good + cxd)

    def test_subset_excludes_chestxdet_only(self):
        sec = compute_secondary_non_chestxdet(self.v31, self.bak)
        self.assertFalse(sec["deciding"])
        self.assertEqual(sec["backup"]["studies"], 4)
        self.assertEqual(sec["backup"]["gates"]["false_alarm"]["value"], 0.0)

    def test_primary_decision_unaffected(self):
        dec = evaluate_decision(self.v31, self.bak)
        self.assertIn("secondary_non_chestxdet", dec)
        self.assertGreater(dec["backup"]["gates"]["false_alarm"]["value"], 0.25)
        self.assertEqual(dec["decision"], "SHIP_NEITHER")


class TestStudy2DecidingSubset(unittest.TestCase):
    def _payloads(self, cxd_pred_bad: bool):
        good = [("PadChest-GR-test", ["Effusion"], ["Effusion"]) for _ in range(5)] + [("PadChest-GR-test", [], [])] + \
               [("CheXpert-val", ["Edema"], ["Edema"]) for _ in range(5)] + [("CheXpert-val", [], [])]
        cxd = [("ChestX-Det-test", [], ["Effusion"] if cxd_pred_bad else []) for _ in range(4)]
        return _payload(good + cxd), _payload(good + cxd)

    def test_decision_on_subset_only(self):
        v, b = self._payloads(cxd_pred_bad=True)
        full = evaluate_decision(v, b)
        self.assertEqual(full["decision"], "SHIP_NEITHER")
        sub = evaluate_decision(v, b, deciding_exclude_sources=("ChestX-Det",))
        self.assertEqual(sub["decision"], "SHIP_BACKUP")  # Study 2: v3.1 is reference only
        # A v3.1 that passes cannot ship in Study 2; a failing backup gives SHIP_NEITHER.
        good_v31, _ = self._payloads(cxd_pred_bad=False)
        bad_backup = _payload([("PadChest-GR-test", ["Effusion"], []) for _ in range(5)] + [("PadChest-GR-test", [], ["Effusion"])] +
                              [("CheXpert-val", ["Edema"], []) for _ in range(5)] + [("CheXpert-val", [], ["Edema"])] +
                              [("ChestX-Det-test", [], []) for _ in range(4)])
        res = evaluate_decision(good_v31, bad_backup, deciding_exclude_sources=("ChestX-Det",))
        self.assertTrue(res["v31"]["gates"]["all_passed"])
        self.assertEqual(res["decision"], "SHIP_NEITHER")
        self.assertEqual(sub["deciding_set"]["studies"], 12)
        self.assertEqual(sub["decision_rule"], "STUDY2_PREREG.md")
        self.assertFalse(sub["full_set_non_deciding"]["deciding"])
        self.assertGreater(sub["full_set_non_deciding"]["backup_gates"]["false_alarm"]["value"], 0.25)

    def test_deciding_ids_and_prereg_hash(self):
        from execution.run_backup_test import build_preregistration_record, deciding_study_ids
        studies = [{"study_id": "b", "source": "PadChest-GR-test"}, {"study_id": "a", "source": "ChestX-Det-test"},
                   {"study_id": "c", "source": "SIIM-Pneumothorax-test"}]
        ids = deciding_study_ids(studies, ("ChestX-Det",))
        self.assertEqual(ids, ["b", "c"])
        rec = build_preregistration_record({}, 3, ("ChestX-Det",), ids)
        self.assertEqual(rec["deciding_set"]["study_count"], 2)
        self.assertEqual(rec["deciding_set"]["exclude_sources"], ["ChestX-Det"])
        self.assertEqual(len(rec["deciding_set"]["study_ids_sha256"]), 64)


class TestStudy2MacroMinSupport(unittest.TestCase):
    def test_rare_findings_excluded_from_deciding_macro_only(self):
        from execution.run_backup_test import evaluate_decision_gates
        spec = [("PadChest-GR-test", ["Effusion"], ["Effusion"]) for _ in range(5)]
        spec += [("PadChest-GR-test", ["Fracture"], [])]  # 1 case, missed
        spec += [("PadChest-GR-test", [], []) for _ in range(5)]
        p = _payload(spec)
        g1 = evaluate_decision_gates(p["summary"])
        g5 = evaluate_decision_gates(p["summary"], macro_min_support=5)
        self.assertAlmostEqual(g1["macro_sensitivity"]["value"], 0.5)
        self.assertAlmostEqual(g5["macro_sensitivity"]["value"], 1.0)
        self.assertAlmostEqual(g5["macro_sensitivity"]["all_findings_value_non_deciding"], 0.5)
        self.assertFalse(g1["macro_sensitivity"]["pass"])
        self.assertTrue(g5["macro_sensitivity"]["pass"])

    def test_study2_decision_uses_min_support_and_study1_does_not(self):
        spec = [("PadChest-GR-test", ["Effusion"], ["Effusion"]) for _ in range(10)]  # NB = 1/11 < 0.15
        spec += [("PadChest-GR-test", ["Fracture"], [])] + [("PadChest-GR-test", [], []) for _ in range(5)]
        spec += [("ChestX-Det-test", [], []) for _ in range(2)]
        v, b = _payload(spec), _payload(spec)
        self.assertEqual(evaluate_decision(v, b)["decision"], "SHIP_NEITHER")
        res = evaluate_decision(v, b, deciding_exclude_sources=("ChestX-Det",))
        self.assertEqual(res["decision"], "SHIP_BACKUP")
        self.assertEqual(res["deciding_set"]["macro_sensitivity_min_support"], 5)


class TestDecidingIdsFile(unittest.TestCase):
    def _write(self, d, ids, exclude=("ChestX-Det",)):
        import hashlib, json
        ids = sorted(ids)
        p = d / "ids.json"
        p.write_text(json.dumps({"exclude_sources": list(exclude), "count": len(ids),
                                 "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "study_ids": ids}))
        return p

    def test_match_tamper_missing(self):
        import json, tempfile
        from pathlib import Path
        from execution.run_backup_test import verify_deciding_ids_file
        studies = [{"study_id": "a", "source": "PadChest-GR-test"}, {"study_id": "b", "source": "ChestX-Det-test"},
                   {"study_id": "c", "source": "CheXpert-val"}]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ok = verify_deciding_ids_file(studies, ("ChestX-Det",), self._write(d, ["a", "c"]))
            self.assertEqual(ok["count"], 2)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify_deciding_ids_file(studies, ("ChestX-Det",), self._write(d, ["a"]))
            with self.assertRaisesRegex(ValueError, "exclude_sources"):
                verify_deciding_ids_file(studies, ("ChestX-Det",), self._write(d, ["a", "c"], exclude=("SIIM",)))
            with self.assertRaises(ValueError):
                verify_deciding_ids_file(studies, ("ChestX-Det",), None)
            with self.assertRaises(FileNotFoundError):
                verify_deciding_ids_file(studies, ("ChestX-Det",), d / "nope.json")

    def test_committed_file_is_self_consistent(self):
        import hashlib, json
        from pathlib import Path
        p = Path(__file__).resolve().parents[1] / "directives" / "study2_deciding_ids.json"
        reg = json.loads(p.read_text())
        ids = reg["study_ids"]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(reg["count"], 175)
        self.assertEqual(len(set(ids)), 175)
        self.assertEqual(reg["sha256"], hashlib.sha256("\n".join(ids).encode()).hexdigest())
        self.assertEqual(reg["sha256"], "f3c1ab2e644b6391604797f068f5a87ace33771e67a661b46987a274320236ef")
        self.assertFalse(any(i.startswith("chestxdet") for i in ids))


if __name__ == "__main__":
    unittest.main()
