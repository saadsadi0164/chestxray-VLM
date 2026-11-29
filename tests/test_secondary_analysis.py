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


if __name__ == "__main__":
    unittest.main()
