"""Research operating point for a failed run, and the app's model/threshold pairing check."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from execution import research_operating_point as rop
from execution.calibrate_vision_core import FINDING_CLASSES


def _entry(t, fa, nb, problems=()):
    return {"t": t, "test_aligned": {"false_alarm_test_mix": fa, "normal_bias_test_mix": nb,
                                     "macro_sensitivity_10": 0.6, "per_finding": {}, "data_problems": list(problems)}}


class TestResearchOperatingPoint(unittest.TestCase):
    def _run(self, grid, feasible=False):
        studies = [{"gt_is_normal": i % 2 == 0, "patient_key": f"p{i}"} for i in range(6)]
        probs = np.random.default_rng(0).uniform(0.01, 0.99, (6, len(FINDING_CLASSES)))
        with mock.patch.object(rop, "select_two_stage_crossfit", return_value={"grid": grid, "feasible": feasible}), \
             mock.patch.object(rop, "choose_suppressed_classes", return_value=[]), \
             mock.patch.object(rop, "fit_finding_thresholds", return_value={"x": 0.5}):
            return rop.research_operating_point(studies, probs)

    def test_smallest_t_meeting_both_safety_limits(self):
        r = self._run([_entry(2.4, 0.19, 0.07), _entry(2.5, 0.157, 0.084), _entry(2.6, 0.13, 0.093)])
        self.assertEqual(r["entry"]["t"], 2.5)

    def test_normal_bias_limit_and_data_problems_respected(self):
        r = self._run([_entry(2.5, 0.15, 0.11), _entry(2.6, 0.14, 0.09, ["thin"]), _entry(2.7, 0.12, 0.095)])
        self.assertEqual(r["entry"]["t"], 2.7)
        with self.assertRaises(ValueError):
            self._run([_entry(2.5, 0.19, 0.05), _entry(3.0, 0.10, 0.12)])

    def test_cli_refuses_passing_run_and_writes_fail_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            row = {"study_id": "s0", "patient_key": "p0", "source": "CheXpert", "labels": [],
                   "probabilities": {c: 0.1 for c in FINDING_CLASSES}}
            (d / "p.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            fake = {"validation_feasible": False, "entry": _entry(2.5, 0.15, 0.08), "suppressed": [],
                    "gate": {"Edema": 0.5}, "finding": {"Edema": 0.3}}
            with mock.patch.object(rop, "research_operating_point", return_value=fake):
                rop.main(["--probabilities", str(d / "p.jsonl"), "--out-dir", str(d / "o"),
                          "--vision-core-sha256", "AB" * 32])
            g = json.loads((d / "o" / "go_no_go_calibrated.json").read_text())
            self.assertEqual(g["overall"], "FAIL")
            self.assertEqual(g["status"], "RESEARCH_OPERATING_POINT")
            self.assertEqual(g["hashes"]["vision_core_pt_sha256"], "ab" * 32)
            with self.assertRaises(SystemExit):  # malformed hash
                rop.main(["--probabilities", str(d / "p.jsonl"), "--out-dir", str(d / "o3"), "--vision-core-sha256", "ab"])
            (d / "orig.json").write_text(json.dumps({"hashes": {"vision_core_pt_sha256": "cd" * 32}}))
            with mock.patch.object(rop, "research_operating_point", return_value=fake):
                with self.assertRaises(SystemExit):  # weights of a different run
                    rop.main(["--probabilities", str(d / "p.jsonl"), "--out-dir", str(d / "o4"),
                              "--vision-core-sha256", "ab" * 32, "--original-go-no-go", str(d / "orig.json")])
            with mock.patch.object(rop, "research_operating_point", return_value={**fake, "validation_feasible": True}):
                with self.assertRaises(SystemExit):
                    rop.main(["--probabilities", str(d / "p.jsonl"), "--out-dir", str(d / "o2"),
                              "--vision-core-sha256", "ab" * 32])


class TestInputChecks(unittest.TestCase):
    def test_duplicate_study_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p.jsonl"
            row = json.dumps({"study_id": "s0", "patient_key": "p0", "source": "CheXpert", "labels": [],
                              "probabilities": {c: 0.1 for c in FINDING_CLASSES}})
            p.write_text(row + "\n" + row + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rop.load_studies(p)


class TestAppModelPairing(unittest.TestCase):
    def test_research_point_without_recorded_hash_is_refused(self):
        from execution import backup_app
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "vision_core.pt").write_bytes(b"x")
            (d / "go_no_go_calibrated.json").write_text(json.dumps(
                {"overall": "FAIL", "status": "RESEARCH_OPERATING_POINT", "hashes": {}}))
            with mock.patch("execution.vision_core.load_vision_core") as load:
                with self.assertRaises(ValueError):
                    backup_app.BackupVisionReporter(d)
                load.assert_not_called()

    def test_wrong_weights_are_refused_before_loading(self):
        from execution import backup_app
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "vision_core.pt").write_bytes(b"other model")
            (d / "go_no_go_calibrated.json").write_text(json.dumps(
                {"overall": "FAIL", "status": "RESEARCH_OPERATING_POINT", "hashes": {"vision_core_pt_sha256": "0" * 64}}))
            with mock.patch("execution.vision_core.load_vision_core") as load:
                with self.assertRaises(ValueError):
                    backup_app.BackupVisionReporter(d)
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
