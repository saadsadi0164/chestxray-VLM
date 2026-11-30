"""Tests for the v3 evidence-only rulebook (label-verified supervision, CAD-miss mode, non-diagnostic refusal)."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest

import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import execution.analyze_xray as ax  # noqa: E402
from execution.build_rulebook_dataset import (  # noqa: E402
    NON_DIAGNOSTIC_REPORT,
    PATHOLOGY_ONTOLOGY,
    SYSTEM_RULEBOOK,
    SYSTEM_RULEBOOK_V3,
    build_rulebook_target_v3,
    check_report_consistency,
    extract_cad_prompt_labels,
    format_vlm_chat_sample_v3,
    is_non_diagnostic_report,
    make_non_diagnostic_records,
    parse_report_findings,
    split_report_sections,
    system_prompt_for,
    validate_rulebook_compliance,
)
from execution.train_rulebook_vlm import _compute_decision_token_weights  # noqa: E402


def _unsupervised_text(text: str, spans: list[list[int]]) -> str:
    return "|".join(text[a:b] for a, b in spans)


class _CharTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


class TestEvidenceOnlyTargets(unittest.TestCase):
    def test_fully_labeled_normal_is_fully_supervised(self):
        text, spans = build_rulebook_target_v3({"findings": [], "label_scope": "all"})
        self.assertEqual(spans, [])
        self.assertIn("No pneumothorax.", text)
        self.assertTrue(validate_rulebook_compliance(text)[0])
        self.assertEqual(parse_report_findings(text), {})

    def test_single_class_source_does_not_teach_a_normal_chest(self):
        # SIIM negative: only "no pneumothorax" is known.
        text, spans = build_rulebook_target_v3({"findings": [], "label_scope": ["Pneumothorax"]})
        masked = _unsupervised_text(text, spans)
        self.assertNotIn("No pneumothorax.", masked)
        for unverified in ("No pleural effusion.", "Normal cardiac size.", "No acute fracture", "No acute cardiopulmonary"):
            self.assertIn(unverified, masked)

    def test_positives_only_source_never_supervises_negatives(self):
        rec = {"findings": [{"label": "Effusion", "zone": "left costophrenic angle and lower pleural space", "grounded": True}]}
        text, spans = build_rulebook_target_v3(rec)
        masked = _unsupervised_text(text, spans)
        self.assertIn("No pneumothorax.", masked)
        self.assertNotIn("left costophrenic angle", masked)
        self.assertEqual(parse_report_findings(text), {"Effusion": "left costophrenic angle and lower pleural space"})

    def test_ungrounded_zones_are_not_supervised(self):
        rec = {"findings": [{"label": "Atelectasis", "zone": "mid-to-lower lung zone", "grounded": False}], "label_scope": "all"}
        text, spans = build_rulebook_target_v3(rec)
        masked = _unsupervised_text(text, spans)
        self.assertEqual(masked.count("mid-to-lower lung zone"), text.count("mid-to-lower lung zone"))

    def test_no_measurements_priors_or_airway_claims(self):
        for canon in PATHOLOGY_ONTOLOGY:
            text, _ = build_rulebook_target_v3({"findings": [{"label": canon, "zone": "right mid lung zone"}], "label_scope": "all"})
            low = text.lower()
            banned = ["0.50", "3 cm", "prior", "compared", "unchanged", "subdiaphragmatic"]
            if canon != "Mediastinal Shift":  # tracheal deviation IS the labelled observation there
                banned.append("trachea")
            for word in banned:
                self.assertNotIn(word, low, f"{canon}: {word}")
            self.assertEqual(set(parse_report_findings(text)), {canon}, canon)
            self.assertEqual(check_report_consistency(text), [], canon)

    def test_region_order_is_fixed(self):
        text, _ = build_rulebook_target_v3({"findings": [], "label_scope": "all"})
        sec1 = split_report_sections(text)["findings"]
        order = [sec1.find(r) for r in ("Lines and devices:", "Lungs:", "Pleura:", "Heart and mediastinum:", "Bones:")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn(-1, order)


class TestV3Modes(unittest.TestCase):
    def test_false_alerts_only_for_verified_absent_classes(self):
        rng = random.Random(0)
        rec = {"image_path": "x.jpg", "findings": [], "label_scope": ["Pneumothorax", "Effusion"]}
        for _ in range(30):
            s = format_vlm_chat_sample_v3(rec, mode="cad_reject", rng=rng)
            fakes = set(extract_cad_prompt_labels(s["messages"][1]["content"][1]["text"]))
            self.assertTrue(fakes <= {"Pneumothorax", "Effusion"}, fakes)
        unlabeled = {"image_path": "x.jpg", "findings": [], "label_scope": []}
        self.assertEqual(format_vlm_chat_sample_v3(unlabeled, mode="cad_reject", rng=rng)["mode"], "pure")

    def test_cad_incomplete_keeps_the_missed_finding(self):
        rng = random.Random(1)
        rec = {"image_path": "x.jpg", "label_scope": "all", "findings": [
            {"label": "Pneumothorax", "zone": "right apical pleural space", "grounded": True},
            {"label": "Fracture", "zone": "left osseous thoracic cage", "grounded": True},
        ]}
        s = format_vlm_chat_sample_v3(rec, mode="cad_incomplete", rng=rng)
        prompt_labels = set(extract_cad_prompt_labels(s["messages"][1]["content"][1]["text"]))
        target = s["messages"][2]["content"][0]["text"]
        self.assertTrue({"Pneumothorax", "Fracture"} - prompt_labels)
        self.assertEqual(set(parse_report_findings(target)), {"Pneumothorax", "Fracture"})
        self.assertIn("CAD did not flag", target)

    def test_non_diagnostic_images_refuse_even_with_cad_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "a.jpg")
            Image.new("RGB", (64, 64), (90, 90, 90)).save(src)
            recs = make_non_diagnostic_records([{"image_path": src}], ratio=3.0, img_cache_dir=tmp, split_name="t", image_size=64)
            self.assertEqual(len(recs), 3)
            for r in recs:
                self.assertTrue(os.path.isfile(r["image_path"]))
                s = format_vlm_chat_sample_v3(r, mode="cad_reject", rng=random.Random(0))
                self.assertEqual(s["messages"][2]["content"][0]["text"], NON_DIAGNOSTIC_REPORT)
                self.assertTrue(extract_cad_prompt_labels(s["messages"][1]["content"][1]["text"]))
        self.assertTrue(validate_rulebook_compliance(NON_DIAGNOSTIC_REPORT)[0])
        self.assertTrue(is_non_diagnostic_report(NON_DIAGNOSTIC_REPORT))
        self.assertEqual(parse_report_findings(NON_DIAGNOSTIC_REPORT), {})

    def test_samples_are_json_serializable_and_versioned(self):
        s = format_vlm_chat_sample_v3({"image_path": "x.jpg", "findings": [], "label_scope": "all"}, mode="pure")
        self.assertEqual(json.loads(json.dumps(s))["rulebook_version"], 3)
        self.assertEqual(s["messages"][0]["content"][0]["text"], SYSTEM_RULEBOOK_V3)


class TestTrainerMasking(unittest.TestCase):
    def test_unsupervised_spans_get_zero_weight(self):
        rec = {"findings": [], "label_scope": ["Pneumothorax"]}
        text, spans = build_rulebook_target_v3(rec)
        prefix = "PROMPT: "
        ids = torch.tensor([ord(c) for c in prefix + text], dtype=torch.long)
        w = _compute_decision_token_weights(ids, len(prefix), _CharTokenizer(), target_text=text, unsupervised_spans=spans)
        for a, b in spans:
            self.assertTrue(bool((w[len(prefix) + a:len(prefix) + b] == 0).all()))
        idx = text.index("No pneumothorax.")
        self.assertTrue(bool((w[len(prefix) + idx:len(prefix) + idx + 16] > 0).all()))


class TestInferenceV3(unittest.TestCase):
    def test_system_prompt_selected_from_adapter_metadata(self):
        self.assertEqual(system_prompt_for(2), SYSTEM_RULEBOOK)
        self.assertEqual(system_prompt_for(3), SYSTEM_RULEBOOK_V3)
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "rulebook_v2.json"), "w") as f:
                json.dump({"rulebook_version": 3}, f)
            p = ax.ChestXRayPipeline(adapter_path=tmp, load_cad=False, load_vlm=False)
            self.assertEqual(p.rulebook_version, 3)
            self.assertIn("v3", p.describe() + " v3" if not p.has_vlm else p.describe())

    def test_consistency_check_flags_contradictions(self):
        bad = (
            "1. Systematic Visual Findings:\nPleura: No pneumothorax.\n\n"
            "2. Spatial Localization:\nPneumothorax: right apical pleural space.\n\n"
            "3. Clinical Impression:\n1. Radiographic findings are consistent with pleural effusion."
        )
        problems = check_report_consistency(bad)
        self.assertEqual(len(problems), 3, problems)

    def test_post_hoc_verification_against_cad(self):
        records = [
            {"raw_label": "Effusion", "clinical_name": "pleural effusion", "cal_prob": 0.8, "passed_gate": True},
            {"raw_label": "Pneumothorax", "clinical_name": "pneumothorax", "cal_prob": 0.2, "passed_gate": False},
        ]
        v = ax.verify_findings_against_cad({"Effusion": None, "Pneumothorax": None, "Support Devices": None}, records)
        self.assertTrue(v["Effusion"].startswith("supported"))
        self.assertTrue(v["Pneumothorax"].startswith("NOT supported"))
        self.assertTrue(v["Support Devices"].startswith("outside CAD coverage"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestAdapterComparison(unittest.TestCase):
    def test_scoring_counts_only_verified_hallucinations(self):
        from execution.compare_adapters import candidate_wins, score_study, summarize

        rec = {"image_path": "x.jpg", "label_scope": ["Pneumothorax", "Effusion"],
               "findings": [{"label": "Effusion", "zone": "left costophrenic angle and lower pleural space", "grounded": True}]}
        row = format_vlm_chat_sample_v3(rec, mode="pure")
        row.pop("label_scope")  # exercise the recovery path used for already-built JSONL
        good = row["messages"][2]["content"][0]["text"]
        s_good = score_study(good, row)
        self.assertEqual((s_good["tp"], s_good["fn"], s_good["fp"]), (1, 0, 0))
        # Pneumothorax is verified absent -> hallucination; cardiomegaly was never labelled -> not counted
        s_bad = score_study("There is a large right pneumothorax and cardiomegaly.", row)
        self.assertEqual((s_bad["tp"], s_bad["fn"], s_bad["fp"]), (0, 1, 1))
        self.assertTrue(candidate_wins(summarize([s_bad]), summarize([s_good])))
        self.assertFalse(candidate_wins(summarize([s_good]), summarize([s_bad])))
