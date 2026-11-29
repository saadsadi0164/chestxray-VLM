"""Amendment 01 data changes: SIIM train-only negatives, oversampling cap, implied Normal negatives."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from execution import build_rulebook_dataset as brd
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX, AUX_CLASSES, _sample_to_aux_mask
from execution.vision_data import vision_aux_mask

ZONE = "right lower zone"


def _chexpert(n_abn: int, n_norm: int) -> list[dict]:
    recs = []
    for i in range(n_abn + n_norm):
        findings = [{"label": "Effusion", "zone": ZONE}] if i < n_abn else []
        recs.append({"source": "CheXpert", "patient_id": f"chexpert_patient{i:05d}",
                     "group_id": f"chexpert_patient{i:05d}", "image_path": f"/x/c{i}.png",
                     "findings": findings, "uncertain_labels": []})
    return recs


def _fake_siim(n_pos: int, n_neg: int):
    def loader(*_a, positives_only: bool = False, **_kw):
        out = []
        for i in range(n_pos + n_neg):
            pos = i < n_pos
            if positives_only and not pos:
                continue
            rec = {"source": "SIIM-Pneumothorax-train", "patient_id": f"siim_{i:05d}",
                   "group_id": f"siim_pneumo_train_{i:06d}", "image_path": f"/x/s{i}.png",
                   "findings": [{"label": "Pneumothorax", "zone": "left apex"}] if pos else []}
            if not pos:
                rec["siim_negative"] = True
            out.append(rec)
        return out
    return loader


def _run_main(tmp: Path, extra: list[str], n_pos=30, n_neg=80):
    argv = ["build_rulebook_dataset.py", "--chexpert-hf", "--siim-pneumo", "--no-strict-min-class",
            "--min-class-count", "1", "--out-dir", str(tmp / "out"), "--img-cache-dir", str(tmp / "img")] + extra
    with mock.patch.object(brd, "load_chexpert_hf", lambda *a, **k: _chexpert(120, 40)), \
            mock.patch.object(brd, "load_siim_pneumo_hf", _fake_siim(n_pos, n_neg)), \
            mock.patch.object(sys, "argv", argv):
        brd.main()
    rows = {}
    for name in ("train", "val"):
        rows[name] = [json.loads(l) for l in (tmp / "out" / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    return rows


def _siim_neg_ids(rows):
    return {r["patient_id"] for r in rows if "siim" in r["source"].lower() and not r["labels"]}


class TestSiimTrainNegatives(unittest.TestCase):
    def test_negatives_train_only_and_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = _run_main(Path(tmp), ["--siim-train-negatives"], n_pos=30, n_neg=80)
        self.assertEqual(_siim_neg_ids(rows["val"]), set())
        train_pos = {r["patient_id"] for r in rows["train"] if "siim" in r["source"].lower() and r["labels"]}
        self.assertGreater(len(train_pos), 10)
        self.assertEqual(len(_siim_neg_ids(rows["train"])), len(train_pos))  # cap = SIIM positives in TRAIN
        train_pids = {r["patient_id"] for r in rows["train"]}
        val_pids = {r["patient_id"] for r in rows["val"]}
        self.assertEqual(train_pids & val_pids, set())

    def test_cap_when_fewer_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = _run_main(Path(tmp), ["--siim-train-negatives"], n_pos=30, n_neg=10)
        self.assertEqual(len(_siim_neg_ids(rows["train"])), 10)

    def test_off_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = _run_main(Path(tmp), [], n_pos=30, n_neg=80)
        self.assertEqual(_siim_neg_ids(rows["train"]) | _siim_neg_ids(rows["val"]), set())

    def test_negatives_do_not_change_the_split_or_normal_budget(self):
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            a = _run_main(Path(t1), ["--siim-train-negatives"])
            b = _run_main(Path(t2), [])
        val_a = sorted(r["patient_id"] for r in a["val"])
        val_b = sorted(r["patient_id"] for r in b["val"])
        self.assertEqual(val_a, val_b)
        norm_a = Counter(r["patient_id"] for r in a["train"] if not r["labels"] and "siim" not in r["source"].lower())
        norm_b = Counter(r["patient_id"] for r in b["train"] if not r["labels"] and "siim" not in r["source"].lower())
        self.assertEqual(norm_a, norm_b)

    def test_siim_negative_supervises_pneumothorax_only(self):
        m = vision_aux_mask({"source": "SIIM-Pneumothorax-train", "labels": []})
        self.assertEqual(m.sum().item(), 1.0)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Pneumothorax"]].item(), 1.0)


class TestOversampleCap(unittest.TestCase):
    def _recs(self):
        recs = []
        for i in range(10):
            recs.append({"source": "PadChest-GR-train", "patient_id": f"p{i}", "group_id": f"g{i}",
                         "image_path": f"/x/{i}.png", "findings": [{"label": "Hernia", "zone": ZONE}]})
        for i in range(10, 400):
            recs.append({"source": "PadChest-GR-train", "patient_id": f"p{i}", "group_id": f"g{i}",
                         "image_path": f"/x/{i}.png", "findings": [{"label": "Effusion", "zone": ZONE}]})
        return recs

    def _count(self, recs, label):
        return sum(1 for r in recs if any(f["label"] == label for f in r["findings"]))

    def test_cap_limits_copies(self):
        out = brd.balance_records_against_normal_bias(self._recs(), min_class_count=400, max_oversample_factor=5)
        self.assertEqual(self._count(out, "Hernia"), 50)

    def test_no_cap_reproduces_v31_behaviour(self):
        out = brd.balance_records_against_normal_bias(self._recs(), min_class_count=400)
        self.assertEqual(self._count(out, "Hernia"), 400)

    def test_factor_one_means_no_copies(self):
        out = brd.balance_records_against_normal_bias(self._recs(), min_class_count=400, max_oversample_factor=1)
        self.assertEqual(self._count(out, "Hernia"), 10)


class TestImpliedNormalNegatives(unittest.TestCase):
    def test_chexpert_normal_supervises_all_pathologies(self):
        m = vision_aux_mask({"source": "CheXpert", "labels": [], "uncertain_labels": []})
        for cls in AUX_CLASSES:
            if cls == "Support Devices":
                continue
            self.assertEqual(m[AUX_CLASS_TO_IDX[cls]].item(), 1.0, cls)
        base = _sample_to_aux_mask("CheXpert", [], positive_labels=[])
        self.assertEqual(m[AUX_CLASS_TO_IDX["Support Devices"]].item(), base[AUX_CLASS_TO_IDX["Support Devices"]].item())
        self.assertEqual(base[AUX_CLASS_TO_IDX["Nodule"]].item(), 0.0)  # was unsupervised before

    def test_uncertain_stays_masked_on_normal(self):
        m = vision_aux_mask({"source": "CheXpert", "labels": [], "uncertain_labels": ["Edema"]})
        self.assertEqual(m[AUX_CLASS_TO_IDX["Edema"]].item(), 0.0)

    def test_abnormal_study_unchanged(self):
        rec = {"source": "CheXpert", "labels": ["Effusion"], "uncertain_labels": ["Edema"]}
        self.assertTrue(bool((vision_aux_mask(rec) == _sample_to_aux_mask("CheXpert", ["Edema"], ["Effusion"])).all()))


if __name__ == "__main__":
    unittest.main()
