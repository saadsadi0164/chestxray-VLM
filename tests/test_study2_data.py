"""Study 2 data changes: NIH ChestX-ray14 loader and sampler, NIH supervision mask, per-source val split,
whole-patient de-duplication, CheXpert U-Ones."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from execution import build_rulebook_dataset as brd
from execution.remove_test_duplicates import remove_flagged_rows
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX, AUX_CLASSES
from execution.vision_data import canonical_source, vision_aux_mask


def _write_release(root: Path, entries: list[tuple[str, str, str, str]], train_val: set[str], rgba: set[str] = frozenset()):
    """entries: (image name, 'A|B' labels, patient id, view)."""
    (root / "images_001" / "images").mkdir(parents=True)
    with open(root / "Data_Entry_2017_v2020.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Image Index", "Finding Labels", "Follow-up #", "Patient ID", "Patient Age", "Patient Gender",
                    "View Position", "OriginalImage[Width", "Height]", "OriginalImagePixelSpacing[x", "y]"])
        for name, labels, pid, view in entries:
            w.writerow([name, labels, 0, pid, 50, "M", view, 1024, 1024, 0.14, 0.14])
            arr = np.full((64, 64), 100, np.uint8)
            img = Image.fromarray(arr, "L")
            if name in rgba:
                img = img.convert("RGBA")
            img.save(root / "images_001" / "images" / name)
    (root / "train_val_list.txt").write_text("\n".join(sorted(train_val)) + "\n")


class TestNihSampler(unittest.TestCase):
    def _rows(self, entries):
        return [{"Image Index": n, "Finding Labels": l, "Patient ID": p, "View Position": v} for n, l, p, v in entries]

    def test_label_mapping_filters_and_quotas(self):
        entries = [
            ("a.png", "Hernia", "1", "PA"), ("b.png", "Hernia|Effusion", "2", "AP"),
            ("c.png", "Effusion", "3", "PA"), ("d.png", "Effusion", "4", "PA"), ("e.png", "Effusion", "5", "AP"),
            ("f.png", "Infiltration", "6", "PA"),                 # Infiltration-only -> skipped
            ("g.png", "No Finding|Effusion", "7", "PA"),          # contradictory -> skipped
            ("h.png", "Weird Label", "8", "PA"),                  # unknown -> skipped
            ("i.png", "No Finding", "9", "PA"), ("j.png", "No Finding", "9", "PA"),  # same all-normal patient
            ("k.png", "No Finding", "10", "PA"), ("l.png", "No Finding", "11", "AP"),
            ("m.png", "No Finding", "12", "PA"), ("n.png", "Effusion", "12", "PA"),  # patient 12 not all-normal
            ("z.png", "Pleural_Thickening", "13", "PA"),
            ("t.png", "Hernia", "14", "PA"),                      # not in train_val
        ]
        names = {e[0] for e in entries} - {"t.png"}
        out = brd.select_nih_rows(self._rows(entries), names, {e[0] for e in entries}, max_samples=100,
                                  class_quota=2, normal_quota=10, max_per_patient=3)
        got = {c["name"] for c in out}
        self.assertNotIn("f.png", got)
        self.assertNotIn("g.png", got)
        self.assertNotIn("h.png", got)
        self.assertNotIn("t.png", got)
        self.assertNotIn("m.png", got)  # patient 12 has an abnormal image -> not a clean normal
        self.assertIn("z.png", got)
        self.assertEqual(next(c for c in out if c["name"] == "z.png")["findings"], ["Pleural Thickening"])
        hernia = [c for c in out if "Hernia" in c["findings"]]
        self.assertEqual(len(hernia), 2)  # both Hernia images (rarest class taken first)
        eff = sum(1 for c in out if "Effusion" in c["findings"])
        self.assertEqual(eff, 2)  # quota 2: b.png counts, plus one more
        normals = [c for c in out if c["normal"]]
        self.assertEqual(len({c["patient"] for c in normals}), len(normals))  # one per patient
        self.assertFalse({"i.png", "j.png"} <= got)

    def test_normals_match_ap_share_and_are_deterministic(self):
        entries = [(f"ab{i}.png", "Effusion", f"p{i}", "AP" if i < 3 else "PA") for i in range(4)]
        entries += [(f"nAP{i}.png", "No Finding", f"q{i}", "AP") for i in range(20)]
        entries += [(f"nPA{i}.png", "No Finding", f"r{i}", "PA") for i in range(20)]
        names = {e[0] for e in entries}
        a = brd.select_nih_rows(self._rows(entries), names, names, max_samples=12, class_quota=10, normal_quota=8)
        b = brd.select_nih_rows(self._rows(entries), names, names, max_samples=12, class_quota=10, normal_quota=8)
        self.assertEqual([c["name"] for c in a], [c["name"] for c in b])
        normals = [c for c in a if c["normal"]]
        self.assertEqual(len(normals), 8)
        self.assertEqual(sum(1 for c in normals if c["view"] == "AP"), 6)  # 3 of 4 abnormal are AP

    def test_max_samples_and_patient_cap(self):
        entries = [(f"x{i}.png", "Effusion", "same", "PA") for i in range(10)]
        names = {e[0] for e in entries}
        out = brd.select_nih_rows(self._rows(entries), names, names, max_samples=100, max_per_patient=3)
        self.assertEqual(len(out), 3)


class TestNihLoader(unittest.TestCase):
    def test_loads_records_with_masks_and_converts_rgba(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nih"
            entries = [("00000001_000.png", "Effusion|Infiltration", "1", "AP"),
                       ("00000002_000.png", "No Finding", "2", "PA"),
                       ("00000003_000.png", "Mass", "3", "PA")]
            _write_release(root, entries, {e[0] for e in entries}, rgba={"00000003_000.png"})
            recs = brd.load_nih_cxr14_local(root, max_samples=10, img_cache_dir=str(Path(tmp) / "cache"),
                                            vision_cache=True)
            self.assertEqual(len(recs), 3)
            by = {r["patient_id"]: r for r in recs}
            self.assertEqual(by["nih_1"]["source"], "NIH-CXR14")
            self.assertEqual([f["label"] for f in by["nih_1"]["findings"]], ["Effusion"])
            self.assertEqual(by["nih_1"]["unannotated_labels"], ["Infiltration"])
            self.assertEqual(by["nih_1"]["uncertain_labels"], ["Consolidation", "Pneumonia", "Edema"])
            self.assertEqual(by["nih_2"]["findings"], [])
            self.assertEqual(by["nih_3"]["uncertain_labels"], [])
            for r in recs:
                with Image.open(r["image_path"]) as im:
                    self.assertIn(im.mode, ("L", "I", "I;16"))

    def test_release_must_be_unambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                brd.find_nih_release(root)
            _write_release(root / "a", [("x.png", "Mass", "1", "PA")], {"x.png"})
            _write_release(root / "b", [("y.png", "Mass", "2", "PA")], {"y.png"})
            with self.assertRaises(FileNotFoundError):
                brd.find_nih_release(root)


class TestNihMask(unittest.TestCase):
    def test_canonical_source_and_mask(self):
        self.assertEqual(canonical_source("NIH-CXR14"), "NIH-CXR14")
        rec = {"source": "NIH-CXR14", "labels": ["Effusion"], "unannotated_labels": ["Infiltration"],
               "uncertain_labels": ["Consolidation", "Pneumonia", "Edema"]}
        m = vision_aux_mask(rec)
        sup = {c for c in AUX_CLASSES if m[AUX_CLASS_TO_IDX[c]].item() == 1.0}
        self.assertEqual(sup, {"Atelectasis", "Cardiomegaly", "Effusion", "Mass", "Nodule", "Pneumothorax",
                               "Emphysema", "Fibrosis", "Pleural Thickening", "Hernia", "Normal"})

    def test_nih_normal_gets_no_implied_negatives(self):
        m = vision_aux_mask({"source": "NIH-CXR14", "labels": [], "unannotated_labels": ["Infiltration"]})
        for cls in ("Fracture", "Lung Opacity", "Support Devices", "Lung Lesion", "Calcification", "Infiltration"):
            self.assertEqual(m[AUX_CLASS_TO_IDX[cls]].item(), 0.0, cls)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Normal"]].item(), 1.0)

    def test_unknown_source_fails_closed(self):
        with self.assertRaises(ValueError):
            canonical_source("SomeNewDataset")


class TestPerSourceSplit(unittest.TestCase):
    def test_padchest_ratio_applied_separately(self):
        recs = [{"source": "CheXpert", "patient_id": f"chexpert_patient{i}", "group_id": f"c{i}", "findings": []}
                for i in range(1000)]
        recs += [{"source": "PadChest-GR-train", "patient_id": f"padchest_{i}", "group_id": f"p{i}", "findings": []}
                 for i in range(200)]
        tr, va = brd.split_records_by_group(recs, val_ratio=0.10, seed=1, source_val_ratio={"padchest": 0.25})
        fam = Counter(brd._source_family(r["source"]) for r in va)
        self.assertEqual(fam["chexpert"], 100)
        self.assertEqual(fam["padchest"], 50)
        self.assertEqual({r["patient_id"] for r in tr} & {r["patient_id"] for r in va}, set())

    def test_default_split_unchanged(self):
        recs = [{"source": "CheXpert", "patient_id": f"x{i}", "group_id": f"x{i}", "findings": []} for i in range(50)]
        a = brd.split_records_by_group(recs, val_ratio=0.2, seed=3)
        b = brd.split_records_by_group(recs, val_ratio=0.2, seed=3, source_val_ratio=None)
        self.assertEqual([r["patient_id"] for r in a[1]], [r["patient_id"] for r in b[1]])


class TestWholePatientDedup(unittest.TestCase):
    def test_nih_patient_removed_entirely(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            train = [{"image_path": "/w/n1.png", "source": "NIH-CXR14", "patient_id": "nih_7"},
                     {"image_path": "/w/n2.png", "source": "NIH-CXR14", "patient_id": "nih_7"},
                     {"image_path": "/w/c1.png", "source": "CheXpert", "patient_id": "chexpert_patient1"},
                     {"image_path": "/w/c2.png", "source": "CheXpert", "patient_id": "chexpert_patient1"}]
            val = [{"image_path": "/w/n3.png", "source": "NIH-CXR14", "patient_id": "nih_7"}]
            (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
            (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val))
            rep = {"exact_match_count": 0, "perceptual_match_count": 2, "exact_matches": [],
                   "perceptual_matches": [{"compare_image_path": "/w/n1.png"}, {"compare_image_path": "/w/c1.png"}]}
            (d / "rep.json").write_text(json.dumps(rep))
            summary = remove_flagged_rows(d / "rep.json", d, ("nih",))
            kept_train = [json.loads(l)["image_path"] for l in (d / "train.jsonl").read_text().splitlines()]
            kept_val = [json.loads(l)["image_path"] for l in (d / "val.jsonl").read_text().splitlines()]
            self.assertEqual(kept_train, ["/w/c2.png"])  # CheXpert: image only; NIH: whole patient
            self.assertEqual(kept_val, [])
            self.assertEqual(summary["removed_whole_patients"], ["nih_7"])


class TestChexpertUOnes(unittest.TestCase):
    def _rows(self):
        base = {"Frontal/Lateral": 0, "No Finding": 0, "image": Image.new("L", (64, 64), 90), "Path": "x/patient00001/s"}
        for c in ("Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
                  "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
                  "Support Devices"):
            base[c] = 0
        r1 = dict(base, Atelectasis=1, Edema=1, Consolidation=1)
        return [r1]

    def _load(self, u_ones):
        fake = types.ModuleType("datasets")
        rows = self._rows()

        class _DS(list):
            def skip(self, n):
                return _DS(self[n:])

        fake.load_dataset = lambda *a, **k: _DS(rows)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"datasets": fake}):
            return brd.load_chexpert_hf(img_cache_dir=tmp, vision_cache=True, u_ones=u_ones)

    def test_u_ones_for_atelectasis_and_edema_only(self):
        recs = self._load(("Atelectasis", "Edema"))
        self.assertEqual(sorted(f["label"] for f in recs[0]["findings"]), ["Atelectasis", "Edema"])
        self.assertEqual(recs[0]["uncertain_labels"], ["Consolidation"])

    def test_default_keeps_uncertain(self):
        recs = self._load(())
        self.assertEqual(recs, [])  # no certain finding and uncertainty present -> skipped as before


if __name__ == "__main__":
    unittest.main()
