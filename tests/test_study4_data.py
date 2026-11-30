"""Study 4 data additions: RSNA radiologist labels on NIH images, full SIIM, source masking, twin removal."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from execution import build_rulebook_dataset as b
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX
from execution.vision_data import canonical_source, vision_aux_mask


def _png(p: Path, val: int = 100, size: int = 64) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size, size), val, dtype=np.uint8)
    arr[: size // 2] = 255 - val
    Image.fromarray(arr).save(p)


def _fake_nih(root: Path, names_pids: list[tuple[str, str]]) -> None:
    with open(root / "Data_Entry_2017.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Image Index", "Finding Labels", "Follow-up #", "Patient ID", "View Position"])
        for n, pid in names_pids:
            w.writerow([n, "No Finding", 0, pid, "PA"])
    (root / "train_val_list.txt").write_text("\n".join(n for n, _ in names_pids) + "\n")
    for i, (n, _) in enumerate(names_pids):
        _png(root / "images" / n, 40 + 10 * i)


class TestRsna(unittest.TestCase):
    def test_labels_mapping_exclusion_and_one_image_per_patient(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nih, rsna = root / "nih", root / "rsna"
            nih.mkdir()
            rsna.mkdir()
            _fake_nih(nih, [("00000001_000.png", "1"), ("00000002_000.png", "2"), ("00000003_000.png", "3"),
                            ("00000003_001.png", "3"), ("00000004_000.png", "4")])
            cls = [("a", "Lung Opacity"), ("b", "Normal"), ("c", "No Lung Opacity / Not Normal"),
                   ("d", "Lung Opacity"), ("e", "Normal")]
            with open(rsna / "stage_2_detailed_class_info.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["patientId", "class"])
                w.writerows(cls)
            (rsna / "stage_2_train_labels.csv").write_text("patientId,x,y,width,height,Target\n")
            mapping = [{"subset_img_id": "a", "orig_img_id": "00000001_000.png"},
                       {"subset_img_id": "b", "orig_img_id": "00000002_000.png"},
                       {"subset_img_id": "c", "orig_img_id": "00000003_000.png"},
                       {"subset_img_id": "d", "orig_img_id": "00000003_001.png"},
                       {"subset_img_id": "e", "orig_img_id": "00000004_000.png"}]
            (root / "map.json").write_text(json.dumps(mapping))
            recs = b.load_rsna_pneumonia_nih(rsna, root / "map.json", nih, img_cache_dir=str(root / "cache"),
                                             exclude_patient_ids={"nih_4"})
            by = {r["nih_image"]: r for r in recs}
            self.assertEqual(set(by), {"00000001_000.png", "00000002_000.png", "00000003_001.png"})
            self.assertEqual({f["label"] for f in by["00000001_000.png"]["findings"]}, {"Lung Opacity", "Pneumonia"})
            self.assertEqual(by["00000002_000.png"]["findings"], [])
            self.assertEqual(by["00000003_001.png"]["patient_id"], "nih_3")
            self.assertTrue(all(canonical_source(r["source"]) == "RSNA" for r in recs))
            # An incomplete mapping is refused, never guessed.
            (root / "map2.json").write_text(json.dumps(mapping[:2]))
            with self.assertRaises(ValueError):
                b.load_rsna_pneumonia_nih(rsna, root / "map2.json", nih, img_cache_dir=str(root / "cache"))

    def test_rsna_supervises_only_its_classes_and_normals_fully(self):
        pos = {"source": "RSNA-Pneumonia", "labels": ["Lung Opacity", "Pneumonia"]}
        m = vision_aux_mask(pos)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Lung Opacity"]], 1.0)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Effusion"]], 0.0)
        normal = vision_aux_mask({"source": "RSNA-Pneumonia", "labels": []})
        self.assertEqual(normal[AUX_CLASS_TO_IDX["Effusion"]], 1.0)


class TestSiimFull(unittest.TestCase):
    def test_rle_decode(self):
        m = b.siim_rle_to_mask("3 2 4 1", 4, 4)  # column-major relative runs
        flat = m.T.reshape(-1)
        self.assertEqual(list(np.where(flat)[0]), [3, 4, 9])

    def test_loader_excludes_locked_ids_and_labels_pneumothorax(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "siim"
            for iid in ("1.2.3", "1.2.4", "1.2.5"):
                _png(d / "png" / f"{iid}.png", size=64)
            (d / "train-rle.csv").write_text("ImageId, EncodedPixels\n1.2.3, 100 50\n1.2.4, -1\n1.2.5, -1\n")
            man = root / "test_manifest.jsonl"
            man.write_text(json.dumps({"patient_id": "siim_1.2.5"}) + "\n" + json.dumps({"patient_id": "cx_9"}) + "\n")
            recs = b.load_siim_full_local(d, img_cache_dir=str(root / "cache"),
                                          exclude_image_ids=b.load_locked_siim_ids(man))
            by = {r["patient_id"]: r for r in recs}
            self.assertEqual(set(by), {"siim_1.2.3", "siim_1.2.4"})
            self.assertEqual({f["label"] for f in by["siim_1.2.3"]["findings"]}, {"Pneumothorax"})
            self.assertTrue(by["siim_1.2.4"]["siim_negative"])
            self.assertEqual(canonical_source(by["siim_1.2.3"]["source"]), "SIIM")


class TestTwinRemovalMultiSource(unittest.TestCase):
    def test_rsna_training_twins_of_siim_validation_are_removed(self):
        from execution.remove_val_twins import remove_val_twins
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _png(d / "v.png", 30)
            _png(d / "t1.png", 30)   # twin of the validation image
            _png(d / "t2.png", 200)
            val = [{"source": "SIIM-Pneumothorax-full", "image_path": str(d / "v.png"), "patient_id": "siim_x"}]
            train = [{"source": "RSNA-Pneumonia", "image_path": str(d / "t1.png"), "patient_id": "nih_1"},
                     {"source": "NIH-CXR14", "image_path": str(d / "t2.png"), "patient_id": "nih_2"}]
            (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val))
            (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
            rep = remove_val_twins(d, ("SIIM",), ("NIH-CXR14", "RSNA"), workers=1)
            self.assertEqual(rep["removed_train_patients"], ["nih_1"])
            kept = [json.loads(x)["patient_id"] for x in (d / "train.jsonl").read_text().splitlines()]
            self.assertEqual(kept, ["nih_2"])


if __name__ == "__main__":
    unittest.main()


class TestQualityFilter(unittest.TestCase):
    def test_blank_unreadable_conflicting_duplicates_and_val_copies(self):
        from execution.quality_filter import image_quality, quality_filter
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rng = np.random.default_rng(0)

            def img(name, seed):
                a = np.random.default_rng(seed).integers(20, 230, (64, 64)).astype(np.uint8)
                Image.fromarray(a).save(d / name)
                return str(d / name)
            good = img("good.png", 1)
            dup_a, dup_b = img("dup_a.png", 2), str(d / "dup_b.png")
            (d / "dup_b.png").write_bytes((d / "dup_a.png").read_bytes())
            same_a, same_b = img("same_a.png", 3), str(d / "same_b.png")
            (d / "same_b.png").write_bytes((d / "same_a.png").read_bytes())
            leak, val_img = img("leak.png", 4), str(d / "val.png")
            (d / "val.png").write_bytes((d / "leak.png").read_bytes())
            Image.fromarray(np.full((64, 64), 128, np.uint8)).save(d / "blank.png")
            (d / "broken.png").write_bytes(b"not an image")
            Image.fromarray(np.full((64, 64), 255, np.uint8)).save(d / "val_blank.png")
            self.assertIsNone(image_quality(good)[1])
            self.assertEqual(image_quality(str(d / "blank.png"))[1], "blank_low_std")
            self.assertEqual(image_quality(str(d / "broken.png"))[1], "unreadable")
            # 16-bit radiographs (PadChest) are rescaled, not clipped to 8 bits and mistaken for saturated images.
            a16 = (np.random.default_rng(5).integers(2000, 60000, (64, 64))).astype(np.uint16)
            Image.fromarray(a16).save(d / "img16.png")
            self.assertIsNone(image_quality(str(d / "img16.png"))[1])
            cx = lambda p, labels, pid: {"source": "CheXpert", "image_path": p, "labels": labels,  # noqa: E731
                                         "patient_id": pid}
            train = [cx(good, ["Edema"], "1"), cx(good, ["Edema"], "1"),  # oversampled copy of one image: kept
                     cx(dup_a, ["Edema"], "2"), cx(dup_b, [], "3"),          # same pixels, contradicting labels
                     cx(same_a, ["Effusion"], "4"), cx(same_b, ["Effusion"], "5"),  # same pixels, same labels
                     cx(leak, ["Edema"], "6"), cx(str(d / "blank.png"), ["Edema"], "7"),
                     cx(str(d / "broken.png"), [], "8")]
            val = [cx(val_img, [], "9"), cx(str(d / "val_blank.png"), [], "10")]
            (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
            (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val))
            rep = quality_filter(d, workers=1)
            kept = [Path(json.loads(x)["image_path"]).name for x in (d / "train.jsonl").read_text().splitlines()]
            self.assertEqual(kept, ["good.png", "good.png", "same_a.png"])
            vkept = [Path(json.loads(x)["image_path"]).name for x in (d / "val.jsonl").read_text().splitlines()]
            self.assertEqual(vkept, ["val.png"])
            self.assertEqual(rep["reasons"]["train:duplicate_conflicting_labels"], 2)
            self.assertEqual(rep["reasons"]["train:identical_to_validation_image"], 1)
            with self.assertRaises(FileExistsError):
                quality_filter(d, workers=1)
