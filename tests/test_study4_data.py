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
        _png(root / "images" / n, 40 + (7 * i) % 200)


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


class TestMoreSources(unittest.TestCase):
    def test_chestx_det_official_reads_train_split_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "cxdet"
            _png(d / "train" / "100.png")
            _png(d / "train" / "101.png")
            _png(d / "test" / "200.png")
            (d / "ChestX_Det_train.json").write_text(json.dumps([
                {"file_name": "100.png", "syms": ["Cardiomegaly", "Diffuse Nodule"], "boxes": [], "polygons": []},
                {"file_name": "101.png", "syms": [], "boxes": [], "polygons": []},
                {"file_name": "200.png", "syms": ["Effusion"], "boxes": [], "polygons": []}]))
            from unittest.mock import patch
            import hashlib
            sha = hashlib.sha256((d / "ChestX_Det_train.json").read_bytes()).hexdigest()
            with self.assertRaises(ValueError):  # not the official file -> refused
                b.load_chestx_det_official(d, img_cache_dir=str(root / "c"))
            # labels kept outside the image dataset (as on Kaggle), passed explicitly
            ext = root / "labels" / "ChestX_Det_train.json"
            ext.parent.mkdir()
            ext.write_bytes((d / "ChestX_Det_train.json").read_bytes())
            (d / "ChestX_Det_train.json").unlink()
            with patch.object(b, "CHESTX_DET_TRAIN_JSON_SHA256", sha):
                with self.assertRaises(FileNotFoundError):
                    b.load_chestx_det_official(d, img_cache_dir=str(root / "c"))
                recs = b.load_chestx_det_official(d, img_cache_dir=str(root / "c"), labels_json=ext)
            self.assertEqual([r["patient_id"] for r in recs], ["chestxdet_official_100", "chestxdet_official_101"])
            self.assertEqual({f["label"] for f in recs[0]["findings"]}, {"Cardiomegaly", "Nodule"})
            self.assertEqual(canonical_source(recs[0]["source"]), "ChestX-Det")

    def test_fisabio_typical_and_negative_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lab").mkdir()
            (root / "lab" / "train_study_level.csv").write_text(
                "id,Negative for Pneumonia,Typical Appearance,Indeterminate Appearance,Atypical Appearance\n"
                "s1_study,0,1,0,0\ns2_study,1,0,0,0\ns3_study,0,0,1,0\n")
            (root / "lab" / "train_image_level.csv").write_text(
                "id,boxes,label,StudyInstanceUID\ni1_image,,,s1\ni1b_image,,,s1\ni2_image,,,s2\ni3_image,,,s3\n")
            for i in ("i1", "i1b", "i2", "i3"):
                _png(root / "img" / f"{i}.png")
            recs = b.load_fisabio_covid(root / "lab", root / "img", img_cache_dir=str(root / "c"))
            by = {r["patient_id"]: r for r in recs}
            self.assertEqual(set(by), {"fisabio_s1", "fisabio_s2"})  # one image per study, indeterminate unused
            self.assertEqual({f["label"] for f in by["fisabio_s1"]["findings"]}, {"Lung Opacity", "Pneumonia"})
            self.assertEqual(by["fisabio_s2"]["unannotated_labels"], ["Lung Opacity"])
            m = vision_aux_mask({"source": "FISABIO-COVID", "labels": [], "unannotated_labels": ["Lung Opacity"]})
            self.assertEqual((m[AUX_CLASS_TO_IDX["Pneumonia"]], m[AUX_CLASS_TO_IDX["Lung Opacity"]]), (1.0, 0.0))
            self.assertEqual(m[AUX_CLASS_TO_IDX["Effusion"]], 0.0)

    def test_supplementary_holdout_removes_every_record_of_held_patients(self):
        recs = [{"source": "RSNA-Pneumonia", "patient_id": f"nih_{i}", "findings": []} for i in range(400)]
        recs += [{"source": "NIH-CXR14", "patient_id": f"nih_{i}", "findings": []} for i in range(400)]
        keep, supp, held = b.split_supplementary(recs)
        self.assertTrue(20 <= len(held) <= 70)
        self.assertEqual(len(supp), len(held))
        self.assertFalse({r["patient_id"] for r in keep} & held)
        self.assertEqual(b.split_supplementary(recs)[2], held)  # deterministic

    def test_supplementary_summary(self):
        from execution.supplementary_eval import summarize
        rows = [{"study_id": "a", "source": "RSNA-Pneumonia", "labels": ["Lung Opacity", "Pneumonia"]},
                {"study_id": "b", "source": "RSNA-Pneumonia", "labels": []},
                {"study_id": "c", "source": "FISABIO-COVID", "labels": [], "unannotated_labels": ["Lung Opacity"]}]
        m = summarize(rows, {"a": ["Pneumonia"], "b": ["Edema"], "c": []})
        self.assertEqual(m["all: pneumonia sensitivity"]["rate"], 1.0)
        self.assertEqual(m["RSNA-Pneumonia: false alarm on normal radiographs"]["rate"], 1.0)
        self.assertNotIn("FISABIO-COVID: false alarm on normal radiographs", m)


class TestStudy4BuildEndToEnd(unittest.TestCase):
    """Runs the real dataset build (main) with every Study 4 flag the Kaggle runner passes, on small fixtures,
    including NIH patients that also have RSNA images (the case that stopped the first Kaggle data run)."""

    def test_main_with_all_study4_sources(self):
        import hashlib
        import sys
        import types
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(0)

            def pil(seed):
                return Image.fromarray(np.random.default_rng(seed).integers(20, 230, (96, 96)).astype(np.uint8))
            rows = []
            for p in range(1, 41):
                lab = {"No Finding": 3} if p % 3 == 0 else {"Edema": 3, "Cardiomegaly": 1 if p % 2 else 3,
                                                            "Atelectasis": 1, "No Finding": 2}
                rows.append({"Frontal/Lateral": 0, "Path": f"patient{p:05d}/study1", "image": pil(p), **lab})
            fake_datasets = types.SimpleNamespace(load_dataset=lambda *_a, **_kw: rows)

            nih = root / "nih"
            nih.mkdir()
            # second images of NIH patients 1-12 stay NIH-labelled: those patients then have NIH and RSNA images
            names = [(f"{i:08d}_000.png", str(i)) for i in range(1, 13)] + [(f"{i:08d}_001.png", str(i)) for i in range(1, 13)]
            _fake_nih(nih, names)
            rsna = root / "rsna"
            rsna.mkdir()
            with open(rsna / "stage_2_detailed_class_info.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["patientId", "class"])
                for i in range(1, 13):
                    w.writerow([f"r{i}", "Lung Opacity" if i % 2 else "Normal"])
            (rsna / "stage_2_train_labels.csv").write_text("patientId,x,y,width,height,Target\n")
            (root / "map.json").write_text(json.dumps(
                [{"img_id": f"{i:08d}_000.png", "subset_img_id": f"r{i}"} for i in range(1, 13)]))
            siim = root / "siim"
            for i in range(1, 9):
                _png(siim / "png" / f"1.2.{i}.png", 30 + 20 * i, size=64)
            (siim / "train-rle.csv").write_text("ImageId, EncodedPixels\n" + "".join(
                f"1.2.{i}, {'100 50' if i % 2 else '-1'}\n" for i in range(1, 9)))
            cx = root / "cxdet"
            for i in range(5):
                _png(cx / "train_data" / "train" / f"{100 + i}.png", 40 + 30 * i)
            cx_json = root / "ChestX_Det_train.json"
            cx_json.write_text(json.dumps([{"file_name": f"{100 + i}.png", "syms": ["Effusion"] if i % 2 else []}
                                           for i in range(5)]))
            fl, fi = root / "fis_lab", root / "fis_img"
            fl.mkdir()
            (fl / "train_study_level.csv").write_text(
                "id,Negative for Pneumonia,Typical Appearance,Indeterminate Appearance,Atypical Appearance\n"
                + "".join(f"s{i}_study,{int(i % 2 == 0)},{int(i % 2 == 1)},0,0\n" for i in range(1, 7)))
            (fl / "train_image_level.csv").write_text("id,boxes,label,StudyInstanceUID\n" + "".join(
                f"i{i}_image,,,s{i}\n" for i in range(1, 7)))
            for i in range(1, 7):
                _png(fi / f"i{i}.png", 25 + 25 * i)
            out = root / "out"
            argv = ["build_rulebook_dataset.py", "--chexpert-hf", "--siim-full-dir", str(siim),
                    "--rsna-dir", str(rsna), "--rsna-mapping-json", str(root / "map.json"),
                    "--source-val-ratio", "rsna=0", "--chestx-det-official-dir", str(cx),
                    "--chestx-det-labels-json", str(cx_json), "--source-val-ratio", "chestx-det=0",
                    "--fisabio-labels-dir", str(fl), "--fisabio-images-dir", str(fi),
                    "--source-val-ratio", "fisabio=0", "--supplementary-out", str(out / "supplementary_pneumonia.jsonl"),
                    "--format-version", "v3", "--max-normal-ratio", "0.20", "--min-class-count", "1",
                    "--no-strict-min-class", "--image-size", "512", "--vision-cache", "--siim-train-negatives",
                    "--max-oversample-factor", "5", "--val-ratio", "0.10", "--source-val-ratio", "padchest=0.25",
                    "--source-val-ratio", "nih=0", "--source-val-ratio", "chexpert-fresh=0.15",
                    "--nih-root", str(nih), "--max-nih", "20", "--max-chexpert", "40",
                    "--chexpert-u-ones", "Atelectasis,Edema,Cardiomegaly,Enlarged Cardiomediastinum",
                    "--parent-ecm-from-cardiomegaly", "--defer-chexpert-u-ones",
                    "--chexpert-fresh-after-patient", "10", "--img-cache-dir", str(root / "cache"),
                    "--out-dir", str(out)]
            sha = hashlib.sha256(cx_json.read_bytes()).hexdigest()
            with patch.dict(sys.modules, {"datasets": fake_datasets}), patch.object(sys, "argv", argv), \
                    patch.object(b, "CHESTX_DET_TRAIN_JSON_SHA256", sha), \
                    patch.object(b, "SUPPLEMENTARY_FRACTION", 0.25):
                b.main()
            train = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
            val = [json.loads(x) for x in (out / "val.jsonl").read_text().splitlines()]
            srcs = {canonical_source(r["source"]) for r in train}
            self.assertTrue({"CheXpert", "NIH-CXR14", "RSNA", "SIIM", "ChestX-Det", "FISABIO"} <= srcs, srcs)
            self.assertFalse({"RSNA", "NIH-CXR14", "ChestX-Det", "FISABIO"} & {canonical_source(r["source"]) for r in val})
            tr_p = {str(r["patient_id"]) for r in train}
            self.assertFalse(tr_p & {str(r["patient_id"]) for r in val})
            supp = [json.loads(x) for x in (out / "supplementary_pneumonia.jsonl").read_text().splitlines()]
            self.assertTrue(supp)
            self.assertFalse({r["patient_id"] for r in supp} & tr_p)

            # The runner's next steps on the same folder: twin removal, quality filter, preflight validation.
            from execution.quality_filter import quality_filter
            from execution.remove_val_twins import remove_val_twins
            from execution.vision_data import validate_and_split_inputs
            remove_val_twins(out, ("SIIM",), ("NIH-CXR14", "RSNA", "ChestX-Det"), workers=1)
            rep = quality_filter(out, workers=1)
            self.assertLess(rep["dropped_fraction"], 0.10)
            (root / "excl.json").write_text(json.dumps(["heldout_patient_x"]))
            res = validate_and_split_inputs(out / "train.jsonl", out / "val.jsonl", root / "excl.json",
                                            write_outputs=False)
            self.assertTrue(res["val_calib_records"])


class TestReviewFixes(unittest.TestCase):
    """Fixes from the independent Study 4 review (2026-12-02)."""

    def test_prune_and_supplementary_quality(self):
        from execution.quality_filter import prune_images, quality_filter
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            img = d / "cache"
            img.mkdir()
            for n in ("a", "b", "s", "orphan"):
                Image.fromarray(np.random.default_rng(len(n) + ord(n[0])).integers(20, 230, (32, 32)).astype(np.uint8)).save(img / f"{n}.png")
            Image.fromarray(np.full((32, 32), 128, np.uint8)).save(img / "s_blank.png")
            row = lambda n, src="CheXpert": {"source": src, "image_path": str(img / f"{n}.png"),  # noqa: E731
                                             "labels": [], "patient_id": n}
            (d / "train.jsonl").write_text(json.dumps(row("a")) + "\n")
            (d / "val.jsonl").write_text(json.dumps(row("b")) + "\n")
            (d / "supplementary_pneumonia.jsonl").write_text(
                json.dumps(dict(row("s", "RSNA-Pneumonia"), study_id="x1")) + "\n"
                + json.dumps(dict(row("s_blank", "RSNA-Pneumonia"), study_id="x2")) + "\n")
            rep = quality_filter(d, workers=1)
            self.assertEqual(list(rep["dropped_supplementary_images"].values()), ["blank_low_std"])
            self.assertEqual(len((d / "supplementary_pneumonia.jsonl").read_text().splitlines()), 1)
            res = prune_images(d, img)
            self.assertEqual(sorted(p.name for p in img.iterdir()), ["a.png", "b.png", "s.png"])
            self.assertEqual(res["deleted_unreferenced_images"], 2)

    def test_siim_blank_rle_and_dicom_over_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "siim"
            _png(d / "png" / "9.9.1.png", 90)
            _png(d / "masks" / "9.9.2.png", 255)  # a mask PNG is never taken for the X-ray
            _png(d / "png" / "9.9.2.png", 60)
            (d / "train-rle.csv").write_text("ImageId,EncodedPixels\n9.9.1,\n9.9.2,-1\n")
            recs = b.load_siim_full_local(d, img_cache_dir=str(root / "c"))
            self.assertEqual(len(recs), 2)
            self.assertTrue(all(r.get("siim_negative") for r in recs))

    def test_chestx_det_under_a_test_named_ancestor_and_empty_match(self):
        import hashlib
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "test" / "cxdet"  # an ancestor called "test" must not hide the images
            _png(root / "train" / "1.png")
            js = Path(tmp) / "ChestX_Det_train.json"
            js.write_text(json.dumps([{"file_name": "1.png", "syms": []}]))
            sha = hashlib.sha256(js.read_bytes()).hexdigest()
            with patch.object(b, "CHESTX_DET_TRAIN_JSON_SHA256", sha):
                self.assertEqual(len(b.load_chestx_det_official(root, img_cache_dir=str(Path(tmp) / "c"),
                                                                labels_json=js)), 1)
                js.write_text(json.dumps([{"file_name": "2.png", "syms": []}]))
            with patch.object(b, "CHESTX_DET_TRAIN_JSON_SHA256", hashlib.sha256(js.read_bytes()).hexdigest()):
                with self.assertRaises(RuntimeError):
                    b.load_chestx_det_official(root, img_cache_dir=str(Path(tmp) / "c"), labels_json=js)
