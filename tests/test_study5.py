"""Study 5 (STUDY5_PREREG.md): bug fixes and settings."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


class TestPadChestUnmappedFix(unittest.TestCase):
    def test_related_and_fallback_masks(self):
        from execution.build_rulebook_dataset import PADCHEST_OPACITY_FAMILY, padchest_unannotated_for
        self.assertEqual(padchest_unannotated_for(["costophrenic angle blunting"], set()), ["Effusion"])
        self.assertEqual(padchest_unannotated_for(["heart insufficiency"], {"Cardiomegaly"}), ["Edema", "Effusion"])
        self.assertEqual(padchest_unannotated_for(["scoliosis", "vertebral degenerative changes"], set()), [])
        self.assertEqual(padchest_unannotated_for(["vascular redistribution"], set()), ["Edema", "Lung Opacity"])
        self.assertEqual(padchest_unannotated_for(["callus rib fracture"], set()), [])  # "rib" as a word
        self.assertTrue(padchest_unannotated_for(["fibrotic band"], set()))  # "rib" inside a word is not bone

    def test_parent_ecm_unmasks_a_positive_parent(self):
        from execution.build_rulebook_dataset import apply_parent_ecm
        r = {"findings": [{"label": "Cardiomegaly", "zone": "z"}], "unannotated_labels": ["Enlarged Cardiomediastinum", "Edema"]}
        apply_parent_ecm([r])
        self.assertIn("Enlarged Cardiomediastinum", {f["label"] for f in r["findings"]})
        self.assertEqual(r["unannotated_labels"], ["Edema"])

    def test_unknown_label_masks_opacity_family(self):
        from execution.build_rulebook_dataset import PADCHEST_OPACITY_FAMILY, padchest_unannotated_for
        got = padchest_unannotated_for(["interstitial pattern"], {"Lung Opacity"})
        self.assertEqual(set(got), set(PADCHEST_OPACITY_FAMILY) - {"Lung Opacity"})

    def test_aliases_map_to_real_classes(self):
        from execution.build_rulebook_dataset import PADCHEST_ALIASES, PADCHEST_UNMAPPED_RELATED
        from execution.train_rulebook_vlm import AUX_CLASSES
        for v in list(PADCHEST_ALIASES.values()) + [c for t in PADCHEST_UNMAPPED_RELATED.values() for c in t]:
            self.assertIn(v, AUX_CLASSES)

    def test_unannotated_classes_are_masked_in_training(self):
        from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX
        from execution.vision_data import vision_aux_mask
        rec = {"source": "PadChest-GR", "labels": ["Cardiomegaly"], "unannotated_labels": ["Lung Opacity", "Pneumonia"]}
        m = vision_aux_mask(rec)
        self.assertEqual(float(m[AUX_CLASS_TO_IDX["Lung Opacity"]]), 0.0)
        self.assertEqual(float(m[AUX_CLASS_TO_IDX["Pneumonia"]]), 0.0)
        self.assertEqual(float(m[AUX_CLASS_TO_IDX["Cardiomegaly"]]), 1.0)


class TestExcludeUncertainScoring(unittest.TestCase):
    def test_uncertain_studies_not_counted_as_false_positives(self):
        from execution.calibrate_vision_core import FINDING_CLASSES
        from execution.two_stage import _listing_stats, fit_finding_thresholds
        rng = np.random.default_rng(0)
        n = 200
        c = "Pneumonia"
        j = FINDING_CLASSES.index(c)
        probs = rng.uniform(0.0, 0.2, (n, len(FINDING_CLASSES)))
        studies = []
        for i in range(n):
            pos, unc = i < 30, 30 <= i < 90
            probs[i, j] = 0.9 if (pos or unc) else 0.1
            studies.append({"gt_findings": [c] if pos else [], "gt_uncertain": [c] if unc else [],
                            "gt_is_normal": not pos})
        ref = probs[[not s["gt_findings"] for s in studies]]
        gate = {k: 0.05 for k in FINDING_CLASSES}
        t_plain = fit_finding_thresholds(studies, probs, ref, gate)[c]
        t_excl = fit_finding_thresholds(studies, probs, ref, gate, exclude_uncertain=True)[c]
        self.assertIsNotNone(t_excl)
        self.assertLessEqual(t_excl, t_plain)  # uncertain highs no longer push the threshold up
        scored = [{"pred_findings": [c] if probs[i, j] >= 0.5 else []} for i in range(n)]
        abn = [dict(s, gt_is_normal=False) for s in studies]
        p_plain = _listing_stats(scored, abn)["precision_per_finding"][c]
        p_excl = _listing_stats(scored, abn, exclude_uncertain=True)["precision_per_finding"][c]
        self.assertAlmostEqual(p_plain, 30 / 90, places=3)
        self.assertAlmostEqual(p_excl, 1.0, places=3)

    def test_calibration_reads_uncertain_and_unannotated(self):
        from execution.calibrate_vision_core import _normalize_record_study
        rec = {"source": "CheXpert", "patient_id": "chexpert_patient20000", "image_path": "/x/a.png", "study_id": "s1",
               "labels": ["Edema"], "uncertain_labels": ["Pneumonia", "Edema"], "unannotated_labels": ["Lung Opacity"]}
        st = _normalize_record_study(rec, 0, set(), require_image=False)
        self.assertEqual(st["gt_uncertain"], ["Lung Opacity", "Pneumonia"])
        self.assertEqual(st["gt_findings"], ["Edema"])


class TestDicomWindowThenInvert(unittest.TestCase):
    def test_monochrome1_windowed_before_inversion(self):
        try:
            import pydicom
            from pydicom.dataset import FileDataset, FileMetaDataset
            from pydicom.uid import ExplicitVRLittleEndian, generate_uid
        except ImportError:
            self.skipTest("pydicom missing")
        from execution.preprocess import _load_dicom_float32
        with tempfile.TemporaryDirectory() as tmp:
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = generate_uid()
            meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(f"{tmp}/a.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
            arr = np.linspace(0, 4095, 64 * 64).reshape(64, 64).astype(np.uint16)
            ds.Rows, ds.Columns, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 64, 64, 16, 12, 11
            ds.SamplesPerPixel, ds.PixelRepresentation = 1, 0
            ds.PhotometricInterpretation = "MONOCHROME1"
            ds.WindowCenter, ds.WindowWidth = 3000, 1000
            ds.PixelData = arr.tobytes()
            ds.save_as(f"{tmp}/a.dcm", write_like_original=False)
            out = _load_dicom_float32(f"{tmp}/a.dcm")
            inside = (arr >= 2500) & (arr <= 3500)
            self.assertGreater(len(np.unique(out[inside])), 100)  # the window's detail survives
            self.assertGreater(out[arr == 2500].mean(), out[arr == 3500].mean())  # inverted: high value -> dark


class TestJpegCache(unittest.TestCase):
    def test_8bit_saved_as_aspect_jpeg_and_16bit_stays_png(self):
        from PIL import Image
        from execution.preprocess import save_aspect_jpeg_or_png
        with tempfile.TemporaryDirectory() as tmp:
            img8 = Image.fromarray((np.random.default_rng(0).uniform(0, 255, (1000, 800))).astype(np.uint8))
            p, w, h = save_aspect_jpeg_or_png(img8, f"{tmp}/a.jpg")
            self.assertTrue(p.endswith(".jpg"))
            self.assertEqual(max(w, h), 512)
            self.assertEqual(Image.open(p).size, (w, h))
            self.assertAlmostEqual(w / h, 0.8, places=2)
            img16 = Image.fromarray((np.random.default_rng(0).uniform(0, 65535, (600, 600))).astype(np.uint16))
            p16, _, _ = save_aspect_jpeg_or_png(img16, f"{tmp}/b.jpg")
            self.assertTrue(p16.endswith(".png"))


class TestStudy5Script(unittest.TestCase):
    def test_study5_settings(self):
        s = (REPO / "scripts" / "run_kaggle_backup.sh").read_text()
        block = s[s.index("  5) #"):s.index("  *) echo")]
        self.assertIn("MAX_CHEXPERT=140000", block)
        self.assertIn("--padchest-unmapped-fix", block)
        self.assertIn("--exclude-uncertain", block)
        self.assertIn("USE_CHESTXDET=0", block)
        self.assertIn('DECISION_RULE="directives/STUDY5_PREREG.md"', block)
        self.assertIn("CHEXPERT_FRESH_AFTER_PATIENT=15810", block)

    def test_locked_test_accepts_study5_rule(self):
        from execution.run_backup_test import SUBSET_PREREG_FILENAMES
        self.assertIn("STUDY5_PREREG.md", SUBSET_PREREG_FILENAMES)


if __name__ == "__main__":
    unittest.main()
