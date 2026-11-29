"""ChestX-Det mask-fallback guards, vision supervision mask, and train/val de-duplication."""

from __future__ import annotations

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
from execution.train_rulebook_vlm import AUX_CLASS_TO_IDX, _sample_to_aux_mask
from execution.vision_data import _validate_record_metadata, vision_aux_mask
from execution.vision_metrics import _extract_group_observations


def _label_img(ids: list[int]) -> Image.Image:
    arr = np.full((64, 64), 255, dtype=np.uint8)
    for k, cid in enumerate(ids):
        arr[2 + 12 * k : 12 + 12 * k, 2:12] = cid  # 100-pixel block per ID
    return Image.fromarray(arr, mode="L")


def _fake_stream(label_sets: list[list[int]]):
    rows = [{"image": Image.new("L", (64, 64), 80), "mask": Image.new("RGB", (64, 64)), "label": _label_img(s)}
            for s in label_sets]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: iter(rows)
    return fake


# Mask IDs: 255 only (normal), 3+5 (Consolidation+Effusion), 12 only, 12+5, 4 (Diffuse Nodule)
LABEL_SETS = [[], [3, 5], [12], [12, 5], [4]]


class TestChestXDetFallbackGuards(unittest.TestCase):
    def _load(self, official):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(sys.modules, {"datasets": _fake_stream(LABEL_SETS)}), \
                mock.patch.object(brd, "_fetch_official_chestx_det_json", return_value=official):
            return brd.load_chestx_det_hf(img_cache_dir=tmp, split="train", vision_cache=True)

    def _check_fallback(self, recs):
        # The ID-12-only study is dropped (it would otherwise be read as Normal); 4 remain.
        self.assertEqual(len(recs), 4)
        ids = [r["patient_id"] for r in recs]
        self.assertNotIn("chestxdet_train_000002", ids)
        self.assertIn("chestxdet_train_000003", ids)  # ID 12 + Effusion is kept
        for r in recs:
            self.assertEqual(r["unannotated_labels"], ["Nodule", "Pneumothorax"])
        by_id = {r["patient_id"]: sorted({f["label"] for f in r["findings"]}) for r in recs}
        self.assertEqual(by_id["chestxdet_train_000000"], [])
        self.assertEqual(by_id["chestxdet_train_000001"], ["Consolidation", "Effusion"])
        self.assertEqual(by_id["chestxdet_train_000003"], ["Effusion"])
        self.assertEqual(by_id["chestxdet_train_000004"], ["Nodule"])  # Diffuse Nodule alias

    def test_fallback_when_official_json_unavailable(self):
        self._check_fallback(self._load(None))

    def test_fallback_when_official_order_does_not_match(self):
        mismatched = [{"file_name": f"{i}.png", "syms": ["Cardiomegaly"], "boxes": [[1, 1, 5, 5]]} for i in range(5)]
        self._check_fallback(self._load(mismatched))

    def test_verified_official_path_has_no_fallback_guards(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(sys.modules, {"datasets": _fake_stream([[], [], []])}), \
                mock.patch.object(brd, "_fetch_official_chestx_det_json",
                                  return_value=[{"file_name": f"{100 + i}.png", "syms": [], "boxes": []} for i in range(3)]):
            recs = brd.load_chestx_det_hf(img_cache_dir=tmp, split="train", vision_cache=True)
        self.assertEqual(len(recs), 3)
        for r in recs:
            self.assertNotIn("unannotated_labels", r)
        self.assertEqual([r["patient_id"] for r in recs], ["chestxdet_100", "chestxdet_101", "chestxdet_102"])

    def test_unannotated_labels_reach_the_jsonl_sample(self):
        rec = {"source": "ChestX-Det-train", "patient_id": "chestxdet_train_000004", "group_id": "g",
               "image_path": "x.png", "findings": [{"label": "Nodule", "zone": "right upper zone"}],
               "unannotated_labels": ["Pneumothorax", "Nodule"]}
        out = brd.format_vlm_chat_sample(rec, mode="pure", format_version="v3")
        self.assertEqual(out["unannotated_labels"], ["Nodule", "Pneumothorax"])
        self.assertEqual(out["labels"], ["Nodule"])
        plain = brd.format_vlm_chat_sample({k: v for k, v in rec.items() if k != "unannotated_labels"},
                                           mode="pure", format_version="v3")
        self.assertNotIn("unannotated_labels", plain)


def _row(pid="chestxdet_train_000001", labels=None, unannotated=("Nodule", "Pneumothorax"), source="ChestX-Det-train"):
    r = {"source": source, "patient_id": pid, "group_id": "", "image_path": "a.png", "labels": list(labels or [])}
    if unannotated is not None:
        r["unannotated_labels"] = list(unannotated)
    return r


class TestVisionMaskAndValidation(unittest.TestCase):
    def test_mask_zeroes_unannotated_even_when_positive(self):
        rec = _row(labels=["Nodule", "Mass"])
        m = vision_aux_mask(rec)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Nodule"]].item(), 0.0)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Pneumothorax"]].item(), 0.0)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Mass"]].item(), 1.0)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Effusion"]].item(), 1.0)
        self.assertEqual(m[AUX_CLASS_TO_IDX["Normal"]].item(), 1.0)

    def test_mask_unchanged_without_unannotated_labels(self):
        for src, unc, labels in (("CheXpert", ["Edema"], ["Effusion"]), ("SIIM", None, ["Pneumothorax"]),
                                 ("PadChest-GR", None, []), ("ChestX-Det-train", None, ["Mass"])):
            rec = {"source": src, "labels": labels, "uncertain_labels": unc}
            self.assertTrue(np.array_equal(vision_aux_mask(rec).numpy(),
                                           _sample_to_aux_mask(src, unc, positive_labels=labels).numpy()))

    def test_fallback_id_requires_guards(self):
        ok = _row()
        _validate_record_metadata(ok, 0, "train", frozenset(), Counter())
        for bad in (_row(unannotated=None), _row(unannotated=["Nodule"]), _row(unannotated=[])):
            with self.assertRaisesRegex(ValueError, "without the mask-fallback guards"):
                _validate_record_metadata(bad, 0, "train", frozenset(), Counter())
        # Non-fallback ChestX-Det ids (official file names) need no guards
        _validate_record_metadata(_row(pid="chestxdet_36200", unannotated=None), 0, "train", frozenset(), Counter())

    def test_invalid_unannotated_entries_rejected(self):
        for bad in (["Normal", "Nodule", "Pneumothorax"], ["Nodule", "Pneumothorax", "NotAClass"]):
            with self.assertRaisesRegex(ValueError, "unannotated_labels"):
                _validate_record_metadata(_row(unannotated=bad), 0, "train", frozenset(), Counter())
        bad = _row()
        bad["unannotated_labels"] = "Nodule"
        with self.assertRaisesRegex(ValueError, "must be a list"):
            _validate_record_metadata(bad, 0, "train", frozenset(), Counter())

    def test_nodule_mass_group_skips_guarded_negatives(self):
        recs = [
            _row(pid="chestxdet_train_000001", labels=[]),            # Mass neg, Nodule unknown -> skipped
            _row(pid="chestxdet_train_000002", labels=["Mass"]),      # Mass pos -> 1
            _row(pid="chestxdet_train_000003", labels=["Nodule"]),    # Nodule unknown, Mass neg -> skipped
            {"source": "PadChest-GR", "patient_id": "p1", "labels": [], "image_path": "b.png"},  # both annotated -> 0
        ]
        y, _, pk, _ = _extract_group_observations(recs, None, "Nodule/Mass")
        self.assertEqual(list(zip(pk, y)), [("chestxdet_train_000002", 1), ("p1", 0)])
        y_ptx, _, pk_ptx, _ = _extract_group_observations(recs, None, "Pneumothorax")
        self.assertEqual(pk_ptx, ["p1"])


class TestRemoveTestDuplicates(unittest.TestCase):
    def _setup(self, root: Path):
        data = root / "ds"
        data.mkdir()
        train = [{"image_path": "/w/a.png", "mode": "pure"}, {"image_path": "/w/a.png", "mode": "cad_reject"},
                 {"image_path": "/w/b.png"}, {"image_path": "/w/c.png"}]
        val = [{"image_path": "/w/d.png"}, {"image_path": "/w/e.png"}]
        (data / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train), encoding="utf-8")
        (data / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val), encoding="utf-8")
        report = {"exact_match_count": 1, "perceptual_match_count": 2,
                  "exact_matches": [{"compare_image_path": "/w/a.png"}],
                  "perceptual_matches": [{"compare_image_path": "/w/a.png"}, {"compare_image_path": "/w/e.png"}]}
        rp = root / "rep.json"
        rp.write_text(json.dumps(report), encoding="utf-8")
        return data, rp

    def test_removes_all_rows_of_flagged_images_and_keeps_backups(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, rp = self._setup(Path(tmp))
            original_train = (data / "train.jsonl").read_text(encoding="utf-8")
            summary = remove_flagged_rows(rp, data)
            self.assertEqual(summary["flagged_unique_images"], 2)
            self.assertEqual(summary["splits"]["train.jsonl"], {"rows_before": 4, "rows_after": 2, "rows_removed": 2})
            self.assertEqual(summary["splits"]["val.jsonl"], {"rows_before": 2, "rows_after": 1, "rows_removed": 1})
            kept = [json.loads(l)["image_path"] for l in (data / "train.jsonl").read_text().splitlines()]
            self.assertEqual(kept, ["/w/b.png", "/w/c.png"])
            self.assertEqual((data / "train.jsonl.pre_dedup").read_text(encoding="utf-8"), original_train)
            self.assertTrue((data / "dedup_removed.json").is_file())
            with self.assertRaises(FileExistsError):
                remove_flagged_rows(rp, data)

    def test_fails_when_flagged_image_missing_from_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, rp = self._setup(Path(tmp))
            rep = json.loads(rp.read_text())
            rep["perceptual_matches"].append({"compare_image_path": "/w/zzz.png"})
            rp.write_text(json.dumps(rep))
            before = (data / "train.jsonl").read_text()
            with self.assertRaisesRegex(ValueError, "not found"):
                remove_flagged_rows(rp, data)
            self.assertEqual((data / "train.jsonl").read_text(), before)
            self.assertFalse((data / "train.jsonl.pre_dedup").exists())

    def test_clean_report_changes_nothing_but_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, rp = self._setup(Path(tmp))
            rp.write_text(json.dumps({"exact_match_count": 0, "perceptual_match_count": 0,
                                      "exact_matches": [], "perceptual_matches": []}))
            summary = remove_flagged_rows(rp, data)
            self.assertEqual(summary["splits"]["train.jsonl"]["rows_removed"], 0)
            self.assertEqual(summary["splits"]["val.jsonl"]["rows_removed"], 0)


class TestRgbaImages(unittest.TestCase):
    def test_opaque_rgba_accepted_and_identical_to_rgb_after_preprocessing(self):
        from execution.vision_core import preprocess_to_rgb_image
        from execution.vision_data import _verify_and_hash_image
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 256, (512, 400, 3), dtype=np.uint8)
        alpha = np.full((512, 400, 1), 255, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "opaque.png"
            Image.fromarray(np.concatenate([rgb, alpha], axis=2), mode="RGBA").save(p)
            _verify_and_hash_image(p, {})
            same = np.array_equal(np.asarray(preprocess_to_rgb_image(p)),
                                  np.asarray(preprocess_to_rgb_image(Image.fromarray(rgb, mode="RGB"))))
            self.assertTrue(same)

    def test_transparent_rgba_rejected(self):
        from execution.vision_data import _verify_and_hash_image
        arr = np.full((512, 400, 4), 200, dtype=np.uint8)
        arr[0, 0, 3] = 254
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "transparent.png"
            Image.fromarray(arr, mode="RGBA").save(p)
            with self.assertRaisesRegex(ValueError, "transparent pixels"):
                _verify_and_hash_image(p, {})

    def test_other_modes_still_rejected(self):
        from execution.vision_data import _verify_and_hash_image
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "la.png"
            Image.new("LA", (512, 400)).save(p)
            with self.assertRaisesRegex(ValueError, "Unsupported image mode"):
                _verify_and_hash_image(p, {})


if __name__ == "__main__":
    unittest.main()
