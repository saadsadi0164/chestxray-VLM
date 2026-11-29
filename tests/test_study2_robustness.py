"""Study 2 robustness: NIH test-twin patient exclusion, resilient streaming, NIH exclusion before sampling,
trainer run deadline."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from execution import build_rulebook_dataset as brd
from execution import nih_test_twins as ntt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _noise_png(path: Path, seed: int, size: int = 96) -> None:
    rng = np.random.default_rng(seed)
    small = (rng.random((12, 12)) * 255).astype(np.uint8)
    Image.fromarray(small, "L").resize((size, size), Image.BILINEAR).save(path)


def _nih_tree(root: Path, entries: list[tuple[str, str, int]], train_val: set[str]) -> None:
    """entries: (image name, patient id, image seed)."""
    img_dir = root / "images_001" / "images"
    img_dir.mkdir(parents=True)
    with open(root / "Data_Entry_2017_v2020.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Image Index", "Finding Labels", "Follow-up #", "Patient ID", "Patient Age", "Patient Gender",
                    "View Position", "OriginalImage[Width", "Height]", "OriginalImagePixelSpacing[x", "y]"])
        for name, pid, seed in entries:
            w.writerow([name, "Effusion", 0, pid, 50, "M", "PA", 1024, 1024, 0.14, 0.14])
            _noise_png(img_dir / name, seed)
    (root / "train_val_list.txt").write_text("\n".join(sorted(train_val)) + "\n")


def _locked(root: Path, seeds: list[int]) -> tuple[Path, Path, Path]:
    imgs = root / "test_images"
    imgs.mkdir(parents=True)
    rows = []
    for k, seed in enumerate(seeds):
        name = f"test_{k:04d}.png"
        _noise_png(imgs / name, seed, size=64)  # different resolution than the NIH copy
        rows.append({"study_id": f"siim_test_{k}", "image_path": f"test_images/{name}", "source": "SIIM-Pneumothorax-test"})
    man = root / "test_manifest.jsonl"
    man.write_text("".join(json.dumps(r) + "\n" for r in rows))
    held = root / "heldout_patient_ids.json"
    held.write_text(json.dumps(["chexpert_p1", "padchest_p2"]))
    return man, imgs, held


class TestNihTestTwins(unittest.TestCase):
    def test_twin_patient_excluded_with_all_images_and_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [("00000007_000.png", "7", 1001), ("00000007_001.png", "7", 1002),
                       ("00000008_000.png", "8", 1003), ("00000009_000.png", "9", 1004),
                       ("00000010_000.png", "10", 1005)]
            # 00000010 is in test_list (not train_val): never used for training, so never scanned.
            _nih_tree(root / "nih", entries, {e[0] for e in entries} - {"00000010_000.png"})
            man, imgs, held = _locked(root / "locked", [1001, 1005, 77777])
            rep = ntt.find_nih_test_twins(root / "nih", man, imgs, workers=1)
            self.assertEqual(rep["nih_train_val_images_scanned"], 4)
            self.assertEqual(rep["excluded_nih_patients"], ["nih_7"])
            self.assertEqual(rep["matched_test_studies"], ["siim_test_0"])
            self.assertEqual(rep["matched_test_studies_by_source"], {"SIIM-Pneumothorax-test": 1})
            self.assertEqual(rep["test_studies_by_source"], {"SIIM-Pneumothorax-test": 3})
            out_rep, out_ex = root / "rep.json", root / "ex.json"
            rc = ntt.main(["--nih-root", str(root / "nih"), "--manifest", str(man), "--images-dir", str(imgs),
                           "--heldout-patient-ids", str(held), "--out-report", str(out_rep),
                           "--out-exclusions", str(out_ex), "--workers", "2"])
            self.assertEqual(rc, 0)
            merged = json.loads(out_ex.read_text())["patient_ids"]
            self.assertEqual(merged, ["chexpert_p1", "nih_7", "padchest_p2"])
            # Merged list is accepted by the trainer's strict parser.
            from execution.vision_data import load_strict_excluded_patient_ids
            self.assertIn("nih_7", load_strict_excluded_patient_ids(out_ex))
            with self.assertRaises(FileExistsError):
                ntt.main(["--nih-root", str(root / "nih"), "--manifest", str(man), "--images-dir", str(imgs),
                          "--heldout-patient-ids", str(held), "--out-report", str(out_rep),
                          "--out-exclusions", str(out_ex)])

    def test_no_twins_and_unreadable_fraction_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [(f"{i:08d}_000.png", str(i), 2000 + i) for i in range(1, 5)]
            _nih_tree(root / "nih", entries, {e[0] for e in entries})
            man, imgs, held = _locked(root / "locked", [99999])
            rep = ntt.find_nih_test_twins(root / "nih", man, imgs, workers=1)
            self.assertEqual(rep["excluded_nih_patients"], [])
            (root / "nih" / "images_001" / "images" / "00000001_000.png").write_bytes(b"not a png")
            rc = ntt.main(["--nih-root", str(root / "nih"), "--manifest", str(man), "--images-dir", str(imgs),
                           "--heldout-patient-ids", str(held), "--out-report", str(root / "r.json"),
                           "--out-exclusions", str(root / "e.json"), "--workers", "1"])
            self.assertEqual(rc, 1)  # 1 of 4 unreadable > 1%

    def test_empty_heldout_list_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _nih_tree(root / "nih", [("00000001_000.png", "1", 5)], {"00000001_000.png"})
            man, imgs, held = _locked(root / "locked", [6])
            held.write_text("[]")
            with self.assertRaises(ValueError):
                ntt.main(["--nih-root", str(root / "nih"), "--manifest", str(man), "--images-dir", str(imgs),
                          "--heldout-patient-ids", str(held), "--out-report", str(root / "r.json"),
                          "--out-exclusions", str(root / "e.json")])


class TestNihExclusionBeforeSampling(unittest.TestCase):
    def test_excluded_patient_never_sampled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [(f"{i:08d}_000.png", str(i), 3000 + i) for i in range(1, 6)]
            _nih_tree(root / "nih", entries, {e[0] for e in entries})
            recs = brd.load_nih_cxr14_local(root / "nih", max_samples=100, img_cache_dir=str(root / "cache"),
                                            image_size=64, exclude_patient_ids={"nih_3", "chexpert_x"})
            pids = {r["patient_id"] for r in recs}
            self.assertNotIn("nih_3", pids)
            self.assertEqual(pids, {"nih_1", "nih_2", "nih_4", "nih_5"})
            self.assertFalse(any("00000003" in r["image_path"] for r in recs))


class _FakeStream:
    """Rows 0..n-1; `fail_at` maps row index -> remaining failures there (shared across instances)."""

    def __init__(self, n, fail_at, with_state, opened, start=0):
        self.n, self.fail_at, self.with_state, self.opened, self.start = n, fail_at, with_state, opened, start
        self.pos = start
        self.skips = []

    def skip(self, k):
        s = _FakeStream(self.n, self.fail_at, self.with_state, self.opened, start=k)
        s.skips = self.skips + [k]
        self.opened.append(("skip", k))
        return s

    def __iter__(self):
        while self.pos < self.n:
            if self.fail_at.get(self.pos, 0) > 0:
                self.fail_at[self.pos] -= 1
                raise ConnectionError(f"boom at {self.pos}")
            v = self.pos
            self.pos += 1
            yield {"i": v}

    def __getattr__(self, name):
        if name in ("state_dict", "load_state_dict") and not self.__dict__.get("with_state"):
            raise AttributeError(name)
        if name == "state_dict":
            return lambda: {"pos": self.pos}
        if name == "load_state_dict":
            def _load(st):
                self.pos = st["pos"]
                self.opened.append(("state", st["pos"]))
            return _load
        raise AttributeError(name)


class TestResilientStream(unittest.TestCase):
    def _run(self, n, fail_at, with_state, open_failures=0, **kw):
        opened, waits = [], []
        state = {"open_fail": open_failures}

        def make():
            if state["open_fail"]:
                state["open_fail"] -= 1
                raise OSError("metadata fetch failed")
            opened.append(("open", None))
            return _FakeStream(n, fail_at, with_state, opened)

        out = [r["i"] for _, r in brd._resilient_stream(make, sleep=waits.append, **kw)]
        return out, opened, waits

    def test_resumes_without_duplicates_or_gaps(self):
        for with_state in (True, False):
            with self.subTest(with_state=with_state):
                out, opened, waits = self._run(50, {10: 1, 30: 1}, with_state)
                self.assertEqual(out, list(range(50)))
                self.assertEqual(waits, [15.0, 30.0])  # exponential backoff
                if with_state:
                    self.assertIn(("state", 10), opened)
                    self.assertNotIn("skip", [o[0] for o in opened])
                else:
                    self.assertIn(("skip", 10), opened)

    def test_open_failure_is_retried(self):
        out, _, waits = self._run(5, {}, True, open_failures=2)
        self.assertEqual(out, list(range(5)))
        self.assertEqual(len(waits), 2)

    def test_outage_spanning_one_backoff_keeps_the_row(self):
        for with_state in (True, False):
            with self.subTest(with_state=with_state):
                out, _, _ = self._run(20, {7: 2}, with_state)  # two failures at the same row: not corrupt
                self.assertEqual(out, list(range(20)))

    def test_corrupt_row_skipped_after_repeated_failures(self):
        for with_state in (True, False):
            with self.subTest(with_state=with_state):
                out, opened, _ = self._run(20, {7: 99}, with_state)
                self.assertEqual(out, [i for i in range(20) if i != 7])
                self.assertIn(("skip", 8), opened)

    def test_exhausted_retries_raise_and_budget_resets_on_progress(self):
        with self.assertRaises(ConnectionError):
            self._run(20, {3: 1, 4: 1, 5: 1}, True, max_retries=2)
        out, _, _ = self._run(60, {3: 1, 20: 1, 40: 1}, True, max_retries=1, progress_reset_rows=10)
        self.assertEqual(out, list(range(60)))

    def test_backoff_is_capped(self):
        _, _, waits = self._run(30, {i: 1 for i in range(0, 24, 3)}, True, max_retries=10,
                                progress_reset_rows=10**6, max_wait_seconds=100)
        self.assertEqual(max(waits), 100)


class TestRemoveValTwins(unittest.TestCase):
    def test_nih_patient_twinning_siim_val_removed_from_train_only(self):
        from execution.remove_val_twins import main as rvt_main, remove_val_twins
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            imgs = d / "img"; imgs.mkdir()
            for name, seed in (("siim_v0.png", 41), ("siim_v1.png", 42), ("nih_a0.png", 41), ("nih_a1.png", 77),
                               ("nih_b0.png", 88), ("cx0.png", 41)):
                _noise_png(imgs / name, seed, size=96 if name.startswith("nih") else 64)
            train = [
                {"source": "NIH-CXR14", "patient_id": "nih_1", "image_path": str(imgs / "nih_a0.png")},
                {"source": "NIH-CXR14", "patient_id": "nih_1", "image_path": str(imgs / "nih_a1.png")},
                {"source": "NIH-CXR14", "patient_id": "nih_2", "image_path": str(imgs / "nih_b0.png")},
                {"source": "CheXpert", "patient_id": "chexpert_patient00001", "image_path": str(imgs / "cx0.png")},
            ]
            val = [{"source": "SIIM-Pneumothorax-train", "patient_id": "siim_v0", "image_path": str(imgs / "siim_v0.png")},
                   {"source": "SIIM-Pneumothorax-train", "patient_id": "siim_v1", "image_path": str(imgs / "siim_v1.png")}]
            (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
            (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val))
            val_before = (d / "val.jsonl").read_bytes()
            rep = remove_val_twins(d, workers=1)
            self.assertEqual(rep["removed_train_patients"], ["nih_1"])
            kept = [json.loads(x) for x in (d / "train.jsonl").read_text().splitlines()]
            self.assertEqual([r["patient_id"] for r in kept], ["nih_2", "chexpert_patient00001"])  # CheXpert kept
            self.assertEqual((d / "val.jsonl").read_bytes(), val_before)
            self.assertTrue((d / "train.jsonl.pre_valtwin").is_file())
            self.assertTrue((d / "val_twin_removed.json").is_file())
            with self.assertRaises(FileExistsError):
                rvt_main(["--data-dir", str(d)])


class TestTrainerDeadline(unittest.TestCase):
    def tearDown(self) -> None:
        import execution.train_vision_core as tvc
        tvc.configure_schedule()

    def _train(self, deadline_offset):
        import execution.train_vision_core as tvc
        from test_train_vision_core import build_valid_dataset, make_tiny_dinov2_backbone
        tvc.configure_schedule(2, 2, 1e-5, 2.0, "source_stratified")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        ds = build_valid_dataset(root)
        import time as _t
        t0 = _t.time()
        res = tvc.run_training(ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], root / "run", seed=7,
                               batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                               backbone=make_tiny_dinov2_backbone(seed=5), dropout_p=0.0,
                               deadline_unix=None if deadline_offset is None else t0 + deadline_offset)
        gng = json.loads((root / "run" / "go_no_go.json").read_text())
        epochs = [json.loads(x) for x in (root / "run" / "epoch_metrics.jsonl").read_text().splitlines() if x.strip()]
        return res, gng, epochs

    def test_deadline_stops_after_first_epoch_and_finalizes(self):
        res, gng, epochs = self._train(0.0)  # deadline already reached after epoch 0
        self.assertEqual(len(epochs), 1)
        sched = gng["training_schedule"]
        self.assertTrue(sched["truncated_by_deadline"])
        self.assertEqual((sched["epochs_completed"], sched["planned_epochs"]), (1, 4))
        self.assertEqual(sched["deadline_stop"]["stopped_before_epoch"], 1)
        self.assertEqual(res["deadline_stop"]["stopped_before_epoch"], 1)
        self.assertIn("vision_core_sha256", gng)

    def test_far_deadline_and_no_deadline_run_full_schedule(self):
        for off in (10_000.0, None):
            with self.subTest(offset=off):
                _, gng, epochs = self._train(off)
                self.assertEqual([e["stage"] for e in epochs], ["A", "A", "B", "B"])
                self.assertFalse(gng["training_schedule"]["truncated_by_deadline"])


if __name__ == "__main__":
    unittest.main()
