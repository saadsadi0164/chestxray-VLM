"""Amendment 01 trainer options: schedule overrides, gamma_neg, source-stratified selection."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import execution.train_vision_core as tvc
from execution.train_rulebook_vlm import AUX_CLASSES, AUX_CLASS_TO_IDX
from execution.vision_metrics import PRIORITY_GROUPS, evaluate_val_select
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_train_vision_core import build_valid_dataset, make_tiny_dinov2_backbone  # noqa: E402


class TestConfigureSchedule(unittest.TestCase):
    def tearDown(self) -> None:
        tvc.configure_schedule()

    def test_defaults_reproduce_original(self):
        eff = tvc.configure_schedule()
        self.assertEqual(eff, {"stage_a_epochs": 2, "stage_b_epochs": 8, "stage_b_backbone_lr": 2e-5,
                               "asl_gamma_neg": 4.0, "selection_metric": "pooled"})
        self.assertEqual(tvc.TOTAL_EPOCHS, 10)

    def test_overrides_and_no_stacking(self):
        tvc.configure_schedule(4, 4, 1e-5, 2.0, "source_stratified")
        self.assertEqual((tvc.STAGE_A_EPOCHS, tvc.STAGE_B_EPOCHS, tvc.TOTAL_EPOCHS), (4, 4, 8))
        self.assertEqual(tvc.STAGE_B_BACKBONE_LR, 1e-5)
        self.assertEqual(tvc.ASL_GAMMA_NEG, 2.0)
        self.assertEqual(tvc.SELECTION_METRIC, "source_stratified")
        tvc.configure_schedule(stage_a_epochs=3)
        self.assertEqual((tvc.STAGE_A_EPOCHS, tvc.STAGE_B_EPOCHS), (3, 8))  # others back to defaults
        self.assertEqual(tvc.ASL_GAMMA_NEG, 4.0)

    def test_invalid_values_rejected(self):
        for kwargs in ({"stage_a_epochs": 0}, {"stage_b_epochs": 0}, {"stage_b_backbone_lr": 0.0},
                       {"asl_gamma_neg": -1.0}, {"selection_metric": "best"}):
            with self.assertRaises(ValueError):
                tvc.configure_schedule(**kwargs)

    def test_cli_parses_flags(self):
        args = tvc._parse_args(["--train-jsonl", "a", "--val-jsonl", "b", "--exclude-patients-json", "c",
                                "--output-dir", "d", "--stage-a-epochs", "4", "--stage-b-epochs", "4",
                                "--stage-b-backbone-lr", "1e-5", "--asl-gamma-neg", "2",
                                "--selection-metric", "source_stratified"])
        self.assertEqual((args.stage_a_epochs, args.stage_b_epochs, args.stage_b_backbone_lr,
                          args.asl_gamma_neg, args.selection_metric), (4, 4, 1e-5, 2.0, "source_stratified"))


class TestSourceStratifiedSelection(unittest.TestCase):
    def test_source_confound_scores_high_pooled_low_stratified(self):
        # Source A: all positives, high scores; source B: all negatives, low scores; within-source no signal.
        records, rows = [], []
        for i in range(40):
            src = "CheXpert" if i < 20 else "PadChest-GR-val"
            pos = (i < 18) or (20 <= i < 22)
            labels = list(PRIORITY_GROUPS[:1]) if pos else []
            records.append({"source": src, "patient_id": f"p{i}", "labels": labels, "uncertain_labels": []})
            base = 2.0 if src == "CheXpert" else -2.0
            rows.append([base + (0.01 * (i % 3))] * len(AUX_CLASSES))
        logits = torch.tensor(rows, dtype=torch.float32)
        pooled = evaluate_val_select(records, logits, allow_incomplete_slice=True, selection_metric="pooled")
        strat = evaluate_val_select(records, logits, allow_incomplete_slice=True, selection_metric="source_stratified")
        g = PRIORITY_GROUPS[0]
        self.assertGreater(pooled["groups"][g]["auroc"], 0.7)
        self.assertEqual(strat["selection_metric"], "source_stratified")
        self.assertLess(strat["source_stratified_auroc"]["groups"][g], 0.65)
        self.assertEqual(strat["pooled_mean_auroc"], pooled["selection_score"])
        self.assertEqual(strat["selection_score"], strat["source_stratified_auroc"]["mean_auroc"])
        self.assertLess(strat["selection_score"], pooled["selection_score"] - 0.1)
        with self.assertRaises(ValueError):
            evaluate_val_select(records, logits, allow_incomplete_slice=True, selection_metric="other")


class TestTinyRunWithAmendmentSchedule(unittest.TestCase):
    def tearDown(self) -> None:
        tvc.configure_schedule()

    def test_tiny_cpu_run_uses_overrides(self):
        tvc.configure_schedule(1, 1, 1e-5, 2.0, "source_stratified")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = build_valid_dataset(root)
            out = root / "run"
            seen_gamma = []
            real_loss = tvc.SourceMaskedAsymmetricLoss

            def spy_loss(*a, **k):
                seen_gamma.append(k.get("gamma_neg", a[0] if a else None))
                return real_loss(*a, **k)

            with mock.patch.object(tvc, "SourceMaskedAsymmetricLoss", side_effect=spy_loss):
                res = tvc.run_training(
                    ds["train_jsonl"], ds["val_jsonl"], ds["exclude_json"], out,
                    seed=7, batch_size=2, grad_accum=1, num_workers=0, device="cpu",
                    backbone=make_tiny_dinov2_backbone(seed=5), dropout_p=0.0,
                )
            self.assertEqual(seen_gamma, [2.0])
            epochs = [json.loads(l) for l in (out / "epoch_metrics.jsonl").read_text().splitlines() if l.strip()]
            self.assertEqual([e["stage"] for e in epochs], ["A", "B"])
            sig = json.loads((out / "run_config.json").read_text())["config_signature"]
            self.assertEqual(sig["stage_a_epochs"], 1)
            self.assertEqual(sig["stage_b_epochs"], 1)
            self.assertEqual(sig["stage_b_backbone_lr"], 1e-5)
            self.assertEqual(sig["asl_gamma_neg"], 2.0)
            self.assertEqual(sig["selection_metric"], "source_stratified")
            self.assertTrue((out / "vision_core.pt").is_file())
            self.assertIn("best_selection_score", res)


if __name__ == "__main__":
    unittest.main()
