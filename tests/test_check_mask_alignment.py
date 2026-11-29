"""Offline test of the label-image alignment diagnostic on synthetic aligned vs shuffled masks."""

import random
import unittest

import numpy as np
from PIL import Image

from execution.check_mask_alignment import load_rows, verdict


def _rows(shuffle: bool):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(120):
        base = rng.normal(100, 20, (512, 512)).clip(0, 200)
        lab = np.full((512, 512), 255, np.uint8)
        c = [3, 5][i % 2]
        y, x = rng.integers(50, 400, 2)
        lab[y:y + 80, x:x + 80] = c
        base[y:y + 80, x:x + 80] += 50
        rows.append({"image": Image.fromarray(base.astype(np.uint8)), "label": Image.fromarray(lab),
                     "mask": Image.fromarray(np.zeros((512, 512, 3), np.uint8))})
    if shuffle:
        labs = [r["label"] for r in rows]
        random.Random(1).shuffle(labs)
        rows = [dict(r, label=l) for r, l in zip(rows, labs)]
    return rows


class TestMaskAlignment(unittest.TestCase):
    def test_aligned_passes_shuffled_fails(self):
        self.assertTrue(verdict(load_rows(iter(_rows(False)), 120)))
        self.assertFalse(verdict(load_rows(iter(_rows(True)), 120)))


if __name__ == "__main__":
    unittest.main()
