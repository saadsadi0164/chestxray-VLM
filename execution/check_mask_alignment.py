"""
Label-image alignment diagnostic for mask-labelled chest X-ray datasets (Amendment 01, diagnostic only).

For each mask class, compares mean image brightness inside the class region on its own image with the same
region on random other images. Opacity findings (consolidation, effusion, mass) are brighter on their own
image when masks are aligned (share_brighter well above 0.5); misaligned masks give share_brighter ~0.5.
This found that the Hugging Face copy of ChestX-Det (natealberti/ChestX-Det) has label masks that do not
belong to its images (Consolidation n=211: 0.52; Effusion n=217: 0.49), so the backup does not use it.

Usage on Kaggle (needs Internet):  python execution/check_mask_alignment.py --dataset natealberti/ChestX-Det
"""

import argparse
import random

import numpy as np
from PIL import Image

IDS = {0: "Atelectasis", 1: "Calcification", 2: "Cardiomegaly", 3: "Consolidation", 4: "Diffuse Nodule",
       5: "Effusion", 6: "Emphysema", 7: "Fibrosis", 8: "Fracture", 9: "Mass", 11: "Pleural Thickening", 12: "ID12"}
S = 256


def load_rows(stream, n):
    out = []
    for i, row in enumerate(stream):
        if i >= n:
            break
        img = np.asarray(row["image"].convert("L").resize((S, S), Image.BILINEAR), dtype=np.float32)
        img = (img - img.mean()) / (img.std() + 1e-6)
        lab = np.asarray(row["label"].resize((S, S), Image.NEAREST))
        if lab.ndim == 3:
            lab = lab[..., 0]
        msk = np.asarray(row["mask"].convert("L").resize((S, S), Image.NEAREST)) > 0
        out.append((img, lab, msk))
    return out


def excess_test(rows, region_fn, n_shuffle=8, seed=0):
    """Brightness inside the region on its own image minus the same region on random other images."""
    rng = random.Random(seed)
    diffs = []
    for i, (img, lab, msk) in enumerate(rows):
        reg = region_fn(lab, msk)
        if reg.sum() < 30:
            continue
        own = img[reg].mean()
        others = [rows[j][0][reg].mean() for j in rng.sample([k for k in range(len(rows)) if k != i], n_shuffle)]
        diffs.append(own - float(np.mean(others)))
    d = np.array(diffs)
    if len(d) == 0:
        return None
    return {"n": len(d), "mean_excess": round(float(d.mean()), 3), "share_brighter": round(float((d > 0).mean()), 2)}


def run(rows, title):
    print(f"\n=== {title}: {len(rows)} rows ===")
    print("Aligned masks give a clear excess (opacities brighter, emphysema darker, share far from 0.50).")
    print("Misaligned masks give mean_excess near 0 and share_brighter near 0.50.")
    for cid, name in IDS.items():
        r = excess_test(rows, lambda lab, msk, c=cid: lab == c)
        if r:
            print(f"  label ID {cid:2d} {name:20s} {r}")
    r = excess_test(rows, lambda lab, msk: msk)
    print(f"  'mask' column (any colour)      {r}")




def verdict(rows, class_ids=(3, 5), min_share=0.60) -> bool:
    """True if every listed opacity class shows a clear own-image brightness excess."""
    ok = True
    for cid in class_ids:
        r = excess_test(rows, lambda lab, msk, c=cid: lab == c)
        if r is None or r["share_brighter"] < min_share:
            ok = False
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Label-image alignment diagnostic (brightness excess).")
    ap.add_argument("--dataset", default="natealberti/ChestX-Det")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--rows", type=int, default=600)
    args = ap.parse_args(argv)
    from datasets import load_dataset
    all_ok = True
    for split in args.splits:
        rows = load_rows(load_dataset(args.dataset, split=split, streaming=True), args.rows)
        run(rows, f"{args.dataset} {split}")
        ok = verdict(rows)
        all_ok &= ok
        print(f"VERDICT {split}: {'ALIGNED' if ok else 'NOT ALIGNED (do not train on these labels)'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
