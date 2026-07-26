"""
Stage 0 - Synthetic data generator.

This repo's original 2020 project (Omics Data Automation internship) used real
digital pathology slides from a Providence dataset that are not publicly
redistributable. To keep this pipeline runnable and verifiable by anyone
(including in network-restricted environments), this script generates a small
synthetic image set that mimics the same task shape: binary classification
(e.g. "gene mutation status") from image tiles.

Class 1 images get a faint circular blob injected into random noise, so a
model has a real (if easy) signal to learn from -- enough to produce a
meaningful AUC, without needing controlled-access genomic data.

Swap this script out for real slide-tiling code (e.g. via OpenSlide +
DeepPATH-style tiling) to point the pipeline at real data.
"""
import argparse
import os
import numpy as np
import cv2


def make_image(size: int, label: int, rng: np.random.Generator) -> np.ndarray:
    img = rng.integers(0, 60, size=(size, size, 3), dtype=np.uint8)
    if label == 1:
        center = (rng.integers(size // 4, 3 * size // 4), rng.integers(size // 4, 3 * size // 4))
        radius = size // 6
        color = tuple(int(c) for c in rng.integers(150, 255, size=3))
        cv2.circle(img, center, radius, color, -1)
        img = cv2.GaussianBlur(img, (7, 7), 0)
    return img


def build_split(out_dir: str, n: int, size: int, seed: int):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(out_dir, "class_0"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "class_1"), exist_ok=True)
    for i in range(n // 2):
        img0 = make_image(size, 0, rng)
        img1 = make_image(size, 1, rng)
        cv2.imwrite(os.path.join(out_dir, "class_0", f"tile_{i:04d}.png"), img0)
        cv2.imwrite(os.path.join(out_dir, "class_1", f"tile_{i:04d}.png"), img1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_split(args.out, args.n, args.size, args.seed)
    print(f"Wrote {args.n} synthetic tiles to {args.out}")
