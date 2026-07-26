"""
Stage 1 - Preprocessing (mirrors "Preprocessed 500+ digital pathology slides
using OpenCV" from the original project).

Reads raw tile images from a class-labeled directory tree, resizes and
normalizes them with OpenCV, and writes out a single (X, y) numpy archive
ready for model training.
"""
import argparse
import glob
import os
import cv2
import numpy as np


def load_split(raw_dir: str, image_size: int):
    X, y = [], []
    for label, cls in enumerate(["class_0", "class_1"]):
        paths = sorted(glob.glob(os.path.join(raw_dir, cls, "*.png")))
        for p in paths:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype("float32") / 255.0
            X.append(img)
            y.append(label)
    return np.array(X, dtype="float32"), np.array(y, dtype="int64")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--image-size", type=int, default=96)
    args = p.parse_args()

    X, y = load_split(args.raw_dir, args.image_size)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y)
    print(f"Preprocessed {len(y)} tiles -> {args.out} (X shape {X.shape})")
