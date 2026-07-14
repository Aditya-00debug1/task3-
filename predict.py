"""
Predict cat or dog for a single image (or a folder of images) using the trained SVM.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog


def extract_features(image_bgr: np.ndarray, img_size: tuple[int, int]) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, img_size)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float32)


def predict_one(model: dict, image_path: Path) -> str:
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    feats = extract_features(img, tuple(model["img_size"]))
    pred = int(model["pipeline"].predict([feats])[0])
    return model["labels"][pred]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict cat/dog with trained SVM")
    parser.add_argument("path", type=Path, help="Image file or folder of images")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/svm_cats_dogs.joblib"),
        help="Path to trained model",
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(
            f"Model not found: {args.model}\nRun train_svm.py first."
        )

    model = joblib.load(args.model)

    if args.path.is_file():
        label = predict_one(model, args.path)
        print(f"{args.path.name} -> {label}")
        return

    if args.path.is_dir():
        images = sorted(
            list(args.path.glob("*.jpg"))
            + list(args.path.glob("*.jpeg"))
            + list(args.path.glob("*.png"))
        )
        if not images:
            raise SystemExit(f"No images found in {args.path}")
        for img_path in images:
            try:
                label = predict_one(model, img_path)
                print(f"{img_path.name} -> {label}")
            except Exception as exc:
                print(f"{img_path.name} -> ERROR ({exc})")
        return

    raise SystemExit(f"Path not found: {args.path}")


if __name__ == "__main__":
    main()
