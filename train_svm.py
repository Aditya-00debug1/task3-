"""
Task-03: Cats vs Dogs image classification with Support Vector Machine (SVM).

Pipeline:
  1) Load images
  2) Resize + grayscale
  3) Extract HOG features
  4) Train SVM (RBF kernel)
  5) Evaluate and save model + metrics plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

IMG_SIZE = (64, 64)
LABELS = {"cats": 0, "dogs": 1}
INV_LABELS = {0: "cat", 1: "dog"}


def extract_features(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float32)


def load_dataset(data_dir: Path, max_per_class: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    X: list[np.ndarray] = []
    y: list[int] = []

    for class_name, label in LABELS.items():
        folder = data_dir / class_name
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        images = sorted(folder.glob("*.jpg"))
        if max_per_class is not None:
            images = images[:max_per_class]

        for path in tqdm(images, desc=f"Loading {class_name}"):
            img = cv2.imread(str(path))
            if img is None:
                continue
            try:
                feats = extract_features(img)
                X.append(feats)
                y.append(label)
            except Exception:
                continue

    if not X:
        raise RuntimeError(f"No images loaded from {data_dir}")

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Cat", "Dog"],
        yticklabels=["Cat", "Dog"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix — SVM (Cats vs Dogs)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_sample_predictions(
    image_paths: list[Path],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    n: int = 8,
) -> None:
    idxs = np.linspace(0, len(image_paths) - 1, num=min(n, len(image_paths)), dtype=int)
    cols = 4
    rows = int(np.ceil(len(idxs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for ax, i in zip(axes, idxs):
        img = cv2.imread(str(image_paths[i]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        true_label = INV_LABELS[int(y_true[i])]
        pred_label = INV_LABELS[int(y_pred[i])]
        color = "green" if true_label == pred_label else "red"
        ax.imshow(img)
        ax.set_title(f"T:{true_label} / P:{pred_label}", color=color, fontsize=10)
        ax.axis("off")

    for ax in axes[len(idxs) :]:
        ax.axis("off")

    plt.suptitle("Sample Predictions", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def collect_image_paths(data_dir: Path, max_per_class: int | None) -> list[Path]:
    paths: list[Path] = []
    for class_name in ("cats", "dogs"):
        images = sorted((data_dir / class_name).glob("*.jpg"))
        if max_per_class is not None:
            images = images[:max_per_class]
        paths.extend(images)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SVM on Cats vs Dogs")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset/organized/train"),
        help="Folder with cats/ and dogs/ subfolders",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=800,
        help="Limit images per class for faster training (use 0 for all)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--pca", type=int, default=200, help="PCA components (0 to disable)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    max_per_class = None if args.max_per_class == 0 else args.max_per_class
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and extracting HOG features...")
    X, y = load_dataset(args.data_dir, max_per_class=max_per_class)
    image_paths = collect_image_paths(args.data_dir, max_per_class)

    # Keep path alignment with successfully loaded images by reloading carefully
    # Simpler approach: split indices after filtering failed loads already done in X,y.
    # Rebuild paths only for successful loads by loading again with same settings.
    # For reporting, we split on features only.

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        np.arange(len(y)),
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    steps: list[tuple] = [("scaler", StandardScaler())]
    if args.pca and args.pca > 0:
        n_components = min(args.pca, X_train.shape[0] - 1, X_train.shape[1])
        steps.append(("pca", PCA(n_components=n_components, random_state=42)))
    steps.append(
        (
            "svm",
            SVC(kernel="rbf", C=args.C, gamma="scale", class_weight="balanced"),
        )
    )
    pipe = Pipeline(steps)

    print("Training SVM...")
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Cat", "Dog"])
    cm = confusion_matrix(y_test, y_pred)

    print("\n=========== RESULTS ===========")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(report)

    metrics = {
        "accuracy": float(acc),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "feature_dim": int(X.shape[1]),
        "img_size": list(IMG_SIZE),
        "kernel": "rbf",
        "C": args.C,
        "pca_components": args.pca,
        "max_per_class": max_per_class,
        "dataset": "Kaggle Cats and Dogs (Microsoft Research mirror)",
        "dataset_url": "https://www.kaggle.com/c/dogs-vs-cats/data",
    }
    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(args.output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)

    plot_confusion_matrix(cm, args.output_dir / "confusion_matrix.png")

    # Sample prediction collage using test indices mapped back to original load order.
    # Rebuild ordered paths consistent with load_dataset ordering.
    ordered_paths: list[Path] = []
    for class_name in ("cats", "dogs"):
        images = sorted((args.data_dir / class_name).glob("*.jpg"))
        if max_per_class is not None:
            images = images[:max_per_class]
        for p in images:
            if cv2.imread(str(p)) is not None:
                ordered_paths.append(p)
    # Align length if some failed during feature extraction
    ordered_paths = ordered_paths[: len(y)]
    test_paths = [ordered_paths[i] for i in idx_test]
    plot_sample_predictions(
        test_paths,
        y_test,
        y_pred,
        args.output_dir / "sample_predictions.png",
    )

    model_path = models_dir / "svm_cats_dogs.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "labels": INV_LABELS,
            "img_size": IMG_SIZE,
        },
        model_path,
    )
    print(f"\nSaved model -> {model_path}")
    print(f"Saved metrics -> {args.output_dir}")


if __name__ == "__main__":
    main()
