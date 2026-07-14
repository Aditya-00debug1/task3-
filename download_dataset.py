"""
Download and prepare the Cats vs Dogs dataset for Task-03.

Official task link: https://www.kaggle.com/c/dogs-vs-cats/data
Mirror used here: Microsoft Research "Kaggle Cats and Dogs Dataset"
  https://www.microsoft.com/en-us/download/details.aspx?id=54765
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from tqdm import tqdm

DATA_URL = (
    "https://download.microsoft.com/download/3/E/1/"
    "3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
)
DATASET_DIR = Path("dataset")
RAW_ZIP = DATASET_DIR / "kagglecatsanddogs_5340.zip"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 1_000_000:
        print(f"Zip already present: {destination}")
        return

    print(f"Downloading dataset (~800MB) from Microsoft Research mirror of Kaggle Dogs vs Cats...")
    print(f"  {url}")
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req) as response, open(destination, "wb") as out:
        total = response.headers.get("Content-Length")
        total = int(total) if total else None
        with tqdm(total=total, unit="B", unit_scale=True, desc="Download") as bar:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                bar.update(len(chunk))
    print("Download complete.")


def extract_zip(zip_path: Path, extract_to: Path) -> Path:
    print(f"Extracting {zip_path.name} (this can take a few minutes)...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)

    pet = extract_to / "PetImages"
    if not pet.exists():
        raise FileNotFoundError("Expected PetImages/ after extract.")
    print(f"Extracted to: {pet}")
    return pet


def _valid_images(folder: Path) -> list[Path]:
    images: list[Path] = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        images.extend(folder.glob(pattern))
    # Skip known corrupt / tiny placeholders sometimes present in this dataset
    good: list[Path] = []
    for p in images:
        try:
            if p.stat().st_size < 2048:
                continue
            good.append(p)
        except OSError:
            continue
    return good


def organize_dataset(
    pet_root: Path,
    output_root: Path,
    train_per_class: int = 1000,
    test_per_class: int = 250,
    seed: int = 42,
) -> None:
    random.seed(seed)
    mapping = {
        "cats": pet_root / "Cat",
        "dogs": pet_root / "Dog",
    }

    for label, src in mapping.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing source folder: {src}")
        files = _valid_images(src)
        random.shuffle(files)
        needed = train_per_class + test_per_class
        if len(files) < needed:
            raise RuntimeError(
                f"Not enough images in {src}: found {len(files)}, need {needed}"
            )

        train_files = files[:train_per_class]
        test_files = files[train_per_class : train_per_class + test_per_class]

        for split_name, split_files in (("train", train_files), ("test", test_files)):
            dst = output_root / split_name / label
            dst.mkdir(parents=True, exist_ok=True)
            for i, img in enumerate(tqdm(split_files, desc=f"{split_name}/{label}")):
                ext = img.suffix.lower() or ".jpg"
                target = dst / f"{label}_{i:04d}{ext}"
                if not target.exists():
                    shutil.copy2(img, target)

    print("\nDataset ready at dataset/organized/")
    for split in ("train", "test"):
        for label in ("cats", "dogs"):
            count = len(list((output_root / split / label).glob("*")))
            print(f"  {split}/{label}: {count} images")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Cats vs Dogs dataset")
    parser.add_argument("--force", action="store_true", help="Rebuild organized folders")
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--test-per-class", type=int, default=250)
    args = parser.parse_args()

    organized = DATASET_DIR / "organized"
    if organized.exists() and not args.force:
        cats = len(list((organized / "train" / "cats").glob("*")))
        dogs = len(list((organized / "train" / "dogs").glob("*")))
        if cats > 0 and dogs > 0:
            print("Dataset already prepared at dataset/organized/")
            print(f"  train/cats: {cats}, train/dogs: {dogs}")
            print("Use --force to rebuild.")
            return

    download_file(DATA_URL, RAW_ZIP)
    pet = extract_zip(RAW_ZIP, DATASET_DIR)
    if organized.exists() and args.force:
        shutil.rmtree(organized)
    organize_dataset(
        pet,
        organized,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
    )
    print("\nDone. Next: python train_svm.py")


if __name__ == "__main__":
    main()
