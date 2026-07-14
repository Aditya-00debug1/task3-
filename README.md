# Task-03: Cats vs Dogs Classification using SVM

**Prodigy Infotech — Machine Learning Internship**

Implement a **Support Vector Machine (SVM)** to classify images of **cats** and **dogs**.

- Dataset (task brief): [Kaggle Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
- Download mirror: [Microsoft Research Kaggle Cats and Dogs Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=54765) (same source as the Kaggle competition)

## Project structure

```
task3/
├── download_dataset.py      # Download & organize images
├── train_svm.py             # HOG + PCA + SVM training
├── predict.py               # Predict on new images
├── cats_vs_dogs_svm.ipynb   # Walkthrough notebook
├── requirements.txt
├── dataset/                 # Created after download
├── models/                  # Saved SVM model
└── outputs/                 # Metrics, confusion matrix, samples
```

## How it works

1. Resize each image to **64×64** grayscale  
2. Extract **HOG** (Histogram of Oriented Gradients) features  
3. Scale features + optional **PCA**  
4. Train an **RBF SVM** (`sklearn.svm.SVC`)  
5. Evaluate accuracy, confusion matrix, and classification report  

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# 1) Download dataset
python download_dataset.py

# 2) Train SVM (default: 800 images per class for speed)
python train_svm.py

# Optional: use more images (slower, often slightly better)
python train_svm.py --max-per-class 1000

# Use the full train split
python train_svm.py --max-per-class 0

# 3) Predict
python predict.py path/to/image.jpg
python predict.py dataset/organized/test/cats
```

## Expected results

With HOG + SVM on the filtered subset you typically get roughly **70–85%** accuracy depending on how many images you use and PCA settings. Results are written to:

- `outputs/metrics.json`
- `outputs/classification_report.txt`
- `outputs/confusion_matrix.png`
- `outputs/sample_predictions.png`
- `models/svm_cats_dogs.joblib`

## Notebook

Open `cats_vs_dogs_svm.ipynb` in Jupyter / VS Code / Cursor for a step-by-step demo suitable for internship submission.

## Notes

`download_dataset.py` pulls the official **Microsoft Research** release of the Kaggle Cats and Dogs set and builds a balanced train/test split under `dataset/organized/`.

Default training uses 800 images per class for speed. For stronger results:

```bash
python train_svm.py --max-per-class 1000
# or every organized train image:
python train_svm.py --max-per-class 0
```
