# BrushPrint

**Painter identification from brushwork, using classical computer vision.**

BrushPrint classifies paintings by **Vincent van Gogh**, **Claude Monet** and **Rembrandt** from their colour, texture and brushstroke characteristics. It is built entirely with classical image processing (OpenCV, scikit-image) and classical machine learning (scikit-learn). No deep learning is used.

Course project for *Computer Vision (606384)*, University of Petra, Fall 2026/2027.

> **Status:** in progress. The dataset is complete; the processing pipeline is being implemented.

## Pipeline

1. **Dataset preparation**: selection, cleaning and balancing of the WikiArt images
2. **Preprocessing**: cropping, resizing, colour-space conversion and patch extraction
3. **Filtering and histogram analysis**
4. **Segmentation** of brushstroke regions
5. **Feature extraction**: colour, texture, edge and stroke-shape features, one row per painting
6. **Classification** with several classical classifiers
7. **Evaluation**: model comparison, confusion matrices and feature importance

## Dataset

| Class | Images | Train | Test |
|---|---|---|---|
| Vincent van Gogh | 329 | 263 | 66 |
| Claude Monet | 329 | 263 | 66 |
| Rembrandt | 329 | 263 | 66 |

- **Source:** the [WikiArt dataset](https://huggingface.co/datasets/huggan/wikiart), downloaded from the [Internet Archive](https://archive.org/download/wikiart-dataset/wikiart.tar.gz) on 2 November 2026.
- **Terms:** images from [WikiArt.org](https://www.wikiart.org) are for non-commercial research only. **No images are included in this repository.**
- [`output/metadata.csv`](output/metadata.csv) lists every image used, with its class and train/test split. [`output/counts.csv`](output/counts.csv) gives the class sizes before and after cleaning.

## Getting started

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To rebuild the dataset, place the WikiArt archive in `Data/wikiart/` and run:

```bash
python scripts/prepare_dataset.py
```

To check that no painting appears twice (as a re-scan, a crop or a near-identical version), run:

```bash
python scripts/find_duplicates.py          # images in the dataset
python scripts/find_duplicates.py --pool   # also the cleaned images not selected for the dataset
```

To compute the grayscale histogram, mean brightness and mean saturation of each class on the train split (written to `results/`), run:

```bash
python scripts/class_statistics.py
```

To segment the brushstrokes in every train patch and summarise their number, length and elongation per class (written to `results/`), run:

```bash
python scripts/stroke_statistics.py
```

To build the feature dataset (one row per painting: colour, texture, edge and stroke features, the label and the train/test split, written to `results/features.csv`), run:

```bash
python scripts/extract_features.py
```

To tune and train the classifiers with cross-validation on the train split (scores written to `results/cv_results.csv`, trained models to `output/models/`), run:

```bash
python scripts/train_models.py
```

To check on the train split that the best model really learns (shuffled labels, learning curve, feature groups; written to `results/learning_evidence.csv`), run:

```bash
python scripts/learning_evidence.py
```

To measure the trained models on the test split (scores, predictions and feature importance written to `results/`), run:

```bash
python scripts/evaluate_models.py
```

To draw the report figures into `figures/` (all of them, or one by name), run:

```bash
python scripts/make_figures.py
python scripts/make_figures.py fig_3_1
```

## Tests

```bash
pytest                 # all tests, including those that need the local dataset
pytest -m "not data"   # tests that run without the dataset (as in CI)
```

## Repository structure

```
brushprint/   pipeline code
scripts/      command-line entry points
tests/        test suite
figures/      report figures
results/      result tables
config/       dataset configuration
output/       dataset metadata (images are not tracked)
```

## Acknowledgements

Images courtesy of [WikiArt.org](https://www.wikiart.org), via the WikiArt dataset.
