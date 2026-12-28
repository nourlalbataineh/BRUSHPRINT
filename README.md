# BrushPrint

**Painter identification from brushwork, using classical computer vision.**

BrushPrint classifies paintings by **Vincent van Gogh**, **Claude Monet** and **Rembrandt** from their colour, texture and brushstroke characteristics. It is built entirely with classical image processing (OpenCV, scikit-image) and classical machine learning (scikit-learn). No deep learning is used.

Course project for *Computer Vision (606384)*, University of Petra, Fall 2026/2027.

> **Status:** complete. The best model by cross-validation, an SVM, names the right painter for 89.4% of the test paintings.

## Pipeline

1. **Dataset preparation**: selection, cleaning and balancing of the WikiArt images
2. **Preprocessing**: cropping, resizing, colour-space conversion and patch extraction
3. **Filtering and histogram analysis**
4. **Segmentation** of brushstroke regions
5. **Feature extraction**: colour, texture, edge and stroke-shape features, one row per painting
6. **Classification** with several classical classifiers
7. **Evaluation**: model comparison, confusion matrices and feature importance

An extension also [recognises known paintings](#recognising-known-paintings) in a photo, and a [web console](#web-console) shows the whole analysis step by step.

## Dataset

| Class | Images | Train | Test |
|---|---|---|---|
| Vincent van Gogh | 329 | 263 | 66 |
| Claude Monet | 329 | 263 | 66 |
| Rembrandt | 329 | 263 | 66 |

- **Source:** the [WikiArt dataset](https://huggingface.co/datasets/huggan/wikiart), downloaded from the [Internet Archive](https://archive.org/download/wikiart-dataset/wikiart.tar.gz) on 2 November 2026.
- **Terms:** images from [WikiArt.org](https://www.wikiart.org) are for non-commercial research only. **No images are included in this repository.**
- [`output/metadata.csv`](output/metadata.csv) lists every image used, with its class and train/test split. [`output/counts.csv`](output/counts.csv) gives the class sizes before and after cleaning.

## Results

Accuracy and macro F1 on the 198 test paintings (66 per painter), and the cross-validated accuracy on the 789 train paintings:

| Model | Test accuracy | Test macro F1 | Cross-validated accuracy |
|---|---|---|---|
| SVM (RBF kernel) | 0.894 | 0.894 | 0.918 ± 0.018 |
| Random Forest | 0.909 | 0.910 | 0.901 ± 0.020 |
| Logistic Regression | 0.874 | 0.874 | 0.900 ± 0.029 |
| k-Nearest Neighbours | 0.859 | 0.859 | 0.872 ± 0.013 |
| Baseline (always one painter) | 0.333 | 0.167 | 0.330 ± 0.001 |

All result tables are in [`results/`](results/) and all figures in [`figures/`](figures/).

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

To run the whole pipeline on the dataset and write every result and figure again, run:

```bash
sh scripts/run_all.sh
```

It runs the scripts below in this order: `class_statistics.py`, `stroke_statistics.py`, `extract_features.py`, `train_models.py`, `learning_evidence.py`, `evaluate_models.py`, the [recognition](#recognising-known-paintings) scripts (only if the WikiArt archive is present) and `make_figures.py`. Each one can also be run alone.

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

## Recognising known paintings

Besides naming the painter, BrushPrint can recognise *which* painting a photo shows. The photo is matched with SIFT features and a RANSAC homography against a gallery of 1,005 known paintings: the whole dataset and 18 paintings by Leonardo da Vinci. If no painting has enough matching points, the photo is "unknown" and the painter classifier (trained with `train_models.py`) is used instead. Nothing here changes the classifier or its results.

Build the gallery and the descriptions once, then identify a photo:

```bash
python scripts/build_gallery.py         # features of every known painting, in output/gallery/
python scripts/build_painting_info.py   # results/painting_info.csv
python scripts/identify.py photo.jpg
```

To repeat the evaluation on simulated photos (cropped, rotated, in perspective, blurred, noisy and compressed), run:

```bash
python scripts/make_queries.py
python scripts/evaluate_recognition.py validation   # proposes the threshold
python scripts/evaluate_recognition.py test         # results/recognition_results.csv
python scripts/evaluate_recognition.py photos       # real photos in output/photos/known/ and unknown/
```

To see how strong one distortion must be before recognition fails (written to `results/recognition_stress.csv`), run:

```bash
python scripts/stress_recognition.py
```

A real photo of a gallery painting is named after it, `<painting_id>.jpg` (ids are in `results/painting_info.csv`).

## Demonstration

`make_demo.py` collects example images in `output/demo/` (test paintings, paintings by other painters, sketches, simulated photos, changed copies), with the expected answer for each one in `expected.csv` and a guide in `DEMO.md`. It needs the dataset, the trained models, the gallery and the simulated photos.

```bash
python scripts/make_demo.py
python scripts/demo.py classify <image or folder>    # the painter, with the three probabilities
python scripts/demo.py recognise <image or folder>   # which known painting it is
python scripts/demo.py pick                          # a random example from every folder
```

## Web console

**https://nourlalbataineh.github.io/BRUSHPRINT/** shows every step of the analysis for any JPEG or PNG image. It runs this same Python package in the browser (with [Pyodide](https://pyodide.org)), so the image never leaves the computer.

To build the site into `output/site/` and open it on this computer, run:

```bash
python scripts/build_web.py
python -m http.server --directory output/site 8000
```

To check that the browser version gives the same answers as the results in `results/` (needs [Node.js](https://nodejs.org) and the local dataset), run:

```bash
npm install --prefix ../pyodide pyodide@314.0.8
node scripts/check_web.mjs ../pyodide painter
node scripts/check_web.mjs ../pyodide recognition   # about half an hour
```

`python scripts/make_web_textures.py` draws the paper, linen and background textures in `web/assets/`.

`sh scripts/deploy_web.sh` publishes the site on GitHub Pages.

## Tests

```bash
pytest                 # all tests, including those that need the local dataset
pytest -m "not data"   # tests that run without the dataset (as in CI)
```

## Repository structure

```
brushprint/   pipeline code
scripts/      command-line entry points
web/          web console (HTML, CSS, JavaScript)
tests/        test suite
figures/      report figures
results/      result tables
config/       dataset configuration
output/       dataset metadata (images are not tracked)
```

## Acknowledgements

Images courtesy of [WikiArt.org](https://www.wikiart.org), via the WikiArt dataset. The web console uses the JPEG decoder of [jSquash](https://github.com/jamsinclair/jSquash) (Apache-2.0) and the fonts IBM Plex Mono and Courier Prime (SIL Open Font License); their licences are in `web/`.
