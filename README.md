<div align="center">

# BrushPrint

**Who painted it? Painter identification from brushwork, with classical computer vision.**

[![tests](https://github.com/nourlalbataineh/BRUSHPRINT/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nourlalbataineh/BRUSHPRINT/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Web console](https://img.shields.io/badge/web%20console-live-E3AE57)](https://nourlalbataineh.github.io/BRUSHPRINT/)

[Web console](https://nourlalbataineh.github.io/BRUSHPRINT/) ·
[Results](#results) ·
[How it works](#how-it-works) ·
[Limitations](#limitations) ·
[Getting started](#getting-started) ·
[Dataset](#dataset)

<a href="https://nourlalbataineh.github.io/BRUSHPRINT/"><img src="docs/images/console-result.jpg" alt="Result screen of the web console for The Starry Night: recognised with 999 matching points, Van Gogh 99%" width="100%"></a>

<sub><i>The Starry Night</i> in the web console. The classifier was not trained on this painting.</sub>

</div>

BrushPrint names the painter of a painting (**Vincent van Gogh**, **Claude Monet** or **Rembrandt**) from its colour, texture and brushstrokes. It also recognises 1,005 known paintings in a photo. Everything is classical image processing (OpenCV, scikit-image) and classical machine learning (scikit-learn), with no deep learning.

| 89.4% | 100 of 100 | 0 of 100 | 149 |
|:---:|:---:|:---:|:---:|
| painter accuracy on 198 paintings the model never saw (chance: 33.3%) | simulated photos of known paintings recognised | simulated photos of other paintings mistaken for a known one | features per painting: colour, texture, edges and strokes |

Course project for *Computer Vision (606384)*, University of Petra, Fall 2026/2027.

## Web console

**[nourlalbataineh.github.io/BRUSHPRINT](https://nourlalbataineh.github.io/BRUSHPRINT/)** analyses any JPEG or PNG image and shows each step as it runs. It uses the same Python package as this repository, inside the browser ([Pyodide](https://pyodide.org)), so the image never leaves the computer.

<table>
<tr>
<td width="50%"><img src="docs/images/console-start.jpg" alt="Start screen of the web console, with the place to drop an image and the list of steps"></td>
<td width="50%"><img src="docs/images/console-analysis.jpg" alt="Segmentation step on The Starry Night: 12 patches, 2,248 brushstrokes, stroke directions and the feature tree"></td>
</tr>
<tr>
<td align="center"><sub>Drop an image or choose a file</sub></td>
<td align="center"><sub>Segmentation: 2,248 brushstrokes in 12 patches</sub></td>
</tr>
</table>

The run in these screenshots, on [a painting from the test set](results/test_probabilities.csv):

| Step | Answer |
|---|---|
| Recognition | *The Starry Night*, 999 matching points (at least 14 are needed) |
| Painter | Van Gogh 99%, Rembrandt 1%, Monet 0% |

The first visit downloads more than 100 MB, and later visits use the saved copy. The painter analysis needs an image with a shorter side of at least 1,162 pixels. Smaller images are only compared with the known paintings.

## Results

Scores on the 198 test paintings (66 per painter), and cross-validated accuracy on the 789 training paintings:

| Model | Test accuracy | Test macro F1 | Cross-validated accuracy |
|---|---|---|---|
| **SVM (RBF kernel)**, final model | **0.894** | **0.894** | **0.918 ± 0.018** |
| Random Forest | 0.909 | 0.910 | 0.901 ± 0.020 |
| Logistic Regression | 0.874 | 0.874 | 0.900 ± 0.029 |
| k-Nearest Neighbours | 0.859 | 0.859 | 0.872 ± 0.013 |
| Baseline (always one painter) | 0.333 | 0.167 | 0.330 ± 0.001 |

The final model is the one with the best cross-validated score.

<table>
<tr>
<td width="50%"><img src="figures/fig_5_confusion_svm_rbf.png" alt="Confusion matrix of the SVM: 56, 60 and 61 of 66 paintings right for Van Gogh, Monet and Rembrandt"></td>
<td width="50%"><img src="figures/fig_5_ablation.png" alt="Accuracy with each feature group alone: colour 0.802, texture 0.853, edges and strokes 0.821, all features 0.918"></td>
</tr>
<tr>
<td align="center"><sub>Confusion matrix of the SVM on the test set</sub></td>
<td align="center"><sub>Cross-validated accuracy of each feature group alone</sub></td>
</tr>
</table>

All result tables are in [`results/`](results/) and all figures in [`figures/`](figures/).

## How it works

<img src="figures/fig_pipeline.png" alt="Pipeline: preprocessing, filtering and histograms, segmentation, feature extraction, classification, evaluation" width="100%">

The edges of a patch enclose its brushstrokes. Each region is measured for length, width, elongation and direction:

<img src="figures/fig_3_3_segmentation.png" alt="Segmentation of one patch per painter: CLAHE patch, Canny edges, closing, coloured strokes, adaptive threshold for comparison" width="100%">

| Feature group | Features | Measured with |
|---|---|---|
| Colour and intensity | 35 | HSV and gray histograms, saturation, brightness |
| Texture | 72 | LBP, GLCM, Gabor filters |
| Edges and strokes | 42 | HOG, Harris corners, shape and direction of the strokes |

### Recognising known paintings

A photo is matched with SIFT features and a RANSAC homography against a gallery of 1,005 paintings: the whole dataset and 18 paintings by Leonardo da Vinci. If no painting has enough matching points, the photo is "unknown" and only the painter classifier answers.

<img src="figures/fig_8_recognition.png" alt="Three simulated photos matched to The Night Watch, Wheat Field with Cypresses and the Mona Lisa, and one unknown painting that is rejected" width="100%">

## Limitations

- The classifier always answers with one of its three painters, also for a painting by someone else. Its confidence does not show that the painter is unknown.
- 19 of the 987 images are drawings or etchings, not paintings (5 of them in the test set).
- The recognition was measured on simulated photos of digital images.

## Getting started

Requires Python 3.12.

```bash
git clone https://github.com/nourlalbataineh/BRUSHPRINT.git
cd BRUSHPRINT
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the WikiArt archive in `Data/wikiart/`, build the dataset, then run the whole pipeline:

```bash
python scripts/prepare_dataset.py   # output/dataset/
sh scripts/run_all.sh               # every result and figure
```

`run_all.sh` takes about 20 minutes, or about 2 without the recognition, which is skipped when the archive is missing.

Then analyse an image:

```bash
python scripts/identify.py photo.jpg             # which known painting is it?
python scripts/demo.py classify painting.jpg     # who painted it?
```

<details>
<summary><b>Every script of the pipeline</b></summary>

<br>

`run_all.sh` runs these in order. Each one can also be run alone.

| Script | What it does | Writes |
|---|---|---|
| `class_statistics.py` | Gray histogram, brightness and saturation of each class (train split) | `results/` |
| `stroke_statistics.py` | Number, length and elongation of the strokes of each class (train split) | `results/` |
| `extract_features.py` | One row of 149 features per painting, with its label and split | `results/features.csv` |
| `train_models.py` | Tunes and trains the classifiers with cross-validation (train split) | `results/cv_results.csv`, `output/models/` |
| `learning_evidence.py` | Shuffled labels, learning curve and feature groups (train split) | `results/learning_evidence.csv` |
| `evaluate_models.py` | Scores, predictions and feature importance on the test split | `results/` |
| `build_gallery.py` | SIFT features of every known painting | `output/gallery/` |
| `build_painting_info.py` | Title, painter, year and description of every known painting | `results/painting_info.csv` |
| `make_queries.py` | Simulated photos: cropped, rotated, in perspective, blurred, noisy, compressed | `output/queries/` |
| `evaluate_recognition.py` | `validation` proposes the threshold, `test` measures the recognition | `results/recognition_*.csv` |
| `stress_recognition.py` | How strong one distortion must be before recognition fails | `results/recognition_stress.csv` |
| `make_figures.py` | All report figures, or one by name (`make_figures.py fig_3_1`) | `figures/` |

`find_duplicates.py` checks that no painting appears twice as a re-scan, a crop or a near-identical version. With `--pool` it also checks the cleaned images that were not selected.

`evaluate_recognition.py photos` tests real photos in `output/photos/known/` and `output/photos/unknown/`. A photo of a gallery painting is named after it, `<painting_id>.jpg` (ids are in `results/painting_info.csv`).

</details>

<details>
<summary><b>Demonstration images</b></summary>

<br>

`make_demo.py` collects example images in `output/demo/`: test paintings, paintings by other painters, sketches, simulated photos and changed copies. The expected answer for each one is in `expected.csv`, and `DEMO.md` is a guide. It needs the dataset, the trained models, the gallery and the simulated photos.

```bash
python scripts/make_demo.py
python scripts/demo.py classify <image or folder>    # the painter, with the three probabilities
python scripts/demo.py recognise <image or folder>   # which known painting it is
python scripts/demo.py pick                          # a random example from every folder
```

</details>

<details>
<summary><b>Building the web console</b></summary>

<br>

Build the site into `output/site/` and open it on this computer:

```bash
python scripts/build_web.py
python -m http.server --directory output/site 8000
```

Check that the browser version gives the same answers as `results/` (needs [Node.js](https://nodejs.org) and the local dataset):

```bash
npm install --prefix ../pyodide pyodide@314.0.8
node scripts/check_web.mjs ../pyodide painter
node scripts/check_web.mjs ../pyodide recognition   # about half an hour
```

`python scripts/make_web_textures.py` draws the textures in `web/assets/`, and `sh scripts/deploy_web.sh` publishes the site on GitHub Pages.

</details>

### Tests

```bash
pytest                 # all tests, including those that need the local dataset
pytest -m "not data"   # tests that run without the dataset (as in CI)
```

## Dataset

| Class | Images | Train | Test |
|---|---|---|---|
| Vincent van Gogh | 329 | 263 | 66 |
| Claude Monet | 329 | 263 | 66 |
| Rembrandt | 329 | 263 | 66 |

- **Source:** the [WikiArt dataset](https://huggingface.co/datasets/huggan/wikiart), downloaded from the [Internet Archive](https://archive.org/download/wikiart-dataset/wikiart.tar.gz) on 2 November 2026.
- **Terms:** images from [WikiArt.org](https://www.wikiart.org) are for non-commercial research only. **The dataset images are not in this repository.**
- [`output/metadata.csv`](output/metadata.csv) lists every image used, with its class and split. [`output/counts.csv`](output/counts.csv) gives the class sizes before and after cleaning.

## Repository structure

```
brushprint/   pipeline code
scripts/      command-line entry points
web/          web console (HTML, CSS, JavaScript)
tests/        test suite
figures/      report figures
results/      result tables
docs/         screenshots for this page
config/       dataset configuration
output/       dataset metadata (images are not tracked)
```

## Acknowledgements

Images courtesy of [WikiArt.org](https://www.wikiart.org), via the WikiArt dataset. The web console uses the JPEG decoder of [jSquash](https://github.com/jamsinclair/jSquash) (Apache-2.0) and the fonts IBM Plex Mono and Courier Prime (SIL Open Font License). Their licences are in `web/`.

## Copyright

© 2026 The BrushPrint contributors. All rights reserved.

This project is public to be read and assessed. It is not open source: copying, reusing or submitting any part of it needs written permission, and outside contributions are not accepted. See [`LICENSE`](LICENSE).
