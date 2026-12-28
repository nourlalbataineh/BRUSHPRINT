"""Grayscale histogram, brightness and saturation of each class, on the train split only.

Run from the project folder with:
    .venv/bin/python scripts/class_statistics.py

Every train painting is cropped and resized as in preprocessing. For each
painting the script computes its normalised grayscale histogram, its mean
gray level and its mean HSV saturation; these are then averaged per class, so
every painting counts equally. It writes:
    results/class_intensity_stats.csv   one row per class
    results/class_gray_histograms.csv   the mean histogram of each class
The test split is never read.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    BORDER_FRACTION,
    CLASS_NAMES,
    DATASET_DIR,
    HISTOGRAM_BINS,
    METADATA_CSV,
    RESULTS_DIR,
    TARGET_SHORT_SIDE,
)
from brushprint.filtering import intensity_statistics  # noqa: E402
from brushprint.preprocessing import crop_border, load_rgb, resize_short_side  # noqa: E402

STATS_CSV = RESULTS_DIR / "class_intensity_stats.csv"
HISTOGRAMS_CSV = RESULTS_DIR / "class_gray_histograms.csv"


def train_images(metadata):
    """Rows of the train split only. Nothing in this script looks at the test split."""
    return metadata[metadata["split"] == "train"]


def painting_statistics(class_name, image_id):
    """Histogram, mean gray and mean saturation of one painting after cropping and resizing."""
    rgb = load_rgb(DATASET_DIR / class_name / f"{image_id}.jpg")
    rgb = crop_border(rgb, BORDER_FRACTION)
    rgb = resize_short_side(rgb, TARGET_SHORT_SIDE)
    return intensity_statistics(rgb)


def class_statistics(metadata, n_jobs=-1):
    """Compute the per-class statistics on the train split.

    n_jobs is the number of parallel processes (-1: one per processor core).
    Returns three things: a table with one row per class, a table with the
    mean histogram of each class (one column per class), and the list of
    image ids that were read.
    """
    train = train_images(metadata)
    classes = list(train["class"])
    image_ids = list(train["image_id"])

    # Each painting is independent, so they are processed in parallel; the
    # results come back in the order of image_ids.
    results = Parallel(n_jobs=n_jobs)(
        delayed(painting_statistics)(class_name, image_id)
        for class_name, image_id in zip(classes, image_ids)
    )

    per_painting = pd.DataFrame({
        "class": classes,
        "mean_gray": [result["mean_gray"] for result in results],
        "mean_saturation": [result["mean_saturation"] for result in results],
    })
    histograms = np.array([result["histogram"] for result in results])

    summary_rows = []
    mean_histograms = {"gray_level": np.arange(HISTOGRAM_BINS)}
    for class_name in CLASS_NAMES:
        in_class = (per_painting["class"] == class_name).to_numpy()
        paintings = per_painting[in_class]
        summary_rows.append({
            "class": class_name,
            "n_images": len(paintings),
            "mean_gray": paintings["mean_gray"].mean(),
            "std_gray": paintings["mean_gray"].std(),
            "mean_saturation": paintings["mean_saturation"].mean(),
            "std_saturation": paintings["mean_saturation"].std(),
        })
        mean_histograms[class_name] = histograms[in_class].mean(axis=0)

    return pd.DataFrame(summary_rows), pd.DataFrame(mean_histograms), image_ids


def main():
    """Compute the class statistics and write both tables."""
    start = time.time()
    metadata = pd.read_csv(METADATA_CSV)
    summary, histograms, image_ids = class_statistics(metadata)

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.round(2).to_csv(STATS_CSV, index=False)
    histograms.round(6).to_csv(HISTOGRAMS_CSV, index=False)

    print(f"{len(image_ids)} train paintings in {time.time() - start:.1f} s")
    print(summary.round(2).to_string(index=False))
    print(f"saved {STATS_CSV}")
    print(f"saved {HISTOGRAMS_CSV}")


if __name__ == "__main__":
    main()
