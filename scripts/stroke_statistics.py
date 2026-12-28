"""Number, length and elongation of the segmented brushstrokes of each class, on the train split only.

Run from the project folder with:
    .venv/bin/python scripts/stroke_statistics.py

Every train painting is preprocessed (crop, resize, patches) and the strokes
in each of its patches are segmented. Per class the script reports the median
number of strokes per patch, and the median length and elongation over all
strokes of the class. It writes:
    results/stroke_stats_by_class.csv   one row per class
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

from brushprint.config import CLASS_NAMES, DATASET_DIR, METADATA_CSV, RESULTS_DIR  # noqa: E402
from brushprint.preprocessing import preprocess  # noqa: E402
from brushprint.segmentation import segment_patches  # noqa: E402

STROKE_STATS_CSV = RESULTS_DIR / "stroke_stats_by_class.csv"


def train_images(metadata):
    """Rows of the train split only. Nothing in this script looks at the test split."""
    return metadata[metadata["split"] == "train"]


def painting_strokes(class_name, image_id):
    """Segment every patch of one painting.

    Returns the number of strokes in each patch and one table with the
    properties of all its strokes.
    """
    result = preprocess(DATASET_DIR / class_name / f"{image_id}.jpg", image_id)
    segmented = segment_patches(result["gray"], result["patch_positions"])
    counts = [len(patch["properties"]) for patch in segmented]
    properties = pd.concat([patch["properties"] for patch in segmented], ignore_index=True)
    return counts, properties


def stroke_statistics(metadata, n_jobs=-1):
    """Compute the per-class stroke statistics on the train split.

    n_jobs is the number of parallel processes (-1: one per processor core).
    Returns a table with one row per class and the list of image ids read.
    """
    train = train_images(metadata)
    classes = list(train["class"])
    image_ids = list(train["image_id"])

    # Each painting is independent, so they are processed in parallel; the
    # results come back in the order of image_ids.
    results = Parallel(n_jobs=n_jobs)(
        delayed(painting_strokes)(class_name, image_id)
        for class_name, image_id in zip(classes, image_ids)
    )

    rows = []
    for class_name in CLASS_NAMES:
        counts = []
        tables = []
        for painting_class, (painting_counts, properties) in zip(classes, results):
            if painting_class == class_name:
                counts.extend(painting_counts)
                tables.append(properties)
        strokes = pd.concat(tables, ignore_index=True)
        rows.append({
            "class": class_name,
            "n_images": len(tables),
            "n_patches": len(counts),
            "n_strokes": len(strokes),
            "median_strokes_per_patch": float(np.median(counts)),
            # Patches without a single stroke: flat or very smooth areas.
            "patches_without_strokes_pct": 100 * float(np.mean(np.array(counts) == 0)),
            "median_length": float(strokes["length"].median()),
            "median_elongation": float(strokes["elongation"].median()),
        })
    return pd.DataFrame(rows), image_ids


def main():
    """Compute the stroke statistics and write the table."""
    start = time.time()
    metadata = pd.read_csv(METADATA_CSV)
    summary, image_ids = stroke_statistics(metadata)

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.round(2).to_csv(STROKE_STATS_CSV, index=False)

    print(f"{len(image_ids)} train paintings in {time.time() - start:.1f} s")
    print(summary.round(2).to_string(index=False))
    print(f"saved {STROKE_STATS_CSV}")


if __name__ == "__main__":
    main()
