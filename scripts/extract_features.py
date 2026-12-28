"""Extract the feature dataset: one row per painting, one column per feature, plus the label.

Run from the project folder with:
    .venv/bin/python scripts/extract_features.py

Every painting in output/metadata.csv (train and test) is preprocessed, its
patches are segmented, and its features are computed. Nothing is fitted on
the data here, so computing the test rows does not leak anything. It writes:
    results/features.csv                one row per painting: image_id,
                                        features, label, split
    results/feature_table_example.csv   5 train paintings x 6 features, for the report
    output/features_patches.csv         one row per patch (not committed)
The dataset is checked before it is saved (row counts, split, no missing or
infinite values); columns with the same value in every row are dropped.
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
    CLASS_NAMES,
    DATASET_DIR,
    METADATA_CSV,
    OUTPUT_DIR,
    RESULTS_DIR,
    SEED,
)
from brushprint.features import painting_features  # noqa: E402
from brushprint.preprocessing import preprocess  # noqa: E402

FEATURES_CSV = RESULTS_DIR / "features.csv"
EXAMPLE_TABLE_CSV = RESULTS_DIR / "feature_table_example.csv"
PATCH_FEATURES_CSV = OUTPUT_DIR / "features_patches.csv"

# Columns that are not features.
ID_COLUMN = "image_id"
LABEL_COLUMN = "label"
SPLIT_COLUMN = "split"

# One readable feature from each group, for the example table in the report.
EXAMPLE_COLUMNS = [
    "image_saturation_mean",
    "image_dark_fraction",
    "glcm_contrast_d1_mean",
    "harris_corner_density_mean",
    "stroke_count_mean",
    "stroke_elongation_median",
]
N_EXAMPLE_ROWS = 5
# Six significant digits keep the committed CSV small; features are later
# standardised, so more digits would carry no information.
CSV_FLOAT_FORMAT = "%.6g"


def painting_rows(class_name, image_id):
    """Preprocess one painting and return its feature row and its patch rows."""
    result = preprocess(DATASET_DIR / class_name / f"{image_id}.jpg", image_id)
    positions = result["patch_positions"]
    row, patch_rows = painting_features(result["hsv"], result["gray"], positions)

    # Each patch row also records which patch it is and where it was cut.
    patch_table = pd.DataFrame(patch_rows)
    patch_table.insert(0, "patch_left", [left for _, left in positions])
    patch_table.insert(0, "patch_top", [top for top, _ in positions])
    patch_table.insert(0, "patch", range(len(positions)))
    patch_table.insert(0, ID_COLUMN, image_id)
    return row, patch_table


def extract_all(metadata, n_jobs=-1):
    """Feature table (one row per painting) and patch table for every painting in metadata.

    n_jobs is the number of parallel processes (-1: one per processor core).
    """
    # Each painting is independent, so they are processed in parallel; the
    # results come back in the order of the metadata rows.
    results = Parallel(n_jobs=n_jobs)(
        delayed(painting_rows)(class_name, image_id)
        for class_name, image_id in zip(metadata["class"], metadata["image_id"])
    )

    rows = [row for row, _ in results]
    features = pd.DataFrame(rows)
    features.insert(0, ID_COLUMN, list(metadata["image_id"]))
    features[LABEL_COLUMN] = list(metadata["class"])
    features[SPLIT_COLUMN] = list(metadata["split"])

    patches = pd.concat([table for _, table in results], ignore_index=True)
    return features, patches


def feature_columns(features):
    """Names of the feature columns: every column except the id, label and split."""
    return [name for name in features.columns if name not in (ID_COLUMN, LABEL_COLUMN, SPLIT_COLUMN)]


def constant_columns(features):
    """Feature columns with the same value in every row; they cannot tell paintings apart."""
    constant = []
    for name in feature_columns(features):
        if features[name].nunique() == 1:
            constant.append(name)
    return constant


def validate_features(features, metadata):
    """Raise ValueError if the feature table does not match the metadata or has bad values."""
    if len(features) != len(metadata):
        raise ValueError(f"{len(features)} feature rows for {len(metadata)} paintings")
    if list(features[ID_COLUMN]) != list(metadata["image_id"]):
        raise ValueError("feature rows are not in the order of metadata.csv")
    if list(features[SPLIT_COLUMN]) != list(metadata["split"]):
        raise ValueError("split column differs from metadata.csv")
    if list(features[LABEL_COLUMN]) != list(metadata["class"]):
        raise ValueError("label column differs from metadata.csv")

    names = feature_columns(features)
    finite = np.isfinite(features[names].to_numpy(dtype=float))
    if not finite.all():
        bad = [name for name, ok in zip(names, finite.all(axis=0)) if not ok]
        raise ValueError(f"missing or infinite values in {bad}")


def example_table(features):
    """A few train paintings of mixed classes with one readable feature per group.

    Paintings are drawn at random (SEED) from the train split and taken in
    turn from each class, so the table shows every painter.
    """
    train = features[features[SPLIT_COLUMN] == "train"].sample(frac=1, random_state=SEED)
    picked = []
    turn = 0
    while len(picked) < N_EXAMPLE_ROWS:
        class_name = CLASS_NAMES[turn % len(CLASS_NAMES)]
        candidates = train[(train[LABEL_COLUMN] == class_name) & ~train.index.isin(picked)]
        picked.append(candidates.index[0])
        turn += 1
    table = train.loc[picked, [ID_COLUMN] + EXAMPLE_COLUMNS + [LABEL_COLUMN]]
    return table.round(3).reset_index(drop=True)


def main():
    """Extract, check and save the feature dataset."""
    start = time.time()
    metadata = pd.read_csv(METADATA_CSV)
    features, patches = extract_all(metadata)
    runtime = time.time() - start

    validate_features(features, metadata)
    dropped = constant_columns(features)
    features = features.drop(columns=dropped)

    RESULTS_DIR.mkdir(exist_ok=True)
    features.to_csv(FEATURES_CSV, index=False, float_format=CSV_FLOAT_FORMAT)
    patches.to_csv(PATCH_FEATURES_CSV, index=False, float_format=CSV_FLOAT_FORMAT)
    example_table(features).to_csv(EXAMPLE_TABLE_CSV, index=False)

    print(f"{len(features)} paintings, {len(patches)} patches in {runtime:.1f} s")
    print(features.groupby([LABEL_COLUMN, SPLIT_COLUMN]).size().to_string())
    print(f"{len(feature_columns(features))} feature columns; constant columns dropped: {dropped or 'none'}")
    for path in [FEATURES_CSV, EXAMPLE_TABLE_CSV, PATCH_FEATURES_CSV]:
        print(f"saved {path}")


if __name__ == "__main__":
    main()
