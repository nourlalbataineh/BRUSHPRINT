"""Find images in the dataset that show the same painting (crops and re-scans).

Run from the project folder with:
    .venv/bin/python scripts/find_duplicates.py          # images in the dataset
    .venv/bin/python scripts/find_duplicates.py --pool   # also the unused candidates

Every pair of images within the same class is compared with SIFT + RANSAC
(brushprint/matching.py), in both directions. The script prints how many pairs
fall in each inlier range, writes the pairs worth checking by eye to
results/duplicate_pairs.csv and draws them side by side in
output/duplicate_review.png. A pair with at least DUPLICATE_INLIERS inliers
is treated as the same composition: a re-scan, a crop or a separately painted
near-identical version. The script removes nothing: each flagged pair is
checked by eye, and one image of a confirmed pair is removed by adding it to
config/manual_exclude.txt and rebuilding the dataset.

With --pool the script also includes output/unused/, the cleaned images that
were not selected when the classes were balanced. Removing one image can
change which of them are selected, so checking the whole pool once means no
duplicate can enter the dataset after a rebuild. Results then go to
results/duplicate_pairs_pool.csv and output/duplicate_review_pool.png.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib

# The Agg backend draws straight to files, so no display is needed.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    CLASS_NAMES,
    DATASET_DIR,
    DUPLICATE_INLIERS,
    MATCH_LONG_SIDE,
    METADATA_CSV,
    OUTPUT_DIR,
    RESULTS_DIR,
    REVIEW_INLIERS,
)
from brushprint.matching import load_gray_for_matching, sift_features, symmetric_inliers  # noqa: E402

PAIRS_CSV = RESULTS_DIR / "duplicate_pairs.csv"
REVIEW_IMAGE = OUTPUT_DIR / "duplicate_review.png"

# Cleaned images left out by class balancing (written by prepare_dataset.py).
UNUSED_DIR = OUTPUT_DIR / "unused"
POOL_PAIRS_CSV = RESULTS_DIR / "duplicate_pairs_pool.csv"
POOL_REVIEW_IMAGE = OUTPUT_DIR / "duplicate_review_pool.png"

# Inlier ranges for the summary table: (lowest, highest, label).
INLIER_RANGES = [
    (0, 4, "0-4"),
    (5, 9, "5-9"),
    (10, 19, "10-19"),
    (20, 49, "20-49"),
    (50, None, "50+"),
]

# Review sheet layout: one row per pair, two thumbnails per row.
REVIEW_ROW_HEIGHT_INCHES = 2.6
REVIEW_WIDTH_INCHES = 8.0
REVIEW_THUMBNAIL_SIDE = 400
REVIEW_DPI = 100


def dataset_image_paths(metadata, class_name):
    """Return {image_id: path} for the images of one class in the dataset."""
    paths = {}
    for image_id in metadata.loc[metadata["class"] == class_name, "image_id"]:
        paths[image_id] = DATASET_DIR / class_name / f"{image_id}.jpg"
    return paths


def pool_image_paths(class_name):
    """Return {image_id: path} for one class in output/dataset/ and output/unused/."""
    paths = {}
    for folder in [DATASET_DIR / class_name, UNUSED_DIR / class_name]:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            # Hidden names, such as the .DS_Store files macOS creates, are not images.
            if not path.name.startswith("."):
                paths[path.stem] = path
    return paths


def compute_class_features(paths):
    """Return {image_id: (points, descriptors)} for every image in paths."""
    features = {}
    for image_id, path in paths.items():
        gray = load_gray_for_matching(path, MATCH_LONG_SIDE)
        features[image_id] = sift_features(gray)
    return features


def compare_all_pairs(class_name, image_ids, features):
    """Compare every pair of images once; return one dict per pair."""
    results = []
    for first in range(len(image_ids)):
        for second in range(first + 1, len(image_ids)):
            id_a = image_ids[first]
            id_b = image_ids[second]
            good, inliers = symmetric_inliers(features[id_a], features[id_b])
            results.append({
                "class": class_name,
                "image_a": id_a,
                "image_b": id_b,
                "good_matches": good,
                "inliers": inliers,
            })
    return results


def range_label(inliers):
    """The label of the inlier range that a count falls in."""
    for lowest, highest, label in INLIER_RANGES:
        if inliers >= lowest and (highest is None or inliers <= highest):
            return label
    raise ValueError(f"no range for {inliers} inliers")


def print_range_table(pairs):
    """Print how many pairs of each class fall in each inlier range."""
    labels = [label for _, _, label in INLIER_RANGES]
    pairs = pairs.assign(range=pairs["inliers"].map(range_label))
    table = pd.crosstab(pairs["class"], pairs["range"])
    table = table.reindex(index=CLASS_NAMES, columns=labels, fill_value=0)
    table.loc["all"] = table.sum()
    print("\nPairs per inlier range:")
    print(table.to_string())


def load_thumbnail_rgb(path):
    """Read an image as RGB, shrunk to the size of the review sheet."""
    # OpenCV reads BGR; matplotlib expects RGB.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    scale = REVIEW_THUMBNAIL_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_review_sheet(review_pairs, paths, split_by_id, review_image):
    """Draw every pair to review side by side, with its inliers and verdict."""
    if len(review_pairs) == 0:
        print("No pair to review; no review sheet drawn.")
        return

    figure, axes = plt.subplots(
        len(review_pairs), 2,
        figsize=(REVIEW_WIDTH_INCHES, REVIEW_ROW_HEIGHT_INCHES * len(review_pairs)),
        squeeze=False,
    )
    pair_list = review_pairs.to_dict("records")
    for row_index, pair in enumerate(pair_list):
        verdict = "DUPLICATE" if pair["inliers"] >= DUPLICATE_INLIERS else "review"
        for column_index, image_id in enumerate([pair["image_a"], pair["image_b"]]):
            axis = axes[row_index, column_index]
            axis.imshow(load_thumbnail_rgb(paths[image_id]))
            axis.set_xticks([])
            axis.set_yticks([])
            # An image outside the dataset has no split: it is unused.
            caption = f"{image_id}\n({split_by_id.get(image_id, 'unused')})"
            if column_index == 0:
                caption = f"{pair['inliers']} inliers, {verdict}\n{caption}"
            axis.set_title(caption, fontsize=7)

    figure.tight_layout()
    figure.savefig(review_image, dpi=REVIEW_DPI, facecolor="white")
    plt.close(figure)
    print(f"Review sheet: {review_image}")


def main():
    """Compare all pairs of each class, then write the pair table and the review sheet."""
    parser = argparse.ArgumentParser(description="Find images that show the same painting.")
    parser.add_argument(
        "--pool", action="store_true",
        help="also compare the unused candidates in output/unused/",
    )
    arguments = parser.parse_args()

    if arguments.pool:
        pairs_csv = POOL_PAIRS_CSV
        review_image = POOL_REVIEW_IMAGE
    else:
        pairs_csv = PAIRS_CSV
        review_image = REVIEW_IMAGE

    metadata = pd.read_csv(METADATA_CSV)
    split_by_id = dict(zip(metadata["image_id"], metadata["split"]))

    all_paths = {}
    all_pairs = []
    for class_name in CLASS_NAMES:
        if arguments.pool:
            paths = pool_image_paths(class_name)
        else:
            paths = dataset_image_paths(metadata, class_name)
        all_paths.update(paths)
        image_ids = sorted(paths)
        pair_count = len(image_ids) * (len(image_ids) - 1) // 2

        start = time.time()
        features = compute_class_features(paths)
        feature_seconds = time.time() - start
        print(f"{class_name:<10} {len(image_ids)} images, SIFT in {feature_seconds:.0f} s")

        start = time.time()
        all_pairs.extend(compare_all_pairs(class_name, image_ids, features))
        print(f"{class_name:<10} {pair_count} pairs compared in {time.time() - start:.0f} s")

    pairs = pd.DataFrame(all_pairs)
    print_range_table(pairs)

    review_pairs = pairs[pairs["inliers"] >= REVIEW_INLIERS]
    review_pairs = review_pairs.sort_values(
        ["inliers", "class", "image_a", "image_b"], ascending=[False, True, True, True]
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    review_pairs.to_csv(pairs_csv, index=False)
    print(f"\n{len(review_pairs)} pairs with at least {REVIEW_INLIERS} inliers: {pairs_csv}")
    duplicate_count = (review_pairs["inliers"] >= DUPLICATE_INLIERS).sum()
    print(f"{duplicate_count} of them have at least {DUPLICATE_INLIERS} inliers.")

    save_review_sheet(review_pairs, all_paths, split_by_id, review_image)


if __name__ == "__main__":
    main()
