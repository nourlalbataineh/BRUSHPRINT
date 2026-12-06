"""Paths and constants shared by every stage of the pipeline."""

from pathlib import Path

# The project folder is the parent of this package, so paths work from any
# working directory (scripts, tests, notebooks).
PROJECT_DIR = Path(__file__).resolve().parent.parent

# WikiArt archive. Read only: nothing in the pipeline writes here.
DATA_DIR = PROJECT_DIR / "Data"

# Everything generated from the archive: the cleaned dataset and large outputs.
OUTPUT_DIR = PROJECT_DIR / "output"
DATASET_DIR = OUTPUT_DIR / "dataset"
METADATA_CSV = OUTPUT_DIR / "metadata.csv"

# Small, committed results: report figures and result tables.
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"

# The three painters, in the order used for labels and figures.
CLASS_NAMES = ["van_gogh", "monet", "rembrandt"]

# One fixed seed for every random choice, so each run gives the same result.
SEED = 42

# Duplicate check by local feature matching (scripts/find_duplicates.py).
# A perceptual hash compares whole images, so it misses a detail crop of a
# painting. SIFT keypoints are scale- and rotation-invariant, so a crop still
# matches the full painting, and a crop, resize or re-scan of the same
# painting is a homography: RANSAC counts the matches that agree with one.
MATCH_LONG_SIDE = 640          # long side in pixels before SIFT runs
SIFT_FEATURES = 1000           # keypoints kept per image
RATIO_TEST = 0.75              # Lowe's ratio test: keeps distinctive matches only
MIN_GOOD_MATCHES = 10          # fewer good matches than this: RANSAC is skipped
RANSAC_REPROJ_THRESHOLD = 5.0  # pixels; a match within this distance is an inlier
REVIEW_INLIERS = 12            # a pair with this many inliers is checked by eye
# A pair with at least DUPLICATE_INLIERS inliers is treated as the same
# composition: a re-scan, a crop, or a separately painted near-identical
# version. Every flagged pair is checked by eye before anything is removed.
DUPLICATE_INLIERS = 13
