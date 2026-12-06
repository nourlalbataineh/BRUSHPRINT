"""Checks that no painting appears twice in the real dataset. Skipped without output/dataset/."""

import pandas as pd
import pytest

from brushprint.config import DUPLICATE_INLIERS, METADATA_CSV, RESULTS_DIR

pytestmark = pytest.mark.data

# Written by scripts/find_duplicates.py: the dataset check and the pool check.
PAIRS_FILES = ["duplicate_pairs.csv", "duplicate_pairs_pool.csv"]

# A close-up detail of rembrandt_self-portrait-1659: the case that showed a
# whole-image hash misses crops.
KNOWN_DETAIL_CROP = "rembrandt_self-portrait-1659-1"


@pytest.fixture(scope="module")
def dataset_ids():
    return set(pd.read_csv(METADATA_CSV)["image_id"])


@pytest.mark.parametrize("file_name", PAIRS_FILES)
def test_no_duplicate_pair_is_fully_in_the_dataset(file_name, dataset_ids):
    pairs = pd.read_csv(RESULTS_DIR / file_name)
    duplicates = pairs[pairs["inliers"] >= DUPLICATE_INLIERS]

    both_present = []
    for _, pair in duplicates.iterrows():
        if pair["image_a"] in dataset_ids and pair["image_b"] in dataset_ids:
            both_present.append(f"{pair['image_a']} + {pair['image_b']} ({pair['inliers']})")
    assert both_present == []


def test_known_detail_crop_is_not_in_the_dataset(dataset_ids):
    assert KNOWN_DETAIL_CROP not in dataset_ids
