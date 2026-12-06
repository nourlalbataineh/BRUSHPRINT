"""Checks on the real dataset in output/. Skipped when output/dataset/ is missing."""

import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, DATASET_DIR, METADATA_CSV, OUTPUT_DIR

pytestmark = pytest.mark.data

COUNTS_CSV = OUTPUT_DIR / "counts.csv"

IMAGES_PER_CLASS = 329
TRAIN_PER_CLASS = 263
TEST_PER_CLASS = 66
BEFORE_CLEANING = {"van_gogh": 1889, "monet": 1334, "rembrandt": 776}
AFTER_CLEANING = {"van_gogh": 581, "monet": 1284, "rembrandt": 329}


@pytest.fixture(scope="module")
def metadata():
    return pd.read_csv(METADATA_CSV)


def image_files_of_class(class_name):
    # Hidden names, such as the .DS_Store files macOS creates, are not images.
    files = []
    for path in sorted((DATASET_DIR / class_name).iterdir()):
        if not path.name.startswith("."):
            files.append(path)
    return files


def test_metadata_has_expected_class_and_split_sizes(metadata):
    assert len(metadata) == IMAGES_PER_CLASS * len(CLASS_NAMES)
    assert sorted(metadata["class"].unique()) == sorted(CLASS_NAMES)
    assert set(metadata["split"].unique()) == {"train", "test"}

    for class_name in CLASS_NAMES:
        members = metadata[metadata["class"] == class_name]
        assert len(members) == IMAGES_PER_CLASS
        assert (members["split"] == "train").sum() == TRAIN_PER_CLASS
        assert (members["split"] == "test").sum() == TEST_PER_CLASS


def test_image_ids_are_unique(metadata):
    duplicated = metadata.loc[metadata["image_id"].duplicated(), "image_id"]
    assert list(duplicated) == []


def test_every_listed_image_exists(metadata):
    image_files = {}
    for class_name in CLASS_NAMES:
        for path in image_files_of_class(class_name):
            image_files[(class_name, path.stem)] = path

    missing = []
    for _, row in metadata.iterrows():
        if (row["class"], row["image_id"]) not in image_files:
            missing.append(f"{row['class']}/{row['image_id']}")
    assert missing == []


def test_dataset_folders_hold_only_listed_images(metadata):
    listed = set(zip(metadata["class"], metadata["image_id"]))
    for class_name in CLASS_NAMES:
        on_disk = {(class_name, path.stem) for path in image_files_of_class(class_name)}
        assert on_disk - listed == set(), f"unlisted files in {class_name}"
        assert len(on_disk) == IMAGES_PER_CLASS


def test_no_image_in_both_splits(metadata):
    train_ids = set(metadata.loc[metadata["split"] == "train", "image_id"])
    test_ids = set(metadata.loc[metadata["split"] == "test", "image_id"])
    assert train_ids & test_ids == set()

    # The same picture under two names would also leak between the splits.
    train_hashes = set(metadata.loc[metadata["split"] == "train", "phash"])
    test_hashes = set(metadata.loc[metadata["split"] == "test", "phash"])
    assert train_hashes & test_hashes == set()


def test_counts_match_the_report_numbers():
    counts = pd.read_csv(COUNTS_CSV).set_index("class")

    assert list(counts.index) == CLASS_NAMES
    for class_name in CLASS_NAMES:
        assert counts.loc[class_name, "before_cleaning"] == BEFORE_CLEANING[class_name]
        assert counts.loc[class_name, "after_cleaning"] == AFTER_CLEANING[class_name]
        assert counts.loc[class_name, "used_in_experiments"] == IMAGES_PER_CLASS
