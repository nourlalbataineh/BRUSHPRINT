"""Preprocessing on real paintings from the local dataset."""

import pandas as pd
import pytest

from brushprint.config import (
    CLASS_NAMES,
    DATASET_DIR,
    EXAMPLE_IMAGES,
    METADATA_CSV,
    N_PATCHES,
    PATCH_SIZE,
    SEED,
    TARGET_SHORT_SIDE,
)
from brushprint.preprocessing import preprocess

pytestmark = pytest.mark.data

N_RANDOM_TRAIN = 10


def selected_images():
    """The three example paintings plus 10 random train images, as (class, image_id)."""
    metadata = pd.read_csv(METADATA_CSV)
    train = metadata[metadata["split"] == "train"]
    sample = train.sample(N_RANDOM_TRAIN, random_state=SEED)
    images = list(EXAMPLE_IMAGES.items())
    for _, row in sample.iterrows():
        images.append((row["class"], row["image_id"]))
    return images


def test_examples_are_train_images_of_their_class():
    metadata = pd.read_csv(METADATA_CSV).set_index("image_id")
    assert list(EXAMPLE_IMAGES) == CLASS_NAMES
    for class_name, image_id in EXAMPLE_IMAGES.items():
        assert image_id in metadata.index, image_id
        assert metadata.loc[image_id, "class"] == class_name
        assert metadata.loc[image_id, "split"] == "train"


@pytest.mark.parametrize("class_name, image_id", selected_images())
def test_preprocess_on_real_paintings(class_name, image_id):
    result = preprocess(DATASET_DIR / class_name / f"{image_id}.jpg", image_id)

    height, width = result["rgb"].shape[:2]
    assert min(height, width) == TARGET_SHORT_SIDE
    assert result["rgb"].shape == (height, width, 3)
    assert result["hsv"].shape == (height, width, 3)
    assert result["gray"].shape == (height, width)

    positions = result["patch_positions"]
    assert len(positions) == N_PATCHES
    for row, column in positions:
        assert 0 <= row <= height - PATCH_SIZE
        assert 0 <= column <= width - PATCH_SIZE
