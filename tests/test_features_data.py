"""The saved feature dataset on the local dataset: complete, clean and reproducible."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, METADATA_CSV, N_PATCHES, PROJECT_DIR, SEED
from brushprint.features import painting_features
from brushprint.preprocessing import patch_positions, to_gray, to_hsv

pytestmark = pytest.mark.data

SCRIPT_PATH = PROJECT_DIR / "scripts" / "extract_features.py"
N_PAINTINGS = 987
N_PER_CLASS = 329
N_FEATURES = 149
N_RECHECKED = 6
# Another processor or operating system can round pixel values differently, so
# a fresh extraction may differ slightly from the saved one. Differences are
# measured in standard deviations of each feature over the dataset, because
# the features have very different scales.
MAX_FEATURE_DIFFERENCE = 0.25  # any single feature of a painting
MEAN_FEATURE_DIFFERENCE = 0.01  # average over the features of a painting


def load_script():
    spec = importlib.util.spec_from_file_location("extract_features", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extract_features = load_script()


@pytest.fixture(scope="module")
def metadata():
    return pd.read_csv(METADATA_CSV)


@pytest.fixture(scope="module")
def features():
    return pd.read_csv(extract_features.FEATURES_CSV)


def expected_feature_names():
    """Feature names as the module produces them, from a small synthetic image."""
    rgb = np.random.default_rng(SEED).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    gray = to_gray(rgb)
    row, _ = painting_features(to_hsv(rgb), gray, patch_positions(gray, "names"))
    return list(row)


def test_features_csv_has_one_row_per_painting(features, metadata):
    assert len(features) == N_PAINTINGS
    assert features["label"].value_counts().to_dict() == {name: N_PER_CLASS for name in CLASS_NAMES}
    assert list(features["image_id"]) == list(metadata["image_id"])
    assert list(features["split"]) == list(metadata["split"])
    assert list(features["label"]) == list(metadata["class"])


def test_features_csv_has_the_expected_columns(features):
    names = expected_feature_names()
    assert len(names) == N_FEATURES
    assert list(features.columns) == ["image_id"] + names + ["label", "split"]


def test_features_csv_has_no_missing_infinite_or_constant_values(features):
    values = features[extract_features.feature_columns(features)].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    assert extract_features.constant_columns(features) == []


def test_saved_rows_match_a_fresh_extraction(features, metadata):
    # A few paintings of every split, re-extracted from the images.
    sample = metadata.sample(N_RECHECKED, random_state=SEED)
    names = extract_features.feature_columns(features)
    spread = features[names].std().to_numpy(float)
    for class_name, image_id in zip(sample["class"], sample["image_id"]):
        row, patch_table = extract_features.painting_rows(class_name, image_id)
        assert len(patch_table) == N_PATCHES
        saved = features.loc[features["image_id"] == image_id, names].iloc[0]
        fresh = pd.Series(row)[names]
        difference = np.abs(saved.to_numpy(float) - fresh.to_numpy(float)) / spread
        assert difference.max() <= MAX_FEATURE_DIFFERENCE, f"{image_id}: {names[difference.argmax()]}"
        assert difference.mean() <= MEAN_FEATURE_DIFFERENCE, image_id


def test_example_table_matches_the_dataset(features):
    table = pd.read_csv(extract_features.EXAMPLE_TABLE_CSV)
    assert len(table) == extract_features.N_EXAMPLE_ROWS
    assert set(table["label"]) == set(CLASS_NAMES)
    pd.testing.assert_frame_equal(table, extract_features.example_table(features), check_dtype=False)
