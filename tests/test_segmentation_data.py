"""Segmentation on the local dataset: train images only, sensible stroke counts, saved results up to date."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, METADATA_CSV, N_PATCHES, PROJECT_DIR, SEED

pytestmark = pytest.mark.data

SCRIPT_PATH = PROJECT_DIR / "scripts" / "stroke_statistics.py"
N_IMAGES = 10
# Over all 9,468 train patches the count ranged from 0 to 379 strokes.
MAX_STROKES_PER_PATCH = 500
# Another processor or operating system can round pixel values differently,
# which adds or removes a few strokes, so a fresh run may differ slightly.
STROKE_COUNT_TOLERANCE = 0.0005  # relative: about 200 of 400,000 strokes
STROKE_STATS_TOLERANCE = 0.02    # the saved values have 2 decimals


def load_script():
    spec = importlib.util.spec_from_file_location("stroke_statistics", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stroke_statistics = load_script()


@pytest.fixture(scope="module")
def metadata():
    return pd.read_csv(METADATA_CSV)


def test_segmentation_runs_on_ten_train_images(metadata):
    train = metadata[metadata["split"] == "train"]
    sample = train.sample(N_IMAGES, random_state=SEED)

    all_counts = []
    for class_name, image_id in zip(sample["class"], sample["image_id"]):
        counts, properties = stroke_statistics.painting_strokes(class_name, image_id)
        assert len(counts) == N_PATCHES
        assert sum(counts) == len(properties)
        if len(properties):
            assert (properties["orientation"] >= 0).all() and (properties["orientation"] < 180).all()
            assert (properties["elongation"] >= 1).all()
        all_counts.extend(counts)

    print(f"strokes per patch over {N_IMAGES} train images: "
          f"min {min(all_counts)}, median {np.median(all_counts)}, max {max(all_counts)}")
    assert 0 <= min(all_counts) and max(all_counts) <= MAX_STROKES_PER_PATCH
    # Most patches show brushwork, so a typical patch has many strokes.
    assert 20 <= np.median(all_counts) <= 250


def test_saved_stroke_statistics_match_a_fresh_run(metadata):
    summary, image_ids = stroke_statistics.stroke_statistics(metadata)

    train_ids = set(metadata[metadata["split"] == "train"]["image_id"])
    test_ids = set(metadata[metadata["split"] == "test"]["image_id"])
    assert set(image_ids) == train_ids
    assert not set(image_ids) & test_ids

    saved = pd.read_csv(stroke_statistics.STROKE_STATS_CSV)
    assert list(saved["class"]) == CLASS_NAMES
    np.testing.assert_allclose(summary["n_strokes"], saved["n_strokes"], rtol=STROKE_COUNT_TOLERANCE)
    pd.testing.assert_frame_equal(
        saved.drop(columns="n_strokes"),
        summary.round(2).drop(columns="n_strokes"),
        check_dtype=False,
        rtol=0,
        atol=STROKE_STATS_TOLERANCE,
    )
