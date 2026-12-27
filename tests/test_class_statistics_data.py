"""Class statistics on the local dataset: train split only, saved results up to date."""

import importlib.util

import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, METADATA_CSV, PROJECT_DIR

pytestmark = pytest.mark.data

SCRIPT_PATH = PROJECT_DIR / "scripts" / "class_statistics.py"
# Another processor or operating system can round pixel values differently, so
# a fresh run may differ slightly from the saved results.
STATS_TOLERANCE = 0.02      # gray levels; the saved values have 2 decimals
HISTOGRAM_TOLERANCE = 1e-5  # share of pixels; an average bin holds 0.0039


def load_script():
    spec = importlib.util.spec_from_file_location("class_statistics", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class_statistics = load_script()


@pytest.fixture(scope="module")
def computed():
    metadata = pd.read_csv(METADATA_CSV)
    return metadata, class_statistics.class_statistics(metadata)


def test_only_train_images_are_read(computed):
    metadata, (_, _, image_ids) = computed
    train_ids = set(metadata[metadata["split"] == "train"]["image_id"])
    test_ids = set(metadata[metadata["split"] == "test"]["image_id"])
    assert set(image_ids) == train_ids
    assert len(image_ids) == len(train_ids)
    assert not set(image_ids) & test_ids


def test_saved_results_match_a_fresh_run(computed):
    _, (summary, histograms, _) = computed
    saved_summary = pd.read_csv(class_statistics.STATS_CSV)
    saved_histograms = pd.read_csv(class_statistics.HISTOGRAMS_CSV)

    assert list(saved_summary["class"]) == CLASS_NAMES
    pd.testing.assert_frame_equal(saved_summary, summary.round(2), check_dtype=False, rtol=0, atol=STATS_TOLERANCE)
    pd.testing.assert_frame_equal(
        saved_histograms, histograms.round(6), check_dtype=False, rtol=0, atol=HISTOGRAM_TOLERANCE
    )
