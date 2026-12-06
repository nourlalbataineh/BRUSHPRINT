"""Class statistics use the train split only (no dataset needed)."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, HISTOGRAM_BINS, PROJECT_DIR

SCRIPT_PATH = PROJECT_DIR / "scripts" / "class_statistics.py"


def load_script():
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location("class_statistics", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class_statistics = load_script()


def small_metadata():
    """Two train and one test painting per class."""
    rows = []
    for class_name in CLASS_NAMES:
        for number, split in enumerate(["train", "train", "test"]):
            rows.append({"image_id": f"{class_name}_{number}", "class": class_name, "split": split})
    return pd.DataFrame(rows)


def fake_statistics(class_name, image_id):
    """Stand-in for reading a painting: known values, and a failure on any test image."""
    if image_id.endswith("_2"):
        raise AssertionError(f"test image read: {image_id}")
    number = int(image_id[-1])
    histogram = np.zeros(HISTOGRAM_BINS)
    histogram[number] = 1.0  # every pixel at gray level 0 or 1
    return {"histogram": histogram, "mean_gray": 100.0 + number, "mean_saturation": 50.0 + 10 * number}


def test_train_images_keeps_only_the_train_split():
    train = class_statistics.train_images(small_metadata())
    assert set(train["split"]) == {"train"}
    assert len(train) == 2 * len(CLASS_NAMES)


def test_class_statistics_reads_train_images_only(monkeypatch):
    monkeypatch.setattr(class_statistics, "painting_statistics", fake_statistics)
    metadata = small_metadata()
    summary, histograms, image_ids = class_statistics.class_statistics(metadata, n_jobs=1)

    train_ids = metadata[metadata["split"] == "train"]["image_id"]
    assert sorted(image_ids) == sorted(train_ids)

    assert list(summary["class"]) == CLASS_NAMES
    assert list(summary["n_images"]) == [2, 2, 2]
    # Mean over the two train paintings of each class (number 0 and 1).
    assert summary["mean_gray"].tolist() == pytest.approx([100.5] * 3)
    assert summary["mean_saturation"].tolist() == pytest.approx([55.0] * 3)

    assert list(histograms.columns) == ["gray_level"] + CLASS_NAMES
    assert len(histograms) == HISTOGRAM_BINS
    for class_name in CLASS_NAMES:
        assert histograms[class_name].sum() == pytest.approx(1.0)
        assert histograms[class_name][0] == pytest.approx(0.5)
        assert histograms[class_name][1] == pytest.approx(0.5)
