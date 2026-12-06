"""Stroke statistics use the train split only (no dataset needed)."""

import importlib.util

import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, PROJECT_DIR

SCRIPT_PATH = PROJECT_DIR / "scripts" / "stroke_statistics.py"


def load_script():
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location("stroke_statistics", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stroke_statistics = load_script()


def small_metadata():
    """Two train and one test painting per class."""
    rows = []
    for class_name in CLASS_NAMES:
        for number, split in enumerate(["train", "train", "test"]):
            rows.append({"image_id": f"{class_name}_{number}", "class": class_name, "split": split})
    return pd.DataFrame(rows)


def fake_strokes(class_name, image_id):
    """Stand-in for segmenting a painting: known values, and a failure on any test image."""
    if image_id.endswith("_2"):
        raise AssertionError(f"test image read: {image_id}")
    number = int(image_id[-1])
    # Painting 0: patches with 0 and 2 strokes; painting 1: 4 and 6 strokes.
    counts = [4 * number, 4 * number + 2]
    n_strokes = sum(counts)
    properties = pd.DataFrame({
        "length": [10.0 + number] * n_strokes,
        "width": [5.0] * n_strokes,
        "elongation": [2.0 + number] * n_strokes,
        "orientation": [0.0] * n_strokes,
        "area": [40.0] * n_strokes,
    })
    return counts, properties


def test_train_images_keeps_only_the_train_split():
    train = stroke_statistics.train_images(small_metadata())
    assert set(train["split"]) == {"train"}
    assert len(train) == 2 * len(CLASS_NAMES)


def test_stroke_statistics_reads_train_images_only(monkeypatch):
    monkeypatch.setattr(stroke_statistics, "painting_strokes", fake_strokes)
    metadata = small_metadata()
    summary, image_ids = stroke_statistics.stroke_statistics(metadata, n_jobs=1)

    train_ids = metadata[metadata["split"] == "train"]["image_id"]
    assert sorted(image_ids) == sorted(train_ids)

    assert list(summary["class"]) == CLASS_NAMES
    assert list(summary["n_images"]) == [2, 2, 2]
    assert list(summary["n_patches"]) == [4, 4, 4]
    # Patch counts 0, 2, 4, 6: 12 strokes, median 3, one patch of four empty.
    assert list(summary["n_strokes"]) == [12, 12, 12]
    assert summary["median_strokes_per_patch"].tolist() == pytest.approx([3.0] * 3)
    assert summary["patches_without_strokes_pct"].tolist() == pytest.approx([25.0] * 3)
    # 2 strokes of length 10 and 10 strokes of length 11: median 11.
    assert summary["median_length"].tolist() == pytest.approx([11.0] * 3)
    assert summary["median_elongation"].tolist() == pytest.approx([3.0] * 3)
