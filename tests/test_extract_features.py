"""The feature dataset script's checks and tables (no dataset needed)."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, PROJECT_DIR


def load_script(name):
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extract_features = load_script("extract_features")
make_figures = load_script("make_figures")


def small_metadata():
    """Three train and one test painting per class."""
    rows = []
    for class_name in CLASS_NAMES:
        for number, split in enumerate(["train", "train", "train", "test"]):
            rows.append({"image_id": f"{class_name}_{number}", "class": class_name, "split": split})
    return pd.DataFrame(rows)


def fake_painting_rows(class_name, image_id):
    """Stand-in for extracting one painting: known feature values and two patch rows."""
    number = int(image_id[-1])
    row = {"colour": float(CLASS_NAMES.index(class_name)), "texture": float(number), "same": 1.0}
    for name in extract_features.EXAMPLE_COLUMNS:
        row[name] = float(number)
    patches = pd.DataFrame({"image_id": [image_id] * 2, "patch": [0, 1], "texture": [0.0, 1.0]})
    return row, patches


@pytest.fixture
def extracted(monkeypatch):
    monkeypatch.setattr(extract_features, "painting_rows", fake_painting_rows)
    metadata = small_metadata()
    features, patches = extract_features.extract_all(metadata, n_jobs=1)
    return metadata, features, patches


def test_extract_all_gives_one_row_per_painting_with_label_and_split(extracted):
    metadata, features, patches = extracted
    assert len(features) == len(metadata)
    assert features.columns[0] == "image_id"
    assert list(features.columns[-2:]) == ["label", "split"]
    assert list(features["image_id"]) == list(metadata["image_id"])
    assert list(features["label"]) == list(metadata["class"])
    assert list(features["split"]) == list(metadata["split"])
    assert len(patches) == 2 * len(metadata)
    extract_features.validate_features(features, metadata)


def test_feature_columns_exclude_id_label_and_split(extracted):
    _, features, _ = extracted
    names = extract_features.feature_columns(features)
    assert "image_id" not in names and "label" not in names and "split" not in names
    assert names[:3] == ["colour", "texture", "same"]


def test_constant_columns_are_found(extracted):
    _, features, _ = extracted
    assert extract_features.constant_columns(features) == ["same"]


def test_validation_rejects_missing_and_infinite_values(extracted):
    metadata, features, _ = extracted
    for bad in [np.nan, np.inf]:
        broken = features.copy()
        broken.loc[2, "texture"] = bad
        with pytest.raises(ValueError, match="texture"):
            extract_features.validate_features(broken, metadata)


def test_validation_rejects_a_changed_split_or_order(extracted):
    metadata, features, _ = extracted
    changed_split = features.copy()
    changed_split.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="split"):
        extract_features.validate_features(changed_split, metadata)

    with pytest.raises(ValueError, match="order"):
        extract_features.validate_features(features.iloc[::-1].reset_index(drop=True), metadata)

    with pytest.raises(ValueError, match="rows"):
        extract_features.validate_features(features.iloc[:-1], metadata)


def test_example_table_shows_train_paintings_of_every_class(monkeypatch):
    # Mostly test paintings, so a table drawn from every split would almost
    # surely contain one.
    monkeypatch.setattr(extract_features, "painting_rows", fake_painting_rows)
    rows = []
    for class_name in CLASS_NAMES:
        for number, split in enumerate(["train", "train"] + ["test"] * 7):
            rows.append({"image_id": f"{class_name}_{number}", "class": class_name, "split": split})
    features, _ = extract_features.extract_all(pd.DataFrame(rows), n_jobs=1)

    table = extract_features.example_table(features)
    assert len(table) == extract_features.N_EXAMPLE_ROWS
    assert list(table.columns) == ["image_id"] + extract_features.EXAMPLE_COLUMNS + ["label"]
    assert set(table["label"]) == set(CLASS_NAMES)
    assert table["image_id"].is_unique
    train_ids = set(features.loc[features["split"] == "train", "image_id"])
    assert set(table["image_id"]) <= train_ids


def test_separability_ranking_uses_train_rows_only():
    # "useful" separates the classes in the train rows; "leaky" separates them
    # only in the test rows. A ranking that read the test rows would put
    # "leaky" first.
    generator = np.random.default_rng(0)
    rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        for number in range(10):
            split = "test" if number >= 6 else "train"
            useful = class_index + generator.normal(0, 0.3) if split == "train" else generator.normal(0, 1)
            leaky = generator.normal(0, 1) if split == "train" else 100 * class_index
            rows.append({"image_id": f"{class_name}_{number}", "useful": useful, "leaky": leaky,
                         "label": class_name, "split": split})
    ranking = make_figures.separability_ranking(pd.DataFrame(rows), 2)
    assert list(ranking.index) == ["useful", "leaky"]
