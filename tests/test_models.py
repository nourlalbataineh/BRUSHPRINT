"""The classifiers: separation of the splits, scaling, tuning and reproducibility.

Synthetic feature tables are used wherever a model is trained, so these tests
are quick and the expected result is known in advance.
"""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

from brushprint.config import CLASS_NAMES, PROJECT_DIR, RESULTS_DIR, SEED
from brushprint.models import (
    best_scores,
    build_baseline,
    build_pipelines,
    features_and_labels,
    load_features,
    train_split_only,
    tune_model,
)

MODEL_NAMES = list(build_pipelines())
ROWS_PER_CLASS = 40


def load_script(name):
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_models = load_script("train_models")


def separable_data():
    """Three classes whose means are far apart compared with the noise.

    The features have very different scales, like the real ones (fractions
    between 0 and 1 next to Gabor magnitudes in the hundreds).
    """
    rng = np.random.default_rng(SEED)
    scales = np.array([0.01, 1, 10, 100, 1000])
    blocks = []
    for number in range(len(CLASS_NAMES)):
        centre = np.zeros(len(scales))
        centre[number] = 6
        blocks.append((centre + rng.normal(size=(ROWS_PER_CLASS, len(scales)))) * scales)
    X = pd.DataFrame(np.vstack(blocks), columns=[f"feature_{i}" for i in range(len(scales))])
    y = pd.Series(np.repeat(CLASS_NAMES, ROWS_PER_CLASS))
    return X, y


def tuned(name, X, y):
    pipeline, grid = build_pipelines()[name]
    return tune_model(pipeline, grid, X, y)


# =============================================================================
# DATA: only train rows may reach the models
# =============================================================================

def test_train_split_only_accepts_train_rows():
    table = pd.DataFrame({"feature": [1.0, 2.0], "split": ["train", "train"]})
    pd.testing.assert_frame_equal(train_split_only(table), table)


@pytest.mark.parametrize("other", ["test", "Train", None])
def test_train_split_only_rejects_any_other_row(other):
    table = pd.DataFrame({"feature": [1.0, 2.0, 3.0], "split": ["train", other, "train"]})
    with pytest.raises(ValueError, match="1 rows"):
        train_split_only(table)


def test_load_features_returns_only_the_requested_split():
    train = load_features("train")
    test = load_features("test")
    assert set(train["split"]) == {"train"}
    assert set(test["split"]) == {"test"}
    assert set(train["image_id"]).isdisjoint(test["image_id"])
    assert (len(train), len(test)) == (789, 198)


def test_load_features_rejects_an_unknown_split():
    with pytest.raises(ValueError):
        load_features("all")


def test_id_label_and_split_are_not_features():
    X, y = features_and_labels(load_features("train"))
    assert X.shape == (789, 149)
    assert {"image_id", "label", "split"}.isdisjoint(X.columns)
    assert set(y) == set(CLASS_NAMES)


def test_training_script_gives_the_models_only_train_rows(monkeypatch, tmp_path):
    """Runs main() with a stand-in for the tuning that records the rows it receives."""
    received = []

    def fake_tune_model(pipeline, grid, X, y):
        received.append(X)
        return tune_model(build_baseline(), {}, X, y, n_jobs=1)

    monkeypatch.setattr(train_models, "tune_model", fake_tune_model)
    # The real results and models must not be overwritten by a test.
    monkeypatch.setattr(train_models, "CV_RESULTS_CSV", tmp_path / "cv_results.csv")
    monkeypatch.setattr(train_models, "CV_GRID_CSV", tmp_path / "cv_grid.csv")
    monkeypatch.setattr(train_models, "MODELS_DIR", tmp_path / "models")
    train_models.main()

    expected, _ = features_and_labels(load_features("train"))
    assert len(received) == len(MODEL_NAMES) + 1  # the models and the baseline
    for X in received:
        pd.testing.assert_frame_equal(X, expected)
    saved = {path.stem for path in (tmp_path / "models").iterdir()}
    assert saved == {"baseline", *MODEL_NAMES}


# =============================================================================
# MODELS
# =============================================================================

@pytest.mark.parametrize("name", MODEL_NAMES)
def test_scaler_is_the_first_step_of_the_pipeline(name):
    pipeline, _ = build_pipelines()[name]
    assert [step for step, _ in pipeline.steps] == ["scaler", "model"]
    assert isinstance(pipeline.steps[0][1], StandardScaler)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_separable_classes_are_learnt(name):
    X, y = separable_data()
    assert best_scores(tuned(name, X, y))["cv_accuracy_mean"] > 0.9


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_shuffled_labels_give_chance_level(name):
    # Without a link between features and labels a good score could only come
    # from the held-out rows leaking into the training.
    X, y = separable_data()
    shuffled = y.sample(frac=1, random_state=SEED).reset_index(drop=True)
    assert best_scores(tuned(name, X, shuffled))["cv_accuracy_mean"] < 0.5


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_tuning_twice_gives_the_same_scores(name):
    # Shuffled labels give scores that vary between folds, so a change of
    # folds or of a random state would show; perfect scores would hide it.
    X, y = separable_data()
    shuffled = y.sample(frac=1, random_state=SEED).reset_index(drop=True)
    first = tuned(name, X, shuffled)
    second = tuned(name, X, shuffled)
    assert first.best_params_ == second.best_params_
    for key in first.cv_results_:
        if key.startswith("split"):
            np.testing.assert_array_equal(first.cv_results_[key], second.cv_results_[key])


def test_best_scores_are_those_of_the_highest_macro_f1():
    X, y = separable_data()
    shuffled = y.sample(frac=1, random_state=SEED).reset_index(drop=True)
    search = tuned("knn", X, shuffled)
    scores = best_scores(search)
    macro_f1 = search.cv_results_["mean_test_f1_macro"]
    assert len(set(macro_f1)) > 1
    assert scores["cv_macro_f1_mean"] == max(macro_f1)
    assert scores["cv_accuracy_mean"] == search.cv_results_["mean_test_accuracy"][macro_f1.argmax()]


def test_baseline_scores_one_third_on_balanced_classes():
    X, y = separable_data()
    scores = best_scores(tune_model(build_baseline(), {}, X, y, n_jobs=1))
    assert scores["cv_accuracy_mean"] == pytest.approx(1 / 3, abs=0.02)


# =============================================================================
# SAVED RESULTS
# =============================================================================

@pytest.mark.data
def test_saved_cv_results_have_every_model_above_the_baseline():
    results = pd.read_csv(RESULTS_DIR / "cv_results.csv").set_index("model")
    assert sorted(results.index) == sorted(["baseline", *MODEL_NAMES])
    for column in ["cv_accuracy_mean", "cv_macro_f1_mean"]:
        assert results[column].between(0, 1).all()
        assert (results.loc[MODEL_NAMES, column] > results.loc["baseline", column]).all()


@pytest.mark.data
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_best_parameters_come_from_the_current_grid(name):
    # Fails if a grid was changed without running the training script again.
    results = pd.read_csv(RESULTS_DIR / "cv_results.csv").set_index("model")
    saved = json.loads(results.loc[name, "best_parameters"])
    _, grid = build_pipelines()[name]
    combinations = [{key.replace("model__", ""): value for key, value in combination.items()}
                    for combination in ParameterGrid(grid)]
    assert saved in combinations
