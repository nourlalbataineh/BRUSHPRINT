"""The evaluation: scores, confusion matrix, feature groups and learning evidence."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from brushprint import evaluation
from brushprint.config import CLASS_NAMES, LABEL_SHUFFLES, PROJECT_DIR, RESULTS_DIR, SEED
from brushprint.evaluation import (
    ablation_test,
    best_model_name,
    group_columns,
    learning_curve_test,
    overall_scores,
    painter_confusion,
    per_class_scores,
    permutation_scores,
    shuffled_label_test,
)
from brushprint.features import FEATURE_GROUPS, feature_group
from brushprint.models import build_baseline, build_pipelines, features_and_labels, load_features

MODEL_NAMES = ["baseline", *build_pipelines()]

# Hand-made example: van_gogh 3 paintings (2 right), monet 2 (1 right), rembrandt 1 (right).
TRUE = ["van_gogh", "van_gogh", "van_gogh", "monet", "monet", "rembrandt"]
PREDICTED = ["van_gogh", "van_gogh", "monet", "monet", "van_gogh", "rembrandt"]


def load_script(name):
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_feature_table(rows_per_class=40):
    """Colour separates the painters perfectly; texture and strokes are pure noise."""
    rng = np.random.default_rng(SEED)
    y = pd.Series(np.repeat(CLASS_NAMES, rows_per_class))
    X = pd.DataFrame({
        "image_value_mean": np.repeat([0.0, 10.0, 20.0], rows_per_class) + rng.normal(size=len(y)),
        "lbp_bin00_mean": rng.normal(size=len(y)),
        "stroke_count_mean": rng.normal(size=len(y)),
    })
    return X, y


# =============================================================================
# SCORES
# =============================================================================

def test_scores_of_a_hand_made_example():
    classes = per_class_scores(TRUE, PREDICTED).set_index("class")
    assert classes["precision"].tolist() == pytest.approx([2 / 3, 1 / 2, 1])
    assert classes["recall"].tolist() == pytest.approx([2 / 3, 1 / 2, 1])
    assert classes["f1"].tolist() == pytest.approx([2 / 3, 1 / 2, 1])
    assert classes["paintings"].tolist() == [3, 2, 1]

    scores = overall_scores(TRUE, PREDICTED)
    assert scores["accuracy"] == pytest.approx(4 / 6)
    for name in ["macro_precision", "macro_recall", "macro_f1"]:
        assert scores[name] == pytest.approx((2 / 3 + 1 / 2 + 1) / 3)


def test_precision_and_recall_are_not_swapped():
    # Everything is called monet: monet has recall 1 and precision 1/3.
    classes = per_class_scores(CLASS_NAMES, ["monet"] * 3).set_index("class")
    assert classes.loc["monet", "recall"] == 1
    assert classes.loc["monet", "precision"] == pytest.approx(1 / 3)
    # Painters that are never predicted count as 0, without a warning or NaN.
    assert classes.loc["van_gogh", "precision"] == 0


def test_confusion_matrix_follows_the_order_of_class_names():
    # Alphabetical order would put monet first.
    assert CLASS_NAMES == ["van_gogh", "monet", "rembrandt"]
    assert painter_confusion(TRUE, PREDICTED).tolist() == [[2, 1, 0], [1, 1, 0], [0, 0, 1]]


def test_confusion_matrix_keeps_a_painter_that_never_occurs():
    assert painter_confusion(["monet"], ["monet"]).shape == (3, 3)


def test_best_model_is_chosen_by_cross_validation(monkeypatch, tmp_path):
    path = tmp_path / "cv_results.csv"
    pd.DataFrame({
        "model": ["knn", "svm_rbf", "random_forest"],
        "cv_accuracy_mean": [0.9, 0.7, 0.8],
        "cv_macro_f1_mean": [0.6, 0.9, 0.7],
    }).to_csv(path, index=False)
    monkeypatch.setattr(evaluation, "CV_RESULTS_CSV", path)
    assert best_model_name() == "svm_rbf"


# =============================================================================
# FEATURE GROUPS
# =============================================================================

def test_group_columns_picks_exactly_the_columns_of_the_group():
    columns = [
        "image_id", "image_hue_bin00", "lbp_bin00_mean", "glcm_energy_d1_std", "gabor_w4_a000_mean_mean",
        "hog_bin00_mean", "harris_corner_density_std", "edge_density_mean", "stroke_length_median", "label",
    ]
    features = [name for name in columns if name not in ("image_id", "label")]
    assert group_columns(features, "Colour and intensity") == ["image_hue_bin00"]
    assert group_columns(features, "Texture (LBP, GLCM, Gabor)") == [
        "lbp_bin00_mean", "glcm_energy_d1_std", "gabor_w4_a000_mean_mean"]
    assert group_columns(features, "Edges and strokes (HOG, Harris, strokes)") == [
        "hog_bin00_mean", "harris_corner_density_std", "edge_density_mean", "stroke_length_median"]


def test_every_real_feature_is_in_exactly_one_group():
    X, _ = features_and_labels(load_features("train"))
    groups = [group_columns(X.columns, group) for group in FEATURE_GROUPS]
    assert [len(columns) for columns in groups] == [35, 72, 42]
    assert sorted(sum(groups, [])) == sorted(X.columns)


def test_unknown_feature_has_no_group():
    with pytest.raises(ValueError):
        feature_group("label")


# =============================================================================
# LEARNING EVIDENCE AND IMPORTANCE
# =============================================================================

def test_shuffled_labels_fall_to_chance_level():
    X, y = small_feature_table()
    pipeline, _ = build_pipelines()["svm_rbf"]
    rows = shuffled_label_test(pipeline, X, y)
    assert [row["setting"] for row in rows][:2] == ["real labels", "shuffle 1"]
    assert len(rows) == LABEL_SHUFFLES + 1
    assert rows[0]["cv_accuracy_mean"] > 0.95
    shuffled = [row["cv_accuracy_mean"] for row in rows[1:]]
    assert np.mean(shuffled) == pytest.approx(1 / 3, abs=0.08)
    assert len(set(shuffled)) > 1  # every shuffle is a different one


def test_learning_curve_trains_on_growing_parts_of_the_folds():
    X, y = small_feature_table()
    pipeline, _ = build_pipelines()["logistic_regression"]
    rows = learning_curve_test(pipeline, X, y)
    # 120 paintings, so each fold trains on 96 of them.
    assert [row["paintings"] for row in rows] == [9, 24, 48, 72, 96]
    assert [row["setting"] for row in rows] == ["10%", "25%", "50%", "75%", "100%"]


def test_ablation_finds_the_group_that_carries_the_information():
    X, y = small_feature_table()
    pipeline, grid = build_pipelines()["logistic_regression"]
    rows = {row["setting"]: row for row in ablation_test(pipeline, grid, X, y)}
    assert list(rows) == [*FEATURE_GROUPS, "All features"]
    assert rows["Colour and intensity"]["cv_accuracy_mean"] > 0.95
    assert rows["Texture (LBP, GLCM, Gabor)"]["cv_accuracy_mean"] < 0.6
    assert rows["All features"]["features"] == 3


def test_permutation_importance_finds_the_informative_feature():
    X, y = small_feature_table()
    pipeline, _ = build_pipelines()["logistic_regression"]
    mean, _ = permutation_scores(pipeline.fit(X, y), X, y)
    assert mean.argmax() == 0
    assert mean[0] > 0.4
    assert abs(mean[1:]).max() < 0.05


def test_evaluation_script_predicts_the_test_rows_and_trains_nothing(monkeypatch, tmp_path):
    """Runs main() with stand-in models trained on train rows only."""
    script = load_script("evaluate_models")
    X, y = features_and_labels(load_features("train"))
    forest = build_pipelines()["random_forest"][0].set_params(model__n_estimators=5).fit(X, y)
    svm = build_pipelines()["svm_rbf"][0].fit(X, y)
    models = {"baseline": build_baseline().fit(X, y), "random_forest": forest, "svm_rbf": svm}
    monkeypatch.setattr(script, "load_models", lambda: models)
    monkeypatch.setattr(script, "best_model_name", lambda: "random_forest")
    monkeypatch.setattr(script, "permutation_scores", lambda model, X, y: (np.zeros(X.shape[1]),) * 2)
    # The real results must not be overwritten by a test.
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path)
    script.main()

    predictions = pd.read_csv(tmp_path / "test_predictions.csv")
    test = load_features("test")
    assert predictions["image_id"].tolist() == test["image_id"].tolist()
    expected = forest.predict(features_and_labels(test)[0])
    assert predictions["random_forest"].tolist() == expected.tolist()
    probabilities = pd.read_csv(tmp_path / "test_probabilities.csv")
    assert probabilities["svm_prediction"].tolist() == predictions["svm_rbf"].tolist()
    assert probabilities[[f"p_{name}" for name in CLASS_NAMES]].sum(axis=1).to_numpy() == pytest.approx(1, abs=2e-4)
    results = pd.read_csv(tmp_path / "test_results.csv").set_index("model")
    assert results.loc["baseline", "accuracy"] == pytest.approx(1 / 3, abs=1e-3)


# =============================================================================
# SAVED RESULTS
# =============================================================================

@pytest.mark.data
def test_saved_test_results_have_one_row_per_model():
    results = pd.read_csv(RESULTS_DIR / "test_results.csv").set_index("model")
    assert results.index.tolist() == MODEL_NAMES
    assert results.notna().all().all()
    assert ((results >= 0) & (results <= 1)).all().all()


@pytest.mark.data
def test_saved_scores_agree_with_the_saved_predictions():
    results = pd.read_csv(RESULTS_DIR / "test_results.csv").set_index("model")
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    test = load_features("test")
    assert predictions["image_id"].tolist() == test["image_id"].tolist()
    assert predictions["label"].tolist() == test["label"].tolist()
    for name in MODEL_NAMES:
        for score, value in overall_scores(predictions["label"], predictions[name]).items():
            assert results.loc[name, score] == pytest.approx(value, abs=1e-4)


@pytest.mark.data
def test_saved_shuffled_label_accuracy_is_near_chance():
    table = pd.read_csv(RESULTS_DIR / "learning_evidence.csv")
    shuffled = table[(table["experiment"] == "shuffled_labels") & (table["setting"] != "real labels")]
    assert len(shuffled) == LABEL_SHUFFLES
    assert (shuffled["cv_accuracy_mean"] < 0.5).all()


@pytest.mark.data
def test_saved_ablation_with_all_features_repeats_the_training_result():
    table = pd.read_csv(RESULTS_DIR / "learning_evidence.csv").set_index("setting")
    trained = pd.read_csv(RESULTS_DIR / "cv_results.csv").set_index("model")
    best = trained.loc[best_model_name(), "cv_accuracy_mean"]
    assert table.loc["All features", "cv_accuracy_mean"] == pytest.approx(best, abs=1e-4)
