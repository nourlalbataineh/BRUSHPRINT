"""The exported model, gallery and model card against the project's own files."""

import importlib.util
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES, GALLERY_DIR, OUTPUT_DIR, PROJECT_DIR, RESULTS_DIR
from brushprint.gallery_search import unpack_features
from brushprint.models import features_and_labels, load_features
from brushprint.web import explain_prediction, load_web_model, svm_predict

pytestmark = pytest.mark.data


def load_script(name):
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_web_model_agrees_with_the_trained_svm_on_every_test_painting(tmp_path):
    load_script("export_web_model").export_model(tmp_path / "model.npz")
    model = load_web_model(tmp_path / "model.npz")
    pipeline = joblib.load(OUTPUT_DIR / "models" / "svm_rbf.joblib")
    X, _ = features_and_labels(load_features("test"))

    predictions = [svm_predict(model, row) for row in X.to_dict("records")]
    assert [prediction["label"] for prediction in predictions] == pipeline.predict(X).tolist()
    probabilities = [[p["probabilities"][name] for name in pipeline.classes_] for p in predictions]
    np.testing.assert_allclose(probabilities, pipeline.predict_proba(X), atol=1e-6)


def test_explanation_of_the_starry_night(tmp_path):
    load_script("export_web_model").export_model(tmp_path / "model.npz")
    model = load_web_model(tmp_path / "model.npz")
    table = load_features("test")
    X, _ = features_and_labels(table[table["image_id"] == "vincent-van-gogh_the-starry-night-1889(1)"])
    profiles = load_script("build_web").model_card()["profiles"]
    explanation = explain_prediction(model, X.to_dict("records")[0], profiles)

    assert round(100 * explanation["confidence"]) == 99
    assert (explanation["runner_up"], explanation["lead"]) == ("rembrandt", 98)
    assert [round(100 * group["probability"]) for group in explanation["hidden"].values()] == [96, 94, 100]
    assert {group["label"] for group in explanation["hidden"].values()} == {"van_gogh"}
    assert len(explanation["outside"]) == 12
    assert explanation["typical_outside"] == 1
    assert [item["label"] for item in explanation["evidence"]] == ["mean brightness", "stroke coverage", "edge density"]


def test_saved_probabilities_agree_with_the_saved_predictions():
    probabilities = pd.read_csv(RESULTS_DIR / "test_probabilities.csv")
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    assert probabilities["image_id"].tolist() == predictions["image_id"].tolist()
    assert probabilities["svm_prediction"].tolist() == predictions["svm_rbf"].tolist()


def test_exported_gallery_equals_the_gallery(tmp_path):
    script = load_script("export_web_gallery")
    painting_ids = pd.read_csv(GALLERY_DIR / "gallery.csv")["painting_id"].tolist()
    places = script.export_features(painting_ids, tmp_path)
    assert list(places) == painting_ids

    files = [path.read_bytes() for path in sorted(tmp_path.glob("gallery-*.bin"))]
    assert max(len(data) for data in files) <= script.MAX_FILE_BYTES
    for painting_id, place in places.items():
        points, descriptors = unpack_features(files[place["file"]], place["offset"], place["points"])
        with np.load(GALLERY_DIR / f"{painting_id}.npz") as saved:
            np.testing.assert_array_equal(points, saved["points"])
            np.testing.assert_array_equal(descriptors, saved["descriptors"])


def test_split_of_every_gallery_painting_is_the_one_the_classifier_used():
    splits = load_script("export_web_gallery").painting_splits()
    features = pd.read_csv(RESULTS_DIR / "features.csv")
    assert splits == dict(zip(features["image_id"], features["split"]))
    gallery = pd.read_csv(GALLERY_DIR / "gallery.csv")
    outside = gallery.loc[~gallery["painting_id"].isin(list(splits)), "class"]
    assert set(outside) == {"leonardo"}


def test_model_card_equals_the_saved_results():
    card = load_script("build_web").model_card()
    assert json.loads(json.dumps(card)) == card

    # The tables in results/ have 4 decimals.
    results = pd.read_csv(RESULTS_DIR / "test_results.csv").set_index("model").loc["svm_rbf"]
    assert round(card["accuracy"], 4) == results["accuracy"]
    per_class = pd.read_csv(RESULTS_DIR / "test_per_class.csv")
    per_class = per_class[per_class["model"] == "svm_rbf"].set_index("class")
    assert card["test_paintings"] == per_class["paintings"].sum()
    for name in CLASS_NAMES:
        for score in ["precision", "recall"]:
            assert round(card["per_class"][name][score], 4) == per_class.loc[name, score]

    # Every recognition rate of the summary is over the photos counted here.
    summary = pd.read_csv(RESULTS_DIR / "recognition_summary.csv").set_index("class").loc["all"]
    assert (card["known_photos"], card["unknown_photos"]) == (summary["known_queries"], summary["unknown_queries"])
    assert card["known_recognised"] / card["known_photos"] == summary["recognition_rate"]
    assert card["false_accepts"] / card["unknown_photos"] == summary["false_accept_rate"]
    assert card["gallery_paintings"] == len(pd.read_csv(GALLERY_DIR / "gallery.csv"))

    evidence = pd.read_csv(RESULTS_DIR / "learning_evidence.csv")
    ablation = evidence[evidence["experiment"] == "ablation"]
    assert [row["accuracy"] for row in card["ablation"]] == ablation["cv_accuracy_mean"].tolist()
    # The feature tree on the screen has the groups and sizes of the ablation.
    sizes = {row["setting"]: row["features"] for row in card["ablation"]}
    assert sizes.pop("All features") == sum(sizes.values())
    assert card["feature_groups"] == sizes
