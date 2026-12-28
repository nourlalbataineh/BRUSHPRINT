"""The web console's Python part, on synthetic images and models."""

import importlib.util
import io

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from brushprint import gallery_search, web
from brushprint.config import (
    CLASS_NAMES,
    MATCH_LONG_SIDE,
    MIN_RECOGNITION_INLIERS,
    N_PATCHES,
    PROJECT_DIR,
    READABLE_FEATURES,
    SEED,
)
from brushprint.features import FEATURE_GROUPS, feature_group, painting_features
from brushprint.matching import load_gray_for_matching
from brushprint.models import build_pipelines
from brushprint.preprocessing import preprocess_rgb
from brushprint.recognition import UNKNOWN, best_matches, image_features

# The entries of gallery.json, with the two values the result uses.
PAINTINGS = {f"painting-{number:02d}": {"split": None, "artist": "Leonardo da Vinci"} for number in range(20)}
PAINTINGS["painting-03"] = {"split": "train", "artist": "Claude Monet"}
PAINTINGS["painting-04"] = {"split": "test", "artist": "Claude Monet"}
CARD = {
    "per_class": {name: {"precision": 0.9, "recall": 0.8} for name in CLASS_NAMES},
    "profiles": {"train_range": {}, "readable": {}, "typical_outside": 1.0},
}


def load_script(name):
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def painted_image(height, width, seed=0):
    """An RGB image full of random ellipses: edges, enclosed regions and SIFT keypoints."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 120, dtype=np.uint8)
    for _ in range(height * width // 700):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axes = (int(rng.integers(8, 30)), int(rng.integers(4, 12)))
        colour = tuple(int(value) for value in rng.integers(0, 256, size=3))
        cv2.ellipse(image, centre, axes, float(rng.integers(0, 180)), 0, 360, colour, -1)
    return image


def file_bytes(rgb, file_format="PNG", **options):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format=file_format, **options)
    return buffer.getvalue()


def overlapping_classes(columns, rows_per_class=60):
    """Three classes that overlap, so every support vector and probability matters."""
    rng = np.random.default_rng(SEED)
    blocks = [rng.normal(loc=number * 0.4, size=(rows_per_class, len(columns))) for number in range(3)]
    return pd.DataFrame(np.vstack(blocks), columns=columns), np.repeat(CLASS_NAMES, rows_per_class)


def exported_model(pipeline, path):
    np.savez(path, **load_script("export_web_model").model_arrays(pipeline))
    return web.load_web_model(path)


# =============================================================================
# CLASSIFIER
# =============================================================================


@pytest.mark.parametrize("gamma", ["scale", 0.01])
def test_svm_predict_equals_scikit_learn(tmp_path, gamma):
    X, y = overlapping_classes([f"feature_{number}" for number in range(6)])
    pipeline = build_pipelines()["svm_rbf"][0].set_params(model__C=10, model__gamma=gamma).fit(X, y)
    model = exported_model(pipeline, tmp_path / "model.npz")

    new, _ = overlapping_classes(list(X.columns), rows_per_class=100)
    new = new + np.random.default_rng(1).normal(size=new.shape)
    predictions = [web.svm_predict(model, row) for row in new.to_dict("records")]

    labels = pipeline.predict(new)
    # The test only means something if every class is predicted.
    assert set(labels) == set(CLASS_NAMES)
    assert [prediction["label"] for prediction in predictions] == labels.tolist()
    probabilities = [[p["probabilities"][name] for name in pipeline.classes_] for p in predictions]
    np.testing.assert_allclose(probabilities, pipeline.predict_proba(new), atol=1e-6)


def test_exported_model_keeps_every_array_exactly(tmp_path):
    X, y = overlapping_classes([f"feature_{number}" for number in range(4)])
    pipeline = build_pipelines()["svm_rbf"][0].fit(X, y)
    arrays = load_script("export_web_model").model_arrays(pipeline)
    model = exported_model(pipeline, tmp_path / "model.npz")
    assert set(model) == set(arrays)
    for name, array in arrays.items():
        np.testing.assert_array_equal(model[name], array)
        assert model[name].dtype == np.asarray(array).dtype


# =============================================================================
# GALLERY
# =============================================================================


def test_packed_features_are_read_back_exactly():
    rng = np.random.default_rng(SEED)
    paintings = []
    for count in [7, 0, 1000]:
        points = rng.uniform(0, 640, size=(count, 2)).astype(np.float32)
        paintings.append((points, rng.integers(0, 256, size=(count, 128), dtype=np.uint8)))

    data = b""
    offsets = []
    for points, descriptors in paintings:
        offsets.append(len(data))
        data += gallery_search.pack_features(points, descriptors)

    for (points, descriptors), offset in zip(paintings, offsets):
        read_points, read_descriptors = gallery_search.unpack_features(data, offset, len(points))
        np.testing.assert_array_equal(read_points, points)
        np.testing.assert_array_equal(read_descriptors, descriptors)
        assert read_points.dtype == np.float32 and read_descriptors.dtype == np.uint8


def small_gallery(count=20):
    gallery = {}
    for number in range(count):
        data = file_bytes(painted_image(300, 400, seed=number))
        points, descriptors = gallery_search.photo_features(data)
        gallery[f"painting-{number:02d}"] = (points, descriptors.astype(np.uint8))
    return gallery


@pytest.fixture(scope="module")
def gallery():
    return small_gallery()


@pytest.mark.parametrize("file_format", ["PNG", "JPEG"])
def test_photo_is_read_from_memory_as_from_a_file(tmp_path, file_format):
    data = file_bytes(painted_image(500, 700), file_format)
    path = tmp_path / "photo"
    path.write_bytes(data)
    gray, colour = gallery_search.decode_for_matching(data)
    np.testing.assert_array_equal(gray, load_gray_for_matching(path, MATCH_LONG_SIDE))
    assert colour.shape == (*gray.shape, 3)
    np.testing.assert_array_equal(gallery_search.photo_features(data)[1], image_features(path)[1])


def test_split_gallery_gives_the_same_recognition_as_the_whole(gallery):
    data = file_bytes(painted_image(300, 400, seed=3))
    query = gallery_search.photo_features(data)
    floats = {name: (points, descriptors.astype(np.float32)) for name, (points, descriptors) in gallery.items()}
    expected = best_matches(query, floats, top=5)

    names = list(gallery)
    for n_parts in [1, 3]:
        parts = []
        for number in range(n_parts):
            part = {name: gallery[name] for name in names[number::n_parts]}
            scores = [score for batch in gallery_search.match_batches(query, part) for score in batch]
            assert len(scores) == len(part)
            parts.append(gallery_search.finish_search(query, part, scores))
        found = web.recognition_step(data, parts, 0)["data"]
        assert [(c["painting_id"], c["inliers"]) for c in found["candidates"]] == expected
        assert found["recognised"]
        assert 0 < len(found["pairs"]) <= gallery_search.MAX_MATCH_LINES


# =============================================================================
# THE WHOLE ANALYSIS
# =============================================================================


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """An SVM trained on random numbers with the real feature names."""
    result = preprocess_rgb(painted_image(1200, 1300), "names")
    row, _ = painting_features(result["hsv"], result["gray"], result["patch_positions"])
    X, y = overlapping_classes(list(row), rows_per_class=20)
    pipeline = build_pipelines()["svm_rbf"][0].fit(X, y)
    return exported_model(pipeline, tmp_path_factory.mktemp("model") / "model.npz")


@pytest.fixture(scope="module")
def large_photo():
    return painted_image(1200, 1300, seed=50)


@pytest.fixture(scope="module")
def steps(large_photo, gallery, model):
    return web.analyse(file_bytes(large_photo), "my photo.png", gallery, model, CARD, PAINTINGS)


def test_analyse_returns_the_nine_steps_in_order(steps):
    assert [step["step"] for step in steps] == list(range(9))
    assert [step["name"] for step in steps] == web.STEP_NAMES
    for step in steps:
        assert step["seconds"] >= 0
        assert step["data"]
    # Steps 5, 7 and 8 are numbers only.
    assert [step["step"] for step in steps if not step["images"]] == [5, 7, 8]


def test_every_image_decodes_and_fits_the_screen(steps):
    for step in steps:
        for name, data in step["images"].items():
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                assert max(image.size) <= web.DISPLAY_SIDE, name


def test_numbers_of_the_steps_agree_with_the_pipeline(steps, large_photo):
    result = preprocess_rgb(large_photo, "my photo")
    row, _ = painting_features(result["hsv"], result["gray"], result["patch_positions"])

    corners = [(c["row"], c["column"]) for c in steps[2]["data"]["accepted"]]
    assert corners == result["patch_positions"]
    assert {item["name"]: item["value"] for item in steps[5]["data"]["features"]} == row
    assert [item["group"] for item in steps[5]["data"]["features"]].count(0) == 35

    patches = steps[4]["data"]["patches"]
    assert len(patches) == N_PATCHES
    assert sum(patch["strokes"] for patch in patches) == row["stroke_pooled_count"] > 0
    assert [len(patch["ellipses"]) for patch in patches] == [patch["strokes"] for patch in patches]
    assert sum(steps[4]["data"]["directions"]) == pytest.approx(1)
    assert sum(steps[3]["data"]["before"]) == pytest.approx(1)
    assert steps[7]["data"]["label"] in CLASS_NAMES


def test_unknown_painting_is_not_recognised(steps):
    assert steps[6]["data"]["candidates"][0]["inliers"] < MIN_RECOGNITION_INLIERS
    assert steps[8]["data"]["painting_id"] == UNKNOWN
    assert steps[8]["data"]["painter"] == steps[7]["data"]["label"]


def test_small_photo_is_only_recognised(gallery, model):
    data = file_bytes(painted_image(300, 400, seed=3))
    steps = web.analyse(data, "small.png", gallery, model, CARD, PAINTINGS)
    assert [step["step"] for step in steps] == [0, 6, 8]
    assert steps[0]["data"]["painter_possible"] is False
    assert steps[0]["data"]["short_side"] == 300
    assert steps[2]["data"]["painting_id"] == "painting-03"
    assert steps[2]["data"]["painter"] is None


TRAIN_NOTE = "Train: this painting was in the training set, so the painter prediction is not a test of the model."


OUTSIDE_NOTE = ("Leonardo da Vinci is not one of the three painters the classifier knows, "
                "so this is only the closest of the three.")


@pytest.mark.parametrize("painting_id, split_note, outside_note", [
    ("painting-03", TRAIN_NOTE, None),
    ("painting-04", "Test: unseen by the classifier.", None),
    ("painting-05", None, OUTSIDE_NOTE),  # in the gallery, not in the dataset
])
def test_result_says_what_the_classifier_knows_of_the_painting(painting_id, split_note, outside_note):
    recognition = {"recognised": True, "candidates": [{"painting_id": painting_id, "inliers": 50}]}
    steps = {6: {"data": recognition}, 7: {"data": {"label": "monet", "low_confidence": False}}}
    data = web.result_step(steps, PAINTINGS)["data"]
    assert (data["split_note"], data["outside_note"]) == (split_note, outside_note)
    # An unknown painting has no note, whatever its closest candidate is.
    recognition["recognised"] = False
    data = web.result_step(steps, PAINTINGS)["data"]
    assert (data["split_note"], data["outside_note"]) == (None, None)


@pytest.mark.parametrize("number, note", [
    (3, "Train: this painting was in the training set."),  # no prediction to warn about
    (4, "Test: unseen by the classifier."),
    (5, None),  # by a painter the classifier does not know, but nothing was predicted
])
def test_small_photo_also_shows_the_split(gallery, model, number, note):
    data = file_bytes(painted_image(300, 400, seed=number))
    steps = web.analyse(data, "small.png", gallery, model, CARD, PAINTINGS)
    assert steps[-1]["data"]["split_note"] == note
    assert steps[-1]["data"]["painting_id"] == f"painting-{number:02d}"
    assert steps[-1]["data"]["outside_note"] is None


@pytest.mark.parametrize("short_side, possible", [(1161, False), (1162, True)])
def test_smallest_photo_the_painter_analysis_accepts(short_side, possible):
    rgb = np.zeros((short_side, 1300, 3), dtype=np.uint8)
    step = web.intake_step(file_bytes(rgb), "photo.png", rgb, "Pillow")
    assert step["data"]["painter_possible"] is possible


def test_decoder_is_reported(large_photo, model):
    data = file_bytes(large_photo)
    assert next(web.painter_steps(data, "a.png", model, CARD))["data"]["decoder"] == "Pillow"
    given = next(web.painter_steps(data, "a.png", model, CARD, rgb=large_photo))
    assert given["data"]["decoder"] == "libjpeg-turbo"


def test_pixels_of_another_size_are_refused(large_photo, model):
    with pytest.raises(ValueError, match="decoded image"):
        next(web.painter_steps(file_bytes(large_photo), "a.png", model, CARD, rgb=large_photo[:, :-1]))


def test_damaged_file_is_refused(large_photo, model):
    data = file_bytes(large_photo, "JPEG", quality=90)
    with pytest.raises(OSError):
        next(web.painter_steps(data[:len(data) // 2], "a.jpg", model, CARD))


def test_low_confidence_when_the_most_probable_painter_is_another(monkeypatch):
    prediction = {
        "label": "monet", "decisions": [0.1, 0.1, 0.1],
        "probabilities": {"monet": 0.3, "rembrandt": 0.3, "van_gogh": 0.4},
    }
    monkeypatch.setattr(web, "svm_predict", lambda model, features: prediction)
    model = {"classes": sorted(CLASS_NAMES), "feature_names": [], "mean": []}
    assert web.classification_step(model, {}, CARD)["data"]["low_confidence"] is True
    prediction["label"] = "van_gogh"
    assert web.classification_step(model, {}, CARD)["data"]["low_confidence"] is False


# =============================================================================
# WHY THIS PAINTER
# =============================================================================


def test_every_readable_feature_exists(model):
    assert set(READABLE_FEATURES) <= {str(name) for name in model["feature_names"]}


def test_hidden_group_equals_a_prediction_with_the_scaler_mean(steps, model):
    row = {item["name"]: item["value"] for item in steps[5]["data"]["features"]}
    explanation = steps[7]["data"]["explanation"]
    label = steps[7]["data"]["label"]
    assert list(explanation["hidden"]) == list(FEATURE_GROUPS)
    for group, found in explanation["hidden"].items():
        by_hand = dict(row)
        for column, name in enumerate(model["feature_names"].tolist()):
            if feature_group(name) == group:
                by_hand[name] = model["mean"][column]
        expected = web.svm_predict(model, by_hand)
        assert found == {"probability": expected["probabilities"][label], "label": expected["label"]}
    # Hiding changes a copy, not the painting's own features.
    assert web.svm_predict(model, row)["probabilities"][label] == explanation["confidence"]


@pytest.mark.parametrize("label, runner_up, lead", [("van_gogh", "rembrandt", 98), ("rembrandt", "van_gogh", -98)])
def test_lead_is_the_difference_of_the_percentages_on_the_screen(monkeypatch, label, runner_up, lead):
    prediction = {"label": label, "probabilities": {"monet": 0.0001, "rembrandt": 0.0053, "van_gogh": 0.9946}}
    monkeypatch.setattr(web, "svm_predict", lambda model, features: prediction)
    explanation = web.explain_prediction({"feature_names": [], "mean": []}, {}, CARD["profiles"])
    assert (explanation["runner_up"], explanation["lead"]) == (runner_up, lead)


def test_features_outside_the_train_range_are_named():
    train_range = {"low": [0, 1], "inside": [0, 1], "edge": [0, 1], "high": [0, 1]}
    row = {"low": -0.1, "inside": 0.5, "edge": 1, "high": 1.1}
    assert web.outside_features(row, train_range) == ["low", "high"]


def evidence_profile(predicted_median, other_median):
    """A measure with standard deviation 1, whose usual values lie within 1 of the median."""
    ranges = {"monet": predicted_median, "rembrandt": other_median}
    return {"std": 1.0, **{name: [median - 1, median, median + 1] for name, median in ranges.items()}}


def test_evidence_keeps_the_three_strongest_measures():
    names = list(READABLE_FEATURES)
    # The painting has the value 0 everywhere, and the predicted painter's
    # median is 0 too, so the score is the distance to the other median.
    other_medians = [1.0, 3.0, 0.5, 0.4, -2.0]
    readable = {name: evidence_profile(0, other) for name, other in zip(names, other_medians)}
    # Very far from the other painter, but also outside the predicted painter's range.
    readable[names[5]] = evidence_profile(1.5, 9)
    row = dict.fromkeys(names, 0.0)

    evidence = web.find_evidence(row, readable, "monet", "rembrandt")
    assert [item["feature"] for item in evidence] == [names[1], names[4], names[0]]
    assert evidence[0]["label"] == READABLE_FEATURES[names[1]][0]
    assert evidence[0]["predicted_range"] == [-1, 1]
    assert evidence[0]["runner_up_range"] == [2, 4]

    # The limit itself counts, anything less does not.
    limits = {name: readable[name] for name in names[2:4]}
    assert [item["feature"] for item in web.find_evidence(row, limits, "monet", "rembrandt")] == [names[2]]
    nothing = {name: readable[name] for name in [names[3], names[5]]}
    assert web.find_evidence(row, nothing, "monet", "rembrandt") == []


def test_profiles_use_the_train_rows_only():
    build_web = load_script("build_web")
    X, y = overlapping_classes(list(READABLE_FEATURES))
    table = X.assign(image_id=[f"painting-{number}" for number in range(len(X))], label=y, split="train")
    profiles = build_web.training_profiles(table)
    assert profiles["paintings"] == len(table)

    extreme = table.iloc[[0]].assign(split="test", **dict.fromkeys(READABLE_FEATURES, 1e9))
    with_test = pd.concat([table, extreme], ignore_index=True)
    assert build_web.training_profiles(with_test) == profiles
    # The only number about the test paintings: all measures of this one are unusual.
    assert build_web.typical_outside(with_test, profiles["train_range"]) == len(READABLE_FEATURES)


# =============================================================================
# SERVICE WORKER
# =============================================================================


def test_service_worker_saves_every_file_of_the_page():
    folder = PROJECT_DIR / "web"
    suffixes = {".css", ".js", ".woff2", ".jpg", ".wasm"}
    files = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.suffix in suffixes}
    text = (folder / "sw.js").read_text(encoding="utf-8")
    listed = text.split("const PAGE_FILES = [")[1].split("];")[0]
    saved = {line.strip().strip('",') for line in listed.splitlines() if line.strip()}
    # The browser itself keeps sw.js; "./" is index.html.
    assert saved == files - {"sw.js"} | {"./"}
