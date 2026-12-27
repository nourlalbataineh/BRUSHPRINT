"""Checks of the real gallery and the recognition results. Skipped without output/dataset/."""

import importlib.util

import pandas as pd
import pytest

from brushprint.config import (
    GALLERY_DIR,
    LEONARDO_CLASS,
    LEONARDO_PAINTINGS,
    METADATA_CSV,
    MIN_RECOGNITION_INLIERS,
    OUTPUT_DIR,
    PROJECT_DIR,
    QUERIES_DIR,
    RESULTS_DIR,
    SEED,
)
from brushprint.recognition import GALLERY_CSV_NAME

pytestmark = pytest.mark.data

if not (GALLERY_DIR / GALLERY_CSV_NAME).exists() or not QUERIES_DIR.is_dir():
    pytest.skip("run scripts/build_gallery.py and scripts/make_queries.py first", allow_module_level=True)


def load_script(name):
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gallery_table():
    return pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME)


@pytest.fixture(scope="module")
def queries():
    return pd.read_csv(RESULTS_DIR / "recognition_queries.csv")


def test_gallery_is_the_dataset_and_the_leonardo_list(gallery_table):
    leonardo = gallery_table[gallery_table["class"] == LEONARDO_CLASS]
    others = gallery_table[gallery_table["class"] != LEONARDO_CLASS]
    metadata = pd.read_csv(METADATA_CSV)
    assert len(others) == 987
    assert set(others["painting_id"]) == set(metadata["image_id"])
    assert sorted(leonardo["file"]) == sorted(f"Data/wikiart/{file}" for file in LEONARDO_PAINTINGS)
    for painting_id in gallery_table["painting_id"]:
        assert (GALLERY_DIR / f"{painting_id}.npz").exists()


def test_no_gallery_painting_is_unused(gallery_table):
    unused = {path.stem for path in (OUTPUT_DIR / "unused").rglob("*.jpg")}
    assert len(unused) > 0
    assert unused.isdisjoint(gallery_table["painting_id"])


def test_known_queries_are_in_the_gallery_and_unknown_ones_are_not(gallery_table, queries):
    known = queries[queries["known"]]
    unknown = queries[~queries["known"]]
    assert len(known) == len(unknown) == 200
    assert set(known["source_id"]) <= set(gallery_table["painting_id"])
    assert set(unknown["source_id"]).isdisjoint(gallery_table["painting_id"])
    # The threshold is chosen on one half and measured on the other.
    assert queries["source_id"].is_unique
    assert (queries.groupby(["known", "split"]).size() == 100).all()


def test_painting_info_describes_every_gallery_painting(gallery_table):
    info = pd.read_csv(RESULTS_DIR / "painting_info.csv")
    assert set(info["painting_id"]) == set(gallery_table["painting_id"])


def test_saved_results_match_a_fresh_evaluation():
    evaluate_recognition = load_script("evaluate_recognition")
    saved = pd.read_csv(RESULTS_DIR / "recognition_results.csv")
    sample = saved.sample(10, random_state=SEED).reset_index(drop=True)
    paths = [QUERIES_DIR / f"{query_id}.jpg" for query_id in sample["query_id"]]
    fresh = evaluate_recognition.match_all(sample[evaluate_recognition.QUERY_COLUMNS], paths)
    fresh["outcome"] = [
        evaluate_recognition.outcome(row, MIN_RECOGNITION_INLIERS) for _, row in fresh.iterrows()
    ]
    assert list(fresh["outcome"]) == list(sample["outcome"])
    # Another OpenCV build can find slightly different keypoints. A chance
    # best match may then change, but a recognised painting may not.
    recognised = sample["outcome"] == "recognised"
    assert list(fresh.loc[recognised, "best_id"]) == list(sample.loc[recognised, "best_id"])
    difference = (fresh["best_inliers"] - sample["best_inliers"]).abs()
    assert (difference <= 3 + 0.05 * sample["best_inliers"]).all()


def test_saved_stress_results_match_a_fresh_run(tmp_path, monkeypatch):
    stress_recognition = load_script("stress_recognition")
    monkeypatch.setattr(stress_recognition, "STRESS_DIR", tmp_path)
    saved = pd.read_csv(RESULTS_DIR / "recognition_stress_photos.csv")
    files = pd.read_csv(RESULTS_DIR / "recognition_queries.csv").set_index("query_id")["file"]
    sample = saved.sample(3, random_state=SEED).reset_index(drop=True)
    photos = sample[["distortion", "level", "query_id", "source_id", "class", "known"]].copy()
    photos["file"] = list(files[photos["query_id"]])
    # One process: the photo folder set above is not passed on to others.
    fresh = stress_recognition.run_photos(photos, n_jobs=1)
    assert list(fresh["outcome"]) == list(sample["outcome"])
    # The same allowance for another OpenCV build as above.
    difference = (fresh["best_inliers"] - sample["best_inliers"]).abs()
    assert (difference <= 3 + 0.05 * sample["best_inliers"]).all()
