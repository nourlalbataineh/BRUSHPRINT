"""The demo folder against the dataset and the saved results. Skipped without output/dataset/."""

import pandas as pd
import pytest

from brushprint.config import DEMO_DIR, GALLERY_DIR, METADATA_CSV, RESULTS_DIR, SEED
from brushprint.recognition import GALLERY_CSV_NAME
from scripts import demo

pytestmark = pytest.mark.data

if not (DEMO_DIR / "expected.csv").exists():
    pytest.skip("run scripts/make_demo.py first", allow_module_level=True)


def painting_ids(folder):
    """The painting of every image; what follows "__" says how the image was changed."""
    paths = demo.find_images(DEMO_DIR / folder)
    assert len(paths) > 0
    return [path.stem.split("__")[0] for path in paths]


def test_live_predictions_are_the_saved_ones():
    saved = pd.read_csv(RESULTS_DIR / "test_predictions.csv").sample(5, random_state=SEED)
    paths = [
        DEMO_DIR / "01_test_paintings" / label / f"{image_id}.jpg"
        for label, image_id in zip(saved["label"], saved["image_id"])
    ]
    assert demo.classify(paths, n_jobs=1) == list(saved["svm_rbf"])


def test_test_paintings_are_exactly_the_test_split():
    metadata = pd.read_csv(METADATA_CSV)
    test = metadata[metadata["split"] == "test"]
    paths = demo.find_images(DEMO_DIR / "01_test_paintings")
    assert sorted((path.parent.name, path.stem) for path in paths) == sorted(zip(test["class"], test["image_id"]))


def test_wrong_paintings_are_exactly_the_errors_of_the_svm():
    saved = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    errors = saved.loc[saved["svm_rbf"] != saved["label"], "image_id"]
    assert len(errors) == 21
    assert sorted(painting_ids("02_picked_from_test/wrong")) == sorted(errors)


@pytest.mark.parametrize("folder", [
    "03_unused_paintings", "04_other_painters", "06_sketches_and_early_work", "08_recognise_unknown",
])
def test_unknown_images_are_not_gallery_paintings(folder):
    gallery = pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME)["painting_id"]
    assert set(painting_ids(folder)).isdisjoint(gallery)


def test_expected_answers_cover_every_image():
    expected = pd.read_csv(DEMO_DIR / "expected.csv")
    listed = {f"{folder}/{file}" for folder, file in zip(expected["folder"], expected["file"])}
    images = {
        path.relative_to(DEMO_DIR).as_posix()
        for path in demo.find_images(DEMO_DIR) if "11_phone" not in path.parts
    }
    assert listed == images
