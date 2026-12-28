"""The demo command and the demo folder, on synthetic images."""

import cv2
import numpy as np
import pandas as pd
import pytest

from brushprint.config import CLASS_NAMES
from scripts import demo, identify, make_demo


class StubModel:
    """Stands in for the trained SVM, which is not on GitHub."""


def save_image(path, height, width, seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def stub_classifier(monkeypatch):
    """Always answers Monet; the size check of the preprocessing stays real."""
    def predict(path, model):
        identify.preprocess(path, path.stem)
        return "monet", {"van_gogh": 0.2, "monet": 0.7, "rembrandt": 0.1}, {}

    monkeypatch.setattr(demo.joblib, "load", lambda path: StubModel())
    monkeypatch.setattr(demo, "predict_painter", predict)


# =============================================================================
# scripts/demo.py
# =============================================================================

def test_classify_never_loads_the_gallery(tmp_path, monkeypatch, stub_classifier):
    def refuse(*arguments, **options):
        raise AssertionError("classify used the recognition")

    for module, name in [(identify, "load_gallery"), (identify, "best_matches"), (identify, "image_features"),
                         (demo, "find_matches"), (demo, "print_identity")]:
        monkeypatch.setattr(module, name, refuse)
    path = save_image(tmp_path / "a.png", 1200, 1300)
    assert demo.classify([path], n_jobs=1) == ["monet"]


def test_classify_goes_on_after_images_without_an_answer(tmp_path, capsys, stub_classifier):
    small = save_image(tmp_path / "a_small.png", 300, 400)
    broken = tmp_path / "b_broken.jpg"
    broken.write_text("not an image")
    large = save_image(tmp_path / "c_large.png", 1200, 1300)
    assert demo.classify([small, broken, large], n_jobs=1) == [None, None, "monet"]
    printed = capsys.readouterr().out
    assert "no prediction for a_small.png: image is too small" in printed
    assert "no prediction for b_broken.jpg" in printed


def test_classify_judges_only_images_in_a_painter_folder(tmp_path, capsys, stub_classifier):
    paths = [
        save_image(tmp_path / "monet" / "a.png", 1200, 1200),
        save_image(tmp_path / "rembrandt" / "b.png", 1200, 1200),
        save_image(tmp_path / "other" / "c.png", 1200, 1200),
    ]
    demo.classify(paths, n_jobs=1)
    lines = capsys.readouterr().out.splitlines()
    assert "right" in lines[1] and "WRONG" in lines[2]
    assert "right" not in lines[3] and "WRONG" not in lines[3]
    assert lines[4] == "1 of 2 right: accuracy 0.500"


def test_find_images_takes_images_of_all_subfolders(tmp_path):
    first = save_image(tmp_path / "a" / "1.JPG", 10, 10)
    second = save_image(tmp_path / "b" / "2.png", 10, 10)
    (tmp_path / "notes.md").write_text("text")
    (tmp_path / "._1.jpg").write_text("made by macOS")
    assert demo.find_images(tmp_path) == [first, second]
    assert demo.find_images(first) == [first]


def test_pick_returns_existing_files_and_skips_empty_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "DEMO_DIR", tmp_path)
    save_image(tmp_path / "05_leonardo" / "a.png", 10, 10)
    save_image(tmp_path / "01_test_paintings" / "monet" / "b.png", 10, 10)
    (tmp_path / "11_phone").mkdir()
    picked = demo.pick_images(list(demo.FOLDERS))
    assert [name for name, _ in picked] == ["01_test_paintings", "05_leonardo"]
    assert all(path.is_file() for _, path in picked)


def test_a_missing_gallery_image_gives_an_answer_without_a_figure(tmp_path, monkeypatch, capsys):
    painting_id = pd.read_csv(identify.PAINTING_INFO_CSV)["painting_id"][0]
    pd.DataFrame({"painting_id": [painting_id], "file": ["not/here.jpg"]}).to_csv(
        tmp_path / identify.GALLERY_CSV_NAME, index=False)
    monkeypatch.setattr(identify, "GALLERY_DIR", tmp_path)
    matches = [(painting_id, 100), (painting_id, 5)]
    assert identify.print_identity(tmp_path / "photo.jpg", matches) == painting_id
    assert "No match figure" in capsys.readouterr().out


# =============================================================================
# scripts/make_demo.py
# =============================================================================

def test_pick_is_the_same_for_the_same_names():
    names = [f"painting_{number:02d}.jpg" for number in range(40)]
    first = make_demo.pick(names, 6)
    assert first == make_demo.pick(reversed(names), 6)
    assert first == sorted(first)
    assert len(set(first)) == 6 and set(first) <= set(names)


def test_pick_large_leaves_out_small_images(tmp_path):
    side = make_demo.smallest_short_side()
    small = save_image(tmp_path / "small.png", side - 1, side + 50)
    large = save_image(tmp_path / "large.png", side, side + 50)
    assert make_demo.pick_large([small, large], 1) == [large]


def test_clear_close_and_wrong_paintings():
    table = pd.DataFrame({
        "image_id": ["d", "c", "b", "a"],
        "label": ["monet", "monet", "monet", "rembrandt"],
        "svm_prediction": ["monet", "monet", "monet", "monet"],
        "p_van_gogh": [0.0, 0.0, 0.3, 0.1],
        "p_monet": [1.0, 1.0, 0.4, 0.8],
        "p_rembrandt": [0.0, 0.0, 0.3, 0.1],
    })
    picked = make_demo.pick_from_test(table)
    # Equal confidence: the order of the ids decides.
    assert list(picked["clear"]["image_id"]) == ["c", "d", "b"]
    assert list(picked["close"]["image_id"]) == ["b", "c", "d"]
    assert list(picked["wrong"]["image_id"]) == ["a"]


def test_changed_copies_have_the_size_and_change_of_their_name():
    image = np.random.default_rng(0).integers(0, 256, (1000, 1500, 3), dtype=np.uint8)
    copies = make_demo.changed_copies(image)
    assert set(copies) == {"mirrored", "rotated-90", "gray", "negative", "900px"}
    np.testing.assert_array_equal(copies["mirrored"], image[:, ::-1])
    np.testing.assert_array_equal(copies["rotated-90"], np.rot90(image, k=-1))
    np.testing.assert_array_equal(copies["negative"].astype(int) + image, 255)
    assert copies["gray"].shape == (1000, 1500)
    assert copies["900px"].shape == (900, 1350, 3)


def test_images_that_are_not_paintings():
    plain = make_demo.plain_image()
    assert len(np.unique(plain.reshape(-1, 3), axis=0)) == 1
    page = make_demo.text_page()
    assert page.shape == (*make_demo.PAGE_SIZE, 3)
    # Mostly white, with some black text.
    assert 0.8 < (page == 255).mean() < 0.99
    assert page.min() == 0
    np.testing.assert_array_equal(page, make_demo.text_page())
    for image in [plain, page]:
        assert min(image.shape[:2]) >= make_demo.smallest_short_side()


def test_png_is_saved_without_loss(tmp_path):
    image = np.random.default_rng(1).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    make_demo.save_png(image, tmp_path / "a.png")
    np.testing.assert_array_equal(make_demo.load_rgb(tmp_path / "a.png"), image)


@pytest.mark.parametrize("name, painter", [
    ("vincent-van-gogh_irises__mirrored.png", "van_gogh"),
    ("paul-signac_breakfast.jpg", "paul-signac"),
    ("plain-colour.png", None),
])
def test_true_painter_comes_from_the_file_name(tmp_path, name, painter):
    assert make_demo.true_painter(tmp_path / name) == painter


def test_summary_line_counts_each_kind_of_answer():
    rows = pd.DataFrame({
        "file": ["claude-monet_a.jpg", "paul-signac_b.jpg", "leonardo-da-vinci_c__x.jpg", "claude-monet_d.jpg"],
        "recognised_as": ["unknown", "unknown", "leonardo-da-vinci_c", "claude-monet_e"],
        "predicted_painter": ["monet", "rembrandt", None, "van_gogh"],
        "right": [True, None, None, False],
    })
    line = make_demo.summary_line(rows, {"leonardo-da-vinci_c", "claude-monet_e"})
    assert line == ("right painter: 1 of 2; not by one of the three painters, named: Rembrandt 1; "
                    "recognised: 1 of 1; answered unknown, correctly: 2 of 3; too small for the painter: 1")


def test_notes_go_under_their_folder():
    notes = make_demo.read_notes("## 05_leonardo\n\nLook here.\n\n## Times\n\nOne second.\n")
    assert notes == {"05_leonardo": "Look here.", "Times": "One second."}
    expected = pd.DataFrame(columns=make_demo.EXPECTED_COLUMNS)
    guide = make_demo.guide_text(expected, set(), notes)
    assert guide.index("## 05_leonardo") < guide.index("Look here.") < guide.index("## 06_")
    assert guide.index("## 11_phone") < guide.index("## Times") < guide.index("One second.")


def test_zip_has_the_same_bytes_every_time(tmp_path, monkeypatch):
    folder = tmp_path / "demo"
    save_image(folder / "05_leonardo" / "a.png", 10, 10)
    monkeypatch.setattr(make_demo, "DEMO_DIR", folder)
    monkeypatch.setattr(make_demo, "ZIP_PATH", tmp_path / "demo.zip")
    make_demo.write_zip()
    first = make_demo.ZIP_PATH.read_bytes()
    (folder / "05_leonardo" / "a.png").touch()
    make_demo.write_zip()
    assert make_demo.ZIP_PATH.read_bytes() == first


def test_every_folder_has_a_known_command():
    for question, commands in demo.FOLDERS.values():
        assert question.endswith("?")
        assert set(commands) <= {"classify", "recognise"} and commands
    assert set(make_demo.ARTIST_CLASSES.values()) == set(CLASS_NAMES)
