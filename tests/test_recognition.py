"""Recognition of known paintings, on synthetic images."""

import importlib.util

import cv2
import numpy as np
import pandas as pd
import pytest

from brushprint import config
from brushprint.config import PROJECT_DIR, RESULTS_DIR
from brushprint.matching import sift_features, symmetric_inliers
from brushprint.recognition import (
    UNKNOWN,
    best_matches,
    build_gallery,
    decide,
    image_features,
    load_gallery,
    match_picture,
    recognise,
    symmetric_inlier_points,
)

# Any value between the inliers of chance matches and of a real match works
# for these images; the project's own threshold is chosen on real paintings.
TEST_MIN_INLIERS = 20


def load_script(name):
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_queries = load_script("make_queries")
evaluate_recognition = load_script("evaluate_recognition")
build_painting_info = load_script("build_painting_info")
stress_recognition = load_script("stress_recognition")
make_figures = load_script("make_figures")


def make_texture(seed, height=480, width=640):
    """Smoothed noise: blobs of many sizes, so SIFT finds many keypoints."""
    noise = np.random.default_rng(seed).integers(0, 256, (height, width), dtype=np.uint8)
    fine = cv2.GaussianBlur(noise, (0, 0), 3).astype(np.float32)
    coarse = cv2.GaussianBlur(noise, (0, 0), 9).astype(np.float32)
    return cv2.normalize(fine + 2 * coarse, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def photo_of(gray):
    """The image scaled, rotated and seen in perspective."""
    height, width = gray.shape
    source = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    target = np.array([[60, 20], [500, 70], [470, 420], [20, 350]], dtype=np.float32)
    return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(source, target), (540, 450))


@pytest.fixture(scope="module")
def gallery():
    return {f"painting_{seed}": sift_features(make_texture(seed)) for seed in range(4)}


# =============================================================================
# RECOGNITION
# =============================================================================

def test_warped_copy_is_recognised(gallery):
    painting_id, inliers = recognise(sift_features(photo_of(make_texture(2))), gallery, TEST_MIN_INLIERS)
    assert painting_id == "painting_2"
    assert inliers >= TEST_MIN_INLIERS


def test_different_image_is_unknown(gallery):
    painting_id, inliers = recognise(sift_features(photo_of(make_texture(99))), gallery, TEST_MIN_INLIERS)
    assert painting_id == UNKNOWN
    assert inliers < TEST_MIN_INLIERS


def test_threshold_decides(gallery):
    query = sift_features(photo_of(make_texture(2)))
    _, inliers = recognise(query, gallery, 1)
    assert recognise(query, gallery, inliers) == ("painting_2", inliers)
    assert recognise(query, gallery, inliers + 1) == (UNKNOWN, inliers)


def test_blank_photo_is_unknown(gallery):
    blank = sift_features(np.full((300, 400), 128, np.uint8))
    assert recognise(blank, gallery, 1) == (UNKNOWN, 0)


def test_best_matches_are_sorted_and_limited(gallery):
    matches = best_matches(sift_features(photo_of(make_texture(1))), gallery, top=3)
    assert len(matches) == 3
    assert matches[0][0] == "painting_1"
    inliers = [count for _, count in matches]
    assert inliers == sorted(inliers, reverse=True)


def test_equal_scores_do_not_depend_on_gallery_order(gallery):
    blank = sift_features(np.full((300, 400), 128, np.uint8))
    reversed_gallery = dict(reversed(list(gallery.items())))
    assert best_matches(blank, gallery) == best_matches(blank, reversed_gallery)


def test_drawn_points_are_the_counted_inliers(gallery):
    query = sift_features(photo_of(make_texture(2)))
    points_a, points_b = symmetric_inlier_points(query, gallery["painting_2"])
    _, inliers = symmetric_inliers(query, gallery["painting_2"])
    assert len(points_a) == len(points_b) == inliers


# =============================================================================
# GALLERY
# =============================================================================

def test_gallery_round_trip(tmp_path):
    entries = []
    for seed in range(2):
        path = tmp_path / f"image_{seed}.png"
        cv2.imwrite(str(path), make_texture(seed))
        # An absolute file stays as it is when joined to the project folder.
        entries.append({"painting_id": f"painting_{seed}", "class": "monet", "file": str(path)})
    build_gallery(pd.DataFrame(entries), tmp_path / "gallery", n_jobs=1)
    loaded = load_gallery(tmp_path / "gallery")

    assert list(loaded) == ["painting_0", "painting_1"]
    for entry in entries:
        points, descriptors = image_features(entry["file"])
        loaded_points, loaded_descriptors = loaded[entry["painting_id"]]
        assert len(points) > 0
        assert np.array_equal(points, loaded_points)
        assert np.array_equal(descriptors, loaded_descriptors)
        assert loaded_descriptors.dtype == descriptors.dtype


def test_repeated_painting_id_is_refused(tmp_path):
    entries = pd.DataFrame({"painting_id": ["a", "a"], "class": "monet", "file": "x.jpg"})
    with pytest.raises(ValueError, match="same painting_id"):
        build_gallery(entries, tmp_path, n_jobs=1)


def test_missing_gallery_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_gallery.py"):
        load_gallery(tmp_path)


def test_match_picture_shows_both_images_and_lines(tmp_path):
    texture = make_texture(5)
    cv2.imwrite(str(tmp_path / "painting.png"), texture)
    cv2.imwrite(str(tmp_path / "photo.png"), photo_of(texture))
    picture = match_picture(tmp_path / "photo.png", tmp_path / "painting.png", (0, 200, 0))
    assert picture.shape[1] == 2 * config.MATCH_LONG_SIDE
    # The images are gray, so any coloured pixel belongs to a line.
    assert (picture[:, :, 1].astype(int) - picture[:, :, 0] > 50).any()


# =============================================================================
# SIMULATED PHOTOS
# =============================================================================

def simulate(query_id, image):
    generator = make_queries.query_generator(query_id)
    parameters = make_queries.draw_parameters(generator)
    return parameters, make_queries.simulate_photo(image, parameters, generator)


def test_queries_are_reproducible():
    image = cv2.cvtColor(make_texture(1), cv2.COLOR_GRAY2RGB)
    first_parameters, first_photo = simulate("known_000", image)
    second_parameters, second_photo = simulate("known_000", image)
    other_parameters, _ = simulate("known_001", image)
    assert first_parameters == second_parameters
    assert np.array_equal(first_photo, second_photo)
    assert first_parameters != other_parameters


def test_transform_parameters_stay_in_range():
    limits = {
        "keep_area": (0.70, 1.00), "rotation": (-10, 10), "long_side": (480, 960),
        "brightness": (0.8, 1.2), "contrast": (0.8, 1.2), "blur_sigma": (0, 1.5),
        "noise_sigma": (0, 5), "jpeg_quality": (50, 85),
    }
    for corner in range(4):
        for axis in ["x", "y"]:
            limits[f"corner{corner}_{axis}"] = (-0.10, 0.10)

    rows = [make_queries.draw_parameters(make_queries.query_generator(f"q{i}")) for i in range(300)]
    table = pd.DataFrame(rows)
    for name, (lowest, highest) in limits.items():
        assert table[name].between(lowest, highest).all(), name
        # The draws also use the range, not just one part of it.
        assert table[name].max() - table[name].min() > 0.8 * (highest - lowest), name


@pytest.mark.parametrize("shape", [(900, 1300), (1300, 900), (300, 1300)])
def test_photo_has_the_wanted_size_and_contains_the_whole_crop(shape):
    image = np.full((*shape, 3), 255, np.uint8)
    for index in range(20):
        parameters = make_queries.draw_parameters(make_queries.query_generator(f"size_{index}"))
        painting = make_queries.crop_painting(image, parameters)
        area = painting.shape[0] * painting.shape[1] / (shape[0] * shape[1])
        assert area == pytest.approx(parameters["keep_area"], abs=0.01)

        height, width = painting.shape[:2]
        corners, photo_width, photo_height = make_queries.corner_positions(width, height, parameters)
        assert max(photo_width, photo_height) == parameters["long_side"]
        # Every corner is inside the photo, with background around it.
        assert corners.min() > 0
        assert corners[:, 0].max() < photo_width and corners[:, 1].max() < photo_height


def test_simulated_photo_is_recognised(gallery):
    image = cv2.cvtColor(make_texture(3), cv2.COLOR_GRAY2RGB)
    _, photo = simulate("known_007", image)
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    assert recognise(sift_features(gray), gallery, TEST_MIN_INLIERS)[0] == "painting_3"


# =============================================================================
# EVALUATION AND DESCRIPTIONS
# =============================================================================

def results_table():
    rows = [
        # source, known, best, inliers
        ("a", True, "a", 50),
        ("b", True, "c", 14),
        ("c", True, "c", 9),
        ("x", False, "a", 11),
        ("y", False, "b", 6),
    ]
    table = pd.DataFrame(rows, columns=["source_id", "known", "best_id", "best_inliers"])
    return table.assign(**{"class": "monet"})


def test_proposed_threshold_is_the_midpoint_rounded_up():
    # Highest false match: 14 (painting b taken for c); lowest correct match: 9.
    results = results_table()
    assert evaluate_recognition.propose_threshold(results) == 12  # 11.5 rounded up
    # Without the wrong painting the highest false match is 11.
    assert evaluate_recognition.propose_threshold(results[results["source_id"] != "b"]) == 10


def test_threshold_in_config_follows_from_the_validation_results():
    results = pd.read_csv(RESULTS_DIR / "recognition_validation.csv")
    assert len(results) == 200
    assert evaluate_recognition.propose_threshold(results) == config.MIN_RECOGNITION_INLIERS


def test_outcomes_and_rates():
    results = results_table()
    results["outcome"] = [evaluate_recognition.outcome(row, 10) for _, row in results.iterrows()]
    assert list(results["outcome"]) == ["recognised", "wrong painting", "missed", "false accept", "rejected"]
    overall = evaluate_recognition.summarise(results).set_index("class").loc["all"]
    assert overall["recognition_rate"] == pytest.approx(1 / 3)
    assert overall["wrong_painting_rate"] == pytest.approx(1 / 3)
    assert overall["missed_rate"] == pytest.approx(1 / 3)
    assert overall["false_accept_rate"] == pytest.approx(1 / 2)


def test_decide_uses_the_first_match():
    assert decide([("a", 12), ("b", 3)], 12) == "a"
    assert decide([("a", 12), ("b", 3)], 13) == UNKNOWN


@pytest.mark.parametrize("file_name, title", [
    ("vincent-van-gogh_the-starry-night-1889(1).jpg", "The Starry Night"),
    ("vincent-van-gogh_an-old-woman-of-arles.jpg", "An Old Woman of Arles"),
    # Words are separated by hyphens, so a hyphenated word cannot be restored.
    ("rembrandt_self-portrait-ii.jpg", "Self Portrait II"),
    ("rembrandt_jacob-iii-de-gheyn.jpg", "Jacob III de Gheyn"),
    ("claude-monet_the-artist-s-house-at-giverny.jpg", "The Artist's House at Giverny"),
    ("claude-monet_port-d-aval.jpg", "Port d'Aval"),
    ("vincent-van-gogh_l-arlesienne.jpg", "L'Arlesienne"),
    ("vincent-van-gogh_le-moulin-de-la-galette-4.jpg", "Le Moulin de la Galette 4"),
])
def test_title_case(file_name, title):
    parsed, _ = build_painting_info.parse_title_and_year(file_name)
    assert build_painting_info.title_case(parsed) == title


def test_title_case_only_changes_capitals_and_apostrophes():
    info = pd.read_csv(RESULTS_DIR / "painting_info.csv")
    metadata = pd.read_csv(config.METADATA_CSV).set_index("image_id")
    dataset = info[info["painting_id"].isin(metadata.index)]
    titles = dataset["title"].str.lower().str.replace("'", " ")
    assert list(titles) == list(metadata.loc[dataset["painting_id"], "title"])


def test_description_leaves_out_missing_values():
    row = build_painting_info.info_row("id", "water lilies", "claude-monet", "", "Impressionism", "unknown_genre")
    assert row["year"] == row["genre"] == "unknown"
    assert row["description"] == "'Water Lilies' is a painting by Claude Monet (Impressionism)."


def test_team_description_replaces_the_template():
    info = pd.DataFrame([
        build_painting_info.info_row(name, name, "rembrandt", "1642", "Baroque", "portrait") for name in ["a", "b"]
    ])
    team = pd.DataFrame({"painting_id": ["b"], "description": ["Written by hand."], "source": ["A book"]})
    merged = build_painting_info.add_team_descriptions(info, team).set_index("painting_id")
    assert merged.loc["b", "description"] == "Written by hand."
    assert list(merged["generated_by"]) == ["template", "team"]
    with pytest.raises(ValueError, match="not in the gallery"):
        build_painting_info.add_team_descriptions(info, team.assign(painting_id="zzz"))


def test_painting_info_is_complete():
    info = pd.read_csv(RESULTS_DIR / "painting_info.csv", dtype=str, keep_default_na=False)
    assert (info != "").all().all()
    assert set(info["generated_by"]) <= {"template", "team"}
    assert info["painting_id"].is_unique


# =============================================================================
# INLIER FIGURE
# =============================================================================

def test_inlier_figure_shows_every_validation_photo():
    results = pd.read_csv(RESULTS_DIR / "recognition_validation.csv")
    groups = make_figures.inlier_groups(results)
    assert sum(len(inliers) for inliers in groups.values()) == len(results)
    assert len(groups["false"]) == (~results["known"]).sum()
    assert (groups["missed"] < config.MIN_RECOGNITION_INLIERS).all()


def test_inlier_figure_refuses_to_hide_a_wrong_painting():
    # Painting b is taken for c with 14 inliers, enough to be accepted.
    with pytest.raises(ValueError, match="wrong painting"):
        make_figures.inlier_groups(results_table())


# =============================================================================
# STRESS TEST
# =============================================================================

STRESS_CASES = [
    (distortion, level) for distortion, levels in stress_recognition.STRESS_LEVELS.items() for level in levels
]


@pytest.mark.parametrize("distortion, level", STRESS_CASES)
def test_stress_changes_one_distortion_only(distortion, level):
    parameters = stress_recognition.stress_parameters("known_001", distortion, level)
    for name, mildest in stress_recognition.MILDEST.items():
        assert parameters[name] == (level if name == distortion else mildest), name
    for corner in range(4):
        for axis in ["x", "y"]:
            shift = abs(parameters[f"corner{corner}_{axis}"])
            assert shift == pytest.approx(level if distortion == "corner_shift" else 0)


def test_stress_levels_of_one_painting_share_crop_and_background():
    names = ["crop_x", "crop_y", "background_red", "background_green", "background_blue"]
    drawn = [stress_recognition.stress_parameters("known_001", *case) for case in STRESS_CASES]
    for parameters in drawn:
        assert [parameters[name] for name in names] == [drawn[0][name] for name in names]


def test_mildest_values_are_the_mild_end_of_the_simulated_photos():
    mildest = stress_recognition.MILDEST
    assert mildest["keep_area"] == config.QUERY_KEEP_AREA[1]
    assert mildest["long_side"] == config.QUERY_LONG_SIDE[1]
    assert mildest["blur_sigma"] == config.QUERY_BLUR_SIGMA[0]
    assert mildest["noise_sigma"] == config.QUERY_NOISE_SIGMA[0]
    assert mildest["jpeg_quality"] == config.QUERY_JPEG_QUALITY[1]


def test_shifted_corners_never_fold_the_painting():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    for index in range(100):
        directions = stress_recognition.corner_directions(np.random.default_rng(index))
        for shift in stress_recognition.STRESS_LEVELS["corner_shift"]:
            assert cv2.isContourConvex((square + shift * directions).astype(np.float32))


def test_stress_photo_has_the_stated_size():
    image = cv2.cvtColor(make_texture(1), cv2.COLOR_GRAY2RGB)
    for level in stress_recognition.STRESS_LEVELS["long_side"]:
        parameters = stress_recognition.stress_parameters("known_001", "long_side", level)
        photo = make_queries.simulate_photo(image, parameters, np.random.default_rng(0))
        assert max(photo.shape[:2]) == level


def test_saved_stress_results_have_every_level():
    summary = pd.read_csv(RESULTS_DIR / "recognition_stress.csv")
    assert list(zip(summary["distortion"], summary["level"])) == STRESS_CASES
    assert (summary["known_photos"] == 30).all()
    # Unknown paintings are tried at the hardest level of each distortion.
    hardest = [level == stress_recognition.STRESS_LEVELS[name][-1] for name, level in STRESS_CASES]
    assert list(summary["unknown_photos"] == 30) == hardest
    rates = summary[["recognition_rate", "wrong_painting_rate", "missed_rate"]]
    assert np.allclose(rates.sum(axis=1), 1, atol=1e-3)


def test_saved_stress_summary_follows_from_the_photos():
    photos = pd.read_csv(RESULTS_DIR / "recognition_stress_photos.csv")
    saved = pd.read_csv(RESULTS_DIR / "recognition_stress.csv")
    fresh = stress_recognition.summarise(photos)
    pd.testing.assert_frame_equal(fresh, saved, check_dtype=False, rtol=1e-3)
