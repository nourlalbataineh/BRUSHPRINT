"""Unit tests for brushprint/matching.py on synthetic textures (no dataset needed)."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from brushprint.config import (
    DUPLICATE_INLIERS,
    MATCH_LONG_SIDE,
    MIN_GOOD_MATCHES,
    REVIEW_INLIERS,
    SEED,
)
from brushprint.matching import (
    count_inliers,
    load_gray_for_matching,
    ratio_test_matches,
    sift_features,
    symmetric_inliers,
)

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "find_duplicates.py"

TEXTURE_SIZE = 480
# Blurred noise gives blobs of many sizes, so SIFT finds plenty of keypoints,
# much like the brushstrokes of a painting.
TEXTURE_BLUR_SIGMA = 3
CROP_SCALE = 1.5


def make_texture(seed):
    """Return a TEXTURE_SIZE x TEXTURE_SIZE uint8 grayscale texture."""
    rng = np.random.default_rng(seed)
    noise = rng.random((TEXTURE_SIZE, TEXTURE_SIZE)).astype(np.float32)
    blurred = cv2.GaussianBlur(noise, (0, 0), TEXTURE_BLUR_SIGMA)
    stretched = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    return stretched.astype(np.uint8)


def make_scaled_crop(texture):
    """Return a central detail of the texture, enlarged as a close-up would be."""
    crop = texture[120:360, 100:340]
    return cv2.resize(crop, None, fx=CROP_SCALE, fy=CROP_SCALE, interpolation=cv2.INTER_LINEAR)


def load_script():
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location("find_duplicates", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# =============================================================================
# count_inliers and symmetric_inliers
# =============================================================================

def test_scaled_crop_of_the_same_texture_is_a_duplicate():
    texture = make_texture(SEED)
    crop = make_scaled_crop(texture)

    _, inliers = count_inliers(*sift_features(texture), *sift_features(crop))
    assert inliers >= DUPLICATE_INLIERS


def test_two_different_textures_stay_below_review():
    first = make_texture(SEED)
    second = make_texture(SEED + 1)

    _, inliers = symmetric_inliers(sift_features(first), sift_features(second))
    assert inliers < REVIEW_INLIERS


def test_too_few_good_matches_returns_zero_without_ransac(monkeypatch):
    def fail_if_called(*arguments, **keyword_arguments):
        raise AssertionError("findHomography must not run with too few matches")

    monkeypatch.setattr(cv2, "findHomography", fail_if_called)

    # Identical descriptors match each other at distance 0, so every one passes
    # the ratio test: exactly MIN_GOOD_MATCHES - 1 good matches.
    rng = np.random.default_rng(SEED)
    count = MIN_GOOD_MATCHES - 1
    points = rng.random((count, 2)).astype(np.float32) * 100
    descriptors = rng.random((count, 128)).astype(np.float32)

    good, inliers = count_inliers(points, descriptors, points, descriptors)
    assert good == count
    assert inliers == 0


def test_image_without_keypoints_gives_zero():
    flat = np.full((200, 300), 128, dtype=np.uint8)
    points, descriptors = sift_features(flat)
    assert points.shape == (0, 2)
    assert descriptors.shape == (0, 128)

    texture_features = sift_features(make_texture(SEED))
    assert count_inliers(points, descriptors, *texture_features) == (0, 0)


def test_symmetric_score_does_not_depend_on_order():
    texture_features = sift_features(make_texture(SEED))
    crop_features = sift_features(make_scaled_crop(make_texture(SEED)))

    forward = symmetric_inliers(texture_features, crop_features)
    backward = symmetric_inliers(crop_features, texture_features)
    assert forward[1] == backward[1]


# =============================================================================
# ratio_test_matches
# =============================================================================

def test_each_keypoint_of_b_is_used_only_once():
    # Many descriptors of A are near-copies of one descriptor of B. Each one
    # passes the ratio test, but only the closest may be kept: otherwise RANSAC
    # can squash all of A onto that one point and count them as inliers.
    rng = np.random.default_rng(SEED)
    descriptors_b = rng.random((3, 128)).astype(np.float32) * 100
    near_copies = descriptors_b[0] + rng.normal(0, 0.5, (8, 128)).astype(np.float32)

    matches = ratio_test_matches(near_copies, descriptors_b)
    used_in_b = [index_b for _, index_b in matches]
    assert used_in_b == [0]

    # The one kept is the closest of the near-copies.
    distances = np.linalg.norm(near_copies - descriptors_b[0], axis=1)
    assert matches[0][0] == int(np.argmin(distances))


def test_fewer_than_two_descriptors_gives_no_matches():
    rng = np.random.default_rng(SEED)
    one = rng.random((1, 128)).astype(np.float32)
    many = rng.random((20, 128)).astype(np.float32)
    assert ratio_test_matches(one, many) == []
    assert ratio_test_matches(many, one) == []


# =============================================================================
# load_gray_for_matching
# =============================================================================

@pytest.mark.parametrize(
    "height, width, channels",
    [
        (900, 1300, 3),   # landscape colour image, shrunk
        (1300, 900, 3),   # portrait colour image, shrunk
        (300, 200, 4),    # small image with an alpha channel, enlarged
        (500, 500, 1),    # square grayscale image
    ],
)
def test_load_gray_for_matching_gives_uint8_with_exact_long_side(tmp_path, height, width, channels):
    rng = np.random.default_rng(SEED)
    pixels = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), pixels)

    gray = load_gray_for_matching(path, MATCH_LONG_SIDE)
    assert gray.ndim == 2
    assert gray.dtype == np.uint8
    assert max(gray.shape) == MATCH_LONG_SIDE
    # The aspect ratio is kept, up to rounding of the short side.
    expected_short = MATCH_LONG_SIDE * min(height, width) / max(height, width)
    assert abs(min(gray.shape) - expected_short) <= 1


def test_load_gray_for_matching_rejects_unreadable_file(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        load_gray_for_matching(path, MATCH_LONG_SIDE)


# =============================================================================
# scripts/find_duplicates.py
# =============================================================================

def test_pool_includes_dataset_and_unused_images(tmp_path, monkeypatch):
    find_duplicates = load_script()
    monkeypatch.setattr(find_duplicates, "DATASET_DIR", tmp_path / "dataset")
    monkeypatch.setattr(find_duplicates, "UNUSED_DIR", tmp_path / "unused")

    (tmp_path / "dataset" / "monet").mkdir(parents=True)
    (tmp_path / "unused" / "monet").mkdir(parents=True)
    (tmp_path / "dataset" / "monet" / "a.jpg").touch()
    (tmp_path / "unused" / "monet" / "b.jpg").touch()
    (tmp_path / "unused" / "monet" / ".DS_Store").touch()

    paths = find_duplicates.pool_image_paths("monet")
    assert sorted(paths) == ["a", "b"]
    assert paths["b"] == tmp_path / "unused" / "monet" / "b.jpg"

    # A class with no unused folder (Rembrandt, the smallest class) still works.
    (tmp_path / "dataset" / "rembrandt").mkdir()
    (tmp_path / "dataset" / "rembrandt" / "c.jpg").touch()
    assert sorted(find_duplicates.pool_image_paths("rembrandt")) == ["c"]


def test_range_labels_cover_every_count():
    find_duplicates = load_script()
    assert find_duplicates.range_label(0) == "0-4"
    assert find_duplicates.range_label(9) == "5-9"
    assert find_duplicates.range_label(19) == "10-19"
    assert find_duplicates.range_label(20) == "20-49"
    assert find_duplicates.range_label(500) == "50+"
