"""Unit tests for brushprint/preprocessing.py on small synthetic images."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from brushprint import preprocessing
from brushprint.config import (
    BORDER_FRACTION,
    MAX_PATCH_DRAWS,
    MAX_PATCH_OVERLAP,
    MIN_PATCH_GRADIENT,
    N_PATCHES,
    PATCH_SIZE,
    TARGET_SHORT_SIDE,
)


def noise_image(height, width, seed=0):
    """Random gray noise: strong texture everywhere."""
    generator = np.random.default_rng(seed)
    return generator.integers(0, 256, size=(height, width), dtype=np.uint8)


def counting_image(height, width):
    """An image whose pixel values encode their row and column, to check crops."""
    rows = np.arange(height).reshape(-1, 1)
    columns = np.arange(width).reshape(1, -1)
    return rows * 1000 + columns


# crop_border


def test_crop_removes_expected_pixels_on_each_side():
    image = counting_image(250, 400)
    cropped = preprocessing.crop_border(image, BORDER_FRACTION)

    # 6% of 250 is 15 rows, 6% of 400 is 24 columns, on every side.
    assert cropped.shape == (250 - 2 * 15, 400 - 2 * 24)
    assert cropped[0, 0] == 15 * 1000 + 24
    assert cropped[-1, -1] == (250 - 15 - 1) * 1000 + (400 - 24 - 1)


def test_crop_rounds_down_to_whole_pixels():
    image = counting_image(110, 90)
    cropped = preprocessing.crop_border(image, BORDER_FRACTION)
    # 6.6 rows -> 6, 5.4 columns -> 5.
    assert cropped.shape == (110 - 12, 90 - 10)


def test_crop_keeps_colour_channels():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    assert preprocessing.crop_border(image, BORDER_FRACTION).shape == (88, 176, 3)


@pytest.mark.parametrize("fraction", [-0.1, 0.5, 0.7])
def test_crop_rejects_impossible_fraction(fraction):
    with pytest.raises(ValueError):
        preprocessing.crop_border(np.zeros((100, 100), dtype=np.uint8), fraction)


# resize_short_side


@pytest.mark.parametrize("height, width", [(1100, 1700), (1900, 1100), (1100, 1100), (1382, 2809)])
def test_resize_gives_exact_short_side_and_keeps_aspect_ratio(height, width):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    resized = preprocessing.resize_short_side(image, TARGET_SHORT_SIDE)

    new_height, new_width = resized.shape[:2]
    assert min(new_height, new_width) == TARGET_SHORT_SIDE
    assert resized.shape[2] == 3
    assert resized.dtype == np.uint8
    # The long side must be what the original aspect ratio predicts, within one pixel.
    if height <= width:
        assert abs(new_width - width * TARGET_SHORT_SIDE / height) <= 1
    else:
        assert abs(new_height - height * TARGET_SHORT_SIDE / width) <= 1


def test_resize_refuses_to_enlarge():
    image = np.zeros((1000, 1500, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="too small"):
        preprocessing.resize_short_side(image, TARGET_SHORT_SIDE)


def test_preprocess_raises_when_image_is_too_small_after_cropping(tmp_path):
    # 1,050 px is above 1,024 before the crop but 1,050 - 2 * 63 = 924 after it.
    path = tmp_path / "small.png"
    Image.fromarray(noise_image(1050, 1400)).convert("RGB").save(path)
    with pytest.raises(ValueError, match="too small"):
        preprocessing.preprocess(path, "small")


# load_rgb


@pytest.mark.parametrize("mode, file_name", [
    ("L", "gray.png"),
    ("RGBA", "rgba.png"),
    ("CMYK", "cmyk.jpg"),
    ("P", "palette.png"),
    ("RGB", "rgb.jpg"),
])
def test_every_mode_loads_as_three_channel_rgb_uint8(tmp_path, mode, file_name):
    path = tmp_path / file_name
    Image.new(mode, (40, 30)).save(path)

    image = preprocessing.load_rgb(path)
    assert image.shape == (30, 40, 3)
    assert image.dtype == np.uint8


def test_load_rgb_keeps_rgb_channel_order(tmp_path):
    # OpenCV would return blue first; the pipeline expects red first.
    path = tmp_path / "red.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(path)
    assert preprocessing.load_rgb(path)[0, 0].tolist() == [255, 0, 0]


def test_load_rgb_of_grayscale_has_equal_channels(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (8, 8), 77).save(path)
    assert preprocessing.load_rgb(path)[0, 0].tolist() == [77, 77, 77]


# to_hsv and to_gray


def test_hsv_and_gray_shapes_and_ranges():
    generator = np.random.default_rng(1)
    image = generator.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)

    hsv = preprocessing.to_hsv(image)
    gray = preprocessing.to_gray(image)

    assert hsv.shape == (60, 80, 3)
    assert hsv.dtype == np.uint8
    assert hsv[:, :, 0].max() <= 179  # OpenCV hue is degrees / 2
    assert gray.shape == (60, 80)
    assert gray.dtype == np.uint8


@pytest.mark.parametrize("rgb, hue", [((255, 0, 0), 0), ((0, 255, 0), 60), ((0, 0, 255), 120)])
def test_hsv_of_pure_colours(rgb, hue):
    image = np.full((4, 4, 3), rgb, dtype=np.uint8)
    assert preprocessing.to_hsv(image)[0, 0].tolist() == [hue, 255, 255]


def test_hsv_of_gray_has_no_saturation():
    image = np.full((4, 4, 3), 128, dtype=np.uint8)
    hsv = preprocessing.to_hsv(image)
    assert hsv[0, 0, 1] == 0
    assert hsv[0, 0, 2] == 128
    assert preprocessing.to_gray(image)[0, 0] == 128


# patch_positions


def assert_inside(positions, shape, size=PATCH_SIZE):
    height, width = shape
    for row, column in positions:
        assert 0 <= row and row + size <= height
        assert 0 <= column and column + size <= width


def test_patch_positions_count_and_inside_image():
    gray = noise_image(1024, 1500)
    positions = preprocessing.patch_positions(gray, "painting-a")
    assert len(positions) == N_PATCHES
    assert_inside(positions, gray.shape)


def test_patch_positions_reach_the_last_valid_row_and_column():
    # A patch exactly as large as the image has one possible position.
    gray = noise_image(PATCH_SIZE, PATCH_SIZE)
    assert preprocessing.patch_positions(gray, "tight", n=3) == [(0, 0)] * 3


def test_patch_positions_are_reproducible_for_the_same_id_and_image():
    gray = noise_image(1024, 1500)
    first = preprocessing.patch_positions(gray, "painting-a")
    second = preprocessing.patch_positions(gray.copy(), "painting-a")
    assert first == second


def test_patch_positions_differ_for_a_different_id():
    gray = noise_image(1024, 1500)
    first = preprocessing.patch_positions(gray, "painting-a")
    second = preprocessing.patch_positions(gray, "painting-b")
    assert first != second


@pytest.mark.parametrize("position_b, expected", [
    ((0, 0), 1.0),        # same position
    ((0, 300), 0.0),      # side by side, not touching
    ((300, 300), 0.0),    # diagonal, not touching
    ((0, 256), 0.0),      # edges touching: no shared area
    ((0, 128), 0.5),      # shifted by half a patch
    ((128, 0), 0.5),
    ((128, 128), 0.25),   # half along both axes
    ((-128, -128), 0.25), # order of the two patches does not matter
])
def test_overlap_fraction(position_b, expected):
    assert preprocessing.overlap_fraction((0, 0), position_b, 256) == pytest.approx(expected)


def test_overlap_fraction_is_symmetric():
    first = preprocessing.overlap_fraction((10, 40), (100, 7), 256)
    second = preprocessing.overlap_fraction((100, 7), (10, 40), 256)
    assert first == second


@pytest.mark.parametrize("height, width", [(1024, 1024), (1024, 1500), (1024, 2500)])
def test_patches_on_a_textured_image_overlap_by_at_most_half(height, width):
    # 1024 x 1024 is the smallest preprocessed image, where spreading is hardest.
    gray = noise_image(height, width)
    for image_id in ["a", "b", "c", "d", "e", "f"]:
        positions = preprocessing.patch_positions(gray, image_id)
        assert len(positions) == N_PATCHES
        for first in range(len(positions)):
            for second in range(first + 1, len(positions)):
                overlap = preprocessing.overlap_fraction(positions[first], positions[second], PATCH_SIZE)
                assert overlap <= MAX_PATCH_OVERLAP, (image_id, positions[first], positions[second])


def test_patch_positions_reject_patch_larger_than_image():
    with pytest.raises(ValueError):
        preprocessing.patch_positions(noise_image(200, 300), "tiny")


def test_no_patch_falls_fully_in_the_flat_half():
    # Left half flat gray, right half noise. A patch fully in the left half
    # has no texture and must be skipped.
    gray = noise_image(1024, 2048)
    gray[:, :1024] = 128
    for image_id in ["a", "b", "c", "d", "e"]:
        positions = preprocessing.patch_positions(gray, image_id)
        assert len(positions) == N_PATCHES
        for _, column in positions:
            assert column + PATCH_SIZE > 1024, f"patch at column {column} is fully flat"


def test_flat_half_is_below_and_noise_above_the_threshold():
    # Guards the test above: it only means something if the flat half really
    # fails the check and the noise passes it.
    gray = noise_image(512, 1024)
    gray[:, :512] = 128
    gradient = preprocessing.gradient_magnitude(gray)
    assert gradient[:, :256].mean() < MIN_PATCH_GRADIENT
    assert gradient[:, 768:].mean() > MIN_PATCH_GRADIENT


def test_flat_image_still_gets_all_patches(monkeypatch):
    gray = np.full((1024, 1500), 90, dtype=np.uint8)

    # Count the draws to prove the loop stops at MAX_PATCH_DRAWS.
    draws = []
    real_generator = np.random.default_rng

    def counting_generator(seed):
        generator = real_generator(seed)

        def integers(*args, **kwargs):
            draws.append(1)
            return generator.integers(*args, **kwargs)

        # numpy generators are read-only, so a stand-in with the one method
        # patch_positions uses is returned instead.
        return SimpleNamespace(integers=integers)

    monkeypatch.setattr(preprocessing.np.random, "default_rng", counting_generator)
    positions = preprocessing.patch_positions(gray, "flat")

    assert len(positions) == N_PATCHES
    assert_inside(positions, gray.shape)
    # Two integers (row and column) per draw.
    assert len(draws) == 2 * MAX_PATCH_DRAWS


def test_flat_image_positions_are_reproducible():
    gray = np.full((1024, 1500), 90, dtype=np.uint8)
    assert preprocessing.patch_positions(gray, "flat") == preprocessing.patch_positions(gray, "flat")


def test_fallback_prefers_the_most_textured_rejects():
    # Weak texture in the right half only, below the threshold everywhere:
    # columns 0, 0, 1, 1, 0, 0, ... give a Sobel gradient of 4 per pixel.
    # The fallback must pick patches that overlap it.
    gray = np.full((512, 2048), 100, dtype=np.uint8)
    stripes = ((np.arange(1024) // 2) % 2).astype(np.uint8)
    gray[:, 1024:] += stripes
    gradient = preprocessing.gradient_magnitude(gray)
    assert gradient.max() < MIN_PATCH_GRADIENT
    assert gradient[:, 1100:-1].min() > 0  # the last column mirrors the border

    positions = preprocessing.patch_positions(gray, "weak")
    assert len(positions) == N_PATCHES
    for _, column in positions:
        assert column + PATCH_SIZE > 1024


# extract_patches and preprocess


def test_extract_patches_cuts_the_right_squares():
    image = counting_image(600, 800)
    patches = preprocessing.extract_patches(image, [(0, 0), (10, 20)], size=50)
    assert [patch.shape for patch in patches] == [(50, 50), (50, 50)]
    assert patches[1][0, 0] == 10 * 1000 + 20


def test_preprocess_output(tmp_path):
    path = tmp_path / "painting.jpg"
    generator = np.random.default_rng(3)
    pixels = generator.integers(0, 256, size=(1382, 1800, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)

    result = preprocessing.preprocess(path, "painting")

    assert set(result) == {"rgb", "hsv", "gray", "patch_positions"}
    height, width = result["rgb"].shape[:2]
    assert height == TARGET_SHORT_SIDE
    # 1800 - 2 * 108 = 1584 columns and 1382 - 2 * 82 = 1218 rows after the crop.
    assert abs(width - 1584 * TARGET_SHORT_SIDE / 1218) <= 1
    assert result["rgb"].dtype == np.uint8
    assert result["hsv"].shape == (height, width, 3)
    assert result["gray"].shape == (height, width)
    assert len(result["patch_positions"]) == N_PATCHES
    assert_inside(result["patch_positions"], (height, width))


# patch_candidates


def half_flat_image():
    """Noise with a flat left half: some candidates are flat, some overlap."""
    gray = noise_image(700, 900)
    gray[:, :450] = 128
    return gray


def weak_image():
    """Texture below the threshold everywhere: every patch comes from the fallback."""
    return (128 + noise_image(600, 800, seed=1) // 128).astype(np.uint8)


# Saved before patch_candidates was split out of patch_positions.
HALF_FLAT_POSITIONS = [
    (301, 573), (329, 452), (31, 476), (189, 474), (48, 228), (422, 232),
    (119, 382), (431, 613), (186, 615), (287, 240), (40, 622), (198, 304),
]


def test_patch_positions_are_the_same_as_before_patch_candidates():
    assert preprocessing.patch_positions(half_flat_image(), "half") == HALF_FLAT_POSITIONS


@pytest.mark.parametrize("gray, image_id", [(half_flat_image(), "half"), (weak_image(), "weak")])
def test_accepted_candidates_are_the_patch_positions(gray, image_id):
    accepted, _ = preprocessing.patch_candidates(gray, image_id)
    corners = [(candidate["row"], candidate["column"]) for candidate in accepted]
    assert corners == preprocessing.patch_positions(gray, image_id)


def test_rejected_candidates_have_the_right_reason():
    accepted, rejected = preprocessing.patch_candidates(half_flat_image(), "half")
    assert {candidate["reason"] for candidate in accepted} == {""}
    assert {candidate["reason"] for candidate in rejected} == {"flat", "overlap"}
    for candidate in rejected:
        assert (candidate["texture"] < MIN_PATCH_GRADIENT) == (candidate["reason"] == "flat")
    # Every draw is in exactly one of the two lists.
    draws = sorted(candidate["draw"] for candidate in accepted + rejected)
    assert draws == list(range(len(draws)))


def test_fallback_candidates_keep_their_reason():
    accepted, rejected = preprocessing.patch_candidates(weak_image(), "weak")
    assert [candidate["reason"] for candidate in accepted] == ["flat"] * N_PATCHES
    assert len(accepted) + len(rejected) == MAX_PATCH_DRAWS


# preprocess_rgb


def test_preprocess_is_preprocess_rgb_on_the_loaded_image(tmp_path):
    rgb = np.random.default_rng(3).integers(0, 256, size=(1200, 1300, 3), dtype=np.uint8)
    path = tmp_path / "painting.png"
    Image.fromarray(rgb).save(path)
    from_path = preprocessing.preprocess(path, "painting")
    from_pixels = preprocessing.preprocess_rgb(rgb, "painting")
    assert from_path["patch_positions"] == from_pixels["patch_positions"]
    for name in ["rgb", "hsv", "gray"]:
        np.testing.assert_array_equal(from_path[name], from_pixels[name])


@pytest.mark.parametrize("image", [
    np.zeros((1200, 1200), dtype=np.uint8),
    np.zeros((1200, 1200, 4), dtype=np.uint8),
    np.zeros((1200, 1200, 3), dtype=np.float32),
])
def test_preprocess_rgb_rejects_anything_but_rgb_uint8(image):
    with pytest.raises(ValueError, match="RGB uint8"):
        preprocessing.preprocess_rgb(image, "painting")
