"""Image operations with fixed rounding (brushprint/arithmetic.py) on synthetic images."""

import math
import zlib
from fractions import Fraction

import cv2
import numpy as np
import pytest
from skimage.feature import local_binary_pattern

from brushprint.arithmetic import (
    area_weights,
    clahe,
    fused_multiply_add,
    fused_multiply_add_64,
    hsv_saturation,
    resize_area,
    uniform_lbp,
)
from brushprint.config import SEED

# An image size and a target size with a shrink factor that is not a whole number.
HEIGHT, WIDTH = 301, 407
NEW_HEIGHT, NEW_WIDTH = 256, 346


def textured_rgb():
    """Smooth colour waves plus noise: every gray level and many near-ties."""
    generator = np.random.default_rng(SEED)
    rows, columns = np.mgrid[:HEIGHT, :WIDTH]
    # Whole-number waves, so the test image itself needs no rounding.
    waves = np.stack([(rows * 2 + columns) % 256, (rows * columns // 50) % 256, (columns * 3) % 256], axis=2)
    noise = generator.integers(-20, 21, size=waves.shape)
    return np.clip(waves + noise, 0, 255).astype(np.uint8)


def textured_gray():
    return textured_rgb()[:, :, 0]


def largest_difference(first, second):
    return int(np.abs(first.astype(int) - second.astype(int)).max())


def test_fused_multiply_add_rounds_once():
    # (1 + e)^2 - 1 = 2e + e^2: rounding the product first loses e^2.
    e = np.float32(2.0 ** -12)
    a = np.array([1 + e], np.float32)
    minus_one = np.array([-1], np.float32)
    assert fused_multiply_add(a, a, minus_one)[0] == np.float32(2 * 2.0 ** -12 + 2.0 ** -24)
    assert (a * a + minus_one)[0] == np.float32(2 * 2.0 ** -12)


def test_fused_multiply_add_64_equals_exact_arithmetic():
    generator = np.random.default_rng(SEED)
    a = generator.random(2000)
    b = generator.integers(0, 256, 2000).astype(float)
    c = generator.random(2000) * 255
    # Fraction computes without any rounding; float() then rounds once.
    exact = [float(Fraction(x) * Fraction(y) + Fraction(z)) for x, y, z in zip(a, b, c)]
    np.testing.assert_array_equal(fused_multiply_add_64(a, b, c), exact)
    assert (a * b + c != exact).any()


@pytest.mark.parametrize("old_size, new_size", [(1218, 1024), (1500, 1024), (2809, 1382), (10, 10)])
def test_area_weights_sum_to_one_and_cover_every_pixel(old_size, new_size):
    weights = area_weights(old_size, new_size)
    assert len(weights) == new_size
    used = set()
    for pairs in weights:
        assert math.isclose(sum(weight for _, weight in pairs), 1, abs_tol=2e-3)
        used.update(old_index for old_index, _ in pairs)
    assert used == set(range(old_size))


def test_resize_agrees_with_opencv_to_one_level():
    image = textured_rgb()
    reference = cv2.resize(image, (NEW_WIDTH, NEW_HEIGHT), interpolation=cv2.INTER_AREA)
    resized = resize_area(image, NEW_WIDTH, NEW_HEIGHT)
    assert resized.shape == reference.shape and resized.dtype == np.uint8
    assert largest_difference(resized, reference) <= 1
    assert (resized != reference).mean() < 0.001


def test_resize_to_the_same_size_changes_nothing():
    image = textured_rgb()
    np.testing.assert_array_equal(resize_area(image, WIDTH, HEIGHT), image)


def test_saturation_agrees_with_opencv_to_one_level():
    image = textured_rgb()
    reference = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1]
    saturation = hsv_saturation(image)
    assert largest_difference(saturation, reference) <= 1
    assert (saturation != reference).mean() < 0.001
    assert hsv_saturation(np.zeros((2, 2, 3), np.uint8)).max() == 0


# 296 x 400 is a multiple of 8 on both sides, 301 x 400 on one, 301 x 407 on none.
@pytest.mark.parametrize("height, width", [(296, 400), (301, 400), (HEIGHT, WIDTH)])
def test_clahe_agrees_with_opencv_to_one_level(height, width):
    gray = textured_gray()[:height, :width]
    reference = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    equalized = clahe(gray, 2.0, 8)
    assert largest_difference(equalized, reference) <= 1
    assert (equalized != reference).mean() < 0.001


def test_lbp_agrees_with_skimage_except_at_ties():
    gray = textured_gray()
    reference = local_binary_pattern(gray, 8, 1, method="uniform")[1:-1, 1:-1]
    codes = uniform_lbp(gray, 8, 1)
    assert codes.shape == reference.shape
    assert (codes != reference).mean() < 0.01


def test_results_are_the_same_on_every_computer():
    # Checksums of the exact pixels. They must be equal on every processor and
    # operating system; a change here means the saved results change too.
    rgb = textured_rgb()
    gray = textured_gray()
    checksums = {
        "resize": zlib.crc32(resize_area(rgb, NEW_WIDTH, NEW_HEIGHT).tobytes()),
        "saturation": zlib.crc32(hsv_saturation(rgb).tobytes()),
        "clahe": zlib.crc32(clahe(gray, 2.0, 8).tobytes()),
        "lbp": zlib.crc32(uniform_lbp(gray, 8, 1).astype(np.uint8).tobytes()),
    }
    assert checksums == {
        "resize": 3953106420,
        "saturation": 887633275,
        "clahe": 2733616981,
        "lbp": 671135021,
    }
