"""Filters, equalization and histograms on small synthetic images."""

import cv2
import numpy as np
import pytest

from brushprint.config import HISTOGRAM_BINS, SEED
from brushprint.filtering import (
    average_filter,
    equalize_clahe,
    equalize_global,
    gaussian_filter,
    gray_histogram,
    intensity_statistics,
    median_filter,
    sharpen,
)
from brushprint.preprocessing import gradient_magnitude

FILTERS = [average_filter, gaussian_filter, median_filter, sharpen]
EQUALIZERS = [equalize_global, equalize_clahe]


def noise_image(shape, seed=SEED):
    """Random uint8 image of the given shape."""
    generator = np.random.default_rng(seed)
    return generator.integers(0, 256, size=shape, dtype=np.uint8)


def noisy_flat_image(level=128, noise=20, size=128):
    """A flat gray image with added Gaussian noise, clipped to 0-255."""
    generator = np.random.default_rng(SEED)
    values = level + generator.normal(0, noise, size=(size, size))
    return np.clip(values, 0, 255).astype(np.uint8)


def low_contrast_image(low=100, high=140, size=128):
    """Gray levels drawn uniformly from the narrow range low..high."""
    generator = np.random.default_rng(SEED)
    return generator.integers(low, high + 1, size=(size, size), dtype=np.uint8)


def blurred_step_edge(size=64):
    """Left half 50, right half 200, blurred (sigma 1) so the edge is soft."""
    image = np.full((size, size), 50, dtype=np.uint8)
    image[:, size // 2:] = 200
    return cv2.GaussianBlur(image, (0, 0), 1.0)


@pytest.mark.parametrize("filter_function", FILTERS)
@pytest.mark.parametrize("shape", [(60, 80), (60, 80, 3)])
def test_filters_keep_shape_and_type(filter_function, shape):
    image = noise_image(shape)
    result = filter_function(image)
    assert result.shape == shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("equalizer", EQUALIZERS)
def test_equalizers_keep_shape_and_type(equalizer):
    image = low_contrast_image()
    result = equalizer(image)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("filter_function", [gaussian_filter, median_filter, average_filter])
def test_smoothing_reduces_noise(filter_function):
    image = noisy_flat_image()
    smoothed = filter_function(image)
    assert smoothed.std() < 0.6 * image.std()
    # Smoothing must not shift the overall brightness.
    assert abs(float(smoothed.mean()) - float(image.mean())) < 1


def test_median_removes_isolated_pixels():
    image = np.full((50, 50), 100, dtype=np.uint8)
    image[10, 10] = 255
    image[30, 40] = 0
    assert np.all(median_filter(image) == 100)


def test_sharpening_increases_edge_gradient():
    edge = blurred_step_edge()
    before = gradient_magnitude(edge)
    after = gradient_magnitude(sharpen(edge))
    # The edge gets steeper, and the small overshoot on each side of it adds
    # gradient, so the mean over the image rises too (18.75 -> 20.25).
    assert after.max() > 1.15 * before.max()
    assert after.mean() > 1.05 * before.mean()


def test_sharpening_leaves_flat_image_unchanged():
    # A flat image has no detail to amplify.
    image = np.full((40, 40), 90, dtype=np.uint8)
    assert np.array_equal(sharpen(image), image)


def test_sharpening_clips_instead_of_wrapping():
    # Near-white next to near-black: the overshoot must stop at 255 and 0,
    # not wrap around to dark or bright values.
    image = np.zeros((40, 40), dtype=np.uint8)
    image[:, 20:] = 250
    sharpened = sharpen(image)
    assert sharpened[:, 20].min() == 255
    assert sharpened[:, 19].max() == 0


def test_global_equalization_spreads_low_contrast():
    image = low_contrast_image()
    equalized = equalize_global(image)
    assert equalized.std() > 3 * image.std()
    assert equalized.min() < 10
    assert equalized.max() == 255


def test_global_equalization_makes_cumulative_histogram_straight():
    # After equalization the share of pixels at or below level v is about
    # v / 255: the cumulative histogram is close to a straight line.
    equalized = equalize_global(low_contrast_image())
    cumulative = np.cumsum(gray_histogram(equalized))
    straight_line = np.arange(HISTOGRAM_BINS) / (HISTOGRAM_BINS - 1)
    # The image has 41 gray levels, so the cumulative histogram rises in
    # steps of about 1/41; it cannot follow the line more closely than that.
    assert np.abs(cumulative - straight_line).max() < 0.05


def test_global_equalization_keeps_gray_level_order():
    image = low_contrast_image()
    equalized = equalize_global(image)
    levels = np.unique(image)
    mapped = [int(equalized[image == level][0]) for level in levels]
    assert mapped == sorted(mapped)


def test_clahe_stays_in_range_and_raises_contrast():
    # Dark left half and bright right half, each with low contrast: CLAHE
    # stretches each half locally.
    image = low_contrast_image(20, 40)
    image[:, 64:] = low_contrast_image(200, 220)[:, 64:]
    result = equalize_clahe(image)
    assert result.shape == image.shape
    assert 0 <= result.min() and result.max() <= 255
    assert result[:, :64].std() > image[:, :64].std()
    assert result[:, 64:].std() > image[:, 64:].std()


def test_clahe_raises_contrast_less_than_global_equalization():
    # The clip limit is what keeps CLAHE from over-amplifying.
    image = low_contrast_image()
    assert equalize_clahe(image).std() < equalize_global(image).std()


@pytest.mark.parametrize("equalizer", EQUALIZERS)
def test_equalizers_reject_colour_images(equalizer):
    with pytest.raises(ValueError):
        equalizer(noise_image((20, 20, 3)))


@pytest.mark.parametrize("function", FILTERS + EQUALIZERS)
def test_non_uint8_images_are_rejected(function):
    with pytest.raises(ValueError):
        function(np.zeros((20, 20), dtype=np.float32))


def test_gray_histogram_has_256_values_summing_to_one():
    histogram = gray_histogram(noise_image((70, 90)))
    assert histogram.shape == (256,)
    assert histogram.sum() == pytest.approx(1.0)
    assert histogram.min() >= 0


def test_gray_histogram_counts_each_level_in_its_own_bin():
    image = np.zeros((10, 10), dtype=np.uint8)
    image[:5] = 255   # half the pixels at the top level
    image[5:, :5] = 7  # a quarter at level 7
    histogram = gray_histogram(image)
    assert histogram[0] == pytest.approx(0.25)
    assert histogram[7] == pytest.approx(0.25)
    assert histogram[255] == pytest.approx(0.5)


def test_intensity_statistics_of_known_colours():
    # Left half pure red (gray 76, saturation 255), right half mid gray
    # (gray 128, saturation 0).
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, :10] = [255, 0, 0]
    image[:, 10:] = [128, 128, 128]
    statistics = intensity_statistics(image)
    assert statistics["mean_gray"] == pytest.approx((76 + 128) / 2)
    assert statistics["mean_saturation"] == pytest.approx(255 / 2)
    assert statistics["histogram"].sum() == pytest.approx(1.0)
    assert statistics["histogram"][76] == pytest.approx(0.5)


def test_intensity_statistics_reject_grayscale():
    with pytest.raises(ValueError):
        intensity_statistics(np.zeros((20, 20), dtype=np.uint8))
