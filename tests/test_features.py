"""Feature extraction on synthetic images (no dataset needed)."""

import cv2
import numpy as np
import pandas as pd
import pytest

from brushprint.config import MIN_POOLED_STROKES, PATCH_SIZE, SEED
from brushprint.features import (
    aggregate_patches,
    aligned_orientation_histogram,
    circular_bin_index,
    extract_patch_features,
    gabor_features,
    glcm_features,
    harris_features,
    hog_orientation_features,
    image_colour_features,
    lbp_features,
    orientation_histogram,
    painting_features,
    pooled_stroke_features,
    stroke_features,
)
from brushprint.preprocessing import patch_positions, to_gray, to_hsv
from brushprint.segmentation import segment_strokes

# Number of values each function returns (documented in its docstring).
N_COLOUR = 35
N_LBP = 10
N_GLCM = 10
N_GABOR = 16
N_HOG = 9
N_HARRIS = 1
N_STROKE = 3
N_PATCH = N_LBP + N_GLCM + N_GABOR + N_HOG + N_HARRIS + N_STROKE  # 49
N_POOLED = 16
N_PAINTING = N_COLOUR + 2 * N_PATCH + N_POOLED  # 149

SHAPE_FEATURES = [
    "stroke_length_median", "stroke_length_iqr",
    "stroke_width_median", "stroke_width_iqr",
    "stroke_elongation_median", "stroke_elongation_iqr",
]


# ---------- synthetic inputs ----------

def flat_patch(level=128):
    return np.full((PATCH_SIZE, PATCH_SIZE), level, np.uint8)


def noise_patch(seed=SEED):
    """Smoothed random texture: brightness changes at several scales and in every direction."""
    generator = np.random.default_rng(seed)
    noise = generator.normal(128, 60, (PATCH_SIZE, PATCH_SIZE))
    return np.clip(cv2.GaussianBlur(noise, (5, 5), 1.5), 0, 255).astype(np.uint8)


def stripes(vertical, period=16):
    """Stripes of the given period: vertical stripes change brightness along x."""
    profile = ((np.arange(PATCH_SIZE) // (period // 2)) % 2 * 200 + 20).astype(np.uint8)
    image = np.tile(profile, (PATCH_SIZE, 1))
    return image if vertical else image.T.copy()


def checkerboard(square=8):
    rows, columns = np.indices((PATCH_SIZE, PATCH_SIZE)) // square
    return (((rows + columns) % 2) * 200 + 20).astype(np.uint8)


def solid_rgb(red, green, blue, size=64):
    return np.full((size, size, 3), (red, green, blue), np.uint8)


def colour_features_of(rgb):
    return image_colour_features(to_hsv(rgb), to_gray(rgb))


def strokes_result(orientations, length=12.0, width=6.0):
    """A stand-in for one segment_strokes result with strokes of the given orientations."""
    n = len(orientations)
    properties = pd.DataFrame({
        "length": [length] * n,
        "width": [width] * n,
        "elongation": [length / width] * n,
        "orientation": list(orientations),
        "area": [50.0] * n,
    })
    return {"properties": properties}


def synthetic_painting(seed=SEED):
    """A 320 x 448 RGB 'painting' of coloured ellipses on a noisy background."""
    generator = np.random.default_rng(seed)
    image = generator.normal(120, 25, (320, 448, 3)).clip(0, 255).astype(np.uint8)
    for _ in range(150):
        centre = (int(generator.integers(0, 448)), int(generator.integers(0, 320)))
        axes = (int(generator.integers(6, 20)), int(generator.integers(2, 6)))
        angle = float(generator.uniform(0, 180))
        colour = generator.integers(0, 256, size=3).tolist()
        cv2.ellipse(image, centre, axes, angle, 0, 360, colour, thickness=-1)
    return image


def painting_inputs(seed=SEED):
    rgb = synthetic_painting(seed)
    gray = to_gray(rgb)
    return to_hsv(rgb), gray, patch_positions(gray, f"synthetic_{seed}")


def assert_finite(features):
    values = np.array(list(features.values()), dtype=float)
    assert np.isfinite(values).all(), {k: v for k, v in features.items() if not np.isfinite(v)}


def values_with_prefix(features, prefix):
    return np.array([value for name, value in features.items() if name.startswith(prefix)])


# ---------- sizes, names, no NaN ----------

@pytest.mark.parametrize("patch", [flat_patch(), flat_patch(0), noise_patch(), stripes(True), checkerboard()],
                         ids=["flat", "black", "noise", "stripes", "checkerboard"])
def test_patch_functions_return_a_fixed_number_of_finite_values(patch):
    result = segment_strokes(patch)
    expected = {
        lbp_features: N_LBP,
        glcm_features: N_GLCM,
        gabor_features: N_GABOR,
        hog_orientation_features: N_HOG,
        harris_features: N_HARRIS,
    }
    for function, n in expected.items():
        features = function(patch)
        assert len(features) == n, function.__name__
        assert_finite(features)
    assert len(stroke_features(result, patch.size)) == N_STROKE

    combined = extract_patch_features(patch, result)
    assert len(combined) == N_PATCH
    assert_finite(combined)


def test_feature_names_do_not_depend_on_the_input():
    first = extract_patch_features(flat_patch(), segment_strokes(flat_patch()))
    second = extract_patch_features(noise_patch(), segment_strokes(noise_patch()))
    assert list(first) == list(second)


@pytest.mark.parametrize("rgb", [solid_rgb(0, 0, 0), solid_rgb(128, 128, 128), synthetic_painting()],
                         ids=["black", "grey", "painting"])
def test_colour_features_have_35_finite_values(rgb):
    features = colour_features_of(rgb)
    assert len(features) == N_COLOUR
    assert_finite(features)


def test_painting_row_has_149_finite_values_and_one_row_per_patch():
    hsv, gray, positions = painting_inputs()
    row, patch_rows = painting_features(hsv, gray, positions)
    assert len(row) == N_PAINTING
    assert_finite(row)
    assert len(patch_rows) == len(positions)
    for patch_row in patch_rows:
        assert len(patch_row) == N_PATCH
    # Colour features, then mean and std of patch features, then pooled strokes.
    names = list(row)
    assert names[0] == "image_hue_bin00"
    assert names[N_COLOUR] == "lbp_bin00_mean"
    assert names[N_COLOUR + 1] == "lbp_bin00_std"
    assert names[-1] == "stroke_pooled_count"


def test_same_input_gives_the_same_features():
    hsv, gray, positions = painting_inputs()
    first, first_patches = painting_features(hsv, gray, positions)
    second, second_patches = painting_features(hsv.copy(), gray.copy(), list(positions))
    assert first == second
    assert first_patches == second_patches


def test_colour_features_reject_mismatched_images():
    rgb = synthetic_painting()
    with pytest.raises(ValueError):
        image_colour_features(to_hsv(rgb), to_gray(rgb)[:100])


# ---------- histograms sum to 1 ----------

def test_histograms_sum_to_one():
    patch = noise_patch()
    assert values_with_prefix(lbp_features(patch), "lbp_bin").sum() == pytest.approx(1)
    assert values_with_prefix(hog_orientation_features(patch), "hog_bin").sum() == pytest.approx(1)

    colour = colour_features_of(synthetic_painting())
    assert values_with_prefix(colour, "image_hue_bin").sum() == pytest.approx(1)
    assert values_with_prefix(colour, "image_gray_bin").sum() == pytest.approx(1)

    orientations = np.random.default_rng(SEED).uniform(0, 180, 100)
    pooled = pooled_stroke_features([strokes_result(orientations)])
    assert values_with_prefix(pooled, "stroke_orientation_bin").sum() == pytest.approx(1)


# ---------- circular bins ----------

def test_circular_bins_are_centred_on_zero():
    # 30-degree hue bins: bin 0 covers 345-15 degrees, so both sides of red meet in it.
    assert list(circular_bin_index([0, 14.9, 15, 44.9, 345, 359], 360, 12)) == [0, 0, 1, 1, 0, 0]
    # 22.5-degree orientation bins: horizontal strokes (near 0 or 180) share bin 0,
    # vertical strokes (90) are in the middle of bin 4.
    assert list(circular_bin_index([0, 179, 11.2, 11.3, 90], 180, 8)) == [0, 0, 0, 1, 4]


# ---------- stroke orientation ----------

def test_aligned_histogram_does_not_change_when_strokes_are_rotated_by_45_degrees():
    generator = np.random.default_rng(SEED)
    # A main direction around 30 degrees plus scattered strokes.
    orientations = np.concatenate([generator.normal(30, 8, 80), generator.uniform(0, 180, 40)]) % 180
    rotated = (orientations + 45) % 180

    # 45 degrees is two whole bins, so the absolute histogram moves by two bins...
    assert np.allclose(np.roll(orientation_histogram(orientations), 2), orientation_histogram(rotated))
    assert not np.allclose(orientation_histogram(orientations), orientation_histogram(rotated))
    # ...but the peak-aligned histogram is the same.
    aligned = aligned_orientation_histogram(orientations)
    assert np.allclose(aligned, aligned_orientation_histogram(rotated))

    pooled = pooled_stroke_features([strokes_result(orientations)])
    pooled_rotated = pooled_stroke_features([strokes_result(rotated)])
    assert pooled == pytest.approx(pooled_rotated)


@pytest.mark.parametrize("seed", range(5))
def test_aligned_histogram_has_its_largest_bin_first(seed):
    orientations = np.random.default_rng(seed).uniform(0, 180, 60)
    aligned = aligned_orientation_histogram(orientations)
    assert aligned[0] == aligned.max()
    assert aligned.sum() == pytest.approx(1)


def test_orientation_entropy_is_zero_for_one_direction_and_three_bits_for_all():
    one_direction = pooled_stroke_features([strokes_result([45.0] * 40)])
    assert one_direction["stroke_orientation_entropy"] == pytest.approx(0)
    assert one_direction["stroke_orientation_bin00"] == pytest.approx(1)

    # Five strokes at the centre of each of the 8 bins: a uniform histogram.
    every_direction = pooled_stroke_features([strokes_result(np.repeat(np.arange(8) * 22.5, 5))])
    assert every_direction["stroke_orientation_entropy"] == pytest.approx(3)


# ---------- pooled stroke shape ----------

def test_pooled_shape_uses_medians_and_iqr_over_all_patches():
    # Two patches; lengths 10, 20, 30, 40 (x 10 strokes): median 25, IQR 32.5 - 17.5 = 15.
    first = strokes_result([0.0] * 20)
    first["properties"]["length"] = [10.0] * 10 + [20.0] * 10
    second = strokes_result([90.0] * 20)
    second["properties"]["length"] = [30.0] * 10 + [40.0] * 10
    pooled = pooled_stroke_features([first, second])
    assert pooled["stroke_length_median"] == pytest.approx(25)
    assert pooled["stroke_length_iqr"] == pytest.approx(15)
    assert pooled["stroke_width_iqr"] == pytest.approx(0)
    assert pooled["stroke_pooled_count"] == 40


@pytest.mark.parametrize("n_strokes", [0, 1, MIN_POOLED_STROKES - 1])
def test_too_few_strokes_give_zero_shape_features(n_strokes):
    # The strokes are spread over two patches, one of them may be empty.
    results = [strokes_result([30.0] * n_strokes), strokes_result([])]
    pooled = pooled_stroke_features(results)
    assert len(pooled) == N_POOLED
    assert_finite(pooled)
    assert pooled["stroke_pooled_count"] == n_strokes
    for name, value in pooled.items():
        if name != "stroke_pooled_count":
            assert value == 0, name


def test_enough_strokes_give_shape_features():
    pooled = pooled_stroke_features([strokes_result([30.0] * MIN_POOLED_STROKES)])
    assert pooled["stroke_length_median"] == pytest.approx(12)
    assert pooled["stroke_elongation_median"] == pytest.approx(2)


# ---------- flat patch ----------

def test_flat_patch_has_no_texture():
    patch = flat_patch()
    assert glcm_features(patch)["glcm_contrast_d1"] == 0
    assert glcm_features(patch)["glcm_contrast_d3"] == 0
    lbp = values_with_prefix(lbp_features(patch), "lbp_bin")
    assert np.count_nonzero(lbp) == 1 and lbp.max() == pytest.approx(1)
    assert harris_features(patch)["harris_corner_density"] == 0
    strokes = stroke_features(segment_strokes(patch), patch.size)
    assert strokes == {"stroke_count": 0, "stroke_area_fraction": 0, "edge_density": 0}
    # A flat patch has no gradient: the documented HOG result is all zeros.
    assert values_with_prefix(hog_orientation_features(patch), "hog_bin").sum() == 0


def test_gabor_ignores_plain_brightness():
    # The even kernel's mean is removed, so a flat patch gives no response at any brightness.
    for level in [0, 128, 255]:
        assert max(gabor_features(flat_patch(level)).values()) < 1e-2


# ---------- direction: stripes ----------

def test_stripes_peak_at_the_right_orientation():
    vertical = stripes(vertical=True)
    horizontal = stripes(vertical=False)

    # HOG bin 0 = gradients along x (vertical stripes), bin 4 = 80-100 degrees (horizontal).
    assert np.argmax(values_with_prefix(hog_orientation_features(vertical), "hog_bin")) == 0
    assert np.argmax(values_with_prefix(hog_orientation_features(horizontal), "hog_bin")) == 4

    def strongest_angle(patch):
        gabor = gabor_features(patch)
        return max([0, 45, 90, 135], key=lambda angle: gabor[f"gabor_w8_a{angle:03d}_mean"])

    assert strongest_angle(vertical) == 0
    assert strongest_angle(horizontal) == 90


# ---------- colour ----------

def test_pure_red_falls_in_the_red_bin():
    for rgb in [solid_rgb(255, 0, 0), solid_rgb(200, 0, 30)]:  # hue 0 and hue about 351 degrees
        features = colour_features_of(rgb)
        assert features["image_hue_bin00"] == pytest.approx(1)
        assert features["image_hue_fraction"] == pytest.approx(1)


def test_pure_blue_falls_in_the_blue_bin():
    # Blue is 240 degrees: bin 240 / 30 = 8.
    assert colour_features_of(solid_rgb(0, 0, 255))["image_hue_bin08"] == pytest.approx(1)


@pytest.mark.parametrize("rgb", [solid_rgb(0, 0, 0), solid_rgb(128, 128, 128), solid_rgb(30, 10, 5)],
                         ids=["black", "grey", "dark-brown"])
def test_pixels_without_hue_give_an_empty_hue_histogram(rgb):
    features = colour_features_of(rgb)
    assert features["image_hue_fraction"] == 0
    assert values_with_prefix(features, "image_hue_bin").sum() == 0


def test_saturation_ignores_dark_pixels():
    # Left half dark brown (V 30 < 40, S high), right half light grey (S 0).
    rgb = np.concatenate([solid_rgb(30, 10, 5), solid_rgb(180, 180, 180)], axis=1)
    features = colour_features_of(rgb)
    assert features["image_saturation_mean"] == 0
    assert features["image_saturation_std"] == 0


def test_black_image_has_zero_saturation_not_nan():
    features = colour_features_of(solid_rgb(0, 0, 0))
    assert features["image_saturation_mean"] == 0
    assert features["image_value_mean"] == 0
    assert features["image_dark_fraction"] == 1


def test_gray_histogram_and_dark_bright_fractions():
    # 100 pixels: 25 at 10 (bin 0, dark), 25 at 63 (bin 3, dark), 25 at 64 (bin 4),
    # 15 at 191 (bin 11), 10 at 255 (bin 15, bright).
    levels = [10] * 25 + [63] * 25 + [64] * 25 + [191] * 15 + [255] * 10
    gray = np.array(levels, np.uint8).reshape(10, 10)
    rgb = np.stack([gray] * 3, axis=2)
    features = colour_features_of(rgb)

    histogram = values_with_prefix(features, "image_gray_bin")
    expected = np.zeros(16)
    expected[[0, 3, 4, 11, 15]] = [0.25, 0.25, 0.25, 0.15, 0.10]
    assert histogram == pytest.approx(expected)
    # Dark: below 64 (63 counts, 64 does not); bright: above 191 (191 does not count).
    assert features["image_dark_fraction"] == pytest.approx(0.50)
    assert features["image_bright_fraction"] == pytest.approx(0.10)
    assert features["image_value_mean"] == pytest.approx(np.mean(levels))


# ---------- Harris ----------

def test_checkerboard_has_more_corners_than_flat_or_stripes():
    corners = harris_features(checkerboard())["harris_corner_density"]
    assert corners > harris_features(flat_patch())["harris_corner_density"]
    # Stripes have edges but no corners.
    assert corners > 10 * harris_features(stripes(True))["harris_corner_density"]


def test_harris_counts_each_corner_once():
    # One bright square on a flat patch has 4 corners.
    patch = flat_patch(50)
    patch[100:150, 100:150] = 200
    density = harris_features(patch)["harris_corner_density"]
    assert density * patch.size / 1000 == pytest.approx(4)


def test_harris_ignores_faint_noise():
    noise = np.random.default_rng(SEED).normal(128, 2, (PATCH_SIZE, PATCH_SIZE))
    patch = noise.clip(0, 255).astype(np.uint8)
    assert harris_features(patch)["harris_corner_density"] == 0


# ---------- stroke features per patch ----------

def test_stroke_features_count_area_and_edges():
    patch = flat_patch(40)
    for column in [60, 128, 196]:
        cv2.ellipse(patch, (column, 128), (25, 10), 45, 0, 360, 200, thickness=-1)
    result = segment_strokes(patch)
    features = stroke_features(result, patch.size)
    assert features["stroke_count"] == 3
    expected_area = result["properties"]["area"].sum() / patch.size
    assert features["stroke_area_fraction"] == pytest.approx(expected_area)
    assert 0 < features["stroke_area_fraction"] < 0.1
    assert features["edge_density"] == pytest.approx(np.count_nonzero(result["edges"]) / patch.size)


# ---------- aggregation ----------

def test_aggregate_patches_gives_mean_and_population_std():
    rows = [{"a": 1.0, "b": 10.0}, {"a": 3.0, "b": 10.0}, {"a": 5.0, "b": 10.0}, {"a": 7.0, "b": 10.0}]
    aggregated = aggregate_patches(rows)
    assert list(aggregated) == ["a_mean", "a_std", "b_mean", "b_std"]
    assert aggregated["a_mean"] == pytest.approx(4)
    # Deviations -3, -1, 1, 3: variance (9 + 1 + 1 + 9) / 4 = 5.
    assert aggregated["a_std"] == pytest.approx(np.sqrt(5))
    assert aggregated["b_mean"] == pytest.approx(10)
    assert aggregated["b_std"] == 0


def test_aggregate_patches_rejects_an_empty_list():
    with pytest.raises(ValueError):
        aggregate_patches([])
