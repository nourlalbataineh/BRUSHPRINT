"""Stroke segmentation on small synthetic patches drawn with OpenCV."""

import cv2
import numpy as np
import pytest

from brushprint.config import (
    MAX_STROKE_AREA,
    MIN_CANNY_HIGH,
    MIN_STROKE_AREA,
    PATCH_SIZE,
    SEED,
)
from brushprint.segmentation import (
    STROKE_COLUMNS,
    adaptive_threshold,
    auto_canny,
    canny_thresholds,
    close_edges,
    enclosed_region_contours,
    find_stroke_contours,
    segment_patches,
    segment_strokes,
    stroke_properties,
)

BACKGROUND = 60
STROKE = 200


def blank_patch(level=BACKGROUND):
    return np.full((PATCH_SIZE, PATCH_SIZE), level, np.uint8)


def ellipse_patch(axes, angle, centre=(128, 128)):
    """A filled bright ellipse on a dark patch; axes are half-lengths, as cv2.ellipse takes them."""
    patch = blank_patch()
    cv2.ellipse(patch, centre, axes, angle, 0, 360, STROKE, thickness=-1)
    return patch


def angle_difference(a, b):
    """Smallest difference between two orientations in degrees; 0 and 180 are the same."""
    difference = abs(a - b) % 180
    return min(difference, 180 - difference)


def test_blank_patch_gives_no_strokes():
    result = segment_strokes(blank_patch())
    assert result["contours"] == []
    assert len(result["properties"]) == 0
    assert list(result["properties"].columns) == STROKE_COLUMNS
    assert result["edges"].max() == 0


def test_empty_mask_gives_no_contours():
    assert enclosed_region_contours(np.zeros((32, 32), np.uint8)) == []


@pytest.mark.parametrize("n", [1, 3, 5])
def test_separate_ellipses_give_one_stroke_each(n):
    centres = [(50, 50), (200, 50), (50, 200), (200, 200), (128, 128)]
    patch = blank_patch()
    for centre in centres[:n]:
        cv2.ellipse(patch, centre, (25, 10), 45, 0, 360, STROKE, thickness=-1)

    result = segment_strokes(patch)
    assert len(result["contours"]) == n
    assert len(result["properties"]) == n
    # Each ellipse's area is pi * 25 * 10 = 785 px; the enclosed region is
    # slightly smaller, because the edge line itself is not part of it.
    areas = result["properties"]["area"]
    assert ((areas > 600) & (areas < 900)).all()


@pytest.mark.parametrize("angle", [0, 20, 45, 70, 90, 110, 135, 160])
def test_orientation_follows_the_drawn_angle(angle):
    result = segment_strokes(ellipse_patch((40, 8), angle))
    assert len(result["properties"]) == 1
    orientation = result["properties"]["orientation"].iloc[0]
    assert 0 <= orientation < 180
    assert angle_difference(orientation, angle) <= 10


def test_long_thin_ellipse_is_elongated_and_circle_is_not():
    thin = segment_strokes(ellipse_patch((40, 6), 30))["properties"]
    circle = segment_strokes(ellipse_patch((20, 20), 0))["properties"]
    assert thin["elongation"].iloc[0] > 3
    assert circle["elongation"].iloc[0] == pytest.approx(1.0, abs=0.1)
    # Length is the full major axis: about 2 x 40 px.
    assert thin["length"].iloc[0] == pytest.approx(80, abs=8)


def test_regions_inside_an_edge_network_are_found():
    # A grid of lines is one connected edge network. Its outer contour is a
    # single region; the strokes are the 4 x 4 cells it encloses.
    mask = np.zeros((PATCH_SIZE, PATCH_SIZE), np.uint8)
    for position in range(20, 237, 54):
        cv2.line(mask, (position, 20), (position, 236), 255, 2)
        cv2.line(mask, (20, position), (236, position), 255, 2)
    strokes = find_stroke_contours(mask, MIN_STROKE_AREA, 3000)
    assert len(strokes) == 16


def test_region_cut_by_the_patch_border_is_dropped():
    mask = np.zeros((100, 100), np.uint8)
    cv2.circle(mask, (0, 50), 30, 255, 2)  # half of the ring lies outside
    assert find_stroke_contours(mask, 0, 10_000) == []


def ring_mask(radii):
    """Closed circular outlines of the given radii, far enough apart not to touch."""
    mask = np.zeros((PATCH_SIZE, 3 * PATCH_SIZE), np.uint8)
    for index, radius in enumerate(radii):
        centre = (PATCH_SIZE // 2 + index * PATCH_SIZE, PATCH_SIZE // 2)
        cv2.circle(mask, centre, radius, 255, 1)
    return mask


def test_area_limits_are_applied():
    # Enclosed areas of about 12, 450 and 7,800 px: below, inside and above the limits.
    strokes = find_stroke_contours(ring_mask([2, 12, 50]), MIN_STROKE_AREA, MAX_STROKE_AREA)
    assert len(strokes) == 1
    assert MIN_STROKE_AREA <= cv2.contourArea(strokes[0]) <= MAX_STROKE_AREA


def test_contours_with_fewer_than_five_points_are_dropped():
    # A one-pixel hole has a 4-point contour, a two-pixel hole a 6-point one.
    # With no area limit, only the point rule can drop the first.
    mask = np.zeros((40, 80), np.uint8)
    mask[10:20, 10:20] = 255
    mask[15, 15] = 0
    mask[10:20, 50:60] = 255
    mask[15, 55:57] = 0
    assert sorted(len(contour) for contour in enclosed_region_contours(mask)) == [4, 6]
    strokes = find_stroke_contours(mask, 0, 10_000)
    assert [len(contour) for contour in strokes] == [6]


def test_canny_thresholds_follow_the_median():
    darker = canny_thresholds(blank_patch(100))
    brighter = canny_thresholds(blank_patch(180))
    assert darker == (66, 133)
    assert brighter == (118, 239)
    # Very bright patches are clipped to the 0-255 range.
    assert canny_thresholds(blank_patch(250)) == (165, 255)


def test_canny_thresholds_have_a_floor_for_dark_patches():
    assert canny_thresholds(blank_patch(20)) == (MIN_CANNY_HIGH // 2, MIN_CANNY_HIGH)
    assert canny_thresholds(blank_patch(20), floor=0) == (13, 26)


def test_floor_stops_noise_in_a_dark_patch_becoming_edges():
    generator = np.random.default_rng(SEED)
    noise = np.clip(generator.normal(30, 12, (PATCH_SIZE, PATCH_SIZE)), 0, 255).astype(np.uint8)
    smoothed = cv2.GaussianBlur(noise, (5, 5), 1)
    with_floor = (auto_canny(smoothed) > 0).mean()
    low, high = canny_thresholds(smoothed, floor=0)
    without_floor = (cv2.Canny(smoothed, low, high) > 0).mean()
    assert without_floor > 0.1
    assert with_floor < 0.01


def test_auto_canny_finds_the_outline_of_a_shape():
    edges = auto_canny(ellipse_patch((40, 20), 0))
    assert set(np.unique(edges)) == {0, 255}
    # Edges lie on the outline, not inside the ellipse or far outside it.
    assert edges[128, 128] == 0
    assert edges[:, 128 + 40 - 3:128 + 40 + 4].max() == 255


def test_closing_joins_a_one_pixel_gap():
    edges = np.zeros((20, 40), np.uint8)
    edges[10, 5:20] = 255
    edges[10, 21:35] = 255  # one pixel missing at column 20
    closed = close_edges(edges)
    assert closed[10, 20] == 255
    assert closed.shape == edges.shape and closed.dtype == np.uint8


def test_stroke_properties_of_no_contours_is_an_empty_table():
    table = stroke_properties([])
    assert len(table) == 0
    assert list(table.columns) == STROKE_COLUMNS


def test_adaptive_threshold_is_binary_and_follows_local_brightness():
    # A brighter square on a left-to-right gradient: a single global threshold
    # could not separate it everywhere, the adaptive one marks its border area.
    patch = np.tile(np.linspace(40, 200, PATCH_SIZE).astype(np.uint8), (PATCH_SIZE, 1))
    patch[100:150, 100:150] = np.clip(patch[100:150, 100:150].astype(int) + 40, 0, 255)
    binary = adaptive_threshold(patch)
    assert binary.shape == patch.shape
    assert set(np.unique(binary)) <= {0, 255}
    assert binary[102, 125] == 255  # just inside the bright square
    assert binary[97, 125] == 0     # just outside it


def test_segment_patches_returns_one_result_per_position():
    gray = np.zeros((300, 400), np.uint8) + BACKGROUND
    cv2.ellipse(gray, (100, 100), (25, 10), 30, 0, 360, STROKE, thickness=-1)
    positions = [(0, 0), (40, 140)]
    results = segment_patches(gray, positions)
    assert len(results) == 2
    for result in results:
        assert result["patch"].shape == (PATCH_SIZE, PATCH_SIZE)
        assert result["patch"].dtype == np.uint8
    assert len(results[0]["properties"]) == 1


@pytest.mark.parametrize("bad", [
    np.zeros((32, 32), np.float32),
    np.zeros((32, 32, 3), np.uint8),
])
def test_wrong_input_is_rejected(bad):
    with pytest.raises(ValueError):
        segment_strokes(bad)
    with pytest.raises(ValueError):
        canny_thresholds(bad)
