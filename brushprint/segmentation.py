"""Segmentation of brushstroke regions inside a patch.

The chain is: Gaussian smoothing, Canny edges with thresholds set from the
patch's median gray level (with a minimum, so dark patches do not turn
noise into edges), a morphological closing that joins broken edges,
and contours. Each region enclosed by the edges whose area is within the
stroke limits is a stroke; an ellipse fitted to it gives the stroke's length,
elongation and orientation.

The input is a CLAHE-equalized grayscale patch (uint8). Adaptive thresholding
is included only to compare it with the edge-based result in the report.
"""

import cv2
import numpy as np
import pandas as pd

from brushprint.config import (
    ADAPTIVE_BLOCK,
    ADAPTIVE_C,
    CANNY_HIGH_FACTOR,
    CANNY_LOW_FACTOR,
    CLOSING_ITERATIONS,
    CLOSING_KERNEL,
    MAX_STROKE_AREA,
    MIN_CANNY_HIGH,
    MIN_ELLIPSE_POINTS,
    MIN_STROKE_AREA,
)
from brushprint.filtering import check_gray, equalize_clahe, gaussian_filter
from brushprint.preprocessing import extract_patches

STROKE_COLUMNS = ["length", "width", "elongation", "orientation", "area"]


def canny_thresholds(gray, floor=MIN_CANNY_HIGH):
    """Low and high Canny thresholds from the median gray level.

    low = 0.66 x median and high = 1.33 x median, but high is at least floor
    and low at least floor / 2; both are clipped to 255.
    """
    check_gray(gray)
    median = float(np.median(gray))
    low = int(min(255, max(CANNY_LOW_FACTOR * median, floor / 2)))
    high = int(min(255, max(CANNY_HIGH_FACTOR * median, floor)))
    return low, high


def auto_canny(gray):
    """Canny edge map (0 or 255) with thresholds that follow the patch's brightness."""
    low, high = canny_thresholds(gray)
    # A gradient above high starts an edge; one above low continues it only
    # when it is connected to a strong edge, which drops isolated weak noise.
    return cv2.Canny(gray, low, high)


def close_edges(edges, size=CLOSING_KERNEL, iterations=CLOSING_ITERATIONS):
    """Morphological closing: dilation then erosion with a size x size square."""
    check_gray(edges)
    # Dilation bridges small gaps between edge pieces; the erosion after it
    # thins the result back, so the gaps stay filled but lines do not thicken.
    kernel = np.ones((size, size), np.uint8)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def enclosed_region_contours(mask):
    """Contours of the regions completely enclosed by the white lines of the mask."""
    # In a textured patch the edges join into one connected network. Its
    # outer contour is only the outline of the whole network, but every
    # region the network encloses is a separate hole. RETR_CCOMP returns
    # outer contours and holes in two levels; a hole is a contour with a
    # parent (hierarchy entry 3 is the parent's index, -1 for none).
    # CHAIN_APPROX_NONE keeps every boundary point, which the ellipse fit uses.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:  # an empty mask has no contours at all
        return []

    holes = []
    for contour, links in zip(contours, hierarchy[0]):
        parent = links[3]
        if parent != -1:
            holes.append(contour)
    return holes


def find_stroke_contours(mask, min_area, max_area):
    """Contours of the regions enclosed by edges that can be strokes.

    A region is kept when its area is between min_area and max_area
    (inclusive) and its contour has at least MIN_ELLIPSE_POINTS points, the
    minimum cv2.fitEllipse needs. Regions cut by the patch border are not
    enclosed, so they are not returned: their size would be wrong.
    """
    check_gray(mask)
    strokes = []
    for contour in enclosed_region_contours(mask):
        if len(contour) < MIN_ELLIPSE_POINTS:
            continue
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            strokes.append(contour)
    return strokes


def ellipse_axes_and_orientation(contour):
    """Fit an ellipse; return (major axis, minor axis, orientation in degrees, 0-180).

    The orientation is the angle of the major axis from the image's x axis,
    measured as cv2.ellipse draws angles (the y axis points down, so a
    positive angle turns clockwise on screen).
    """
    (_, _), (first_axis, second_axis), angle = cv2.fitEllipse(contour)
    # fitEllipse returns full axis lengths; angle is the direction of the
    # first one. When the second axis is the longer one, the major axis is
    # 90 degrees further on.
    if first_axis >= second_axis:
        return first_axis, second_axis, angle % 180
    return second_axis, first_axis, (angle + 90) % 180


def stroke_properties(contours):
    """One row per stroke: length, width, elongation, orientation and area.

    length and width are the major and minor axes of the fitted ellipse in
    pixels, elongation is length / width (1 for a circle), orientation is the
    major axis angle in degrees (0-180) and area is the contour area in pixels.
    """
    rows = []
    for contour in contours:
        length, width, orientation = ellipse_axes_and_orientation(contour)
        # A contour whose points lie on one line gives a zero or undefined
        # width; it has no ellipse shape to describe, so it is skipped.
        if not np.isfinite(length) or not width > 0:
            continue
        rows.append({
            "length": length,
            "width": width,
            "elongation": length / width,
            "orientation": orientation,
            "area": cv2.contourArea(contour),
        })
    return pd.DataFrame(rows, columns=STROKE_COLUMNS)


def adaptive_threshold(gray, block=ADAPTIVE_BLOCK, c=ADAPTIVE_C):
    """Adaptive Gaussian threshold: a pixel is white if brighter than its local mean minus c."""
    check_gray(gray)
    # The threshold changes across the patch, so dark and light areas are
    # both split into foreground and background.
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c,
    )


def segment_strokes(gray_patch, min_area=MIN_STROKE_AREA, max_area=MAX_STROKE_AREA):
    """Run the whole segmentation chain on one CLAHE grayscale patch.

    Returns a dictionary with "edges" (Canny), "closed" (after closing),
    "contours" (the kept strokes) and "properties" (stroke_properties table).
    """
    check_gray(gray_patch)
    # Smoothing first stops Canny from reporting canvas weave and JPEG noise
    # as edges.
    smoothed = gaussian_filter(gray_patch)
    edges = auto_canny(smoothed)
    closed = close_edges(edges)
    contours = find_stroke_contours(closed, min_area, max_area)
    return {
        "edges": edges,
        "closed": closed,
        "contours": contours,
        "properties": stroke_properties(contours),
    }


def segment_patches(gray, positions):
    """Segment the strokes in every patch of a preprocessed grayscale painting.

    CLAHE is applied to the whole image first and the patches are cut
    afterwards, so each patch is equalized with its real surroundings.
    Returns one segment_strokes result per position, in the same order,
    each with the "patch" (CLAHE grayscale) added.
    """
    check_gray(gray)
    equalized = equalize_clahe(gray)
    results = []
    for patch in extract_patches(equalized, positions):
        result = segment_strokes(patch)
        result["patch"] = patch
        results.append(result)
    return results
