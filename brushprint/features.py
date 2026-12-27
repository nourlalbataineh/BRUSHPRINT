"""Feature extraction: one row of numbers per painting.

Three kinds of features make up a painting's row:
- colour and intensity, measured once on the whole preprocessed image
  (prefix image_);
- texture and edge features measured on each CLAHE patch (LBP, GLCM, Gabor,
  HOG, Harris corners, stroke count and coverage), then summarised over the
  patches by their mean and standard deviation (suffixes _mean and _std);
- stroke shape features, measured on all strokes of the painting's patches
  pooled together (prefix stroke_).

Every function returns a dictionary {feature name: float} whose keys are
always the same, in the same order, and never NaN.

Angles follow image coordinates (x to the right, y down), as in
brushprint/segmentation.py. For Gabor and HOG, 0 degrees is a brightness
change along x, which is what vertical stripes or vertical edges produce.
"""

import math

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from brushprint.config import (
    BRIGHT_LEVEL,
    DARK_LEVEL,
    GABOR_ANGLES,
    GABOR_ASPECT,
    GABOR_SIGMA_FACTOR,
    GABOR_WAVELENGTHS,
    GLCM_ANGLES,
    GLCM_DISTANCES,
    GLCM_LEVELS,
    GLCM_PROPERTIES,
    GRAY_BINS,
    HARRIS_BLOCK,
    HARRIS_K,
    HARRIS_SOBEL,
    HARRIS_THRESHOLD,
    HOG_CELL,
    HOG_ORIENTATIONS,
    HUE_BINS,
    LBP_POINTS,
    LBP_RADIUS,
    MIN_COLOUR_VALUE,
    MIN_HUE_SATURATION,
    MIN_POOLED_STROKES,
    ORIENTATION_BINS,
)
from brushprint.filtering import check_gray, check_uint8
from brushprint.segmentation import segment_patches

# Number of uniform LBP codes: P + 1 uniform patterns plus one for the rest.
LBP_BINS = LBP_POINTS + 2

# Feature groups compared in the ablation, by the start of the column name.
FEATURE_GROUPS = {
    "Colour and intensity": ("image_",),
    "Texture (LBP, GLCM, Gabor)": ("lbp_", "glcm_", "gabor_"),
    "Edges and strokes (HOG, Harris, strokes)": ("hog_", "harris_", "edge_", "stroke_"),
}


def feature_group(name):
    """The group a feature column belongs to, from the start of its name."""
    for group, prefixes in FEATURE_GROUPS.items():
        if name.startswith(prefixes):
            return group
    raise ValueError(f"{name!r} does not belong to any feature group")


def normalised_counts(counts):
    """Divide counts by their total so they sum to 1; all zeros if there is nothing to count."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return np.zeros_like(counts)
    return counts / total


def circular_bin_index(angles, period, n_bins):
    """Bin index of each angle, with bin 0 centred on 0.

    Angles are circular (hue 0 = 360 degrees, a stroke at 0 = 180 degrees),
    so each bin is shifted by half its width: values just below the period
    fall in bin 0 together with values just above 0, instead of being split
    between the first and last bins.
    """
    width = period / n_bins
    shifted = (np.asarray(angles, dtype=float) + width / 2) % period
    return np.floor(shifted / width).astype(int) % n_bins


def named_values(prefix, values):
    """{prefix_bin00: values[0], prefix_bin01: values[1], ...}"""
    features = {}
    for index, value in enumerate(values):
        features[f"{prefix}_bin{index:02d}"] = float(value)
    return features


def mean_and_std(values):
    """Mean and standard deviation of an array, or (0, 0) when it is empty."""
    if values.size == 0:
        return 0.0, 0.0
    return float(values.mean()), float(values.std())


def image_colour_features(hsv, gray):
    """Colour and intensity features of the whole preprocessed image.

    hsv is the OpenCV HSV image (H 0-179, S and V 0-255), gray the grayscale
    image of the same painting, both uint8 and without equalization.
    Returns 35 values:
    - image_hue_bin00-11: hue histogram of the pixels where hue is defined
      (S >= MIN_HUE_SATURATION and V >= MIN_COLOUR_VALUE), 30 degrees per
      bin, bin 00 centred on red; all zeros if no pixel has a hue;
    - image_hue_fraction: share of the pixels where hue is defined;
    - image_saturation_mean / _std: over pixels with V >= MIN_COLOUR_VALUE;
    - image_value_mean / _std: over all pixels;
    - image_gray_bin00-15: grayscale histogram, 16 gray levels per bin;
    - image_dark_fraction / image_bright_fraction: share of pixels below
      DARK_LEVEL and above BRIGHT_LEVEL.
    """
    check_uint8(hsv)
    check_gray(gray)
    if hsv.ndim != 3 or hsv.shape[:2] != gray.shape:
        raise ValueError(f"hsv {hsv.shape} and gray {gray.shape} must be the same image")

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    lit = value >= MIN_COLOUR_VALUE
    has_hue = lit & (saturation >= MIN_HUE_SATURATION)

    # OpenCV stores hue as degrees / 2, so it is doubled back to 0-358 degrees.
    hue_degrees = hue[has_hue].astype(int) * 2
    hue_bins = circular_bin_index(hue_degrees, 360, HUE_BINS)
    hue_histogram = normalised_counts(np.bincount(hue_bins, minlength=HUE_BINS))

    gray_counts, _ = np.histogram(gray, bins=GRAY_BINS, range=(0, 256))
    saturation_mean, saturation_std = mean_and_std(saturation[lit])

    features = named_values("image_hue", hue_histogram)
    features["image_hue_fraction"] = float(has_hue.mean())
    features["image_saturation_mean"] = saturation_mean
    features["image_saturation_std"] = saturation_std
    features["image_value_mean"] = float(value.mean())
    features["image_value_std"] = float(value.std())
    features.update(named_values("image_gray", normalised_counts(gray_counts)))
    features["image_dark_fraction"] = float((gray < DARK_LEVEL).mean())
    features["image_bright_fraction"] = float((gray > BRIGHT_LEVEL).mean())
    return features


def lbp_codes(patch):
    """Uniform LBP code (0 to LBP_BINS - 1) of every pixel, without the outer ring."""
    check_gray(patch)
    codes = local_binary_pattern(patch, LBP_POINTS, LBP_RADIUS, method="uniform")
    # Pixels on the outer ring have no full neighbourhood, so their codes
    # describe the image border, not the paint: they are left out.
    return codes[LBP_RADIUS:-LBP_RADIUS, LBP_RADIUS:-LBP_RADIUS]


def lbp_features(patch):
    """Histogram of uniform local binary patterns (10 values, sum 1).

    Each pixel is coded by which of its 8 neighbours at radius 1 are at least
    as bright as it. Uniform codes 0-8 count the brighter neighbours of a
    pattern with at most two bright/dark changes around the circle (flat
    areas, edges, corners, line ends); code 9 is every other pattern (noise).
    """
    codes = lbp_codes(patch)
    counts, _ = np.histogram(codes, bins=LBP_BINS, range=(0, LBP_BINS))
    return named_values("lbp", normalised_counts(counts))


def glcm_features(patch):
    """Five GLCM texture properties at each distance, averaged over four directions (10 values).

    contrast and dissimilarity grow with the gray-level difference between
    neighbouring pixels (coarse, contrasted texture); homogeneity and energy
    grow on smooth, uniform surfaces; correlation measures how predictable a
    pixel is from its neighbour (1 for a flat patch).
    """
    check_gray(patch)
    # 32 levels instead of 256: with 65,536 pixels a 256 x 256 matrix would
    # be mostly empty, and small brightness noise would change the result.
    quantised = patch // (256 // GLCM_LEVELS)
    matrix = graycomatrix(
        quantised, GLCM_DISTANCES, np.deg2rad(GLCM_ANGLES),
        levels=GLCM_LEVELS, symmetric=True, normed=True,
    )
    features = {}
    for name in GLCM_PROPERTIES:
        # graycoprops returns one row per distance and one column per angle;
        # averaging the angles makes the value independent of direction.
        per_distance = graycoprops(matrix, name).mean(axis=1)
        for distance, value in zip(GLCM_DISTANCES, per_distance):
            features[f"glcm_{name}_d{distance}"] = float(value)
    return features


def gabor_kernel_pair(wavelength, angle):
    """Even (cosine) and odd (sine) Gabor kernels for one wavelength and angle."""
    sigma = GABOR_SIGMA_FACTOR * wavelength
    # The kernel reaches 3 sigma on each side, where the Gaussian is nearly 0.
    half = math.ceil(3 * sigma)
    size = (2 * half + 1, 2 * half + 1)
    theta = np.deg2rad(angle)
    even = cv2.getGaborKernel(size, sigma, theta, wavelength, GABOR_ASPECT, 0, ktype=cv2.CV_32F)
    odd = cv2.getGaborKernel(size, sigma, theta, wavelength, GABOR_ASPECT, np.pi / 2, ktype=cv2.CV_32F)
    # The cosine kernel does not sum to 0, so it would also respond to plain
    # brightness; removing its mean makes it respond to stripes only. The
    # sine kernel is antisymmetric and already sums to 0.
    even = even - even.mean()
    return even, odd


def gabor_magnitude(patch, wavelength, angle):
    """Gabor response magnitude of every pixel for one wavelength and angle (float32)."""
    check_gray(patch)
    image = patch.astype(np.float32)
    even, odd = gabor_kernel_pair(wavelength, angle)
    even_response = cv2.filter2D(image, cv2.CV_32F, even)
    odd_response = cv2.filter2D(image, cv2.CV_32F, odd)
    return cv2.magnitude(even_response, odd_response)


def gabor_features(patch):
    """Mean and std of the Gabor response magnitude for each wavelength and angle (16 values).

    The magnitude combines the even and odd responses, so it measures how
    strongly stripes of that wavelength and direction are present, whatever
    their position (phase). Names: gabor_w4_a045_mean is wavelength 4 px,
    angle 45 degrees.
    """
    features = {}
    for wavelength in GABOR_WAVELENGTHS:
        for angle in GABOR_ANGLES:
            magnitude = gabor_magnitude(patch, wavelength, angle)
            name = f"gabor_w{wavelength}_a{angle:03d}"
            features[f"{name}_mean"] = float(magnitude.mean())
            features[f"{name}_std"] = float(magnitude.std())
    return features


def hog_orientation_features(patch):
    """Gradient orientation histogram of the patch from HOG (9 values, sum 1; all 0 if flat).

    HOG builds a 9-bin gradient orientation histogram (20 degrees per bin,
    bin 0 = 0-20 degrees) in every 32 x 32 cell and normalises each cell to
    sum 1, so a low-contrast cell counts as much as a high-contrast one. The
    cell histograms are averaged into one for the patch.
    """
    check_gray(patch)
    cells = hog(
        patch, orientations=HOG_ORIENTATIONS,
        pixels_per_cell=(HOG_CELL, HOG_CELL), cells_per_block=(1, 1),
        block_norm="L1", feature_vector=False,
    )
    # Shape (cell rows, cell columns, 1, 1, orientations): one row per cell.
    per_cell = cells.reshape(-1, HOG_ORIENTATIONS)
    # Flat cells have an all-zero histogram; renormalising the mean makes the
    # result sum to 1 over the cells that have gradients.
    return named_values("hog", normalised_counts(per_cell.mean(axis=0)))


def harris_features(patch, threshold=HARRIS_THRESHOLD):
    """Harris corners per 1,000 pixels of the patch (1 value).

    A corner is a pixel where the brightness changes in two directions; it is
    counted when its Harris response is a local maximum (3 x 3) and above
    threshold. Broken, busy paint surfaces have many corners, smooth ones few.
    """
    check_gray(patch)
    if threshold is None:
        raise ValueError("HARRIS_THRESHOLD is not set")
    # Scaling to 0-1 makes the threshold independent of the 0-255 range.
    image = patch.astype(np.float32) / 255
    response = cv2.cornerHarris(image, HARRIS_BLOCK, HARRIS_SOBEL, HARRIS_K)
    # Each corner gives a small blob of high response; keeping only the local
    # maxima counts it once.
    local_maximum = response == cv2.dilate(response, np.ones((3, 3), np.uint8))
    corners = np.count_nonzero(local_maximum & (response > threshold))
    return {"harris_corner_density": 1000 * corners / patch.size}


def stroke_features(stroke_result, patch_area):
    """Stroke count, stroke area fraction and edge density of one patch (3 values).

    stroke_result is one result of segmentation.segment_strokes. A patch
    without strokes gets 0 for count and area fraction.
    """
    properties = stroke_result["properties"]
    edges = stroke_result["edges"]
    return {
        "stroke_count": float(len(properties)),
        "stroke_area_fraction": float(properties["area"].sum()) / patch_area,
        "edge_density": np.count_nonzero(edges) / patch_area,
    }


def extract_patch_features(gray_clahe_patch, stroke_result):
    """Every per-patch feature of one CLAHE grayscale patch, as one dictionary (49 values)."""
    features = {}
    features.update(lbp_features(gray_clahe_patch))
    features.update(glcm_features(gray_clahe_patch))
    features.update(gabor_features(gray_clahe_patch))
    features.update(hog_orientation_features(gray_clahe_patch))
    features.update(harris_features(gray_clahe_patch))
    features.update(stroke_features(stroke_result, gray_clahe_patch.size))
    return features


def aggregate_patches(rows):
    """Mean and standard deviation over the patches of every per-patch feature.

    rows is a list of extract_patch_features dictionaries, one per patch.
    Returns {name_mean, name_std} for each feature, in the order of the
    first row. The std is the population std (divided by the number of
    patches), so it is defined for any number of patches.
    """
    if not rows:
        raise ValueError("no patch features to aggregate")
    table = pd.DataFrame(rows)
    features = {}
    for name in rows[0]:
        values = table[name].to_numpy(dtype=float)
        features[f"{name}_mean"] = float(values.mean())
        features[f"{name}_std"] = float(values.std())
    return features


def interquartile_range(values):
    """75th minus 25th percentile: the spread of the middle half of the values."""
    upper, lower = np.percentile(values, [75, 25])
    return float(upper - lower)


def orientation_histogram(orientations):
    """8-bin histogram (sum 1) of stroke orientations in degrees, bin 0 centred on 0."""
    bins = circular_bin_index(orientations, 180, ORIENTATION_BINS)
    return normalised_counts(np.bincount(bins, minlength=ORIENTATION_BINS))


def aligned_orientation_histogram(orientations):
    """8-bin stroke orientation histogram (sum 1), shifted so its largest bin is bin 0.

    The absolute direction of the strokes mostly follows the subject, not the
    painter, so the histogram is rotated circularly to start at its peak.
    What remains is how the strokes spread around their main direction.
    """
    histogram = orientation_histogram(orientations)
    # argmax returns the first largest bin when two are equal.
    return np.roll(histogram, -int(np.argmax(histogram)))


def entropy_bits(histogram):
    """Shannon entropy of a histogram in bits: 0 if one bin has everything, 3 for 8 equal bins."""
    probabilities = histogram[histogram > 0]
    return float(-(probabilities * np.log2(probabilities)).sum())


def pooled_stroke_features(stroke_results):
    """Shape features of all strokes of a painting pooled together (16 values).

    Returns the median and interquartile range of stroke length, width and
    elongation, the peak-aligned orientation histogram
    (stroke_orientation_bin00-07), its entropy and the number of strokes
    pooled. With fewer than MIN_POOLED_STROKES strokes every value except
    stroke_pooled_count is 0, because medians of a handful of strokes are not
    reliable.
    """
    tables = [result["properties"] for result in stroke_results]
    strokes = pd.concat(tables, ignore_index=True)
    enough = len(strokes) >= MIN_POOLED_STROKES

    features = {}
    for name in ["length", "width", "elongation"]:
        values = strokes[name].to_numpy(dtype=float)
        features[f"stroke_{name}_median"] = float(np.median(values)) if enough else 0.0
        features[f"stroke_{name}_iqr"] = interquartile_range(values) if enough else 0.0

    if enough:
        histogram = aligned_orientation_histogram(strokes["orientation"].to_numpy(dtype=float))
    else:
        histogram = np.zeros(ORIENTATION_BINS)
    features.update(named_values("stroke_orientation", histogram))
    features["stroke_orientation_entropy"] = entropy_bits(histogram)
    features["stroke_pooled_count"] = float(len(strokes))
    return features


def painting_features(hsv, gray, positions):
    """The feature row of one preprocessed painting, and the feature rows of its patches.

    hsv and gray are the preprocessed images and positions the patch corners
    from preprocessing.preprocess. Returns (row, patch_rows): row is the
    colour features, then the mean and std of the patch features, then the
    pooled stroke features; patch_rows has one dictionary per patch.
    """
    stroke_results = segment_patches(gray, positions)
    patch_rows = []
    for result in stroke_results:
        patch_rows.append(extract_patch_features(result["patch"], result))

    row = image_colour_features(hsv, gray)
    row.update(aggregate_patches(patch_rows))
    row.update(pooled_stroke_features(stroke_results))
    return row, patch_rows
