"""Filtering and histogram analysis.

Smoothing filters (average, Gaussian, median), sharpening (unsharp mask),
histogram equalization (global and CLAHE) and normalised grayscale histograms.

Every function takes and returns uint8 images (0-255) of the same shape.
Filters work on grayscale or RGB images; equalization works on grayscale only,
because equalizing each colour channel separately would change the colours.
"""

import cv2
import numpy as np

from brushprint.config import (
    AVERAGE_KERNEL,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILES,
    GAUSSIAN_KERNEL,
    GAUSSIAN_SIGMA,
    HISTOGRAM_BINS,
    MEDIAN_KERNEL,
    SHARPEN_AMOUNT,
    SHARPEN_SIGMA,
)
from brushprint.preprocessing import to_gray, to_hsv


def check_uint8(image):
    """Raise ValueError unless the image is a uint8 grayscale or 3-channel array."""
    if image.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image, got {image.dtype}")
    if image.ndim == 3 and image.shape[2] == 3:
        return
    if image.ndim != 2:
        raise ValueError(f"expected a grayscale or 3-channel image, got shape {image.shape}")


def check_gray(gray):
    """Raise ValueError unless the image is a uint8 grayscale array."""
    check_uint8(gray)
    if gray.ndim != 2:
        raise ValueError(f"expected a grayscale image, got shape {gray.shape}")


def average_filter(image, size=AVERAGE_KERNEL):
    """Replace each pixel by the mean of its size x size neighbourhood."""
    check_uint8(image)
    return cv2.blur(image, (size, size))


def gaussian_filter(image, size=GAUSSIAN_KERNEL, sigma=GAUSSIAN_SIGMA):
    """Weighted mean of the neighbourhood, with weights falling off as a Gaussian."""
    check_uint8(image)
    # Near pixels count more than far ones, so edges blur less than with the
    # plain average, while pixel noise is still averaged out.
    return cv2.GaussianBlur(image, (size, size), sigma)


def median_filter(image, size=MEDIAN_KERNEL):
    """Replace each pixel by the median of its size x size neighbourhood."""
    check_uint8(image)
    # A median ignores a few extreme values, so isolated bright or dark pixels
    # disappear completely instead of being smeared out.
    return cv2.medianBlur(image, size)


def sharpen(image, sigma=SHARPEN_SIGMA, amount=SHARPEN_AMOUNT, size=GAUSSIAN_KERNEL):
    """Unsharp mask: add back amount times the detail a Gaussian blur removes."""
    check_uint8(image)
    blurred = cv2.GaussianBlur(image, (size, size), sigma)
    # image + amount * (image - blurred) = (1 + amount) * image - amount * blurred.
    # addWeighted computes in floating point and clips the result to 0-255,
    # so no value wraps around as plain uint8 arithmetic would.
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


def equalize_global(gray):
    """Global histogram equalization: one mapping for the whole image."""
    check_gray(gray)
    return cv2.equalizeHist(gray)


def equalize_clahe(gray, clip_limit=CLAHE_CLIP_LIMIT, tiles=CLAHE_TILES):
    """Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    check_gray(gray)
    # Each tile gets its own mapping, so a dark corner and a bright sky are
    # both stretched; the clip limit stops flat areas being stretched into noise.
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    return clahe.apply(gray)


def gray_histogram(gray, bins=HISTOGRAM_BINS):
    """Histogram of the gray levels, normalised so it sums to 1.

    Normalising makes histograms of images of different sizes comparable.
    """
    check_gray(gray)
    # range (0, 256) gives 256 equal bins whose edges fall between the
    # integer gray levels, so level 255 is counted in the last bin.
    counts, _ = np.histogram(gray, bins=bins, range=(0, 256))
    return counts / counts.sum()


def intensity_statistics(rgb):
    """Grayscale histogram, mean gray level and mean HSV saturation of an RGB image.

    Returns a dictionary with "histogram" (normalised, HISTOGRAM_BINS values),
    "mean_gray" (0-255) and "mean_saturation" (0-255).
    """
    check_uint8(rgb)
    if rgb.ndim != 3:
        raise ValueError(f"expected an RGB image, got shape {rgb.shape}")
    gray = to_gray(rgb)
    saturation = to_hsv(rgb)[:, :, 1]
    return {
        "histogram": gray_histogram(gray),
        "mean_gray": float(gray.mean()),
        "mean_saturation": float(saturation.mean()),
    }
