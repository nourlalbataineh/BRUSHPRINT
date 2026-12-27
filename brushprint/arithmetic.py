"""Image operations with fixed rounding, so every computer gives the same pixels.

OpenCV and scikit-image compute area resizing, HSV saturation, CLAHE and LBP
in floating point, and their result depends on the processor: some processors
compute a * b + c in one step and round once (a "fused" multiply-add), others
round after the multiplication and again after the addition. When a value lies
almost exactly between two gray levels, the pixel then differs by one level.

The functions here follow the same formulas as the libraries, but they say
explicitly where a multiply-add is fused. The choices are the ones used to
compute the tables in results/, so those tables can be reproduced anywhere.
"""

import math

import cv2
import numpy as np

# OpenCV stores 255 / V multiplied by 2^12 as a whole number, which turns the
# division in the saturation formula into a multiplication.
SATURATION_SHIFT = 12
# For these two values of V the exact number ends just above .5 (8851.53 and
# 4997.51) and is rounded down, not up.
SATURATION_ROUNDED_DOWN = [118, 209]


def fused_multiply_add(a, b, c):
    """a * b + c for float32 values, rounded once."""
    # The product of two float32 numbers fits exactly in a float64, so nothing
    # is lost before the final conversion back to float32.
    return (np.float64(a) * b + c).astype(np.float32)


def fused_multiply_add_64(a, b, c):
    """a * b + c for float64 values, rounded once."""
    # There is no larger type to hold the exact product, so the rounding
    # errors of the product and of the sum are computed and added at the end.
    # 2^27 + 1 splits a number in two halves whose products are exact (Dekker).
    a_high = a * 134217729.0 - (a * 134217729.0 - a)
    b_high = b * 134217729.0 - (b * 134217729.0 - b)
    a_low = a - a_high
    b_low = b - b_high
    product = a * b
    product_error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low
    total = product + c
    c_part = total - product
    sum_error = (product - (total - c_part)) + (c - c_part)
    return total + (sum_error + product_error)


def to_uint8(values):
    """Round to the nearest gray level and clip to 0-255."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def area_weights(old_size, new_size):
    """For each new pixel, the old pixels it covers along one axis and their weights.

    Returns a list with one list of (old index, weight) pairs per new pixel.
    """
    scale = 1 / (new_size / old_size)
    weights = []
    for new_index in range(new_size):
        start = new_index * scale
        end = start + scale
        length = min(scale, old_size - start)
        last_whole = min(math.floor(end), old_size - 1)
        first_whole = min(math.ceil(start), last_whole)

        pairs = []
        # A pixel covered only in part counts in proportion to the covered part.
        if first_whole - start > 1e-3:
            pairs.append((first_whole - 1, (first_whole - start) / length))
        for old_index in range(first_whole, last_whole):
            pairs.append((old_index, 1 / length))
        if end - last_whole > 1e-3:
            pairs.append((last_whole, min(end - last_whole, 1, length) / length))
        weights.append(pairs)
    return weights


def shrink_rows(image, new_height, fused):
    """Weighted mean of the rows that each new row covers (float32)."""
    weights = area_weights(image.shape[0], new_height)
    result = np.zeros((new_height,) + image.shape[1:], np.float32)
    most_pairs = max(len(pairs) for pairs in weights)
    # Step k adds the k-th covered row of every new row at once.
    for k in range(most_pairs):
        rows = [row for row, pairs in enumerate(weights) if len(pairs) > k]
        old_rows = [weights[row][k][0] for row in rows]
        weight = np.array([weights[row][k][1] for row in rows], np.float32)
        weight = weight.reshape((-1,) + (1,) * (image.ndim - 1))
        if fused:
            result[rows] = fused_multiply_add(image[old_rows], weight, result[rows])
        else:
            result[rows] += image[old_rows] * weight
    return result


def resize_area(image, new_width, new_height):
    """Shrink a uint8 image; each new pixel is the mean of the area it covers.

    Same formula as cv2.resize with INTER_AREA for a scale that is not a whole number.
    """
    # Columns first, then rows. Swapping the axes lets one function do both.
    columns_first = image.swapaxes(0, 1).astype(np.float32)
    narrow = shrink_rows(columns_first, new_width, fused=True).swapaxes(0, 1)
    return to_uint8(shrink_rows(narrow, new_height, fused=False))


def hsv_saturation(rgb):
    """HSV saturation 255 * (max - min) / max of every pixel, 0 for black (uint8)."""
    table = np.zeros(256, int)
    table[1:] = np.rint((255 << SATURATION_SHIFT) / np.arange(1, 256))
    table[SATURATION_ROUNDED_DOWN] -= 1

    value = rgb.max(axis=2)
    difference = (value - rgb.min(axis=2)).astype(int)
    half = 1 << (SATURATION_SHIFT - 1)
    return ((difference * table[value] + half) >> SATURATION_SHIFT).astype(np.uint8)


def clahe_tile_mapping(tile, clip_limit):
    """New gray level of each of the 256 gray levels, from the clipped histogram of one tile."""
    counts = np.bincount(tile.ravel(), minlength=256)
    limit = max(int(clip_limit * tile.size / 256), 1)
    clipped = int(np.maximum(counts - limit, 0).sum())
    # The pixels above the limit are shared equally between all gray levels;
    # what is left over goes to evenly spaced levels, one pixel each.
    counts = np.minimum(counts, limit) + clipped // 256
    left_over = clipped % 256
    if left_over > 0:
        step = max(256 // left_over, 1)
        counts[np.arange(0, 256, step)[:left_over]] += 1
    scale = np.float32(255) / np.float32(tile.size)
    return to_uint8(np.cumsum(counts).astype(np.float32) * scale)


def clahe_neighbours(size, tile_size, tiles):
    """For each pixel along one axis: the tiles before and after it, and the weight of each."""
    position = fused_multiply_add(np.arange(size, dtype=np.float32), 1 / np.float32(tile_size), -0.5)
    before = np.floor(position).astype(int)
    weight_after = position - before.astype(np.float32)
    weight_before = 1 - weight_after
    # Pixels outside the first and last tile centres use the nearest tile twice.
    return np.maximum(before, 0), np.minimum(before + 1, tiles - 1), weight_before, weight_after


def clahe(gray, clip_limit, tiles):
    """CLAHE with tiles x tiles tiles; same formula as cv2.createCLAHE."""
    height, width = gray.shape
    padded = gray
    if height % tiles != 0 or width % tiles != 0:
        # OpenCV pads both sides, also one that is already a multiple of tiles.
        padded = cv2.copyMakeBorder(
            gray, 0, tiles - height % tiles, 0, tiles - width % tiles, cv2.BORDER_REFLECT_101
        )
    tile_height = padded.shape[0] // tiles
    tile_width = padded.shape[1] // tiles

    mapping = np.zeros((tiles, tiles, 256), np.float32)
    for i in range(tiles):
        for j in range(tiles):
            tile = padded[i * tile_height:(i + 1) * tile_height, j * tile_width:(j + 1) * tile_width]
            mapping[i, j] = clahe_tile_mapping(tile, clip_limit)

    # Each pixel mixes the mappings of the four nearest tiles, so no tile
    # borders are visible.
    top, bottom, weight_top, weight_bottom = clahe_neighbours(height, tile_height, tiles)
    left, right, weight_left, weight_right = clahe_neighbours(width, tile_width, tiles)
    # As columns, the row values combine with the row of column values.
    top, bottom = top[:, None], bottom[:, None]
    weight_top, weight_bottom = weight_top[:, None], weight_bottom[:, None]

    upper = fused_multiply_add(mapping[top, left, gray], weight_left, mapping[top, right, gray] * weight_right)
    lower = fused_multiply_add(mapping[bottom, left, gray], weight_left, mapping[bottom, right, gray] * weight_right)
    return to_uint8(fused_multiply_add(upper, weight_top, lower * weight_bottom))


def uniform_lbp(gray, points, radius):
    """Uniform LBP code of every pixel, without the outer ring of radius pixels.

    Same codes as skimage's local_binary_pattern with method="uniform".
    """
    image = gray.astype(float)
    height, width = image.shape
    rows, columns = np.mgrid[radius:height - radius, radius:width - radius]
    centre = image[radius:height - radius, radius:width - radius]

    at_least_as_bright = []
    for index in range(points):
        angle = 2 * math.pi * index / points
        y = rows + round(-radius * math.sin(angle), 5)
        x = columns + round(radius * math.cos(angle), 5)
        top, left = np.floor(y).astype(int), np.floor(x).astype(int)
        bottom, right = np.ceil(y).astype(int), np.ceil(x).astype(int)
        down, across = y - top, x - left
        # A neighbour between pixels is interpolated from the four around it.
        upper = fused_multiply_add_64(1 - across, image[top, left], across * image[top, right])
        lower = fused_multiply_add_64(1 - across, image[bottom, left], across * image[bottom, right])
        neighbour = fused_multiply_add_64(1 - down, upper, down * lower)
        at_least_as_bright.append(neighbour >= centre)

    signs = np.array(at_least_as_bright).astype(int)
    changes = np.abs(np.diff(signs, axis=0)).sum(axis=0)
    # Uniform patterns are coded by their number of brighter neighbours.
    return np.where(changes <= 2, signs.sum(axis=0), points + 1)
