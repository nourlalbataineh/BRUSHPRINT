"""Image preprocessing: one consistent input for every later stage.

Each painting is loaded as RGB, its border is cropped, and it is resized so its
shorter side is TARGET_SHORT_SIDE pixels. It is then converted to HSV (for
colour features) and grayscale (for texture, edges and segmentation), and
N_PATCHES square patches are placed on it for brushstroke analysis.

Images are numpy arrays in RGB order (not OpenCV's BGR), uint8, 0-255.
Patch positions are (row, column) of the top-left corner.
"""

import zlib

import cv2
import numpy as np
from PIL import Image

from brushprint.config import (
    BORDER_FRACTION,
    MAX_PATCH_DRAWS,
    MAX_PATCH_OVERLAP,
    MIN_PATCH_GRADIENT,
    N_PATCHES,
    PATCH_SIZE,
    SEED,
    TARGET_SHORT_SIDE,
)


def load_rgb(path):
    """Read an image file and return it as an RGB uint8 array (height x width x 3)."""
    # Pillow reports the colour mode of the file (L, RGBA, CMYK, P, ...), and
    # convert("RGB") turns every one of them into three 8-bit channels.
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return np.array(rgb, dtype=np.uint8)


def crop_border(image, fraction):
    """Remove the given fraction of the height and width on every side."""
    if not 0 <= fraction < 0.5:
        raise ValueError(f"border fraction must be in [0, 0.5), got {fraction}")

    height, width = image.shape[:2]
    # Whole pixels only, rounded down.
    rows = int(height * fraction)
    columns = int(width * fraction)
    return image[rows:height - rows, columns:width - columns]


def resize_short_side(image, size):
    """Resize so the shorter side is exactly size pixels, keeping the aspect ratio."""
    height, width = image.shape[:2]
    short_side = min(height, width)
    # Enlarging would invent detail that is not in the painting, and texture
    # measured on an enlarged image would not be comparable with the others.
    if short_side < size:
        raise ValueError(
            f"image is too small: shorter side {short_side} px after cropping, "
            f"at least {size} px needed"
        )

    scale = size / short_side
    if height <= width:
        new_height = size
        new_width = round(width * scale)
    else:
        new_width = size
        new_height = round(height * scale)

    # INTER_AREA averages the pixels it merges, so shrinking does not alias
    # fine brushwork into false patterns.
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def to_hsv(image):
    """Convert RGB to HSV. OpenCV ranges: H 0-179, S 0-255, V 0-255."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


def to_gray(image):
    """Convert RGB to a single-channel grayscale image."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def gradient_magnitude(gray):
    """Return the Sobel gradient magnitude of a grayscale image (float32)."""
    # float32 keeps negative derivatives, which uint8 would cut off at 0.
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gradient_x, gradient_y)


def overlap_fraction(position_a, position_b, size):
    """Return the area two square patches share, as a fraction of one patch's area."""
    row_a, column_a = position_a
    row_b, column_b = position_b
    # Along each axis the shared length is the patch size minus the offset,
    # or 0 when the patches do not meet.
    shared_rows = max(0, size - abs(row_a - row_b))
    shared_columns = max(0, size - abs(column_a - column_b))
    return (shared_rows * shared_columns) / (size * size)


def overlaps_too_much(candidate, accepted, size):
    """True if the candidate overlaps any accepted patch by more than MAX_PATCH_OVERLAP."""
    for position in accepted:
        if overlap_fraction(candidate, position, size) > MAX_PATCH_OVERLAP:
            return True
    return False


def patch_candidates(gray, image_id, n=N_PATCHES, size=PATCH_SIZE):
    """Draw random patch positions until n are accepted; return (accepted, rejected).

    Positions are drawn at random, but the generator is seeded from the image
    id, so the same painting always gets the same patches. A candidate is
    rejected if its mean gradient is below MIN_PATCH_GRADIENT (it shows no
    brushwork), or if it overlaps an accepted patch by more than
    MAX_PATCH_OVERLAP of its area (it would describe the same spot again).

    Each candidate is a dictionary: "draw" (0 for the first one drawn), "row"
    and "column" of its top-left corner, "texture" (its mean gradient) and
    "reason" ("flat" or "overlap" if it was rejected, otherwise "").
    A rejected candidate used to fill a missing place is moved to accepted
    and keeps its reason.
    """
    height, width = gray.shape
    if height < size or width < size:
        raise ValueError(f"image {width}x{height} is smaller than a {size} px patch")

    # crc32 turns the id into the same number in every run (Python's hash()
    # changes between runs); XOR with SEED ties it to the project seed.
    seed = zlib.crc32(image_id.encode("utf-8")) ^ SEED
    generator = np.random.default_rng(seed)
    gradient = gradient_magnitude(gray)

    accepted = []
    rejected = []
    positions = []
    for draw in range(MAX_PATCH_DRAWS):
        if len(accepted) == n:
            break
        # integers() excludes the upper bound, so + 1 allows a patch that
        # touches the bottom or right edge.
        row = int(generator.integers(0, height - size + 1))
        column = int(generator.integers(0, width - size + 1))
        texture = float(gradient[row:row + size, column:column + size].mean())
        candidate = {"draw": draw, "row": row, "column": column, "texture": texture, "reason": ""}
        if texture < MIN_PATCH_GRADIENT:
            candidate["reason"] = "flat"
            rejected.append(candidate)
        elif overlaps_too_much((row, column), positions, size):
            candidate["reason"] = "overlap"
            rejected.append(candidate)
        else:
            accepted.append(candidate)
            positions.append((row, column))

    # A painting with almost no texture (or none, like a flat test image)
    # still gets n patches: the most textured of the rejected candidates,
    # whatever the reason they were rejected.
    missing = n - len(accepted)
    if missing > 0:
        most_textured = sorted(
            rejected, key=lambda c: (c["texture"], c["row"], c["column"]), reverse=True
        )
        accepted.extend(most_textured[:missing])
        used = [candidate["draw"] for candidate in accepted]
        rejected = [candidate for candidate in rejected if candidate["draw"] not in used]

    return accepted, rejected


def patch_positions(gray, image_id, n=N_PATCHES, size=PATCH_SIZE):
    """Choose n square patches on textured, different parts of the image.

    Returns a list of n (row, column) top-left corners: the accepted
    candidates of patch_candidates.
    """
    accepted, _ = patch_candidates(gray, image_id, n, size)
    return [(candidate["row"], candidate["column"]) for candidate in accepted]


def extract_patches(image, positions, size=PATCH_SIZE):
    """Cut the square patches at the given (row, column) positions."""
    patches = []
    for row, column in positions:
        patches.append(image[row:row + size, column:column + size])
    return patches


def preprocess_rgb(rgb, image_id):
    """Run every preprocessing step on an image already loaded as RGB uint8.

    Returns a dictionary with the cropped and resized image as "rgb", "hsv"
    and "gray", and the "patch_positions" on it.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an RGB uint8 image, got {rgb.dtype} with shape {rgb.shape}")

    rgb = crop_border(rgb, BORDER_FRACTION)
    rgb = resize_short_side(rgb, TARGET_SHORT_SIDE)
    hsv = to_hsv(rgb)
    gray = to_gray(rgb)
    positions = patch_positions(gray, image_id)

    # Every later stage relies on these shapes, so a wrong one stops here.
    if min(rgb.shape[:2]) != TARGET_SHORT_SIDE or rgb.shape[2] != 3:
        raise ValueError(f"unexpected preprocessed shape {rgb.shape} for {image_id}")
    if len(positions) != N_PATCHES:
        raise ValueError(f"expected {N_PATCHES} patches for {image_id}, got {len(positions)}")

    return {"rgb": rgb, "hsv": hsv, "gray": gray, "patch_positions": positions}


def preprocess(path, image_id):
    """Load one painting from a file and run every preprocessing step on it."""
    return preprocess_rgb(load_rgb(path), image_id)
