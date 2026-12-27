"""The pipeline step by step, for the web console.

The web console runs this package in the browser. Every step below calls the
same functions as the scripts and returns one dictionary:
- "step": its number, 0 to 8, and "name";
- "images": {name: JPEG or PNG bytes}, the real output of the step for this
  photo, encoded with matplotlib and at most DISPLAY_SIDE pixels;
- "data": the numbers shown on the screen (plain Python values only);
- "seconds": how long the step took.

Two parts can run at the same time, because neither needs the other:
painter_steps (steps 0-5 and 7) and the search in the gallery (step 6).
analyse runs both, one after the other, and adds the result (step 8).

The classifier is stored as plain arrays (scripts/export_web_model.py), and
svm_predict repeats with numpy what scikit-learn's SVC computes from them.
"""

import io
import time
from pathlib import PurePath

import cv2
import matplotlib

# The Agg backend draws without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from brushprint.config import (
    BORDER_FRACTION,
    MATCH_LONG_SIDE,
    MAX_PATCH_OVERLAP,
    MIN_PATCH_GRADIENT,
    MIN_RECOGNITION_INLIERS,
    PATCH_SIZE,
    TARGET_SHORT_SIDE,
)
from brushprint.features import (
    FEATURE_GROUPS,
    feature_group,
    orientation_histogram,
    painting_features,
)
from brushprint.filtering import equalize_clahe, gaussian_filter, gray_histogram
from brushprint.matching import resize_for_matching, sift_features
from brushprint.preprocessing import crop_border, load_rgb, patch_candidates, preprocess_rgb
from brushprint.recognition import (
    UNKNOWN,
    best_matches,
    decide,
    rank_scores,
    symmetric_inlier_points,
)
from brushprint.segmentation import canny_thresholds, segment_patches

STEP_NAMES = [
    "Intake", "Preprocessing", "Patches", "Filtering", "Segmentation",
    "Features", "Recognition", "Classification", "Result",
]
DISPLAY_SIDE = 720      # pixels; long side of the largest image shown
JPEG_QUALITY = 88
HISTOGRAM_BARS = 64     # 4 gray levels per bar
MAX_MATCH_LINES = 40    # more lines would hide the paintings
TOP_CANDIDATES = 5
GALLERY_BATCH = 15      # paintings compared between two progress messages

# Grayscale images are shown from dark brown to cream instead of black to white.
AMBER = LinearSegmentedColormap.from_list("amber", ["#0F0B08", "#6E4F26", "#C79A55", "#F3E3C0"])
EDGE_COLOUR = (240, 201, 130)  # RGB

# =============================================================================
# IMAGES FOR THE SCREEN
# =============================================================================


def shrink_to(image, long_side):
    """Shrink an image so its long side is at most long_side; never enlarge it."""
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale >= 1:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def encode_jpeg(image, colours=AMBER, highest=255):
    """An RGB or grayscale image as JPEG bytes, encoded with matplotlib.

    colours and highest are the colour map of a grayscale image and the value
    shown with its last colour.
    """
    buffer = io.BytesIO()
    plt.imsave(
        buffer, shrink_to(image, DISPLAY_SIDE), cmap=colours, vmin=0, vmax=highest,
        format="jpg", pil_kwargs={"quality": JPEG_QUALITY},
    )
    return buffer.getvalue()


def encode_edges(edges):
    """An edge map as PNG bytes: light lines on a transparent background."""
    picture = np.zeros((*edges.shape, 4), dtype=np.uint8)
    picture[edges > 0] = (*EDGE_COLOUR, 255)
    buffer = io.BytesIO()
    plt.imsave(buffer, picture, format="png")
    return buffer.getvalue()


def make_step(number, images, data, start):
    """The dictionary of one step; start is the time.time() at which it began."""
    return {
        "step": number, "name": STEP_NAMES[number], "images": images, "data": data,
        "seconds": time.time() - start,
    }


# =============================================================================
# CLASSIFIER: the RBF SVM in numpy
# =============================================================================


def load_web_model(path):
    """The arrays of the trained SVM, {name: array}; path is a file name or an open file."""
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def pairwise_decisions(model, row):
    """Decision value of each pair of classes (i, j) for one feature row: positive votes for i."""
    scaled = (row - model["mean"]) / model["scale"]
    # RBF kernel: 1 for a support vector equal to the painting, near 0 for a
    # distant one.
    distances = ((model["support_vectors"] - scaled) ** 2).sum(axis=1)
    kernel = np.exp(-float(model["gamma"]) * distances)

    # The support vectors are stored class by class; ends[k] is where the
    # vectors of class k stop.
    ends = np.cumsum(model["n_support"])
    starts = ends - model["n_support"]
    coefficients = model["dual_coef"]
    n_classes = len(model["classes"])
    decisions = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            of_i = slice(starts[i], ends[i])
            of_j = slice(starts[j], ends[j])
            # Each vector has one coefficient per other class: row j - 1 of a
            # class i vector and row i of a class j vector belong to this pair.
            value = coefficients[j - 1, of_i] @ kernel[of_i]
            value += coefficients[i, of_j] @ kernel[of_j]
            decisions.append(float(value + model["intercept"][len(decisions)]))
    return decisions


def couple_probabilities(pairwise):
    """One probability per class from the probabilities of every pair of classes.

    pairwise[i, j] is the probability of class i when only i and j are
    possible. The result p is the one that agrees best with all pairs (method
    2 of Wu, Lin and Weng, 2004), found with the iteration LIBSVM uses, so the
    values are the same as scikit-learn's.
    """
    n = len(pairwise)
    q = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                q[i, i] += pairwise[j, i] ** 2
                q[i, j] = -pairwise[j, i] * pairwise[i, j]

    p = np.full(n, 1 / n)
    for _ in range(100):
        qp = q @ p
        total = p @ qp
        # At the solution every value of q @ p is the same.
        if np.abs(qp - total).max() < 0.005 / n:
            break
        for i in range(n):
            change = (total - qp[i]) / q[i, i]
            p[i] += change
            total = (total + change * (change * q[i, i] + 2 * qp[i])) / (1 + change) ** 2
            qp = (qp + change * q[i]) / (1 + change)
            p = p / (1 + change)
    return p


def svm_predict(model, features):
    """Classify one painting; features is {feature name: value}.

    Returns "label" (the class with the most votes over the pairs, as SVC's
    predict), "decisions" (the value of each pair) and "probabilities"
    ({class: probability}, as SVC's predict_proba). The most probable class
    can differ from the label, because the probabilities are fitted separately.
    """
    row = np.array([features[name] for name in model["feature_names"]], dtype=float)
    decisions = pairwise_decisions(model, row)
    classes = [str(name) for name in model["classes"]]

    votes = np.zeros(len(classes), dtype=int)
    pairwise = np.zeros((len(classes), len(classes)))
    pair = 0
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            votes[i if decisions[pair] > 0 else j] += 1
            # Platt's sigmoid turns the decision value into a probability; it
            # is kept away from exactly 0 and 1.
            sigmoid = 1 / (1 + np.exp(decisions[pair] * model["prob_a"][pair] + model["prob_b"][pair]))
            pairwise[i, j] = np.clip(sigmoid, 1e-7, 1 - 1e-7)
            pairwise[j, i] = 1 - pairwise[i, j]
            pair += 1

    probabilities = couple_probabilities(pairwise)
    return {
        # argmax returns the first class when votes are equal, as LIBSVM does.
        "label": classes[int(np.argmax(votes))],
        "decisions": decisions,
        "probabilities": {name: float(p) for name, p in zip(classes, probabilities)},
    }


# =============================================================================
# GALLERY: the SIFT features of the known paintings in one block of bytes
# =============================================================================


def pack_features(points, descriptors):
    """The features of one painting as bytes: all points (float32), then all descriptors (uint8)."""
    return points.astype("<f4").tobytes() + descriptors.astype(np.uint8).tobytes()


def unpack_features(data, offset, n_points):
    """Read back (points, descriptors) written by pack_features at an offset."""
    points = np.frombuffer(data, dtype="<f4", count=2 * n_points, offset=offset)
    descriptors = np.frombuffer(data, dtype=np.uint8, count=128 * n_points, offset=offset + 8 * n_points)
    return points.reshape(n_points, 2).copy(), descriptors.reshape(n_points, 128).copy()


# =============================================================================
# STEP 6: RECOGNITION
# =============================================================================


def decode_for_matching(data):
    """The photo as SIFT needs it, grayscale, and in colour at the same size.

    Reads the file as matching.load_gray_for_matching does, but from memory.
    """
    buffer = np.frombuffer(data, dtype=np.uint8)
    gray = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("this file cannot be read as an image")
    gray = resize_for_matching(gray, MATCH_LONG_SIDE)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    bgr = cv2.resize(bgr, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
    return gray, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def photo_features(data):
    """SIFT features of the photo, from the bytes of its file."""
    gray, _ = decode_for_matching(data)
    return sift_features(gray)


def match_batches(query, gallery):
    """Compare the photo with the gallery, GALLERY_BATCH paintings at a time.

    query is photo_features, gallery {painting_id: (points, descriptors)} with
    uint8 descriptors. Yields one list of (painting_id, inliers) per batch, so
    the screen can show the search while it runs.
    """
    ids = list(gallery)
    for start in range(0, len(ids), GALLERY_BATCH):
        batch = {}
        for painting_id in ids[start:start + GALLERY_BATCH]:
            points, descriptors = gallery[painting_id]
            # The matcher needs float32, four times the memory of uint8, so
            # only one batch is converted at a time.
            batch[painting_id] = (points, descriptors.astype(np.float32))
        yield best_matches(query, batch, top=len(batch))


def finish_search(query, gallery, scores):
    """The best candidates of a searched gallery, with the matching points of the first one.

    The gallery can be split between several workers; each one returns this for
    its own part, and recognition_step puts the parts together.
    """
    candidates = rank_scores(scores, TOP_CANDIDATES)
    points, descriptors = gallery[candidates[0][0]]
    in_photo, in_painting = symmetric_inlier_points(query, (points, descriptors.astype(np.float32)))
    if len(in_photo) > MAX_MATCH_LINES:
        shown = np.linspace(0, len(in_photo) - 1, MAX_MATCH_LINES).astype(int)
        in_photo, in_painting = in_photo[shown], in_painting[shown]
    pairs = np.hstack([in_photo, in_painting]).tolist()
    return {"candidates": [list(score) for score in candidates], "pairs": pairs}


def recognition_step(data, parts, start):
    """Step 6 from the photo's file and the finish_search result of every part of the gallery."""
    _, photo = decode_for_matching(data)
    scores = [tuple(score) for part in parts for score in part["candidates"]]
    candidates = rank_scores(scores, TOP_CANDIDATES)
    best_id = candidates[0][0]
    pairs = next(part["pairs"] for part in parts if part["candidates"][0][0] == best_id)
    decision = decide(candidates, MIN_RECOGNITION_INLIERS)
    return make_step(6, {"photo": encode_jpeg(photo)}, {
        "candidates": [{"painting_id": name, "inliers": inliers} for name, inliers in candidates],
        "threshold": MIN_RECOGNITION_INLIERS,
        "recognised": decision != UNKNOWN,
        # Matching points as x, y in the photo and x, y in the painting, in
        # pixels of images whose long side is MATCH_LONG_SIDE.
        "pairs": pairs,
        "photo_size": [photo.shape[1], photo.shape[0]],
    }, start)


# =============================================================================
# STEPS 0-5 AND 7: THE PAINTER
# =============================================================================


def intake_step(data, file_name, rgb, decoder):
    """Step 0: the file, its size, and whether the painter can be analysed."""
    start = time.time()
    with Image.open(io.BytesIO(data)) as image:
        file_format, mode = image.format, image.mode
    height, width = rgb.shape[:2]
    short_side = min(crop_border(rgb, BORDER_FRACTION).shape[:2])
    return make_step(0, {"photo": encode_jpeg(rgb)}, {
        "file_name": file_name, "bytes": len(data), "format": file_format, "mode": mode,
        "decoder": decoder, "width": width, "height": height, "short_side": min(width, height),
        "short_side_after_crop": short_side, "short_side_needed": TARGET_SHORT_SIDE,
        # Preprocessing never enlarges, so a small photo has no features.
        "painter_possible": short_side >= TARGET_SHORT_SIDE,
    }, start)


def preprocessing_step(rgb, result, start):
    """Step 1: the crop, the resized image and its hue, saturation, value and gray channels."""
    cropped = crop_border(rgb, BORDER_FRACTION)
    hue, saturation, value = cv2.split(result["hsv"])
    height, width = result["gray"].shape
    return make_step(1, {
        "cropped": encode_jpeg(cropped),
        "resized": encode_jpeg(result["rgb"]),
        # Hue is an angle (0-179 in OpenCV), so it is shown as a colour wheel.
        "hue": encode_jpeg(hue, colours="hsv", highest=179),
        "saturation": encode_jpeg(saturation),
        "value": encode_jpeg(value),
        "gray": encode_jpeg(result["gray"]),
    }, {
        "border_percent": 100 * BORDER_FRACTION,
        "before": [rgb.shape[1], rgb.shape[0]],
        "cropped": [cropped.shape[1], cropped.shape[0]],
        "resized": [width, height],
    }, start)


def patches_step(gray, image_id):
    """Step 2: every candidate patch in the order drawn, and why some were rejected."""
    start = time.time()
    accepted, rejected = patch_candidates(gray, image_id)
    height, width = gray.shape
    return make_step(2, {"gray": encode_jpeg(gray)}, {
        "size": [width, height], "patch_size": PATCH_SIZE,
        "min_gradient": MIN_PATCH_GRADIENT, "max_overlap": MAX_PATCH_OVERLAP,
        "accepted": accepted, "rejected": rejected,
    }, start)


def clahe_step(gray):
    """Step 3: the gray image after CLAHE, and its histogram before and after."""
    start = time.time()
    equalized = equalize_clahe(gray)
    return make_step(3, {"gray": encode_jpeg(gray), "clahe": encode_jpeg(equalized)}, {
        "before": gray_histogram(gray, HISTOGRAM_BARS).tolist(),
        "after": gray_histogram(equalized, HISTOGRAM_BARS).tolist(),
        "std_before": float(gray.std()), "std_after": float(equalized.std()),
    }, start)


def stroke_ellipses(contours):
    """[centre x, centre y, semi-axis, semi-axis, angle] of the ellipse fitted to each stroke."""
    ellipses = []
    for contour in contours:
        (x, y), (first_axis, second_axis), angle = cv2.fitEllipse(contour)
        values = [x, y, first_axis / 2, second_axis / 2, angle]
        if np.all(np.isfinite(values)):
            ellipses.append([round(value, 1) for value in values])
    return ellipses


def median_or_none(values):
    """The median, or None when there are no values."""
    return float(np.median(values)) if len(values) > 0 else None


def segmentation_step(gray, positions):
    """Step 4: edges, strokes and their ellipses in every patch, and the pooled directions."""
    start = time.time()
    images = {}
    patches = []
    orientations = []
    for number, result in enumerate(segment_patches(gray, positions)):
        # The thresholds segment_strokes used: they are set on the smoothed patch.
        low, high = canny_thresholds(gaussian_filter(result["patch"]))
        strokes = result["properties"]
        orientations.extend(strokes["orientation"])
        images[f"patch_{number:02d}"] = encode_jpeg(result["patch"])
        images[f"edges_{number:02d}"] = encode_edges(result["edges"])
        images[f"closed_{number:02d}"] = encode_edges(result["closed"])
        patches.append({
            "low": low, "high": high,
            "edge_pixels": int(np.count_nonzero(result["edges"])),
            "strokes": len(strokes),
            "length_median": median_or_none(strokes["length"]),
            "elongation_median": median_or_none(strokes["elongation"]),
            "ellipses": stroke_ellipses(result["contours"]),
        })
    return make_step(4, images, {
        "patches": patches,
        "directions": orientation_histogram(orientations).tolist(),
    }, start)


def features_step(row, start):
    """Step 5: all the features of the painting, with the group each belongs to."""
    groups = list(FEATURE_GROUPS)
    values = []
    for name, value in row.items():
        values.append({"name": name, "value": value, "group": groups.index(feature_group(name))})
    return make_step(5, {}, {"groups": groups, "features": values}, start)


def classification_step(model, row, card):
    """Step 7: the painter, the probabilities, and how good the model is for that painter."""
    start = time.time()
    prediction = svm_predict(model, row)
    probabilities = prediction["probabilities"]
    label = prediction["label"]
    return make_step(7, {}, {
        **prediction,
        # The label comes from the votes, not from the probabilities. When the
        # two disagree the painting is close to a boundary.
        "low_confidence": max(probabilities, key=probabilities.get) != label,
        "precision": card["per_class"][label]["precision"],
        "recall": card["per_class"][label]["recall"],
    }, start)


def painter_steps(data, file_name, model, card, rgb=None):
    """Yield steps 0 to 5 and 7 as soon as each is ready; only step 0 if the photo is too small.

    data is the content of the file. rgb is the decoded image when the caller
    has already decoded it (the browser does, with the same JPEG library as
    this project's computers); otherwise Pillow decodes it.
    """
    # Pillow always reads the file once: it stops at a damaged one.
    pillow_rgb = load_rgb(io.BytesIO(data))
    decoder = "Pillow" if rgb is None else "libjpeg-turbo"
    rgb = pillow_rgb if rgb is None else rgb
    if rgb.shape != pillow_rgb.shape:
        raise ValueError(f"the decoded image is {rgb.shape}, but the file says {pillow_rgb.shape}")

    intake = intake_step(data, file_name, rgb, decoder)
    yield intake
    if not intake["data"]["painter_possible"]:
        return

    # As in identify.py: the file name without its extension seeds the patches.
    image_id = PurePath(file_name).stem
    start = time.time()
    result = preprocess_rgb(rgb, image_id)
    yield preprocessing_step(rgb, result, start)
    yield patches_step(result["gray"], image_id)
    yield clahe_step(result["gray"])
    yield segmentation_step(result["gray"], result["patch_positions"])
    start = time.time()
    row, _ = painting_features(result["hsv"], result["gray"], result["patch_positions"])
    yield features_step(row, start)
    yield classification_step(model, row, card)


# =============================================================================
# EVERYTHING
# =============================================================================


def result_step(steps):
    """Step 8: the answer, from the steps that ran ({step number: step})."""
    start = time.time()
    recognition = steps[6]["data"]
    best = recognition["candidates"][0]
    data = {
        "painting_id": best["painting_id"] if recognition["recognised"] else UNKNOWN,
        "inliers": best["inliers"],
        "painter": None,
        "low_confidence": False,
    }
    if 7 in steps:
        data["painter"] = steps[7]["data"]["label"]
        data["low_confidence"] = steps[7]["data"]["low_confidence"]
    return make_step(8, {}, data, start)


def analyse(data, file_name, gallery, model, card, rgb=None):
    """Run every step on one photo and return them in order, 0 to 8.

    Steps 1-5 and 7 are missing when the photo is too small for the painter.
    """
    steps = {step["step"]: step for step in painter_steps(data, file_name, model, card, rgb)}
    start = time.time()
    query = photo_features(data)
    scores = [score for batch in match_batches(query, gallery) for score in batch]
    steps[6] = recognition_step(data, [finish_search(query, gallery, scores)], start)
    steps[8] = result_step(steps)
    return [steps[number] for number in sorted(steps)]
