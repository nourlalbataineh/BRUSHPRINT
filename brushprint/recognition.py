"""Recognition of known paintings: which exact painting does a photo show?

This is not the painter classifier. The photo is compared with every painting
of a gallery by local feature matching (brushprint/matching.py): a photo of a
flat painting is a homography of it, so the right painting gives many RANSAC
inliers and every other painting only a few chance ones. The best gallery
painting is accepted only if it has enough inliers; otherwise the photo shows
an unknown painting.

Features are (points, descriptors) as returned by matching.sift_features.
"""

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from brushprint.config import (
    MATCH_LONG_SIDE,
    MIN_GOOD_MATCHES,
    PROJECT_DIR,
    RANSAC_REPROJ_THRESHOLD,
)
from brushprint.matching import (
    load_gray_for_matching,
    ratio_test_matches,
    sift_features,
    symmetric_inliers,
)

UNKNOWN = "unknown"
GALLERY_CSV_NAME = "gallery.csv"


def image_features(path):
    """SIFT features of an image file, at the size used for matching."""
    return sift_features(load_gray_for_matching(path, MATCH_LONG_SIDE))


def save_features(path, out_path):
    """Compute the features of one image and save them as an .npz file."""
    points, descriptors = image_features(path)
    # OpenCV's SIFT descriptors are whole numbers from 0 to 255 stored as
    # float32, so uint8 keeps them exactly in a quarter of the space.
    np.savez(out_path, points=points, descriptors=descriptors.astype(np.uint8))


def build_gallery(entries, out_dir, n_jobs=-1):
    """Compute and save the features of every known painting.

    entries is a table with the columns painting_id, class and file (relative
    to the project folder). Writes one <painting_id>.npz per painting and
    gallery.csv, which lists them.
    n_jobs is the number of parallel processes (-1: one per processor core).
    """
    if entries["painting_id"].duplicated().any():
        raise ValueError("two gallery paintings have the same painting_id")

    out_dir.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=n_jobs)(
        delayed(save_features)(PROJECT_DIR / file, out_dir / f"{painting_id}.npz")
        for painting_id, file in zip(entries["painting_id"], entries["file"])
    )
    entries[["painting_id", "class", "file"]].to_csv(out_dir / GALLERY_CSV_NAME, index=False)


def load_gallery(out_dir):
    """Load a saved gallery: {painting_id: (points, descriptors)}."""
    table_path = out_dir / GALLERY_CSV_NAME
    if not table_path.exists():
        raise FileNotFoundError(f"{table_path} not found: run scripts/build_gallery.py first")

    gallery = {}
    for painting_id in pd.read_csv(table_path)["painting_id"]:
        with np.load(out_dir / f"{painting_id}.npz") as saved:
            # The matcher needs float32 descriptors.
            gallery[painting_id] = (saved["points"], saved["descriptors"].astype(np.float32))
    return gallery


def rank_scores(scores, top):
    """The top (painting_id, inliers) pairs, most inliers first."""
    # Equal scores are ordered by id, so the result never depends on the
    # order of the gallery.
    return sorted(scores, key=lambda score: (-score[1], score[0]))[:top]


def best_matches(query_features, gallery, top=5):
    """The top gallery paintings as (painting_id, inliers), most inliers first."""
    scores = []
    for painting_id, features in gallery.items():
        _, inliers = symmetric_inliers(query_features, features)
        scores.append((painting_id, inliers))
    return rank_scores(scores, top)


def decide(matches, min_inliers):
    """The painting id of the best match, or UNKNOWN if it has too few inliers."""
    best_id, best_inliers = matches[0]
    if best_inliers < min_inliers:
        return UNKNOWN
    return best_id


def recognise(query_features, gallery, min_inliers):
    """Return (painting_id or UNKNOWN, inliers of the best gallery painting)."""
    matches = best_matches(query_features, gallery, top=1)
    return decide(matches, min_inliers), matches[0][1]


def inlier_points(features_a, features_b):
    """The matched points that agree with one homography: (points in A, points in B).

    The same steps as matching.count_inliers, but it returns the points
    themselves, so that they can be drawn.
    """
    points_a, descriptors_a = features_a
    points_b, descriptors_b = features_b
    good = ratio_test_matches(descriptors_a, descriptors_b)
    nothing = np.zeros((0, 2), dtype=np.float32)
    if len(good) < MIN_GOOD_MATCHES:
        return nothing, nothing

    source = np.array([points_a[index_a] for index_a, _ in good], dtype=np.float32)
    target = np.array([points_b[index_b] for _, index_b in good], dtype=np.float32)
    _, mask = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_REPROJ_THRESHOLD)
    if mask is None:
        return nothing, nothing
    is_inlier = mask.ravel() == 1
    return source[is_inlier], target[is_inlier]


def symmetric_inlier_points(features_a, features_b):
    """inlier_points in the direction with more inliers, as in symmetric_inliers."""
    forward_a, forward_b = inlier_points(features_a, features_b)
    backward_b, backward_a = inlier_points(features_b, features_a)
    if len(backward_a) > len(forward_a):
        return backward_a, backward_b
    return forward_a, forward_b


def load_matching_rgb(path):
    """Read an image in RGB at the size used for matching, so keypoints fit on it."""
    gray = load_gray_for_matching(path, MATCH_LONG_SIDE)
    height, width = gray.shape
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def pad_to_height(image, height):
    """Add white rows at the bottom, so two images side by side end at the same height."""
    missing = height - image.shape[0]
    return cv2.copyMakeBorder(image, 0, missing, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def match_picture(path_a, path_b, line_colour, line_width=1, max_lines=None):
    """Two images side by side (RGB), with a line for every inlier match.

    With max_lines, only that many matches are drawn, evenly taken from all of
    them: hundreds of lines would hide the paintings.
    """
    points_a, points_b = symmetric_inlier_points(image_features(path_a), image_features(path_b))
    if max_lines is not None and len(points_a) > max_lines:
        drawn = np.linspace(0, len(points_a) - 1, max_lines).astype(int)
        points_a, points_b = points_a[drawn], points_b[drawn]
    keypoints_a = [cv2.KeyPoint(float(x), float(y), 1) for x, y in points_a]
    keypoints_b = [cv2.KeyPoint(float(x), float(y), 1) for x, y in points_b]
    matches = [cv2.DMatch(index, index, 0) for index in range(len(points_a))]
    image_a = load_matching_rgb(path_a)
    image_b = load_matching_rgb(path_b)
    height = max(image_a.shape[0], image_b.shape[0])
    # drawMatches only returns an array; it is shown or saved with matplotlib.
    return cv2.drawMatches(
        pad_to_height(image_a, height), keypoints_a, pad_to_height(image_b, height), keypoints_b,
        matches, None, matchColor=line_colour, matchesThickness=line_width,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
