"""Search the gallery of known paintings from memory, for the web console.

The matching itself is in brushprint/recognition.py. The functions here store
the gallery as plain bytes and split the search into parts, so that several
workers of the browser can each search their own share of the paintings.
This module is separate from brushprint/web.py because a search worker needs
only OpenCV, not the feature extraction and drawing libraries.
"""

import cv2
import numpy as np

from brushprint.config import MATCH_LONG_SIDE
from brushprint.matching import resize_for_matching, sift_features
from brushprint.recognition import best_matches, rank_scores, symmetric_inlier_points

MAX_MATCH_LINES = 40    # more lines would hide the paintings
TOP_CANDIDATES = 5
GALLERY_BATCH = 15      # paintings compared between two progress messages


def pack_features(points, descriptors):
    """The features of one painting as bytes: all points (float32), then all descriptors (uint8)."""
    return points.astype("<f4").tobytes() + descriptors.astype(np.uint8).tobytes()


def unpack_features(data, offset, n_points):
    """Read back (points, descriptors) written by pack_features at an offset."""
    points = np.frombuffer(data, dtype="<f4", count=2 * n_points, offset=offset)
    descriptors = np.frombuffer(data, dtype=np.uint8, count=128 * n_points, offset=offset + 8 * n_points)
    return points.reshape(n_points, 2).copy(), descriptors.reshape(n_points, 128).copy()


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
