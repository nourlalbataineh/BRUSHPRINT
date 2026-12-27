"""Local feature matching: decides whether two images show the same painting.

Each image is reduced to SIFT keypoints. Two images are compared by matching
their descriptors and counting how many matches agree with one homography
(the RANSAC inliers). The same painting, cropped, resized or re-scanned, gives
many inliers; two different paintings give only a few chance agreements.
"""

import cv2
import numpy as np

from brushprint.config import (
    MIN_GOOD_MATCHES,
    RANSAC_REPROJ_THRESHOLD,
    RATIO_TEST,
    SIFT_FEATURES,
)

# SIFT descriptors have 128 values. Used to build an empty result for an image
# with no keypoints, so callers never have to handle None.
SIFT_DESCRIPTOR_SIZE = 128


def load_gray_for_matching(path, long_side):
    """Read an image as grayscale and resize it so its long side is long_side."""
    # IMREAD_GRAYSCALE also converts colour, RGBA and CMYK files, so every
    # image reaches SIFT in the same form.
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot read image: {path}")
    return resize_for_matching(gray, long_side)


def resize_for_matching(gray, long_side):
    """Resize a grayscale image so its long side is long_side."""
    height, width = gray.shape
    scale = long_side / max(height, width)
    # round() and max(1, ...) keep the short side a valid size; the long side
    # comes out exactly long_side because scale was computed from it.
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    # INTER_AREA averages the pixels it merges, so shrinking does not alias
    # fine brushwork into false keypoints.
    return cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_AREA)


def sift_features(gray):
    """Return SIFT keypoint coordinates (N x 2, float32) and descriptors (N x 128)."""
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    # A flat image has no keypoints. Depending on the OpenCV version the
    # descriptors are then None or an empty array, so the count is checked.
    if len(keypoints) == 0:
        points = np.zeros((0, 2), dtype=np.float32)
        descriptors = np.zeros((0, SIFT_DESCRIPTOR_SIZE), dtype=np.float32)
        return points, descriptors

    # Plain arrays instead of cv2.KeyPoint objects: they are all the
    # homography needs, and they are cheap to keep in memory for every image.
    points = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    return points, descriptors


def ratio_test_matches(descriptors_a, descriptors_b):
    """Return one-to-one (index_a, index_b) pairs that pass Lowe's ratio test."""
    # k = 2 needs at least two candidates on each side.
    if len(descriptors_a) < 2 or len(descriptors_b) < 2:
        return []

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    candidate_lists = matcher.knnMatch(descriptors_a, descriptors_b, k=2)

    # For each keypoint of B, the closest match that passed the ratio test.
    best_match_for_b = {}
    for candidates in candidate_lists:
        if len(candidates) < 2:
            continue
        best, second = candidates
        # A match is kept only if it is clearly closer than the next best one;
        # repeated textures (sky, canvas weave) give two similar distances.
        if best.distance >= RATIO_TEST * second.distance:
            continue
        # Each keypoint of B may be used only once. Without this, many
        # keypoints of A can all land on the same few keypoints of B, and
        # RANSAC fits a homography that squashes A onto those points: every
        # such match counts as an inlier although the paintings differ.
        current = best_match_for_b.get(best.trainIdx)
        if current is None or best.distance < current.distance:
            best_match_for_b[best.trainIdx] = best

    good = []
    for match in best_match_for_b.values():
        good.append((match.queryIdx, match.trainIdx))
    return good


def count_inliers(points_a, descriptors_a, points_b, descriptors_b):
    """Match two images and return (good_matches, inliers).

    inliers is the number of good matches that agree with one homography.
    It is 0 when there are fewer than MIN_GOOD_MATCHES good matches.
    """
    good = ratio_test_matches(descriptors_a, descriptors_b)
    if len(good) < MIN_GOOD_MATCHES:
        return len(good), 0

    source = np.array([points_a[index_a] for index_a, _ in good], dtype=np.float32)
    target = np.array([points_b[index_b] for _, index_b in good], dtype=np.float32)
    _, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_REPROJ_THRESHOLD)

    # findHomography returns no mask when it cannot fit any homography.
    if inlier_mask is None:
        return len(good), 0
    return len(good), int(inlier_mask.sum())


def symmetric_inliers(features_a, features_b):
    """Match in both directions and return the (good_matches, inliers) with more inliers.

    features_a and features_b are (points, descriptors) from sift_features.
    Matching A to B and B to A can give different counts, so the larger one
    is used: the score then does not depend on the order of the two images.
    """
    forward_good, forward_inliers = count_inliers(*features_a, *features_b)
    backward_good, backward_inliers = count_inliers(*features_b, *features_a)
    if backward_inliers > forward_inliers:
        return backward_good, backward_inliers
    return forward_good, forward_inliers
