"""Find out how strong a distortion must be before recognition fails.

Run from the project folder with:
    .venv/bin/python scripts/stress_recognition.py

Photos of N_PER_CLASS test paintings per class are simulated again as in
scripts/make_queries.py, but with one distortion pushed to the levels of
STRESS_LEVELS while all the others stay at their mildest value. Photos of as
many paintings that are not in the gallery are made at the hardest level of
each distortion. Nothing is chosen from the results. It writes:
    output/stress/                         the photos (not committed)
    results/recognition_stress_photos.csv  the best gallery painting of each photo
    results/recognition_stress.csv         the rates at each level
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    CLASS_NAMES,
    GALLERY_DIR,
    MIN_RECOGNITION_INLIERS,
    OUTPUT_DIR,
    PROJECT_DIR,
    QUERY_JPEG_QUALITY,
    QUERY_LONG_SIDE,
    RESULTS_DIR,
    SEED,
)
from brushprint.matching import symmetric_inliers  # noqa: E402
from brushprint.preprocessing import load_rgb  # noqa: E402
from brushprint.recognition import best_matches, image_features, load_gallery  # noqa: E402
from scripts.evaluate_recognition import outcome  # noqa: E402
from scripts.make_queries import (  # noqa: E402
    OTHER_CLASS,
    QUERIES_CSV,
    draw_parameters,
    query_generator,
    simulate_photo,
)

STRESS_DIR = OUTPUT_DIR / "stress"
PHOTOS_CSV = RESULTS_DIR / "recognition_stress_photos.csv"
SUMMARY_CSV = RESULTS_DIR / "recognition_stress.csv"

N_PER_CLASS = 10
UNKNOWN_CLASSES = ["van_gogh", "monet", OTHER_CLASS]

# Levels of each distortion, from the mildest to the hardest.
STRESS_LEVELS = {
    "keep_area": [0.50, 0.30, 0.20, 0.10],  # part of the painting's area in the photo
    "long_side": [320, 240, 160],           # pixels, of the whole photo
    "corner_shift": [0.20, 0.30, 0.40],     # every corner moves by this part of the side
    "blur_sigma": [3, 5, 8],                # pixels
    "jpeg_quality": [20, 10, 5],
}

MILDEST = {
    "keep_area": 1.0,
    "rotation": 0.0,
    "long_side": QUERY_LONG_SIDE[1],
    "brightness": 1.0,
    "contrast": 1.0,
    "blur_sigma": 0.0,
    "noise_sigma": 0.0,
    "jpeg_quality": QUERY_JPEG_QUALITY[1],
}


# =============================================================================
# MAKING THE PHOTOS
# =============================================================================

def corner_directions(generator):
    """A random direction (-1 or 1) in x and y for each of the four corners.

    Large shifts in some directions fold the painting over itself, which no
    camera can see. Those directions are drawn again. They are checked at the
    hardest level, so one painting has the same directions at every level.
    """
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    hardest = STRESS_LEVELS["corner_shift"][-1]
    while True:
        directions = generator.choice([-1, 1], size=(4, 2))
        corners = square + hardest * directions
        if cv2.isContourConvex(corners.astype(np.float32)):
            return directions


def stress_parameters(query_id, distortion, level):
    """Transform parameters with one distortion at the given level, the others mildest."""
    generator = query_generator(query_id)
    # The crop position and the background colour stay as drawn. They depend
    # only on the query id, so the levels of one painting differ in nothing
    # but the level.
    parameters = draw_parameters(generator)
    parameters.update(MILDEST)
    directions = corner_directions(generator)
    shift = level if distortion == "corner_shift" else 0.0
    for corner in range(4):
        parameters[f"corner{corner}_x"] = shift * directions[corner, 0]
        parameters[f"corner{corner}_y"] = shift * directions[corner, 1]
    if distortion != "corner_shift":
        parameters[distortion] = level
    return parameters


def photo_path(query_id, distortion, level):
    """The file of one stress photo."""
    # :g writes 320.0 as 320 (the level column of a table holds decimals).
    return STRESS_DIR / f"{query_id}_{distortion}_{level:g}.jpg"


def make_photo(query_id, file, distortion, level):
    """Simulate and save one photo; return its path."""
    parameters = stress_parameters(query_id, distortion, level)
    photo = simulate_photo(load_rgb(PROJECT_DIR / file), parameters, query_generator(query_id))
    path = photo_path(query_id, distortion, level)
    cv2.imwrite(
        str(path), cv2.cvtColor(photo, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, int(parameters["jpeg_quality"])],
    )
    return path


def choose_paintings():
    """N_PER_CLASS known and unknown test queries of each class."""
    queries = pd.read_csv(QUERIES_CSV)
    queries = queries[queries["split"] == "test"]
    chosen = []
    for known, class_names in [(True, CLASS_NAMES), (False, UNKNOWN_CLASSES)]:
        for class_name in class_names:
            members = queries[(queries["known"] == known) & (queries["class"] == class_name)]
            chosen.append(members.sample(N_PER_CLASS, random_state=SEED))
    return pd.concat(chosen)[["query_id", "source_id", "class", "file", "known"]]


def photo_table(paintings):
    """One row per photo: known paintings at every level, unknown ones at the hardest."""
    rows = []
    for distortion, levels in STRESS_LEVELS.items():
        for level in levels:
            for _, painting in paintings.iterrows():
                if painting["known"] or level == levels[-1]:
                    rows.append({"distortion": distortion, "level": level, **painting})
    return pd.DataFrame(rows)


# =============================================================================
# MEASURING RECOGNITION
# =============================================================================

def stress_photo(row):
    """Make one photo and match it with the gallery."""
    # The photos already run in parallel, one per core, so OpenCV must not
    # start its own threads on top.
    cv2.setNumThreads(1)
    features = image_features(make_photo(row["query_id"], row["file"], row["distortion"], row["level"]))
    gallery = load_gallery(GALLERY_DIR)
    best_id, best_inliers = best_matches(features, gallery, top=1)[0]
    result = {"best_id": best_id, "best_inliers": best_inliers}
    # The right painting may not be the best match, so it is measured on its own.
    if row["known"]:
        _, result["right_inliers"] = symmetric_inliers(features, gallery[row["source_id"]])
    return result


def run_photos(photos, n_jobs=-1):
    """Add the match and the outcome of every photo to the table."""
    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    matches = Parallel(n_jobs=n_jobs)(delayed(stress_photo)(row) for _, row in photos.iterrows())
    results = pd.concat([photos.reset_index(drop=True), pd.DataFrame(matches)], axis=1)
    # Int64 keeps whole numbers although unknown paintings have no value here.
    results["right_inliers"] = results["right_inliers"].astype("Int64")
    results["outcome"] = [outcome(row, MIN_RECOGNITION_INLIERS) for _, row in results.iterrows()]
    return results.drop(columns="file")


def summarise(results):
    """The rates at each level of each distortion."""
    rows = []
    for (distortion, level), group in results.groupby(["distortion", "level"], sort=False):
        known = group[group["known"]]
        unknown = group[~group["known"]]
        rows.append({
            "distortion": distortion,
            "level": level,
            "known_photos": len(known),
            "recognition_rate": (known["outcome"] == "recognised").mean(),
            "wrong_painting_rate": (known["outcome"] == "wrong painting").mean(),
            "missed_rate": (known["outcome"] == "missed").mean(),
            "median_right_inliers": known["right_inliers"].median(),
            # Empty (NaN) below the hardest level, which has no unknown photos.
            "unknown_photos": len(unknown),
            "false_accept_rate": (unknown["outcome"] == "false accept").mean(),
            "highest_unknown_inliers": unknown["best_inliers"].max(),
        })
    return pd.DataFrame(rows)


def main():
    """Make and match all stress photos, then write the photo table and the rates."""
    start = time.time()
    results = run_photos(photo_table(choose_paintings()))
    results.to_csv(PHOTOS_CSV, index=False, float_format="%.4g")
    summary = summarise(results)
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.4g")
    print(summary.round(3).to_string(index=False))
    print(f"\n{len(results)} photos in {time.time() - start:.0f} s: {PHOTOS_CSV}, {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
