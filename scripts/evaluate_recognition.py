"""Evaluate the recognition of known paintings on the simulated photos.

Run from the project folder with:
    .venv/bin/python scripts/evaluate_recognition.py validation
    .venv/bin/python scripts/evaluate_recognition.py test
    .venv/bin/python scripts/evaluate_recognition.py photos

validation  proposes MIN_RECOGNITION_INLIERS: the midpoint between the highest
            false match and the lowest correct match on the validation queries
            (results/recognition_validation.csv)
test        measures recognition on the test queries with the threshold set in
            brushprint/config.py (results/recognition_results.csv and
            results/recognition_summary.csv)
photos      the same measures on real photos, if there are any, in
            output/photos/known/ and output/photos/unknown/
            (results/recognition_photos.csv). A known photo is named after its
            painting: <painting_id>.jpg, or <painting_id>__2.jpg for a second one.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
from joblib import Parallel, delayed

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint import config  # noqa: E402
from brushprint.config import GALLERY_DIR, PHOTOS_DIR, QUERIES_DIR, RESULTS_DIR  # noqa: E402
from brushprint.recognition import (  # noqa: E402
    GALLERY_CSV_NAME,
    UNKNOWN,
    best_matches,
    decide,
    image_features,
    load_gallery,
)

QUERIES_CSV = RESULTS_DIR / "recognition_queries.csv"
VALIDATION_CSV = RESULTS_DIR / "recognition_validation.csv"
RESULTS_CSV = RESULTS_DIR / "recognition_results.csv"
SUMMARY_CSV = RESULTS_DIR / "recognition_summary.csv"
PHOTOS_CSV = RESULTS_DIR / "recognition_photos.csv"

PHOTO_EXTENSIONS = [".jpg", ".jpeg", ".png"]
QUERY_COLUMNS = ["query_id", "source_id", "class", "known"]


def match_query(path):
    """The best and second-best gallery painting for one photo, with their inliers."""
    # The queries already run in parallel, one per core, so OpenCV must not
    # start its own threads on top.
    cv2.setNumThreads(1)
    best, second = best_matches(image_features(path), load_gallery(GALLERY_DIR), top=2)
    return {"best_id": best[0], "best_inliers": best[1], "second_id": second[0], "second_inliers": second[1]}


def match_all(queries, paths, n_jobs=-1):
    """Add the two best gallery paintings of every query to the table."""
    matches = Parallel(n_jobs=n_jobs)(delayed(match_query)(path) for path in paths)
    return pd.concat([queries.reset_index(drop=True), pd.DataFrame(matches)], axis=1)


def is_correct_match(results):
    """True where the best gallery painting is the one in the photo.

    Every other best match is false: another painting for a known photo, or
    any painting for an unknown one.
    """
    return results["known"] & (results["best_id"] == results["source_id"])


def propose_threshold(results):
    """The midpoint between the highest false and the lowest correct match, rounded up."""
    correct = is_correct_match(results)
    highest_false = results.loc[~correct, "best_inliers"].max()
    lowest_correct = results.loc[correct, "best_inliers"].min()
    return math.ceil((highest_false + lowest_correct) / 2)


def outcome(row, min_inliers):
    """What the decision rule does with one query, given what the photo really shows."""
    recognised_id = decide([(row["best_id"], row["best_inliers"])], min_inliers)
    if recognised_id == UNKNOWN:
        return "missed" if row["known"] else "rejected"
    if not row["known"]:
        return "false accept"
    return "recognised" if recognised_id == row["source_id"] else "wrong painting"


def summarise(results):
    """Rates per class and overall. Needs the outcome column."""
    groups = [(name, group) for name, group in results.groupby("class", sort=False)]
    groups.append(("all", results))
    rows = []
    for name, group in groups:
        known = group[group["known"]]["outcome"]
        unknown = group[~group["known"]]["outcome"]
        # The mean of an empty group is NaN: Leonardo has no unknown queries.
        rows.append({
            "class": name,
            "known_queries": len(known),
            "recognition_rate": (known == "recognised").mean(),
            "wrong_painting_rate": (known == "wrong painting").mean(),
            "missed_rate": (known == "missed").mean(),
            "unknown_queries": len(unknown),
            "false_accept_rate": (unknown == "false accept").mean(),
        })
    return pd.DataFrame(rows)


def queries_of_split(split):
    """The simulated photos of one split: their table and their file paths."""
    queries = pd.read_csv(QUERIES_CSV)
    queries = queries.loc[queries["split"] == split, QUERY_COLUMNS]
    return queries, [QUERIES_DIR / f"{query_id}.jpg" for query_id in queries["query_id"]]


def photo_table():
    """The real photos in output/photos/, as a table like the simulated queries."""
    class_by_id = pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME).set_index("painting_id")["class"]
    rows = []
    paths = []
    for folder, known in [("known", True), ("unknown", False)]:
        for path in sorted((PHOTOS_DIR / folder).glob("*")):
            if path.name.startswith(".") or path.suffix.lower() not in PHOTO_EXTENSIONS:
                continue
            source_id = path.stem.split("__")[0]
            if known and source_id not in class_by_id:
                raise ValueError(f"{path.name}: no gallery painting is called {source_id}")
            class_name = class_by_id[source_id] if known else "photo"
            rows.append({"query_id": path.stem, "source_id": source_id, "class": class_name, "known": known})
            paths.append(path)
    return pd.DataFrame(rows, columns=QUERY_COLUMNS), paths


def run_validation():
    """Match the validation photos, print the inlier ranges and propose the threshold."""
    queries, paths = queries_of_split("validation")
    results = match_all(queries, paths)
    results.to_csv(VALIDATION_CSV, index=False)

    correct = is_correct_match(results)
    print("Inliers of the best match:")
    print(pd.DataFrame({
        "correct matches": results.loc[correct, "best_inliers"].describe(),
        "false matches": results.loc[~correct, "best_inliers"].describe(),
    }).round(1).to_string())
    print("\nLowest correct matches:")
    print(results[correct].nsmallest(8, "best_inliers")[["source_id", "best_inliers"]].to_string(index=False))
    print("\nHighest false matches:")
    highest = results[~correct].nlargest(8, "best_inliers")
    print(highest[["source_id", "best_id", "best_inliers", "known"]].to_string(index=False))
    print(f"\nproposed MIN_RECOGNITION_INLIERS = {propose_threshold(results)}")


def report(results, results_csv, summary_csv=None):
    """Apply the threshold, save the results and print the rates."""
    results["outcome"] = [outcome(row, config.MIN_RECOGNITION_INLIERS) for _, row in results.iterrows()]
    results.to_csv(results_csv, index=False)
    summary = summarise(results)
    if summary_csv is not None:
        summary.to_csv(summary_csv, index=False, float_format="%.4f")
    print(f"MIN_RECOGNITION_INLIERS = {config.MIN_RECOGNITION_INLIERS}")
    print(summary.round(3).to_string(index=False))
    failures = results[results["outcome"].isin(["missed", "wrong painting", "false accept"])]
    print(f"\n{len(failures)} failures")
    if len(failures) > 0:
        print(failures.drop(columns=["class", "known"]).to_string(index=False))


def main():
    """Read the command line and evaluate the chosen photos."""
    parser = argparse.ArgumentParser(description="Evaluate the recognition of known paintings.")
    parser.add_argument("queries", choices=["validation", "test", "photos"])
    arguments = parser.parse_args()
    start = time.time()

    if arguments.queries == "validation":
        run_validation()
    elif arguments.queries == "test":
        queries, paths = queries_of_split("test")
        report(match_all(queries, paths), RESULTS_CSV, SUMMARY_CSV)
    else:
        photos, paths = photo_table()
        if len(photos) == 0:
            print(f"No photos in {PHOTOS_DIR}/known or {PHOTOS_DIR}/unknown.")
            return
        report(match_all(photos, paths), PHOTOS_CSV)
    print(f"\n{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
