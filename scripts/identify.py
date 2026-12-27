"""Identify the painting in a photo.

Run from the project folder with:
    .venv/bin/python scripts/identify.py <image>

The photo is compared with every known painting of the gallery. If one
matches, its description is printed; if none does, the painter classifier
(SVM) says whose style the painting is closest to. The photo and the best
gallery painting, with their matching points joined by lines, are saved in
output/identify/.
Needs scripts/build_gallery.py, scripts/build_painting_info.py and
scripts/train_models.py to have been run once.
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib

# The Agg backend draws straight to files, so no display is needed.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    GALLERY_DIR,
    MIN_RECOGNITION_INLIERS,
    OUTPUT_DIR,
    PAINTER_NAMES,
    PROJECT_DIR,
    RESULTS_DIR,
)
from brushprint.features import painting_features  # noqa: E402
from brushprint.preprocessing import preprocess  # noqa: E402
from brushprint.recognition import (  # noqa: E402
    GALLERY_CSV_NAME,
    UNKNOWN,
    best_matches,
    decide,
    image_features,
    load_gallery,
    match_picture,
)

MODEL_PATH = OUTPUT_DIR / "models" / "svm_rbf.joblib"
PAINTING_INFO_CSV = RESULTS_DIR / "painting_info.csv"
IDENTIFY_DIR = OUTPUT_DIR / "identify"
LINE_COLOUR = (0, 200, 0)  # RGB


def predict_painter(path):
    """Class name predicted by the SVM from the same features as in training."""
    result = preprocess(path, path.stem)
    row, _ = painting_features(result["hsv"], result["gray"], result["patch_positions"])
    model = joblib.load(MODEL_PATH)
    # The same columns in the same order as in the training table.
    table = pd.DataFrame([row])[list(model.feature_names_in_)]
    return model.predict(table)[0]


def save_match_figure(photo_path, painting_path, title):
    """Save the photo beside the gallery painting, with the inlier matches."""
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.imshow(match_picture(photo_path, painting_path, LINE_COLOUR))
    axis.set_title(title)
    axis.axis("off")
    figure.tight_layout()
    IDENTIFY_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = IDENTIFY_DIR / f"{photo_path.stem}_match.png"
    figure.savefig(figure_path, dpi=150, facecolor="white")
    plt.close(figure)
    return figure_path


def print_painter(path):
    try:
        painter = PAINTER_NAMES[predict_painter(path)]
    except ValueError as error:
        # preprocess never enlarges a photo, so a small one has no features.
        print(f"The painter cannot be predicted: {error}.")
        return
    print(f"Predicted painter (SVM): {painter}")
    print("The classifier only knows Van Gogh, Monet and Rembrandt, so any other painter gets one of these names too.")


def main():
    parser = argparse.ArgumentParser(description="Identify the painting in a photo.")
    parser.add_argument("image", type=Path)
    path = parser.parse_args().image
    if not path.is_file():
        sys.exit(f"file not found: {path}")

    try:
        features = image_features(path)
    except ValueError as error:
        sys.exit(str(error))
    matches = best_matches(features, load_gallery(GALLERY_DIR), top=2)
    painting_id = decide(matches, MIN_RECOGNITION_INLIERS)

    info = pd.read_csv(PAINTING_INFO_CSV).set_index("painting_id")
    (best_id, best_inliers), (second_id, second_inliers) = matches
    best = info.loc[best_id]
    if painting_id == UNKNOWN:
        print("No known painting matched.")
        print(f"Closest: {best['title']} ({best['artist']}), {best_inliers} inliers, "
              f"below the {MIN_RECOGNITION_INLIERS} needed")
        print_painter(path)
        title = f"No match. Closest: {best['title']} ({best_inliers} inliers)"
    else:
        print(f"Recognised: {best['title']} ({best['artist']})")
        print(best["description"])
        print(f"Source: {best['source']}")
        print(f"Inliers: {best_inliers} (at least {MIN_RECOGNITION_INLIERS} needed)")
        second = info.loc[second_id]
        print(f"Runner-up: {second['title']} ({second['artist']}), {second_inliers} inliers")
        title = f"{best['title']} ({best['artist']}), {best_inliers} inliers"

    files = pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME).set_index("painting_id")["file"]
    print(f"Match figure: {save_match_figure(path, PROJECT_DIR / files[best_id], title)}")


if __name__ == "__main__":
    main()
