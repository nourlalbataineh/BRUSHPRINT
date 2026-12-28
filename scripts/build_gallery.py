"""Build the gallery of known paintings used for recognition.

Run from the project folder with:
    .venv/bin/python scripts/build_gallery.py

The gallery holds every painting of the dataset (train and test) and the
Leonardo da Vinci paintings listed in brushprint/config.py. It is a lookup
table, not training data. The SIFT features of each painting are computed
once and saved in output/gallery/ (not committed), with gallery.csv.
"""

import sys
import time
from pathlib import Path

import pandas as pd

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    DATASET_DIR,
    GALLERY_DIR,
    LEONARDO_CLASS,
    LEONARDO_PAINTINGS,
    METADATA_CSV,
    PROJECT_DIR,
    WIKIART_DIR,
)
from brushprint.recognition import build_gallery  # noqa: E402


def gallery_entries():
    """Table of every gallery painting: painting_id, class, file."""
    metadata = pd.read_csv(METADATA_CSV)
    rows = []
    for class_name, image_id in zip(metadata["class"], metadata["image_id"]):
        path = DATASET_DIR / class_name / f"{image_id}.jpg"
        rows.append({"painting_id": image_id, "class": class_name, "file": path.relative_to(PROJECT_DIR)})
    for file in LEONARDO_PAINTINGS:
        path = WIKIART_DIR / file
        rows.append({"painting_id": path.stem, "class": LEONARDO_CLASS, "file": path.relative_to(PROJECT_DIR)})
    return pd.DataFrame(rows)


def main():
    """Rebuild the gallery from nothing and print its size."""
    entries = gallery_entries()
    # Features left from an older gallery would only take up space.
    if GALLERY_DIR.is_dir():
        for old_file in GALLERY_DIR.glob("*.npz"):
            old_file.unlink()

    start = time.time()
    build_gallery(entries, GALLERY_DIR)
    seconds = time.time() - start

    size = sum(path.stat().st_size for path in GALLERY_DIR.iterdir())
    print(entries["class"].value_counts(sort=False).to_string())
    print(f"{len(entries)} paintings in {seconds:.0f} s, {size / 1e6:.0f} MB in {GALLERY_DIR}")


if __name__ == "__main__":
    main()
