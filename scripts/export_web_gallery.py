"""Export the recognition gallery for the web console.

Run from the project folder, after scripts/build_gallery.py and
scripts/build_painting_info.py, with:
    .venv/bin/python scripts/export_web_gallery.py <output folder>

It writes to the folder:
    data/gallery-NN.bin    the SIFT features of output/gallery/, unchanged,
                           packed one painting after the other
    data/gallery.json      one entry per painting: its description, its split
                           (null outside the dataset), and where its features
                           are (file, offset, number of points)
    images/<id>.jpg        the painting, long side IMAGE_SIDE pixels
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import GALLERY_DIR, MATCH_LONG_SIDE, OUTPUT_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402
from brushprint.gallery_search import pack_features  # noqa: E402
from brushprint.preprocessing import load_rgb  # noqa: E402
from brushprint.recognition import GALLERY_CSV_NAME  # noqa: E402
from brushprint.web import encode_jpeg, shrink_to  # noqa: E402

PAINTING_INFO_CSV = RESULTS_DIR / "painting_info.csv"
INFO_COLUMNS = ["title", "artist", "year", "style", "description", "source", "generated_by"]
# Six files, so that 1, 2, 3 or 6 workers can each load whole files.
GALLERY_FILES = 6
MAX_FILE_BYTES = 25_000_000
# The matching points are measured on images of this size.
IMAGE_SIDE = MATCH_LONG_SIDE


def painting_splits():
    """{painting id: "train" or "test"} for every painting of the dataset."""
    metadata = pd.read_csv(OUTPUT_DIR / "metadata.csv")
    return dict(zip(metadata["image_id"], metadata["split"]))


def read_features(painting_id):
    """(points, descriptors) of one painting as saved by build_gallery.py."""
    with np.load(GALLERY_DIR / f"{painting_id}.npz") as saved:
        return saved["points"], saved["descriptors"]


def save_image(file, out_path):
    """Save a painting at the size used on the screen; return its [width, height]."""
    image = shrink_to(load_rgb(PROJECT_DIR / file), IMAGE_SIDE)
    out_path.write_bytes(encode_jpeg(image))
    return [image.shape[1], image.shape[0]]


def export_features(painting_ids, data_dir):
    """Pack the features of every painting; return {painting_id: where they are}."""
    places = {}
    for number, ids in enumerate(np.array_split(painting_ids, GALLERY_FILES)):
        data = bytearray()
        for painting_id in ids:
            points, descriptors = read_features(painting_id)
            places[painting_id] = {"file": number, "offset": len(data), "points": len(points)}
            data += pack_features(points, descriptors)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"gallery file {number} has {len(data)} bytes: use more files")
        (data_dir / f"gallery-{number:02d}.bin").write_bytes(data)
    return places


def export_gallery(out_dir):
    """Write the features, the images and the table of the whole gallery."""
    data_dir = out_dir / "data"
    images_dir = out_dir / "images"
    data_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME)
    info = pd.read_csv(PAINTING_INFO_CSV, dtype=str).set_index("painting_id")
    splits = painting_splits()
    places = export_features(list(table["painting_id"]), data_dir)
    sizes = Parallel(n_jobs=-1)(
        delayed(save_image)(file, images_dir / f"{painting_id}.jpg")
        for painting_id, file in zip(table["painting_id"], table["file"])
    )

    paintings = []
    for painting_id, class_name, size in zip(table["painting_id"], table["class"], sizes):
        text = info.loc[painting_id, INFO_COLUMNS].fillna("").to_dict()
        paintings.append({
            "id": painting_id, "class": class_name, "split": splits.get(painting_id),
            **text, "size": size, **places[painting_id],
        })
    content = {"files": GALLERY_FILES, "paintings": paintings}
    (data_dir / "gallery.json").write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return len(paintings)


def main():
    """Export the gallery to the folder given on the command line."""
    if len(sys.argv) != 2:
        sys.exit("usage: export_web_gallery.py <output folder>")
    count = export_gallery(Path(sys.argv[1]))
    print(f"{count} paintings exported to {sys.argv[1]}")


# The guard also keeps the parallel worker processes from running the script again.
if __name__ == "__main__":
    main()
