"""Make simulated photos of paintings to test the recognition of known paintings.

Run from the project folder with:
    .venv/bin/python scripts/make_queries.py

A simulated photo is an image of a painting that is cropped, seen in
perspective and rotated in front of a plain background, with changed
brightness and contrast, blur, noise and JPEG compression. There are
N_KNOWN_QUERIES photos of gallery paintings and N_UNKNOWN_QUERIES photos of
paintings that are not in the gallery: unused Van Gogh and Monet paintings and
paintings by other painters. Half of each kind is for validation (choosing the
threshold), half for the test. It writes:
    output/queries/<query_id>.jpg      the photos (not committed)
    results/recognition_queries.csv    source, split and transform of each photo
"""

import sys
import time
import zlib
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
    LEONARDO_CLASS,
    N_KNOWN_QUERIES,
    N_UNKNOWN_QUERIES,
    OUTPUT_DIR,
    PROJECT_DIR,
    QUERIES_DIR,
    QUERY_BLUR_SIGMA,
    QUERY_BRIGHTNESS,
    QUERY_CONTRAST,
    QUERY_CORNER_SHIFT,
    QUERY_JPEG_QUALITY,
    QUERY_KEEP_AREA,
    QUERY_LONG_SIDE,
    QUERY_MARGIN,
    QUERY_NOISE_SIGMA,
    QUERY_ROTATION,
    RESULTS_DIR,
    SEED,
    WIKIART_DIR,
)
from brushprint.preprocessing import load_rgb  # noqa: E402
from brushprint.recognition import GALLERY_CSV_NAME  # noqa: E402

QUERIES_CSV = RESULTS_DIR / "recognition_queries.csv"
POOL_PAIRS_CSV = RESULTS_DIR / "duplicate_pairs_pool.csv"
WIKIART_LABELS_CSV = WIKIART_DIR / "wclasses.csv"

# Painters of the gallery; "other painters" are everyone else.
GALLERY_ARTISTS = ["vincent-van-gogh", "claude-monet", "rembrandt", "leonardo-da-vinci"]
OTHER_CLASS = "other_painter"
# Genre numbers of wclasses.csv that are not paintings: illustration, sketch_and_study.
NOT_PAINTING_GENRES = [132, 137]


# =============================================================================
# CHOOSING THE PAINTINGS
# =============================================================================

def share_equally(total, names):
    """Split total into nearly equal whole numbers, one per name."""
    shares = {}
    for index, name in enumerate(names):
        shares[name] = total // len(names) + (1 if index < total % len(names) else 0)
    return shares


def choose_known():
    """Every Leonardo painting and an equal number of paintings from each class."""
    gallery = pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME)
    leonardo = gallery[gallery["class"] == LEONARDO_CLASS]
    shares = share_equally(N_KNOWN_QUERIES - len(leonardo), CLASS_NAMES)
    chosen = [leonardo]
    for class_name, count in shares.items():
        members = gallery[gallery["class"] == class_name]
        chosen.append(members.sample(count, random_state=SEED))
    return pd.concat(chosen).rename(columns={"painting_id": "source_id"})


def unused_paintings(class_name):
    """Cleaned paintings left out of the dataset, without any that has a near-copy."""
    # The duplicate check compared all of these with the dataset. Every
    # painting it listed is left out here.
    pairs = pd.read_csv(POOL_PAIRS_CSV)
    listed = set(pairs["image_a"]) | set(pairs["image_b"])
    rows = []
    for path in sorted((OUTPUT_DIR / "unused" / class_name).glob("*.jpg")):
        if path.stem not in listed:
            rows.append({"source_id": path.stem, "class": class_name, "file": path.relative_to(PROJECT_DIR)})
    return pd.DataFrame(rows)


def other_painters_paintings():
    """One random painting by each painter who is not in the gallery."""
    table = pd.read_csv(WIKIART_LABELS_CSV)
    table = table[~table["genre"].isin(NOT_PAINTING_GENRES)]
    names = table["file"].str.split("/").str[1]
    artists = names.str.split("_").str[0]
    table = table.assign(artist=artists, source_id=names.str.replace(".jpg", "", regex=False))
    table = table[~table["artist"].isin(GALLERY_ARTISTS)]
    # One per painter, so a few very productive painters do not dominate and
    # no painting can be drawn twice from two style folders.
    table = table.sample(frac=1, random_state=SEED).drop_duplicates("artist")
    folder = WIKIART_DIR.relative_to(PROJECT_DIR)
    files = [folder / file for file in table["file"]]
    return pd.DataFrame({"source_id": table["source_id"], "class": OTHER_CLASS, "file": files})


def choose_unknown():
    """Equal numbers of unused Van Gogh, unused Monet and other painters' paintings."""
    pools = {
        "van_gogh": unused_paintings("van_gogh"),
        "monet": unused_paintings("monet"),
        OTHER_CLASS: other_painters_paintings(),
    }
    chosen = []
    for name, count in share_equally(N_UNKNOWN_QUERIES, pools).items():
        chosen.append(pools[name].sample(count, random_state=SEED))
    return pd.concat(chosen)


def query_table():
    """One row per query: query_id, source_id, class, file, known, split."""
    tables = []
    for known, chosen in [(True, choose_known()), (False, choose_unknown())]:
        chosen = chosen.reset_index(drop=True)
        chosen["known"] = known
        # Rows are in random order within each class, so taking them in turn
        # splits every class in half at random. Each painting is used once, so
        # no painting is in both halves.
        chosen["split"] = ["validation" if index % 2 == 0 else "test" for index in chosen.index]
        prefix = "known" if known else "unknown"
        chosen.insert(0, "query_id", [f"{prefix}_{index:03d}" for index in chosen.index])
        tables.append(chosen)
    return pd.concat(tables, ignore_index=True)


# =============================================================================
# SIMULATING A PHOTO
# =============================================================================

def query_generator(query_id):
    """Random generator of one query: the same id always gives the same photo."""
    return np.random.default_rng(zlib.crc32(query_id.encode("utf-8")) ^ SEED)


def draw_parameters(generator):
    """Draw every transform parameter of one photo within the limits of config.py."""
    parameters = {
        "keep_area": generator.uniform(*QUERY_KEEP_AREA),
        # Position of the crop: 0 = left or top edge, 1 = right or bottom edge.
        "crop_x": generator.uniform(0, 1),
        "crop_y": generator.uniform(0, 1),
        "rotation": generator.uniform(-QUERY_ROTATION, QUERY_ROTATION),
        "long_side": int(generator.integers(QUERY_LONG_SIDE[0], QUERY_LONG_SIDE[1] + 1)),
        "brightness": generator.uniform(*QUERY_BRIGHTNESS),
        "contrast": generator.uniform(*QUERY_CONTRAST),
        "blur_sigma": generator.uniform(*QUERY_BLUR_SIGMA),
        "noise_sigma": generator.uniform(*QUERY_NOISE_SIGMA),
        "jpeg_quality": int(generator.integers(QUERY_JPEG_QUALITY[0], QUERY_JPEG_QUALITY[1] + 1)),
    }
    for corner in range(4):
        for axis in ["x", "y"]:
            shift = generator.uniform(-QUERY_CORNER_SHIFT, QUERY_CORNER_SHIFT)
            parameters[f"corner{corner}_{axis}"] = shift
    for channel in ["red", "green", "blue"]:
        parameters[f"background_{channel}"] = int(generator.integers(0, 256))
    return parameters


def crop_painting(image, parameters):
    """Keep keep_area of the painting; both sides shrink by the same factor."""
    height, width = image.shape[:2]
    side_factor = parameters["keep_area"] ** 0.5
    new_height = round(height * side_factor)
    new_width = round(width * side_factor)
    top = round((height - new_height) * parameters["crop_y"])
    left = round((width - new_width) * parameters["crop_x"])
    return image[top:top + new_height, left:left + new_width]


def corner_positions(width, height, parameters):
    """Where the painting's corners are in the photo, and the photo's size.

    The corners are shifted (perspective), rotated around the centre, and
    scaled so that the photo, with its margin, has the wanted long side.
    """
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)
    for corner in range(4):
        corners[corner, 0] += parameters[f"corner{corner}_x"] * width
        corners[corner, 1] += parameters[f"corner{corner}_y"] * height

    angle = np.deg2rad(parameters["rotation"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    centre = np.array([width / 2, height / 2])
    corners = (corners - centre) @ rotation.T + centre

    margin = QUERY_MARGIN * max(width, height)
    corners = corners - corners.min(axis=0) + margin
    photo_size = corners.max(axis=0) + margin
    scale = parameters["long_side"] / photo_size.max()
    photo_width, photo_height = np.round(photo_size * scale).astype(int)
    return corners * scale, int(photo_width), int(photo_height)


def simulate_photo(image, parameters, generator):
    """Turn an RGB image of a painting into a simulated photo of it (RGB, uint8)."""
    painting = crop_painting(image, parameters)
    # Shrink with INTER_AREA first: warpPerspective alone skips pixels when it
    # shrinks a lot, which would add false detail.
    scale = min(1, parameters["long_side"] / max(painting.shape[:2]))
    painting = cv2.resize(painting, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    height, width = painting.shape[:2]
    corners, photo_width, photo_height = corner_positions(width, height, parameters)
    source = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    background = [parameters[f"background_{channel}"] for channel in ["red", "green", "blue"]]
    photo = cv2.warpPerspective(
        painting, homography, (photo_width, photo_height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=background,
    )

    # float32, so values above 255 or below 0 are not cut off between steps.
    photo = photo.astype(np.float32)
    mean = photo.mean()
    photo = ((photo - mean) * parameters["contrast"] + mean) * parameters["brightness"]
    if parameters["blur_sigma"] > 0:
        photo = cv2.GaussianBlur(photo, (0, 0), parameters["blur_sigma"])
    photo = photo + generator.normal(0, parameters["noise_sigma"], photo.shape)
    return np.clip(np.round(photo), 0, 255).astype(np.uint8)


def make_query(query_id, file):
    """Simulate and save the photo of one query; return its transform parameters."""
    generator = query_generator(query_id)
    parameters = draw_parameters(generator)
    photo = simulate_photo(load_rgb(PROJECT_DIR / file), parameters, generator)
    cv2.imwrite(
        str(QUERIES_DIR / f"{query_id}.jpg"), cv2.cvtColor(photo, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, parameters["jpeg_quality"]],
    )
    return parameters


def main():
    """Make all simulated photos and write their table."""
    start = time.time()
    queries = query_table()
    QUERIES_DIR.mkdir(parents=True, exist_ok=True)
    # Each query has its own generator, so the order they run in does not matter.
    parameters = Parallel(n_jobs=-1)(
        delayed(make_query)(query_id, file)
        for query_id, file in zip(queries["query_id"], queries["file"])
    )
    queries = pd.concat([queries, pd.DataFrame(parameters)], axis=1)
    RESULTS_DIR.mkdir(exist_ok=True)
    queries.to_csv(QUERIES_CSV, index=False, float_format="%.4f")

    print(queries.groupby(["known", "class", "split"], sort=False).size().to_string())
    print(f"{len(queries)} photos in {time.time() - start:.0f} s: {QUERIES_DIR}, {QUERIES_CSV}")


if __name__ == "__main__":
    main()
