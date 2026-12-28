"""Build the folder of example images for a demonstration, with the expected answers.

Run from the project folder with:
    .venv/bin/python scripts/make_demo.py

It writes, all in output/ (not committed):
    demo/01_... to demo/10_...   the images; scripts/demo.py lists what each
                                 folder is for. They are built again every time
    demo/11_phone/               empty, for your own photos; never changed
    demo/expected.csv            the answer of the classifier and of the
                                 recognition for every image
    demo/DEMO.md                 commands, setup and the result of every folder
    demo.zip                     all of it, to copy to another computer
Sections of output/demo_notes.md, if that file exists, are copied into
DEMO.md: a section "## <folder name>" goes under that folder, any other
section at the end. Needs train_models.py, evaluate_models.py,
build_gallery.py, build_painting_info.py, make_queries.py and
stress_recognition.py to have been run.
"""

import shutil
import sys
import textwrap
import time
import zipfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image, ImageDraw, ImageFont

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    CLASS_NAMES,
    DATASET_DIR,
    DEMO_DIR,
    GALLERY_DIR,
    LEONARDO_PAINTINGS,
    MIN_RECOGNITION_INLIERS,
    OUTPUT_DIR,
    PAINTER_NAMES,
    PROJECT_DIR,
    QUERIES_DIR,
    RESULTS_DIR,
    SEED,
    WIKIART_DIR,
)
from brushprint.models import load_features  # noqa: E402
from brushprint.preprocessing import load_rgb, resize_short_side, to_gray  # noqa: E402
from brushprint.recognition import GALLERY_CSV_NAME, UNKNOWN, decide  # noqa: E402
from brushprint.web import outside_features  # noqa: E402
from scripts.build_web import smallest_short_side, training_profiles  # noqa: E402
from scripts.demo import FOLDERS, find_images, painter_answer  # noqa: E402
from scripts.evaluate_recognition import match_query  # noqa: E402
from scripts.identify import MODEL_PATH  # noqa: E402
from scripts.make_queries import (  # noqa: E402
    NOT_PAINTING_GENRES,
    OTHER_CLASS,
    WIKIART_LABELS_CSV,
    draw_parameters,
    query_generator,
    share_equally,
    simulate_photo,
    unused_paintings,
)
from scripts.stress_recognition import STRESS_DIR, STRESS_LEVELS  # noqa: E402

EXPECTED_CSV = DEMO_DIR / "expected.csv"
GUIDE_PATH = DEMO_DIR / "DEMO.md"
ZIP_PATH = OUTPUT_DIR / "demo.zip"
NOTES_PATH = OUTPUT_DIR / "demo_notes.md"
PHONE_FOLDER = "11_phone"
WEB_ADDRESS = "https://nourlalbataineh.github.io/BRUSHPRINT/"

EXPECTED_COLUMNS = [
    "folder", "file", "true_painter", "recognised_as", "inliers", "runner_up_inliers",
    "predicted_painter", "p_van_gogh", "p_monet", "p_rembrandt", "outside_training", "right",
]

# The first part of a file name is the painter; these three are the classes.
ARTIST_CLASSES = {"vincent-van-gogh": "van_gogh", "claude-monet": "monet", "rembrandt": "rembrandt"}

N_CLEAR = 3   # per painter
N_CLOSE = 9
N_UNUSED = 12  # per painter
N_SKETCHES = 6
N_OTHER_KNOWN = 6
N_UNKNOWN = 10

SIMILAR_PAINTERS = [
    "camille-pissarro", "alfred-sisley", "pierre-auguste-renoir", "paul-cezanne", "paul-gauguin",
    "paul-signac", "frans-hals", "gerrit-dou", "johannes-vermeer", "caravaggio",
]
DIFFERENT_PAINTERS = [
    "pablo-picasso", "katsushika-hokusai", "jackson-pollock", "piet-mondrian", "salvador-dali", "mark-rothko",
]
LEONARDO_NAMES = [
    "mona-lisa", "the-last-supper-1495", "the-lady-with-the-ermine-cecilia-gallerani-1496",
    "the-baptism-of-christ", "virgin-of-the-rocks", "the-virgin-of-the-rocks",
]
STARRY_NIGHT = "vincent-van-gogh_the-starry-night-1889(1)"
FAMOUS_PAINTINGS = [
    STARRY_NIGHT,
    "vincent-van-gogh_wheat-field-with-cypresses-1889",
    "rembrandt_the-nightwatch-1642",
    "rembrandt_the-jewish-bride-1666",
    "leonardo-da-vinci_mona-lisa",
    "leonardo-da-vinci_the-last-supper-1495",
    "leonardo-da-vinci_the-lady-with-the-ermine-cecilia-gallerani-1496",
]

SMALL_SHORT_SIDE = 900          # pixels; too small for the painter, enough for recognition
PLAIN_COLOUR = (70, 110, 160)   # RGB
PLAIN_SIZE = (1200, 1600)       # height, width
PAGE_SIZE = (1754, 1240)        # height, width: A4 at 150 dpi
PAGE_MARGIN = 120
PAGE_FONT_SIZE = 26
PAGE_LINE_LENGTH = 72           # characters
PAGE_TEXT = [
    "The first step removes the border of the image and makes its shorter side the same length for every "
    "painting. The image is then converted to a second colour space and to gray.",
    "Twelve square patches are placed on the gray image. Flat areas are left out, because they show no "
    "brushwork, and two patches may share at most half of their area.",
    "A filter reduces the noise before the edges are found. Regions that are closed by edges are measured: "
    "how long they are, how wide, and in which direction they lie.",
    "Colour, texture, edges and strokes together give one row of numbers for each painting. The rows of the "
    "training paintings are used to fit the classifier, and the rows of the others to measure it.",
]


# =============================================================================
# CHOOSING AND COPYING
# =============================================================================

def pick(names, count):
    """A random sample of names in sorted order. The same names always give the same sample."""
    names = sorted(names)
    generator = np.random.default_rng(SEED)
    chosen = generator.choice(len(names), size=count, replace=False)
    return [names[index] for index in sorted(chosen)]


def is_large_enough(path):
    """True if the painter can be predicted for this image file."""
    with Image.open(path) as image:
        return min(image.size) >= smallest_short_side()


def pick_large(paths, count):
    """pick, among the image files that are large enough for the painter analysis."""
    by_name = {path.name: path for path in paths if is_large_enough(path)}
    return [by_name[name] for name in pick(by_name, count)]


def copy_to(paths, folder):
    """Copy files into a folder of output/demo/, with their own names."""
    (DEMO_DIR / folder).mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copyfile(path, DEMO_DIR / folder / path.name)


def save_png(image, path):
    """Save an RGB or gray image without loss."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image)


# =============================================================================
# FOLDERS 01 TO 06: THE PAINTER
# =============================================================================

def pick_from_test(probabilities):
    """The clear, close and wrong test paintings: {subfolder: table rows}.

    The lead is the probability of the predicted painter minus the highest
    other one. Equal values are ordered by painting id.
    """
    table = probabilities.sort_values("image_id")
    columns = [f"p_{name}" for name in CLASS_NAMES]
    confidences = []
    leads = []
    for _, row in table.iterrows():
        predicted = f"p_{row['svm_prediction']}"
        confidences.append(row[predicted])
        leads.append(row[predicted] - max(row[name] for name in columns if name != predicted))
    table = table.assign(confidence=confidences, lead=leads)

    right = table[table["svm_prediction"] == table["label"]]
    clear = [
        right[right["label"] == name].sort_values("confidence", ascending=False, kind="stable").head(N_CLEAR)
        for name in CLASS_NAMES
    ]
    return {
        "clear": pd.concat(clear),
        "close": right.sort_values("lead", kind="stable").head(N_CLOSE),
        "wrong": table[table["svm_prediction"] != table["label"]],
    }


def make_test_folders():
    """Folders 01 and 02: all test paintings, and a few picked by how sure the SVM was."""
    test = load_features("test")
    for class_name, members in test.groupby("label"):
        paths = [DATASET_DIR / class_name / f"{image_id}.jpg" for image_id in members["image_id"]]
        copy_to(paths, f"01_test_paintings/{class_name}")
    for name, rows in pick_from_test(pd.read_csv(RESULTS_DIR / "test_probabilities.csv")).items():
        paths = [DATASET_DIR / label / f"{image_id}.jpg" for label, image_id in zip(rows["label"], rows["image_id"])]
        copy_to(paths, f"02_picked_from_test/{name}")


def make_unused_folder():
    """Folder 03: Van Gogh and Monet paintings that are not in the dataset."""
    for class_name in ["van_gogh", "monet"]:
        paths = [PROJECT_DIR / file for file in unused_paintings(class_name)["file"]]
        copy_to(pick_large(paths, N_UNUSED), f"03_unused_paintings/{class_name}")


def make_other_painters_folder():
    """Folder 04: one painting each by painters the classifier does not know."""
    table = pd.read_csv(WIKIART_LABELS_CSV)
    table = table[~table["genre"].isin(NOT_PAINTING_GENRES)]
    artists = table["file"].str.split("/").str[1].str.split("_").str[0]
    for name, painters in [("similar", SIMILAR_PAINTERS), ("different", DIFFERENT_PAINTERS)]:
        for painter in painters:
            paths = [WIKIART_DIR / file for file in table.loc[artists == painter, "file"]]
            copy_to(pick_large(paths, 1), f"04_other_painters/{name}")


def make_leonardo_folder():
    """Folder 05: Leonardo paintings, which are in the gallery but are not a class."""
    wanted = {f"leonardo-da-vinci_{name}.jpg" for name in LEONARDO_NAMES}
    paths = [WIKIART_DIR / file for file in LEONARDO_PAINTINGS if Path(file).name in wanted]
    copy_to(paths, "05_leonardo")


def make_sketches_folder():
    """Folder 06: sketches and early works, which were removed from the dataset."""
    removed = OUTPUT_DIR / "removed"
    for name, folder, artist in [
        ("van_gogh_sketches", "sketch_and_study", "vincent-van-gogh"),
        ("rembrandt_sketches", "sketch_and_study", "rembrandt"),
        ("van_gogh_early", "not_Post_Impressionism", "vincent-van-gogh"),
    ]:
        paths = (removed / folder).glob(f"{artist}_*.jpg")
        copy_to(pick_large(paths, N_SKETCHES), f"06_sketches_and_early_work/{name}")


# =============================================================================
# FOLDERS 07 TO 09: RECOGNITION
# =============================================================================
# A photo is named after its painting: <painting id>.jpg or
# <painting id>__<more>.jpg, as in evaluate_recognition.py.

def make_known_folder(queries):
    """Folder 07: simulated photos of paintings that are in the gallery."""
    folder = DEMO_DIR / "07_recognise_known"
    folder.mkdir(parents=True)
    gallery = pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME).set_index("painting_id")["file"]
    water_lilies = [name for name in gallery.index if name.startswith("claude-monet_water-lilies")]
    famous = FAMOUS_PAINTINGS + pick(water_lilies, 1)
    for painting_id in famous:
        generator = query_generator(f"demo_{painting_id}")
        parameters = draw_parameters(generator)
        photo = simulate_photo(load_rgb(PROJECT_DIR / gallery[painting_id]), parameters, generator)
        cv2.imwrite(
            str(folder / f"{painting_id}.jpg"), cv2.cvtColor(photo, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, parameters["jpeg_quality"]],
        )

    known = queries[queries["known"] & ~queries["source_id"].isin(famous)]
    for class_name, count in share_equally(N_OTHER_KNOWN, CLASS_NAMES).items():
        members = known[known["class"] == class_name].set_index("source_id")["query_id"]
        for painting_id in pick(members.index, count):
            shutil.copyfile(QUERIES_DIR / f"{members[painting_id]}.jpg", folder / f"{painting_id}.jpg")


def make_unknown_folder(queries):
    """Folder 08: simulated photos of paintings that are not in the gallery, and full-size originals."""
    photos = DEMO_DIR / "08_recognise_unknown" / "photos"
    photos.mkdir(parents=True)
    unknown = queries[~queries["known"]]
    for class_name, count in share_equally(N_UNKNOWN, ["van_gogh", "monet", OTHER_CLASS]).items():
        members = unknown[unknown["class"] == class_name].set_index("source_id")
        chosen = pick(members.index, count)
        for source_id in chosen:
            query_id = members.loc[source_id, "query_id"]
            shutil.copyfile(QUERIES_DIR / f"{query_id}.jpg", photos / f"{source_id}__{query_id}.jpg")
        originals = [PROJECT_DIR / members.loc[source_id, "file"] for source_id in chosen]
        copy_to(pick_large(originals, 1), "08_recognise_unknown/full_size")


def make_hard_folder():
    """Folder 09: photos at the strongest level of each distortion, recognised and missed."""
    photos = pd.read_csv(RESULTS_DIR / "recognition_stress_photos.csv")
    photos = photos[photos["known"]]
    for outcome in ["recognised", "missed"]:
        folder = DEMO_DIR / "09_recognise_hard" / outcome
        folder.mkdir(parents=True)
        for distortion, levels in STRESS_LEVELS.items():
            strongest = levels[-1]
            is_wanted = (
                (photos["distortion"] == distortion) & (photos["level"] == strongest) & (photos["outcome"] == outcome)
            )
            members = photos[is_wanted].set_index("source_id")["query_id"]
            if len(members) == 0:
                continue  # no photo was missed at the lowest JPEG quality
            painting_id = pick(members.index, 1)[0]
            shutil.copyfile(
                STRESS_DIR / f"{members[painting_id]}_{distortion}_{strongest:g}.jpg",
                folder / f"{painting_id}__{distortion}_{strongest:g}.jpg",
            )


# =============================================================================
# FOLDER 10: CHANGED COPIES AND IMAGES THAT ARE NOT PAINTINGS
# =============================================================================

def changed_copies(image):
    """Changed copies of a painting: {what was changed: image}."""
    return {
        "mirrored": cv2.flip(image, 1),
        "rotated-90": cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
        "gray": to_gray(image),
        "negative": 255 - image,
        "900px": resize_short_side(image, SMALL_SHORT_SIDE),
    }


def text_page():
    """A page of black text on white (RGB)."""
    height, width = PAGE_SIZE
    page = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(page)
    # Pillow brings this font with it, so the page is the same everywhere.
    font = ImageFont.load_default(size=PAGE_FONT_SIZE)
    line_height = round(1.5 * PAGE_FONT_SIZE)
    y = PAGE_MARGIN
    paragraph = 0
    while y < height - PAGE_MARGIN:
        for line in textwrap.wrap(PAGE_TEXT[paragraph % len(PAGE_TEXT)], PAGE_LINE_LENGTH):
            if y < height - PAGE_MARGIN:
                draw.text((PAGE_MARGIN, y), line, fill="black", font=font)
            y += line_height
        y += line_height
        paragraph += 1
    return np.array(page)


def plain_image():
    """An image of one flat colour."""
    return np.full((*PLAIN_SIZE, 3), PLAIN_COLOUR, dtype=np.uint8)


def make_changed_folder():
    """Folder 10: changed copies of The Starry Night, a plain colour and a page of text."""
    folder = DEMO_DIR / "10_changed_and_not_paintings"
    folder.mkdir(parents=True)
    painting = load_rgb(DATASET_DIR / "van_gogh" / f"{STARRY_NIGHT}.jpg")
    for change, image in changed_copies(painting).items():
        save_png(image, folder / f"{STARRY_NIGHT}__{change}.png")
    save_png(plain_image(), folder / "plain-colour.png")
    save_png(text_page(), folder / "page-of-text.png")


def make_folders():
    """Build folders 01 to 10 again; the phone folder is only created if it is missing."""
    for name in FOLDERS:
        if name != PHONE_FOLDER and (DEMO_DIR / name).exists():
            shutil.rmtree(DEMO_DIR / name)
    (DEMO_DIR / PHONE_FOLDER).mkdir(parents=True, exist_ok=True)

    queries = pd.read_csv(RESULTS_DIR / "recognition_queries.csv")
    queries = queries[queries["split"] == "test"]
    make_test_folders()
    make_unused_folder()
    make_other_painters_folder()
    make_leonardo_folder()
    make_sketches_folder()
    make_known_folder(queries)
    make_unknown_folder(queries)
    make_hard_folder()
    make_changed_folder()


# =============================================================================
# THE EXPECTED ANSWERS
# =============================================================================

def true_painter(path):
    """The painter in the file name: a class name, another painter, or None for no painting."""
    if "_" not in path.stem:
        return None
    artist = path.stem.split("_")[0]
    return ARTIST_CLASSES.get(artist, artist)


def painter_columns(label, probabilities, outside, painter):
    """The classifier's answer for one image as columns of expected.csv."""
    columns = {"predicted_painter": label, "outside_training": outside}
    for name in CLASS_NAMES:
        columns[f"p_{name}"] = round(probabilities[name], 4)
    if painter in CLASS_NAMES:
        columns["right"] = label == painter
    return columns


def saved_answers(paths, train_range):
    """The painter of the test paintings, from the tables in results/.

    Recognition has no saved answer for them: they are gallery paintings, so
    each one would only be found as itself.
    """
    probabilities = pd.read_csv(RESULTS_DIR / "test_probabilities.csv").set_index("image_id")
    features = load_features("test").set_index("image_id")
    rows = []
    for path in paths:
        saved = probabilities.loc[path.stem]
        by_class = {name: saved[f"p_{name}"] for name in CLASS_NAMES}
        outside = len(outside_features(features.loc[path.stem], train_range))
        rows.append(painter_columns(saved["svm_prediction"], by_class, outside, saved["label"]))
    return rows


def fresh_answers(paths, train_range):
    """The painter and the recognised painting of every image, from the real pipeline."""
    model = joblib.load(MODEL_PATH)
    painters = Parallel(n_jobs=-1)(delayed(painter_answer)(path, model) for path in paths)
    matches = Parallel(n_jobs=-1)(delayed(match_query)(path) for path in paths)
    rows = []
    for path, (label, probabilities, features, _), match in zip(paths, painters, matches):
        row = {
            "recognised_as": decide([(match["best_id"], match["best_inliers"])], MIN_RECOGNITION_INLIERS),
            "inliers": match["best_inliers"],
            "runner_up_inliers": match["second_inliers"],
        }
        if label is not None:
            outside = len(outside_features(features, train_range))
            row.update(painter_columns(label, probabilities, outside, true_painter(path)))
        rows.append(row)
    return rows


def expected_answers():
    """One row per image of folders 01 to 10, with the columns EXPECTED_COLUMNS."""
    train_range = training_profiles(pd.read_csv(RESULTS_DIR / "features.csv"))["train_range"]
    saved_paths = []
    fresh_paths = []
    for folder in FOLDERS:
        if folder in ["01_test_paintings", "02_picked_from_test"]:
            saved_paths.extend(find_images(DEMO_DIR / folder))
        elif folder != PHONE_FOLDER:
            fresh_paths.extend(find_images(DEMO_DIR / folder))

    paths = saved_paths + fresh_paths
    rows = saved_answers(saved_paths, train_range) + fresh_answers(fresh_paths, train_range)
    for path, row in zip(paths, rows):
        inside_demo = path.relative_to(DEMO_DIR)
        row["folder"] = inside_demo.parts[0]
        row["file"] = inside_demo.relative_to(inside_demo.parts[0]).as_posix()
        row["true_painter"] = true_painter(path)
    table = pd.DataFrame(rows, columns=EXPECTED_COLUMNS)
    # Int64 keeps whole numbers although some images have no value.
    whole = ["inliers", "runner_up_inliers", "outside_training"]
    return table.astype({name: "Int64" for name in whole})


# =============================================================================
# THE GUIDE
# =============================================================================

def summary_line(rows, gallery_ids):
    """The result of some images in one line, from their rows of expected.csv."""
    parts = []
    judged = rows[rows["right"].notna()]
    if len(judged) > 0:
        parts.append(f"right painter: {int(judged['right'].sum())} of {len(judged)}")
    others = rows[rows["right"].isna() & rows["predicted_painter"].notna()]
    if len(others) > 0:
        counts = others["predicted_painter"].value_counts()
        named = ", ".join(f"{PAINTER_NAMES[name]} {counts[name]}" for name in CLASS_NAMES if name in counts)
        parts.append(f"not by one of the three painters, named: {named}")

    searched = rows[rows["recognised_as"].notna()]
    painting_ids = [Path(file).stem.split("__")[0] for file in searched["file"]]
    in_gallery = pd.Series([name in gallery_ids for name in painting_ids], index=searched.index, dtype=bool)
    recognised = searched["recognised_as"] == pd.Series(painting_ids, index=searched.index, dtype=object)
    if in_gallery.any():
        parts.append(f"recognised: {int(recognised[in_gallery].sum())} of {int(in_gallery.sum())}")
    if (~in_gallery).any():
        unknown = searched.loc[~in_gallery, "recognised_as"] == UNKNOWN
        parts.append(f"answered unknown, correctly: {int(unknown.sum())} of {len(unknown)}")
    too_small = int((searched["predicted_painter"].isna()).sum())
    if too_small > 0:
        parts.append(f"too small for the painter: {too_small}")
    return "; ".join(parts)


def result_lines(rows, gallery_ids):
    """One line for a folder, then one for each of its subfolders."""
    lines = [f"**Result ({len(rows)} images):** {summary_line(rows, gallery_ids)}"]
    subfolders = rows["file"].str.rpartition("/")[0]
    for name, members in rows.groupby(subfolders):
        if name:
            lines.append(f"- `{name}/` ({len(members)}): {summary_line(members, gallery_ids)}")
    return lines


def read_notes(text):
    """Split notes into their sections: {heading: text}."""
    notes = {}
    for section in ("\n" + text).split("\n## ")[1:]:
        heading, _, body = section.partition("\n")
        notes[heading.strip()] = body.strip()
    return notes


def guide_text(expected, gallery_ids, notes):
    """DEMO.md: commands, one section per folder, the other notes and the setup."""
    lines = [
        "# BrushPrint demo", "",
        "Run from the project folder, with the environment active:", "",
        "```bash",
        "python scripts/demo.py classify <image or folder>    # who painted it (SVM only)",
        "python scripts/demo.py recognise <image or folder>   # which known painting it is",
        "python scripts/demo.py pick [folder]                 # a random image, with its command",
        "```", "",
        f"Web console (JPEG or PNG, one image at a time): {WEB_ADDRESS}", "",
        "The expected answer for every image is in `expected.csv`.", "",
    ]
    for folder, (question, commands) in FOLDERS.items():
        lines.extend([f"## {folder}", "", f"{question} (`{'`, `'.join(commands)}`)", ""])
        rows = expected[expected["folder"] == folder]
        if len(rows) > 0:
            lines.extend([*result_lines(rows, gallery_ids), ""])
        else:
            lines.extend(["Put JPEG or PNG photos here.", ""])
        if folder in notes:
            lines.extend([notes[folder], ""])
    for heading, body in notes.items():
        if heading not in FOLDERS:
            lines.extend([f"## {heading}", "", body, ""])
    lines.extend([
        "## Setup on another computer", "",
        "1. Clone the repository, then `python3.12 -m venv .venv`, `source .venv/bin/activate` and "
        "`pip install -r requirements.txt`.",
        "2. Copy `output/models/` and `output/gallery/` from a computer that has them.",
        "3. Unzip `demo.zip` inside `output/`, so the images are in `output/demo/`.",
        "4. Only the match figures of `recognise` also need the gallery images: `output/dataset/`, and "
        "`Data/wikiart/` for the Leonardo paintings. Without them it answers, but draws no figure.",
        "5. Open the web console once beforehand, so the browser has it saved.",
        "",
    ])
    return "\n".join(lines)


def write_zip():
    """Put output/demo/ in one file. The same images always give the same bytes."""
    with zipfile.ZipFile(ZIP_PATH, "w") as archive:
        # An empty folder is not stored by itself.
        archive.writestr(zipfile.ZipInfo(f"demo/{PHONE_FOLDER}/"), "")
        for path in sorted(DEMO_DIR.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                # ZipInfo has a fixed date, unlike ZipFile.write. The images
                # are already compressed, so they are only stored.
                info = zipfile.ZipInfo(f"demo/{path.relative_to(DEMO_DIR).as_posix()}")
                info.external_attr = 0o644 << 16
                archive.writestr(info, path.read_bytes())


def main():
    """Build the demo folder, its expected answers, its guide and the zip file."""
    start = time.time()
    make_folders()
    expected = expected_answers()
    expected.to_csv(EXPECTED_CSV, index=False)

    gallery_ids = set(pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME)["painting_id"])
    notes = read_notes(NOTES_PATH.read_text(encoding="utf-8")) if NOTES_PATH.exists() else {}
    GUIDE_PATH.write_text(guide_text(expected, gallery_ids, notes), encoding="utf-8")
    write_zip()

    for folder in FOLDERS:
        print(f"{folder}: {len(find_images(DEMO_DIR / folder))} images")
        rows = expected[expected["folder"] == folder]
        if len(rows) > 0:
            print("  " + "\n  ".join(result_lines(rows, gallery_ids)))
    print(f"{ZIP_PATH}: {ZIP_PATH.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
