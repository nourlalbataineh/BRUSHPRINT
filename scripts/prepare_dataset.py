"""Build a clean, balanced three-painter dataset from the WikiArt archive.

Run from the project folder with:   .venv/bin/python scripts/prepare_dataset.py

The script copies images out of the archive, removes unsuitable ones in nine
ordered steps, and writes the final images plus the tables and figures needed
for the report. See main() at the bottom for the order of the steps.
"""

import csv
import random
import re
import shutil
import sys
import textwrap
from pathlib import Path

import imagehash
import matplotlib

# The Agg backend draws straight to files. It is selected before pyplot is
# imported so the script also works with no display attached.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageStat

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import FIGURE_DPI, FIGURE_FONTS, FIGURE_WIDTH  # noqa: E402


# =============================================================================
# SETTINGS
# =============================================================================

# Paths are built from this file's location so the script behaves the same no
# matter which folder it is started from. The file lives in scripts/, so the
# project folder is one level up.
PROJECT_DIR = Path(__file__).resolve().parent.parent
WIKIART_DIR = PROJECT_DIR / "Data" / "wikiart"
LABELS_CSV = WIKIART_DIR / "wclasses.csv"

# Test mode processes a small sample and stops after step 6. It writes to its
# own folder so that a test can never overwrite the results of a full run.
TEST_MODE = False
TEST_IMAGES_PER_PAINTER = 30

if TEST_MODE:
    OUTPUT_DIR = PROJECT_DIR / "output_test"
else:
    OUTPUT_DIR = PROJECT_DIR / "output"

# This file holds human decisions, so it must live OUTSIDE OUTPUT_DIR:
# OUTPUT_DIR is wiped on every run and the decisions would be lost.
MANUAL_EXCLUDE_FILE = PROJECT_DIR / "config" / "manual_exclude.txt"

# Exclusions suggested for human confirmation, one "file_name  # reason" per
# line. They only draw red borders on the review sheets and remove nothing;
# an image leaves the dataset only once it is copied into MANUAL_EXCLUDE_FILE.
PROPOSED_EXCLUSIONS_FILE = PROJECT_DIR / "proposed_exclusions_round2.txt"

# Rebuilding OUTPUT_DIR deletes it. This marker proves a folder was created by
# this script, so a mistyped path can never wipe an unrelated folder.
OUTPUT_MARKER = ".created_by_prepare_dataset"

# Maps the artist slug at the start of each file name to our class name.
PAINTERS = {
    "vincent-van-gogh": "van_gogh",
    "claude-monet": "monet",
    "rembrandt": "rembrandt",
}
CLASS_NAMES = ["van_gogh", "monet", "rembrandt"]

# wclasses.csv stores genres as numbers. This table comes from the $classes
# array in the archive's own classes.php; it is not a guess.
GENRE_NAMES = {
    "129": "abstract_painting",
    "130": "cityscape",
    "131": "genre_painting",
    "132": "illustration",
    "133": "landscape",
    "134": "nude_painting",
    "135": "portrait",
    "136": "religious_painting",
    "137": "sketch_and_study",
    "138": "still_life",
    "139": "unknown_genre",
}
IRRELEVANT_GENRES = ["sketch_and_study", "illustration"]

# Van Gogh's early Realism work looks completely different from his famous
# style, so only the Post-Impressionist period represents the class.
REQUIRED_STYLE_FOR_CLASS = {"van_gogh": "Post_Impressionism"}

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# Quality thresholds.
MIN_SIDE = 500
MIN_BYTES_PER_PIXEL = 0.05
HASH_DISTANCE = 6

# Pillow refuses images above 2 x this many pixels, as a guard against files
# that would exhaust memory. Its default limit is low enough to reject some
# genuine high-resolution scans, so we raise it. 250 million still protects
# the machine: the refusal point of 500 MP needs about 1.5 GB of memory.
MAX_IMAGE_PIXELS = 250_000_000

# Dataset size and split.
MIN_PER_CLASS = 200
MAX_PER_CLASS = 600
TEST_FRACTION = 0.20
SEED = 42

# Review sheets. These help a human decide and never remove anything, so the
# limits are generous: a false alarm costs one glance, a miss stays in the data.
# Every image below its class limit goes on that class's review sheet.
# Monet painted in bright colour, so 40 is already far below his normal range;
# drawings by the other two painters on warm-toned paper reach about 60-80.
SATURATION_REVIEW_LIMITS = {"van_gogh": 80, "monet": 40, "rembrandt": 80}
REVIEW_COLUMNS = 10
DUPLICATE_REVIEW_MAX_DISTANCE = 10
DUPLICATE_PAIRS_PER_ROW = 2

# Figures.
SAMPLE_GRID_COLUMNS = 4
SAMPLE_GRID_DPI = FIGURE_DPI
# Sizes in inches. The width is the report's text width (brushprint/config.py),
# so the figure prints at 100% and the label size stays as set.
SAMPLE_GRID_FIGURE_WIDTH = FIGURE_WIDTH
SAMPLE_GRID_GAP = 0.04
SAMPLE_GRID_LABEL_WIDTH = 0.22
SAMPLE_GRID_FONT_SIZE = 10
SAMPLE_GRID_FONTS = FIGURE_FONTS
DISPLAY_NAMES = {
    "van_gogh": "Vincent van Gogh",
    "monet": "Claude Monet",
    "rembrandt": "Rembrandt",
}

# Finds a year at the end of a title. The optional "-N" is there because the
# archive numbers repeated titles, as in "self-portrait-1660-2".
YEAR_PATTERN = r"-(\d{4})(-\d{1,2})?$"

# Finds the "(1)" that some file names carry just before the extension.
COPY_SUFFIX_PATTERN = r"\(\d+\)$"

METADATA_COLUMNS = [
    "image_id", "class", "artist", "title", "year", "style", "genre",
    "width", "height", "bytes_per_pixel", "phash", "split",
]


# =============================================================================
# SMALL HELPERS
# =============================================================================

def stop_with_error(message):
    """End the run with an error message."""
    # sys.exit with a text prints it and ends the run with a failure status,
    # so a problem can never be mistaken for a successful run.
    sys.exit(f"\nERROR: {message}")


def count_per_class(records):
    """Number of images of each class."""
    counts = {}
    for class_name in CLASS_NAMES:
        counts[class_name] = 0
    for record in records:
        counts[record["class"]] += 1
    return counts


def records_of_class(records, class_name):
    """The records of one class, in their original order."""
    selected = []
    for record in records:
        if record["class"] == class_name:
            selected.append(record)
    return selected


def stop_if_class_too_small(counts, step_title):
    """End the run if a class has fewer than MIN_PER_CLASS images."""
    # The brief's minimum applies at every step, but a 30-image test sample
    # is below it by design, so the check is skipped only in test mode.
    if TEST_MODE:
        return
    for class_name in CLASS_NAMES:
        if counts[class_name] < MIN_PER_CLASS:
            stop_with_error(
                f"after '{step_title}', class '{class_name}' has "
                f"{counts[class_name]} images, below MIN_PER_CLASS = {MIN_PER_CLASS}."
            )


def report_counts(step_title, records):
    """Print, check and return the number of images of each class after a step."""
    counts = count_per_class(records)
    print(f"\n{step_title}")
    for class_name in CLASS_NAMES:
        print(f"  {class_name:<10} {counts[class_name]:>5}")
    stop_if_class_too_small(counts, step_title)
    return counts


def append_to_removal_log(record, reason):
    """Add one removed image and its reason to removal_log.csv."""
    # Each removal is written immediately, so the log stays complete even if
    # a later step stops the run.
    with open(OUTPUT_DIR / "removal_log.csv", "a", newline="", encoding="utf-8") as log_file:
        csv.writer(log_file).writerow([record["file_name"], record["class"], reason])


def move_to_removed(record, reason):
    """Move an image to output/removed/<reason>/ and log it."""
    # Rejected images are moved, not deleted, so every decision can be checked
    # by eye afterwards.
    target_folder = OUTPUT_DIR / "removed" / reason
    target_folder.mkdir(parents=True, exist_ok=True)
    target_path = target_folder / record["file_name"]
    shutil.move(str(record["path"]), str(target_path))
    record["path"] = target_path
    append_to_removal_log(record, reason)


def open_as_rgb(path):
    """Read an image file as RGB."""
    # Files can be grayscale or CMYK. Converting first means every later
    # calculation receives the same three channels whatever the file stores.
    # The file on disk is left alone: re-saving a JPEG would compress it again
    # and damage the brushstroke detail this project depends on.
    with Image.open(path) as image:
        return image.convert("RGB")


def make_square_thumbnail(path, size):
    """A small copy of a painting, centred on a white square."""
    # Paintings have different shapes. Centring each one on a white square
    # gives every grid cell the same size, without cropping the painting.
    picture = open_as_rgb(path)
    picture.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), "white")
    left = (size - picture.width) // 2
    top = (size - picture.height) // 2
    canvas.paste(picture, (left, top))
    return canvas


def hide_axis_frame(axis):
    """Hide the ticks and the frame of a plot, but keep its labels."""
    # axis.axis("off") would also hide the text labels we need, so only the
    # ticks and the frame are hidden.
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def get_file_name(record):
    """Sort key: the file name."""
    return record["file_name"]


def get_shorter_side(record):
    """Sort key: the shorter side in pixels."""
    return min(record["width"], record["height"])


def keep_priority(record):
    """Sort key that puts the best copy of a duplicated painting first."""
    # Most pixels first, as the brief requires. On a tie the shorter name wins
    # so "x.jpg" is preferred to "x(1).jpg", and the name itself makes the
    # order fully repeatable.
    pixels = record["width"] * record["height"]
    return (-pixels, len(record["file_name"]), record["file_name"])


def saturation_sort_key(record):
    """Sort key: the least saturated image first."""
    # Fully grey images all score exactly 0, so the name settles those ties
    # and keeps the review sheet the same between runs.
    return (record["saturation"], record["file_name"])


def parse_title_and_year(file_name):
    """Read the title and the year ("" if there is none) from a WikiArt file name."""
    stem = Path(file_name).stem
    # Only the first "_" separates the artist from the title; some titles
    # contain more, as in "rembrandt_not_detected_220255".
    title_slug = stem.split("_", 1)[1]
    # The "(1)" must go first, otherwise it hides a year just before it.
    title_slug = re.sub(COPY_SUFFIX_PATTERN, "", title_slug)

    year = ""
    match = re.search(YEAR_PATTERN, title_slug)
    if match is not None:
        year = match.group(1)
        title_slug = title_slug[:match.start()]

    title = title_slug.replace("-", " ").replace("_", " ")
    return title, year


# =============================================================================
# PREPARATION
# =============================================================================

def rebuild_output_dir():
    """Delete the results of an earlier run and create empty output folders."""
    output = OUTPUT_DIR.resolve()
    archive = WIKIART_DIR.resolve()

    # These guards come first because the next lines delete a folder tree.
    if output == archive or archive in output.parents or output in archive.parents:
        stop_with_error("OUTPUT_DIR overlaps WIKIART_DIR. The archive must never be touched.")
    if output in MANUAL_EXCLUDE_FILE.resolve().parents:
        stop_with_error("MANUAL_EXCLUDE_FILE is inside OUTPUT_DIR and would be deleted.")

    if output.exists():
        folder_is_empty = not any(output.iterdir())
        if not folder_is_empty and not (output / OUTPUT_MARKER).exists():
            stop_with_error(f"{output} was not created by this script, so it will not be wiped.")
        # Results from an earlier run must not leak into this one. This is the
        # only deletion in the script, and it only touches generated copies.
        shutil.rmtree(output)

    (output / "dataset").mkdir(parents=True)
    (output / OUTPUT_MARKER).touch()
    for class_name in CLASS_NAMES:
        (output / "dataset" / class_name).mkdir()

    with open(output / "removal_log.csv", "w", newline="", encoding="utf-8") as log_file:
        csv.writer(log_file).writerow(["file", "class", "reason"])


def load_genre_codes():
    """Read the archive's label file: {"Style/name.jpg": genre number}."""
    # Everything is read as text so that a blank or malformed value stays
    # visible instead of being converted to a number or NaN.
    table = pd.read_csv(LABELS_CSV, dtype=str, keep_default_na=False)

    genre_code_by_file = {}
    for _, row in table.iterrows():
        genre_code_by_file[row["file"]] = row["genre"]
    return genre_code_by_file


def find_painter_images():
    """List every image of the three painters in the archive."""
    # The walk starts from the disk, not the CSV, so that an image without a
    # label is noticed and logged instead of being silently skipped.
    images_by_artist = {}
    for artist in PAINTERS:
        images_by_artist[artist] = []

    for style_folder in sorted(WIKIART_DIR.iterdir()):
        if not style_folder.is_dir():
            continue
        for path in sorted(style_folder.iterdir()):
            # Hidden names include the "._x.jpg" files macOS leaves behind.
            if path.name.startswith(".") or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            # Comparing the whole slug, not just the start of the name, stops
            # a different painter such as "rembrandt-peale" from matching.
            artist = path.name.split("_", 1)[0]
            if artist in PAINTERS:
                images_by_artist[artist].append({
                    "source_path": path,
                    "file_name": path.name,
                    "style": style_folder.name,
                    "artist": artist,
                    "class": PAINTERS[artist],
                })

    images = []
    for artist in PAINTERS:
        painter_images = images_by_artist[artist]
        if TEST_MODE:
            # A random sample, because the first 30 alphabetically would all
            # come from one style folder and never exercise the style rule.
            painter_images = random.Random(SEED).sample(painter_images, TEST_IMAGES_PER_PAINTER)
        images.extend(painter_images)
    return images


# =============================================================================
# THE NINE STEPS
# =============================================================================

def step1_collect(images):
    """Copy the images into output/dataset/<class>/."""
    records = []
    for image in images:
        target_path = OUTPUT_DIR / "dataset" / image["class"] / image["file_name"]
        # All style folders are merged into one class folder, so two files
        # with one name would silently overwrite each other without this.
        if target_path.exists():
            stop_with_error(f"two source images share the name {image['file_name']}.")
        # copy2 reads the archive and writes only to OUTPUT_DIR.
        shutil.copy2(image["source_path"], target_path)
        image["path"] = target_path
        records.append(image)
    return records


def step2_remove_irrelevant(records, genre_code_by_file):
    """Remove sketches, illustrations, unlabelled files and early Van Gogh works."""
    kept = []
    removed_counts = {}
    for record in records:
        # The CSV identifies files as "Style/name.jpg".
        label_key = f"{record['style']}/{record['file_name']}"
        genre = GENRE_NAMES.get(genre_code_by_file.get(label_key))
        record["genre"] = genre

        required_style = REQUIRED_STYLE_FOR_CLASS.get(record["class"])

        reason = None
        if genre is None:
            # Without a genre we cannot tell whether the work is a sketch.
            reason = "missing_label"
        elif genre in IRRELEVANT_GENRES:
            reason = genre
        elif required_style is not None and record["style"] != required_style:
            reason = f"not_{required_style}"

        if reason is None:
            kept.append(record)
        else:
            move_to_removed(record, reason)
            removed_counts[reason] = removed_counts.get(reason, 0) + 1

    for reason, count in sorted(removed_counts.items()):
        print(f"  removed as {reason}: {count}")
    return kept


def read_file_name_list(path):
    """Read the file names of a decision file, without the reasons."""
    # Both decision files use "file_name  # reason". Everything after "#" is
    # for humans, so a line holding only a comment yields no name.
    # utf-8-sig also accepts the invisible marker some editors put at the
    # start of a text file, which would otherwise corrupt the first name.
    names = set()
    with open(path, encoding="utf-8-sig") as list_file:
        for line in list_file:
            name = line.split("#")[0].strip()
            if name != "":
                names.add(name)
    return names


def step3_remove_manual_exclusions(records):
    """Remove the images listed in manual_exclude.txt; returns (kept, excluded)."""
    if not MANUAL_EXCLUDE_FILE.exists():
        MANUAL_EXCLUDE_FILE.touch()
    names_to_exclude = read_file_name_list(MANUAL_EXCLUDE_FILE)
    names_found = set()

    kept = []
    excluded = []
    for record in records:
        if record["file_name"] in names_to_exclude:
            record["manually_excluded"] = True
            move_to_removed(record, "manual_exclusion")
            names_found.add(record["file_name"])
            excluded.append(record)
        else:
            record["manually_excluded"] = False
            kept.append(record)

    # A typo here would silently leave an etching in the dataset.
    for name in sorted(names_to_exclude - names_found):
        print(f"  WARNING: not found (typo, or already removed in step 2): {name}")
    print(f"  removed as manual_exclusion: {len(names_found)}")
    return kept, excluded


def read_image_size(path):
    """Return (width, height, problem); problem is None for a good image."""
    try:
        with Image.open(path) as image:
            # Image.open only reads the header. load() decodes every pixel,
            # which is the only way to discover a truncated file.
            image.load()
            return image.width, image.height, None
    except Image.DecompressionBombError:
        return None, None, "too_large"
    except Exception:
        # Pillow raises many exception types for damaged files. For this step
        # the cause is irrelevant: any failure means the image is unusable.
        return None, None, "corrupted"


def step4_remove_corrupted(records):
    """Remove files that cannot be decoded and store the size of the others."""
    kept = []
    removed_counts = {"corrupted": 0, "too_large": 0}
    for record in records:
        width, height, problem = read_image_size(record["path"])
        if problem is None:
            record["width"] = width
            record["height"] = height
            record["bytes_per_pixel"] = record["path"].stat().st_size / (width * height)
            kept.append(record)
        else:
            move_to_removed(record, problem)
            removed_counts[problem] += 1

    print(f"  removed as corrupted: {removed_counts['corrupted']}")
    print(f"  removed as too_large: {removed_counts['too_large']}")
    return kept


def step5_remove_low_quality(records):
    """Remove images that are too small or too heavily compressed."""
    kept = []
    fails_side = 0
    fails_bytes = 0
    fails_both = 0
    for record in records:
        side_is_low = get_shorter_side(record) < MIN_SIDE
        bytes_are_low = record["bytes_per_pixel"] < MIN_BYTES_PER_PIXEL

        # Each rule is counted on its own, so the printed numbers show what
        # each threshold does even for an image that fails both.
        if side_is_low:
            fails_side += 1
        if bytes_are_low:
            fails_bytes += 1
        if side_is_low and bytes_are_low:
            fails_both += 1

        if side_is_low:
            move_to_removed(record, "low_resolution")
        elif bytes_are_low:
            move_to_removed(record, "low_bytes_per_pixel")
        else:
            kept.append(record)

    print(f"  rule MIN_SIDE < {MIN_SIDE}: {fails_side} images")
    print(f"  rule MIN_BYTES_PER_PIXEL < {MIN_BYTES_PER_PIXEL}: {fails_bytes} images")
    print(f"  failing both rules (counted in each line above): {fails_both} images")
    return kept


def compute_phashes(records):
    """Store the perceptual hash of every image in its record."""
    for record in records:
        record["phash"] = imagehash.phash(open_as_rgb(record["path"]))


def remove_label_conflicts(records):
    """Remove both images when two painters share the same picture."""
    # The same picture under two painters means at least one label is wrong,
    # and we cannot tell which, so neither image can be trusted.
    conflicted_names = set()
    for first_index in range(len(records)):
        first = records[first_index]
        for second_index in range(first_index + 1, len(records)):
            second = records[second_index]
            if first["class"] != second["class"]:
                if first["phash"] - second["phash"] <= HASH_DISTANCE:
                    conflicted_names.add(first["file_name"])
                    conflicted_names.add(second["file_name"])

    kept = []
    for record in records:
        if record["file_name"] in conflicted_names:
            move_to_removed(record, "label_conflict")
        else:
            kept.append(record)
    print(f"  removed as label_conflict: {len(conflicted_names)}")
    return kept


def remove_same_class_duplicates(records):
    """Keep only the best copy of each painting within a class."""
    # Visiting the best copies first means that when an image matches one
    # already kept, the kept one is by construction the better copy. Comparing
    # only with kept images also stops a chain A~B~C from removing C when C
    # does not actually resemble A.
    kept = []
    removed_count = 0
    for class_name in CLASS_NAMES:
        kept_in_class = []
        for record in sorted(records_of_class(records, class_name), key=keep_priority):
            is_duplicate = False
            for kept_record in kept_in_class:
                if record["phash"] - kept_record["phash"] <= HASH_DISTANCE:
                    is_duplicate = True
                    break
            if is_duplicate:
                move_to_removed(record, "duplicate")
                removed_count += 1
            else:
                kept_in_class.append(record)
        kept.extend(kept_in_class)
    print(f"  removed as duplicate: {removed_count}")
    return kept


def step6_remove_duplicates(records):
    """Remove label conflicts and duplicates, found by perceptual hash."""
    compute_phashes(records)
    # Conflicts are resolved first: if a conflicted image were kept as the
    # "best copy" of a group, it would wrongly remove its same-class copies.
    records = remove_label_conflicts(records)
    return remove_same_class_duplicates(records)


def compute_mean_saturation(path):
    """Mean HSV saturation of an image (0-255)."""
    # Etchings are ink on paper, so they have almost no colour saturation.
    # The S channel of HSV measures exactly that, independent of brightness.
    saturation_channel = open_as_rgb(path).convert("HSV").getchannel("S")
    return ImageStat.Stat(saturation_channel).mean[0]


def draw_review_image(axis, record, caption):
    """Draw one image with its caption in a cell of a review sheet."""
    axis.set_visible(True)
    axis.imshow(make_square_thumbnail(record["path"], 300))
    hide_axis_frame(axis)
    axis.set_xlabel(caption, fontsize=5)


def draw_red_border(axis):
    """Mark a cell of a review sheet with a red border."""
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("red")
        spine.set_linewidth(3)


def make_empty_review_grid(row_count, column_count, cell_width, cell_height):
    """Create a review sheet of hidden cells; returns the figure and its cells."""
    figure, axes = plt.subplots(
        row_count, column_count,
        figsize=(column_count * cell_width, row_count * cell_height),
        squeeze=False,
    )
    # squeeze=False keeps a grid even with one row, so flatten always works.
    all_axes = axes.flatten()
    # Cells are hidden until used, so a part-filled last row stays blank.
    for axis in all_axes:
        axis.set_visible(False)
    figure.subplots_adjust(hspace=0.35, wspace=0.08)
    return figure, all_axes


def save_review_figure(figure, file_name):
    """Save a review sheet in the output folder."""
    # bbox_inches="tight" keeps captions on the outer rows inside the image.
    # tight_layout would do the same but takes minutes on a grid this large.
    figure.savefig(OUTPUT_DIR / file_name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_saturation_sheet(class_name, members, proposed_names):
    """Draw the low-saturation images of one class on a review sheet."""
    row_count = (len(members) + REVIEW_COLUMNS - 1) // REVIEW_COLUMNS
    figure, all_axes = make_empty_review_grid(row_count, REVIEW_COLUMNS, 2.0, 2.6)

    for index in range(len(members)):
        record = members[index]
        # The name is wrapped, never shortened: it must be exact to be copied
        # into manual_exclude.txt.
        caption = "\n".join(textwrap.wrap(record["file_name"], 38))
        caption = caption + f"\nsaturation {record['saturation']:.1f}"
        draw_review_image(all_axes[index], record, caption)
        if record["file_name"] in proposed_names:
            draw_red_border(all_axes[index])

    save_review_figure(figure, f"review_low_saturation_{class_name}.png")


def step7a_save_saturation_review(records):
    """Save the review sheets that help to spot etchings and drawings."""
    # The file is optional: with no proposals the sheets just have no borders.
    proposed_names = set()
    if PROPOSED_EXCLUSIONS_FILE.exists():
        proposed_names = read_file_name_list(PROPOSED_EXCLUSIONS_FILE)

    for class_name in SATURATION_REVIEW_LIMITS:
        limit = SATURATION_REVIEW_LIMITS[class_name]
        members = []
        for record in records_of_class(records, class_name):
            record["saturation"] = compute_mean_saturation(record["path"])
            if record["saturation"] < limit:
                members.append(record)
        members.sort(key=saturation_sort_key)

        print(f"  {class_name}: {len(members)} images below saturation {limit}")
        if len(members) > 0:
            save_saturation_sheet(class_name, members, proposed_names)


def hash_readable_excluded_images(manually_excluded):
    """Hash the manually excluded images that can be read, and return them."""
    # Excluded images stay on the duplicate sheet so that each exclusion can
    # still be checked against its partner. Step 3 runs before the corruption
    # check, so an excluded file may be unreadable and has to be skipped here.
    readable = []
    for record in manually_excluded:
        width, height, problem = read_image_size(record["path"])
        if problem is None:
            record["phash"] = imagehash.phash(open_as_rgb(record["path"]))
            readable.append(record)
    return readable


def find_near_duplicate_pairs(records):
    """Pairs whose hash distance is just above the duplicate limit, the closest first."""
    # Sorting first makes the pair numbering the same on every run.
    ordered = sorted(records, key=get_file_name)

    pairs = []
    for first_index in range(len(ordered)):
        first = ordered[first_index]
        for second_index in range(first_index + 1, len(ordered)):
            second = ordered[second_index]
            distance = int(first["phash"] - second["phash"])
            # Pairs at or below HASH_DISTANCE were already handled in step 6.
            # The review covers the band just above it, where the hash alone
            # cannot separate two photos of one work from two similar works.
            if HASH_DISTANCE < distance <= DUPLICATE_REVIEW_MAX_DISTANCE:
                both_excluded = first["manually_excluded"] and second["manually_excluded"]
                if not both_excluded:
                    pairs.append((distance, first, second))
    pairs.sort(key=duplicate_pair_sort_key)
    return pairs


def duplicate_pair_sort_key(pair):
    """Sort key: the closest pair first, then by file name."""
    distance, first, second = pair
    return (distance, first["file_name"], second["file_name"])


def duplicate_caption(record):
    """The file name, with a note if the image is manually excluded."""
    caption = "\n".join(textwrap.wrap(record["file_name"], 52))
    if record["manually_excluded"]:
        caption = caption + "\n[in manual_exclude.txt]"
    return caption


def save_duplicate_review_sheet(pairs):
    """Draw the near-duplicate pairs side by side on a review sheet."""
    row_count = (len(pairs) + DUPLICATE_PAIRS_PER_ROW - 1) // DUPLICATE_PAIRS_PER_ROW
    column_count = DUPLICATE_PAIRS_PER_ROW * 2
    figure, all_axes = make_empty_review_grid(row_count, column_count, 2.8, 3.5)

    for pair_index in range(len(pairs)):
        distance, first, second = pairs[pair_index]
        left_axis = all_axes[pair_index * 2]
        right_axis = all_axes[pair_index * 2 + 1]
        draw_review_image(left_axis, first, duplicate_caption(first))
        draw_review_image(right_axis, second, duplicate_caption(second))
        # The pair number links the picture to its written verdict.
        title = f"Pair {pair_index + 1}, distance {distance}"
        left_axis.set_title(title, fontsize=8, fontweight="bold")
        right_axis.set_title(title, fontsize=8, fontweight="bold")

    save_review_figure(figure, "review_duplicates.png")


def step7b_save_duplicate_review(records, manually_excluded):
    """Save the review sheet of near-duplicate pairs."""
    readable_excluded = hash_readable_excluded_images(manually_excluded)
    pairs = find_near_duplicate_pairs(records + readable_excluded)
    print(f"  pairs at Hamming distance {HASH_DISTANCE + 1}-{DUPLICATE_REVIEW_MAX_DISTANCE}: {len(pairs)}")
    if len(pairs) > 0:
        save_duplicate_review_sheet(pairs)


def step8_balance_by_resolution(records, smallest_class_size):
    """Keep the same number of images per class, the largest first; the rest go to unused/."""
    n_per_class = min(smallest_class_size, MAX_PER_CLASS)
    if n_per_class < MIN_PER_CLASS:
        stop_with_error(f"N_PER_CLASS = {n_per_class} is below MIN_PER_CLASS = {MIN_PER_CLASS}.")
    print(f"  N_PER_CLASS = {n_per_class}")

    kept = []
    for class_name in CLASS_NAMES:
        # Names are sorted first so the shuffle always starts from the same
        # order, which is what makes SEED reproduce the same selection.
        candidates = sorted(records_of_class(records, class_name), key=get_file_name)
        random.Random(SEED).shuffle(candidates)
        # Python's sort is stable: images with equal shorter sides keep their
        # shuffled order, which is exactly a random tie-break.
        candidates.sort(key=get_shorter_side, reverse=True)

        kept.extend(candidates[:n_per_class])

        unused_folder = OUTPUT_DIR / "unused" / class_name
        unused_folder.mkdir(parents=True, exist_ok=True)
        for record in candidates[n_per_class:]:
            target_path = unused_folder / record["file_name"]
            shutil.move(str(record["path"]), str(target_path))
            record["path"] = target_path

    return kept, n_per_class


def step9_assign_split(records):
    """Assign each image to the train or test split, separately inside each class."""
    for class_name in CLASS_NAMES:
        members = sorted(records_of_class(records, class_name), key=get_file_name)
        random.Random(SEED).shuffle(members)

        # Splitting inside each class gives the same class balance in both
        # train and test.
        test_count = round(len(members) * TEST_FRACTION)
        for index in range(len(members)):
            if index < test_count:
                members[index]["split"] = "test"
            else:
                members[index]["split"] = "train"
        print(f"  {class_name:<10} train {len(members) - test_count:>4}   test {test_count:>4}")


# =============================================================================
# OUTPUT FILES
# =============================================================================

def write_metadata(records):
    """Write metadata.csv, one row per image of the dataset."""
    rows = []
    for record in sorted(records, key=get_file_name):
        title, year = parse_title_and_year(record["file_name"])
        rows.append({
            "image_id": Path(record["file_name"]).stem,
            "class": record["class"],
            "artist": record["artist"],
            "title": title,
            "year": year,
            "style": record["style"],
            "genre": record["genre"],
            "width": record["width"],
            "height": record["height"],
            "bytes_per_pixel": round(record["bytes_per_pixel"], 4),
            "phash": str(record["phash"]),
            "split": record["split"],
        })
    pd.DataFrame(rows, columns=METADATA_COLUMNS).to_csv(OUTPUT_DIR / "metadata.csv", index=False)


def write_counts(before_counts, after_counts, n_per_class):
    """Write counts.csv, the class sizes before and after cleaning."""
    rows = []
    for class_name in CLASS_NAMES:
        rows.append({
            "class": class_name,
            "before_cleaning": before_counts[class_name],
            "after_cleaning": after_counts[class_name],
            "used_in_experiments": n_per_class,
        })
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "counts.csv", index=False)


def make_thumbnail_of_height(path, height):
    """A copy of a painting at a given height, with its proportions kept."""
    # The painting keeps its own shape, so nothing is cropped or stretched.
    picture = open_as_rgb(path)
    width = round(picture.width * height / picture.height)
    return picture.resize((width, height), Image.LANCZOS)


def choose_sample_grid_records(records):
    """Pick the paintings of the sample figure: one list per class, in CLASS_NAMES order."""
    # Sorting before sampling makes the choice depend only on SEED.
    rows = []
    for class_name in CLASS_NAMES:
        members = sorted(records_of_class(records, class_name), key=get_file_name)
        rows.append(random.Random(SEED).sample(members, SAMPLE_GRID_COLUMNS))
    return rows


def get_row_height(row_records, images_width):
    """The height at which a row of paintings fills the given width."""
    # At height h, a picture is h * (width / height) wide, so a whole row is
    # h * (sum of those ratios) plus the gaps. Solving that for h gives the
    # height at which the row fills images_width exactly.
    ratio_sum = 0
    for record in row_records:
        ratio_sum = ratio_sum + record["width"] / record["height"]
    space_for_pictures = images_width - SAMPLE_GRID_GAP * (len(row_records) - 1)
    return space_for_pictures / ratio_sum


def save_sample_grid(records):
    """Draw the sample figure, one row of paintings per class."""
    rows = choose_sample_grid_records(records)

    # The layout is computed in inches and placed by hand. Each row gets its
    # own height so that all rows are equally wide: a row of upright portraits
    # becomes taller, a row of wide landscapes shorter.
    images_left = SAMPLE_GRID_GAP + SAMPLE_GRID_LABEL_WIDTH + SAMPLE_GRID_GAP
    images_width = SAMPLE_GRID_FIGURE_WIDTH - images_left - SAMPLE_GRID_GAP
    row_heights = []
    for row_records in rows:
        row_heights.append(get_row_height(row_records, images_width))
    figure_height = SAMPLE_GRID_GAP + sum(row_heights) + SAMPLE_GRID_GAP * len(rows)
    figure_width = SAMPLE_GRID_FIGURE_WIDTH
    figure = plt.figure(figsize=(figure_width, figure_height), facecolor="white")

    # Matplotlib measures from the bottom, so rows are placed from the top down.
    row_top = figure_height - SAMPLE_GRID_GAP
    for row_index in range(len(rows)):
        row_height = row_heights[row_index]
        row_bottom = row_top - row_height
        height_in_pixels = round(row_height * SAMPLE_GRID_DPI)
        left = images_left
        for record in rows[row_index]:
            width = row_height * record["width"] / record["height"]
            # add_axes takes fractions of the figure size, not inches.
            axis = figure.add_axes([
                left / figure_width, row_bottom / figure_height,
                width / figure_width, row_height / figure_height,
            ])
            # The axes already has the picture's shape. aspect="auto" stops a
            # one-pixel rounding difference from leaving a hairline at the edge.
            picture = make_thumbnail_of_height(record["path"], height_in_pixels)
            axis.imshow(picture, aspect="auto")
            axis.axis("off")
            left = left + width + SAMPLE_GRID_GAP

        # The label is centred on the row's height, reading bottom to top.
        label_x = (SAMPLE_GRID_GAP + SAMPLE_GRID_LABEL_WIDTH / 2) / figure_width
        label_y = (row_bottom + row_height / 2) / figure_height
        figure.text(
            label_x, label_y, DISPLAY_NAMES[CLASS_NAMES[row_index]],
            rotation=90, ha="center", va="center",
            fontsize=SAMPLE_GRID_FONT_SIZE, fontfamily=SAMPLE_GRID_FONTS,
        )
        row_top = row_bottom - SAMPLE_GRID_GAP

    # No bbox_inches="tight": the margins above are exact and must not change.
    figure.savefig(OUTPUT_DIR / "sample_grid.png", dpi=SAMPLE_GRID_DPI, facecolor="white")
    plt.close(figure)


def print_final_table(records, before_counts, after_counts, n_per_class):
    """Print the class sizes and the number of removals for each reason."""
    print("\nFINAL TABLE")
    print(f"  {'class':<10} {'before':>7} {'after':>7} {'used':>6} {'train':>6} {'test':>6}")
    for class_name in CLASS_NAMES:
        members = records_of_class(records, class_name)
        test_count = 0
        for record in members:
            if record["split"] == "test":
                test_count += 1
        train_count = len(members) - test_count
        print(f"  {class_name:<10} {before_counts[class_name]:>7} {after_counts[class_name]:>7} "
              f"{len(members):>6} {train_count:>6} {test_count:>6}")

    # Counting from the log means this table reports what was really recorded.
    removal_counts = pd.read_csv(OUTPUT_DIR / "removal_log.csv")["reason"].value_counts()
    print("\nRemovals per reason")
    for reason in sorted(removal_counts.index):
        print(f"  {reason:<26} {removal_counts[reason]:>5}")

    # Step 8 stops the run if this is false, so reaching here confirms it.
    print(f"\nN_PER_CLASS = {n_per_class}, which is >= MIN_PER_CLASS = {MIN_PER_CLASS}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run the nine steps in order and write the result files."""
    # Must be set before any image is opened.
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

    if TEST_MODE:
        print(f"*** TEST MODE: {TEST_IMAGES_PER_PAINTER} images per painter, stops after step 6, "
              "MIN_PER_CLASS check skipped ***")

    rebuild_output_dir()
    genre_code_by_file = load_genre_codes()
    images = find_painter_images()

    records = step1_collect(images)
    before_counts = report_counts("Step 1 - Collected (before cleaning)", records)

    records = step2_remove_irrelevant(records, genre_code_by_file)
    report_counts("Step 2 - After removing irrelevant works", records)

    records, manually_excluded = step3_remove_manual_exclusions(records)
    report_counts("Step 3 - After manual exclusions", records)

    records = step4_remove_corrupted(records)
    report_counts("Step 4 - After removing corrupted files", records)

    records = step5_remove_low_quality(records)
    report_counts("Step 5 - After removing low quality images", records)

    records = step6_remove_duplicates(records)
    after_counts = report_counts("Step 6 - After removing duplicates (after cleaning)", records)

    if TEST_MODE:
        print("\nTEST MODE: stopping after step 6.")
        return

    print("\nStep 7 - Review sheets for etchings and near-duplicates")
    step7a_save_saturation_review(records)
    step7b_save_duplicate_review(records, manually_excluded)

    smallest_class_size = min(after_counts.values())
    print("\nStep 8 - Balancing by resolution")
    records, n_per_class = step8_balance_by_resolution(records, smallest_class_size)
    report_counts("Step 8 - Used in experiments", records)

    print("\nStep 9 - Train/test split")
    step9_assign_split(records)

    write_metadata(records)
    write_counts(before_counts, after_counts, n_per_class)
    save_sample_grid(records)
    print_final_table(records, before_counts, after_counts, n_per_class)
    print(f"\nDone. Results are in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
