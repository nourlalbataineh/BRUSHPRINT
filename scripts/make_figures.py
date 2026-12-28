"""Draw the report figures into figures/.

Run from the project folder with:
    .venv/bin/python scripts/make_figures.py            # every figure
    .venv/bin/python scripts/make_figures.py fig_3_1    # one figure

Each figure is drawn by one function at its size in the report (FIGURE_WIDTH)
and saved as a PNG at FIGURE_DPI with a white background. Figures use the
three example paintings in EXAMPLE_IMAGES.
"""

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

# The Agg backend draws straight to files, so no display is needed.
matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from skimage.exposure import rescale_intensity
from skimage.feature import hog
from sklearn.feature_selection import f_classif

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    BORDER_FRACTION,
    CLASS_NAMES,
    DATASET_DIR,
    EXAMPLE_IMAGES,
    FIGURE_DPI,
    FIGURE_FONT_SIZE,
    FIGURE_FONTS,
    FIGURE_WIDTH,
    FIGURES_DIR,
    GABOR_ANGLES,
    GABOR_WAVELENGTHS,
    GALLERY_DIR,
    HOG_CELL,
    HOG_ORIENTATIONS,
    METADATA_CSV,
    MIN_RECOGNITION_INLIERS,
    ORIENTATION_BINS,
    PAINTER_NAMES,
    PATCH_SIZE,
    PROJECT_DIR,
    QUERIES_DIR,
    RESULTS_DIR,
    SEED,
)
from brushprint.evaluation import best_model_name, painter_confusion  # noqa: E402
from brushprint.features import (  # noqa: E402
    LBP_BINS,
    feature_group,
    gabor_magnitude,
    lbp_codes,
    orientation_histogram,
)
from brushprint.filtering import (  # noqa: E402
    average_filter,
    equalize_clahe,
    equalize_global,
    gaussian_filter,
    gray_histogram,
    median_filter,
    sharpen,
)
from brushprint.preprocessing import (  # noqa: E402
    extract_patches,
    gradient_magnitude,
    load_rgb,
    preprocess,
)
from brushprint.recognition import GALLERY_CSV_NAME, match_picture  # noqa: E402
from brushprint.segmentation import adaptive_threshold, segment_patches  # noqa: E402

# Every figure is drawn at its size in the report, in the report's font, so
# the text prints at exactly the size set here.
plt.rcParams["font.family"] = FIGURE_FONTS
plt.rcParams["font.size"] = FIGURE_FONT_SIZE

# Space in a grid of pictures, in inches.
ROW_LABEL_WIDTH = 0.16  # left strip for the painter names
TITLE_HEIGHT = 0.30     # top strip for column titles of up to two lines
GAP = 0.03              # between pictures
MARGIN = 0.02           # right and bottom edges
# Histogram panels need room for their axis and tick labels.
HISTOGRAM_GAP = 0.10     # between panels
HISTOGRAM_RIGHT = 0.08   # right edge, for the last "255"
HISTOGRAM_BOTTOM = 0.14  # bottom strip for the gray-level tick labels

# One colour and one line style per painter in line charts. The colours are
# told apart with every common colour-vision deficiency; the line styles keep
# the classes apart in a black-and-white print.
CLASS_COLOURS = {"van_gogh": "#257de0", "monet": "#f47230", "rembrandt": "#00b894"}
CLASS_LINE_STYLES = {"van_gogh": "-", "monet": "--", "rembrandt": ":"}
CLASS_HISTOGRAMS_CSV = RESULTS_DIR / "class_gray_histograms.csv"
FEATURES_CSV = RESULTS_DIR / "features.csv"

# Feature groups for the separability chart (the same groups are compared in
# the evaluation). Colours differ from the painter colours, as bars here are
# features, not painters.
FEATURE_GROUP_COLOURS = {
    "Colour and intensity": "#f2a600",
    "Texture (LBP, GLCM, Gabor)": "#ee7fac",
    "Edges and strokes (HOG, Harris, strokes)": "#008a17",
}
N_TOP_FEATURES = 15

# Evaluation figures. The models in the order of the charts, with their labels.
MODEL_LABELS = {
    "baseline": "Baseline",
    "logistic_regression": "Logistic Regression",
    "knn": "k-NN",
    "svm_rbf": "SVM (RBF)",
    "random_forest": "Random Forest",
}
# A dark and a light blue also differ in a black-and-white print.
SCORE_COLOURS = {"accuracy": "#1f4e8c", "macro_f1": "#8fb8e8"}
EVIDENCE_COLOUR = "#1f4e8c"
N_IMPORTANT_FEATURES = 20
N_MISCLASSIFIED = 8

# Recognition figures. The examples are validation photos: three known
# paintings and one that is not in the gallery.
RECOGNITION_EXAMPLES = ["known_198", "known_026", "known_010", "unknown_108"]
MATCH_LINE_COLOUR = (0, 220, 60)  # RGB 0-255
MAX_MATCH_LINES = 40
CORRECT_COLOUR = "#1f4e8c"
FALSE_COLOUR = "#f2a600"
MISSED_COLOUR = "#c2185b"

# Stress test: panel title and tick label of each distortion.
STRESS_PANELS = {
    "keep_area": ("Area of the\npainting kept", "{:.0%}"),
    "long_side": ("Long side of\nthe photo (px)", "{:.0f}"),
    "corner_shift": ("Corner shift\n(part of the side)", "{:.2f}"),
    "blur_sigma": ("Blur \u03c3 (px)", "{:.0f}"),
    "jpeg_quality": ("JPEG quality", "{:.0f}"),
}

# HOG panel: the patch is faded so the HOG lines in one bright colour stand
# out on top of it, and the reader still sees which strokes they belong to.
HOG_PATCH_OPACITY = 0.4        # patch blended with white
HOG_LINE_COLOUR = (0.90, 0.0, 0.15)  # saturated red, RGB 0-1
# Line brightness is rescaled between two percentiles of the drawn pixels:
# at or below the lower one a line is hidden, at or above the upper one it
# has full strength. The values were compared by eye on the example patches:
# hiding the weakest 70% keeps the main directions without star-shaped cells,
# and full strength from the 90th percentile keeps lines visible in print.
HOG_LINE_LOWER_PERCENTILE = 70
HOG_LINE_UPPER_PERCENTILE = 90


def example_path(class_name):
    """Path of the example painting of a class."""
    return DATASET_DIR / class_name / f"{EXAMPLE_IMAGES[class_name]}.jpg"


def picture_grid(n_columns, row_aspects, column_gap=GAP, right=MARGIN, bottom=MARGIN):
    """Create a figure FIGURE_WIDTH wide with a grid of equal-width picture panels.

    row_aspects gives height / width of the pictures in each row, so each row
    is exactly as tall as its pictures and no space is wasted. column_gap,
    right and bottom are in inches; they are larger when panels have tick
    labels (histograms).
    Returns the figure and a 2-D array of axes.
    """
    panel_width = (FIGURE_WIDTH - ROW_LABEL_WIDTH - right - column_gap * (n_columns - 1)) / n_columns
    row_heights = [panel_width * aspect for aspect in row_aspects]
    height = TITLE_HEIGHT + sum(row_heights) + GAP * (len(row_heights) - 1) + bottom

    figure, axes = plt.subplots(
        len(row_heights), n_columns,
        figsize=(FIGURE_WIDTH, height),
        gridspec_kw={"height_ratios": row_heights},
        squeeze=False,
    )
    # subplots_adjust takes fractions of the figure; wspace and hspace are
    # fractions of the average panel width and height.
    figure.subplots_adjust(
        left=ROW_LABEL_WIDTH / FIGURE_WIDTH,
        right=1 - right / FIGURE_WIDTH,
        top=1 - TITLE_HEIGHT / height,
        bottom=bottom / height,
        wspace=column_gap / panel_width,
        hspace=GAP / (sum(row_heights) / len(row_heights)),
    )
    # Ticks are pixel numbers, which say nothing in a picture; the frame goes
    # with them. set_ylabel still shows a row label.
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    return figure, axes


def save_figure(figure, file_name):
    """Save a figure as a PNG at FIGURE_DPI with a white background and close it."""
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / file_name
    # No bbox_inches="tight": it would change the width set in figsize.
    figure.savefig(path, dpi=FIGURE_DPI, facecolor="white")
    plt.close(figure)
    print(f"saved {path}")
    return path


def show_gray(axis, image, vmax=255, cmap="gray"):
    """Show a single-channel image with a fixed range, so matplotlib does not rescale it."""
    axis.imshow(image, cmap=cmap, vmin=0, vmax=vmax)


def fig_3_1():
    """Preprocessing: one row per example painting, one column per step."""
    columns = [
        "Original",
        "Cropped and\nresized",
        "Hue (H)",
        "Saturation (S)",
        "Value (V)",
        "Grayscale",
        "Patch\npositions",
    ]
    results = {}
    for class_name, image_id in EXAMPLE_IMAGES.items():
        results[class_name] = preprocess(example_path(class_name), image_id)

    row_aspects = []
    for result in results.values():
        height, width = result["gray"].shape
        row_aspects.append(height / width)
    figure, axes = picture_grid(len(columns), row_aspects)

    for row, class_name in enumerate(EXAMPLE_IMAGES):
        original = load_rgb(example_path(class_name))
        result = results[class_name]
        hsv = result["hsv"]
        row_axes = axes[row]

        # Original with the border that is cropped away marked by a dashed line.
        height, width = original.shape[:2]
        crop_rows = int(height * BORDER_FRACTION)
        crop_columns = int(width * BORDER_FRACTION)
        row_axes[0].imshow(original)
        row_axes[0].add_patch(Rectangle(
            (crop_columns, crop_rows),
            width - 2 * crop_columns,
            height - 2 * crop_rows,
            fill=False, edgecolor="yellow", linewidth=0.6, linestyle="--",
        ))

        row_axes[1].imshow(result["rgb"])
        # OpenCV stores hue as 0-179 (degrees / 2). The circular "hsv" colour
        # map shows red at both ends, as hue wraps around.
        show_gray(row_axes[2], hsv[:, :, 0], vmax=179, cmap="hsv")
        show_gray(row_axes[3], hsv[:, :, 1])
        show_gray(row_axes[4], hsv[:, :, 2])
        show_gray(row_axes[5], result["gray"])

        row_axes[6].imshow(result["rgb"])
        for patch_row, patch_column in result["patch_positions"]:
            row_axes[6].add_patch(Rectangle(
                (patch_column, patch_row), PATCH_SIZE, PATCH_SIZE,
                fill=False, edgecolor="yellow", linewidth=0.4,
            ))

        row_axes[0].set_ylabel(PAINTER_NAMES[class_name], labelpad=2)

    for column, title in enumerate(columns):
        axes[0, column].set_title(title, pad=2)

    save_figure(figure, "fig_3_1_preprocessing.png")


def most_textured_patch(result):
    """Return the (row, column) of the patch with the highest mean gradient.

    This picks the patch with the most visible brushstrokes by a fixed rule,
    not by hand.
    """
    gradient = gradient_magnitude(result["gray"])
    best_position = None
    best_texture = -1.0
    for row, column in result["patch_positions"]:
        texture = float(gradient[row:row + PATCH_SIZE, column:column + PATCH_SIZE].mean())
        if texture > best_texture:
            best_position = (row, column)
            best_texture = texture
    return best_position


def fig_3_2_filters():
    """Filters compared on the most textured patch of each example painting."""
    columns = {
        "Original": None,
        "Average\n5 × 5": average_filter,
        "Gaussian\n5 × 5, σ = 1": gaussian_filter,
        "Median\n5 × 5": median_filter,
        "Sharpened\n(unsharp mask)": sharpen,
    }
    figure, axes = picture_grid(len(columns), [1.0] * len(EXAMPLE_IMAGES))

    for row, (class_name, image_id) in enumerate(EXAMPLE_IMAGES.items()):
        result = preprocess(example_path(class_name), image_id)
        position = most_textured_patch(result)
        for column, (title, filter_function) in enumerate(columns.items()):
            image = result["rgb"]
            # The whole image is filtered and the patch cut afterwards, so
            # the patch edges are filtered with their real neighbours.
            if filter_function is not None:
                image = filter_function(image)
            patch = extract_patches(image, [position])[0]
            axes[row, column].imshow(patch)
            if row == 0:
                axes[row, column].set_title(title, pad=2)
        axes[row, 0].set_ylabel(PAINTER_NAMES[class_name], labelpad=2)

    save_figure(figure, "fig_3_2_filters.png")


def draw_histogram(axis, gray):
    """Draw the normalised gray-level histogram and, scaled to fit, its cumulative sum."""
    histogram = gray_histogram(gray)
    axis.stairs(histogram, np.arange(len(histogram) + 1), fill=True, color="0.35")
    # The cumulative histogram shows what equalization does: it becomes a
    # straight line when every gray level is used equally often.
    top = histogram.max() * 1.05
    axis.plot(np.cumsum(histogram) * top, color="tab:red", linewidth=0.6, linestyle="--")
    axis.set_xlim(0, 256)
    axis.set_ylim(0, top)
    axis.set_xticks([0, 128, 255])
    axis.set_yticks([])
    axis.tick_params(length=2, pad=1)
    # A histogram needs its axis line; the other frame lines add nothing.
    axis.spines["bottom"].set_visible(True)
    axis.spines["left"].set_visible(True)


def fig_3_2_histograms():
    """Grayscale image and histogram before equalization, after global equalization and after CLAHE."""
    columns = [
        ("Grayscale", None),
        ("Histogram", None),
        ("Global\nequalization", equalize_global),
        ("Histogram", None),
        ("CLAHE", equalize_clahe),
        ("Histogram", None),
    ]
    grays = {}
    for class_name, image_id in EXAMPLE_IMAGES.items():
        grays[class_name] = preprocess(example_path(class_name), image_id)["gray"]

    row_aspects = []
    for gray in grays.values():
        height, width = gray.shape
        row_aspects.append(height / width)
    figure, axes = picture_grid(
        len(columns), row_aspects,
        column_gap=HISTOGRAM_GAP, right=HISTOGRAM_RIGHT, bottom=HISTOGRAM_BOTTOM,
    )

    for row, class_name in enumerate(EXAMPLE_IMAGES):
        gray = grays[class_name]
        # Columns come in pairs: the image, then its histogram.
        for column in range(0, len(columns), 2):
            equalizer = columns[column][1]
            image = gray if equalizer is None else equalizer(gray)
            show_gray(axes[row, column], image)
            draw_histogram(axes[row, column + 1], image)
            # Tick labels only under the bottom row, where they do not
            # overlap the next row of pictures.
            if row < len(EXAMPLE_IMAGES) - 1:
                axes[row, column + 1].set_xticklabels([])
        axes[row, 0].set_ylabel(PAINTER_NAMES[class_name], labelpad=2)

    for column, (title, _) in enumerate(columns):
        axes[0, column].set_title(title, pad=2)

    save_figure(figure, "fig_3_2_histograms.png")


def fig_3_2_class_histograms():
    """Mean grayscale histogram of each class over the train split, as three lines."""
    # Written by scripts/class_statistics.py, which reads train images only.
    if not CLASS_HISTOGRAMS_CSV.exists():
        raise FileNotFoundError(f"{CLASS_HISTOGRAMS_CSV} not found: run scripts/class_statistics.py first")
    histograms = pd.read_csv(CLASS_HISTOGRAMS_CSV)

    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 2.2))
    highest = 0.0
    for class_name in CLASS_NAMES:
        share = histograms[class_name] * 100  # percent of pixels
        highest = max(highest, share.max())
        axis.plot(
            histograms["gray_level"], share,
            color=CLASS_COLOURS[class_name], linestyle=CLASS_LINE_STYLES[class_name],
            linewidth=1.0, label=PAINTER_NAMES[class_name],
        )

    axis.set_xlim(0, 255)
    axis.set_ylim(0, highest * 1.05)
    axis.set_xticks([0, 32, 64, 96, 128, 160, 192, 224, 255])
    axis.set_xlabel("Gray level")
    axis.set_ylabel("Pixels (%)")
    axis.legend(frameon=False, loc="upper right")
    # A light horizontal grid helps read values; the top and right frame
    # lines carry no information.
    axis.grid(axis="y", color="0.88", linewidth=0.5)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.subplots_adjust(left=0.07, right=0.975, top=0.97, bottom=0.17)

    save_figure(figure, "fig_3_2_class_histograms.png")


def stroke_overlay(patch, contours):
    """The grayscale patch in RGB with every stroke filled in its own colour, half transparent."""
    rgb = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
    filled = rgb.copy()
    # Random but fixed colours, light enough to show on dark patches, so
    # neighbouring strokes can be told apart.
    generator = np.random.default_rng(SEED)
    for contour in contours:
        colour = generator.integers(60, 256, size=3).tolist()
        cv2.drawContours(filled, [contour], -1, colour, thickness=cv2.FILLED)
    return cv2.addWeighted(rgb, 0.4, filled, 0.6, 0)


def fig_3_3_segmentation():
    """Stroke segmentation on the most textured patch of each example painting."""
    columns = [
        "CLAHE patch",
        "Canny edges",
        "After closing\n3 × 3",
        "Strokes\n(enclosed regions)",
        "Adaptive threshold\n(comparison)",
    ]
    figure, axes = picture_grid(len(columns), [1.0] * len(EXAMPLE_IMAGES))

    for row, (class_name, image_id) in enumerate(EXAMPLE_IMAGES.items()):
        result = preprocess(example_path(class_name), image_id)
        position = most_textured_patch(result)
        segmented = segment_patches(result["gray"], [position])[0]
        patch = segmented["patch"]

        show_gray(axes[row, 0], patch)
        show_gray(axes[row, 1], segmented["edges"])
        show_gray(axes[row, 2], segmented["closed"])
        axes[row, 3].imshow(stroke_overlay(patch, segmented["contours"]))
        axes[row, 3].text(
            6, 250, f"{len(segmented['contours'])} strokes",
            fontsize=7, va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
        show_gray(axes[row, 4], adaptive_threshold(patch))
        axes[row, 0].set_ylabel(PAINTER_NAMES[class_name], labelpad=2)

    for column, title in enumerate(columns):
        axes[0, column].set_title(title, pad=2)

    save_figure(figure, "fig_3_3_segmentation.png")


def strongest_gabor_angle(patch, wavelength):
    """The Gabor angle with the largest mean response on the patch: its main stripe direction."""
    best_angle = GABOR_ANGLES[0]
    best_response = -1.0
    for angle in GABOR_ANGLES:
        response = float(gabor_magnitude(patch, wavelength, angle).mean())
        if response > best_response:
            best_angle = angle
            best_response = response
    return best_angle


def draw_orientation_histogram(axis, orientations):
    """Bar chart of the stroke orientation histogram of one patch (bin centres 0, 22.5, ... degrees)."""
    width = 180 / ORIENTATION_BINS
    centres = np.arange(ORIENTATION_BINS) * width
    histogram = orientation_histogram(orientations) * 100  # percent of strokes
    axis.bar(centres, histogram, width=width * 0.85, color="0.35")
    # Dashed line: the share every bin would have if strokes had no
    # preferred direction.
    axis.axhline(100 / ORIENTATION_BINS, color="tab:red", linewidth=0.6, linestyle="--")
    axis.set_xlim(-width / 2, 180 - width / 2)
    axis.set_ylim(0, 40)
    axis.set_xticks([0, 45, 90, 135])
    axis.set_yticks([0, 15, 30])
    axis.tick_params(length=2, pad=1)
    axis.spines["bottom"].set_visible(True)
    axis.spines["left"].set_visible(True)


def hog_overlay(patch):
    """The HOG visualisation of a patch as coloured lines over the faded patch (RGB, 0-1).

    Uses the same settings as the HOG features (orientations, 32 px cells).
    """
    gray = patch.astype(float) / 255
    faded = HOG_PATCH_OPACITY * gray + (1 - HOG_PATCH_OPACITY)  # blended with white
    background = np.stack([faded] * 3, axis=2)

    _, hog_image = hog(
        patch, orientations=HOG_ORIENTATIONS,
        pixels_per_cell=(HOG_CELL, HOG_CELL), cells_per_block=(1, 1),
        block_norm="L1", visualize=True,
    )
    # skimage draws each cell's histogram as lines along the edge direction,
    # brighter for larger bins, but most lines are faint, and every cell has
    # a line in all 9 directions. Rescaling between two percentiles of the
    # drawn pixels hides the weak bins and shows the main directions at full
    # strength.
    drawn = hog_image[hog_image > 0]
    if drawn.size == 0:  # a flat patch has no gradients and no lines
        return background
    lower, upper = np.percentile(drawn, [HOG_LINE_LOWER_PERCENTILE, HOG_LINE_UPPER_PERCENTILE])
    if upper <= lower:  # all lines equally bright: show them all, avoid dividing by 0
        lower = 0.0
    strength = rescale_intensity(hog_image, in_range=(lower, upper), out_range=(0.0, 1.0))
    # One-pixel lines would almost vanish at the printed size, so each line
    # is widened to 3 pixels (a 3 x 3 maximum filter).
    strength = cv2.dilate(strength.astype(np.float32), np.ones((3, 3), np.uint8))

    colour = np.array(HOG_LINE_COLOUR)
    # Where a line is strong the pixel takes the line colour, elsewhere the
    # faded patch shows through.
    alpha = strength[:, :, np.newaxis]
    return (1 - alpha) * background + alpha * colour


def fig_3_4_features():
    """Texture and stroke features on the most textured patch of each example painting."""
    wavelength = GABOR_WAVELENGTHS[-1]
    columns = [
        "CLAHE patch",
        "LBP codes\n(uniform, P = 8, R = 1)",
        f"Gabor magnitude\n(λ = {wavelength} px)",
        f"HOG\n({HOG_CELL} px cells)",
        "Stroke orientations\n(% of strokes)",
    ]
    # Wider gaps than for pictures alone: the chart's percent labels sit
    # between the HOG panel and the chart.
    figure, axes = picture_grid(
        len(columns), [1.0] * len(EXAMPLE_IMAGES),
        column_gap=2 * HISTOGRAM_GAP, right=HISTOGRAM_RIGHT, bottom=HISTOGRAM_BOTTOM,
    )

    for row, (class_name, image_id) in enumerate(EXAMPLE_IMAGES.items()):
        result = preprocess(example_path(class_name), image_id)
        position = most_textured_patch(result)
        segmented = segment_patches(result["gray"], [position])[0]
        patch = segmented["patch"]

        show_gray(axes[row, 0], patch)
        # Codes 0-9 shown in a colour map, as they are labels, not brightness.
        axes[row, 1].imshow(lbp_codes(patch), cmap="viridis", vmin=0, vmax=LBP_BINS - 1)

        angle = strongest_gabor_angle(patch, wavelength)
        magnitude = gabor_magnitude(patch, wavelength, angle)
        # Scaled to its own 99th percentile so the stripe pattern is visible
        # in every row; the colour shows where the response is strong.
        axes[row, 2].imshow(magnitude, cmap="magma", vmin=0, vmax=np.percentile(magnitude, 99))
        axes[row, 2].text(
            6, 250, f"{angle}°", fontsize=7, va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )

        axes[row, 3].imshow(hog_overlay(patch))

        draw_orientation_histogram(axes[row, 4], segmented["properties"]["orientation"])
        axes[row, 4].text(
            170, 38, f"{len(segmented['properties'])} strokes",
            fontsize=7, ha="right", va="top",
        )
        if row < len(EXAMPLE_IMAGES) - 1:
            axes[row, 4].set_xticklabels([])
        axes[row, 0].set_ylabel(PAINTER_NAMES[class_name], labelpad=2)

    for column, title in enumerate(columns):
        axes[0, column].set_title(title, pad=2)

    save_figure(figure, "fig_3_4_features.png")


# Framework figure: two rows of four boxes; the second row runs right to
# left, so every arrow is short. Sizes in inches.
PIPELINE_BOX_HEIGHT = 0.86
PIPELINE_ARROW_GAP = 0.26  # between boxes in a row
PIPELINE_ROW_GAP = 0.30    # between the two rows
PIPELINE_MARGIN = 0.03
# Light fills, one per kind of step; the text stays black, so the figure
# also reads in a black-and-white print.
PIPELINE_COLOURS = {"data": "#fdeee4", "vision": "#e8f0fb", "learning": "#e5f6f1"}
PIPELINE_STEPS = [
    ("data", "Input painting", ["WikiArt JPEG", "Van Gogh, Monet, Rembrandt", "987 images (329 each)"]),
    ("vision", "3.1 Preprocessing", ["crop 6% border", "short side 1,024 px", "RGB → HSV and gray",
                                     "12 textured 256 px patches"]),
    ("vision", "3.2 Filtering, histograms", ["Gaussian 5 × 5 smoothing", "CLAHE equalization",
                                              "gray-level histograms"]),
    ("vision", "3.3 Segmentation", ["Canny, median rule", "closing 3 × 3", "enclosed regions = strokes",
                                    "ellipse fit per stroke"]),
    ("vision", "3.4 Feature extraction", ["colour (whole image)", "LBP, GLCM, Gabor, HOG,",
                                          "Harris corners", "stroke shape (pooled)"]),
    ("data", "Feature dataset", ["one row per painting", "149 features + label", "train 789 / test 198"]),
    ("learning", "3.5 Classification", ["LR, k-NN, SVM, RF", "standardised features", "5-fold CV on train"]),
    ("learning", "3.6 Evaluation", ["test split, used once", "accuracy, macro F1", "confusion matrix"]),
]


def draw_pipeline_box(axis, left, bottom, width, kind, title, lines):
    """One step of the framework: a rounded box with a bold title and short detail lines."""
    axis.add_patch(FancyBboxPatch(
        (left, bottom), width, PIPELINE_BOX_HEIGHT,
        boxstyle="round,pad=0,rounding_size=0.06",
        facecolor=PIPELINE_COLOURS[kind], edgecolor="0.3", linewidth=0.6,
    ))
    centre = left + width / 2
    top = bottom + PIPELINE_BOX_HEIGHT
    axis.text(centre, top - 0.07, title, ha="center", va="top", fontweight="bold")
    axis.text(centre, top - 0.24, "\n".join(lines), ha="center", va="top", fontsize=7, linespacing=1.25)


def draw_pipeline_arrow(axis, start, end):
    """An arrow from start to end, both (x, y) in inches."""
    axis.annotate(
        "", xy=end, xytext=start,
        arrowprops={"arrowstyle": "-|>", "color": "0.2", "linewidth": 0.8, "shrinkA": 0, "shrinkB": 0},
    )


def fig_pipeline():
    """Overall system framework: the steps from the input painting to the evaluation."""
    per_row = len(PIPELINE_STEPS) // 2
    width = (FIGURE_WIDTH - 2 * PIPELINE_MARGIN - (per_row - 1) * PIPELINE_ARROW_GAP) / per_row
    height = 2 * PIPELINE_BOX_HEIGHT + PIPELINE_ROW_GAP + 2 * PIPELINE_MARGIN

    figure = plt.figure(figsize=(FIGURE_WIDTH, height))
    # One axis over the whole figure, with inches as data units.
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, FIGURE_WIDTH)
    axis.set_ylim(0, height)
    axis.axis("off")

    top_bottom = PIPELINE_MARGIN + PIPELINE_BOX_HEIGHT + PIPELINE_ROW_GAP
    boxes = []  # (left, bottom) of each box, in pipeline order
    for index, (kind, title, lines) in enumerate(PIPELINE_STEPS):
        column = index if index < per_row else 2 * per_row - 1 - index
        bottom = top_bottom if index < per_row else PIPELINE_MARGIN
        left = PIPELINE_MARGIN + column * (width + PIPELINE_ARROW_GAP)
        draw_pipeline_box(axis, left, bottom, width, kind, title, lines)
        boxes.append((left, bottom))

    middle = PIPELINE_BOX_HEIGHT / 2
    for index in range(len(boxes) - 1):
        (left, bottom), (next_left, next_bottom) = boxes[index], boxes[index + 1]
        if next_bottom != bottom:  # down from the end of the first row
            draw_pipeline_arrow(axis, (left + width / 2, bottom), (left + width / 2, next_bottom + PIPELINE_BOX_HEIGHT))
        elif next_left > left:  # first row, left to right
            draw_pipeline_arrow(axis, (left + width, bottom + middle), (next_left, bottom + middle))
        else:  # second row, right to left
            draw_pipeline_arrow(axis, (left, bottom + middle), (next_left + width, bottom + middle))

    save_figure(figure, "fig_pipeline.png")


def separability_ranking(features, n):
    """The n features with the highest ANOVA F-score between the classes, on the train rows only.

    F = variance between the class means / variance within the classes,
    for each feature on its own. Nothing is trained. Returns a Series
    {feature name: F}, highest first.
    """
    # The test split is never used for any choice.
    train = features[features["split"] == "train"]
    names = [name for name in train.columns if name not in ("image_id", "label", "split")]
    scores, _ = f_classif(train[names], train["label"])
    return pd.Series(scores, index=names).sort_values(ascending=False).head(n)


def fig_3_4_feature_separability():
    """The features whose values differ most between the painters (ANOVA F), train split only."""
    # Written by scripts/extract_features.py.
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"{FEATURES_CSV} not found: run scripts/extract_features.py first")
    ranking = separability_ranking(pd.read_csv(FEATURES_CSV), N_TOP_FEATURES)

    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 2.9))
    # Largest at the top: barh draws the first value at the bottom.
    ordered = ranking.iloc[::-1]
    colours = [FEATURE_GROUP_COLOURS[feature_group(name)] for name in ordered.index]
    positions = np.arange(len(ordered))
    axis.barh(positions, ordered.to_numpy(), height=0.7, color=colours)
    for position, score in zip(positions, ordered.to_numpy()):
        axis.text(score + 3, position, f"{score:.0f}", va="center", fontsize=7)

    axis.set_yticks(positions)
    axis.set_yticklabels(ordered.index, fontsize=7)
    axis.set_xlim(0, ranking.max() * 1.1)
    axis.set_xlabel("ANOVA F-score between the three painters (train split)")
    axis.tick_params(length=2, pad=1)
    axis.grid(axis="x", color="0.88", linewidth=0.5)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    # Legend above the bars, for the groups that have a bar in the chart.
    shown = []
    for group in FEATURE_GROUP_COLOURS:
        if any(feature_group(name) == group for name in ranking.index):
            shown.append(group)
    handles = [Rectangle((0, 0), 1, 1, color=FEATURE_GROUP_COLOURS[group]) for group in shown]
    figure.legend(handles, shown, frameon=False, loc="upper center", ncol=len(shown))
    figure.subplots_adjust(left=0.25, right=0.98, top=0.91, bottom=0.14)

    save_figure(figure, "fig_3_4_feature_separability.png")


def style_chart(axis, grid_axis):
    """The look shared by the evaluation charts: light grid behind, no top or right frame."""
    axis.tick_params(length=2, pad=2)
    axis.grid(axis=grid_axis, color="0.88", linewidth=0.5)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def read_result(file_name, script):
    """Read a table of results/, or say which script writes it."""
    path = RESULTS_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/{script} first")
    return pd.read_csv(path)


def draw_confusion(axis, matrix):
    """Confusion matrix heatmap with the number of paintings in every cell."""
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum(axis=1).max())
    names = [PAINTER_NAMES[class_name] for class_name in CLASS_NAMES]
    axis.set_xticks(range(len(names)), names)
    axis.set_yticks(range(len(names)), names, rotation=90, va="center")
    axis.tick_params(length=0, pad=2)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for row in range(len(names)):
        for column in range(len(names)):
            count = matrix[row, column]
            # White text on dark cells, black on light ones.
            colour = "white" if count > matrix.sum(axis=1).max() / 2 else "black"
            axis.text(column, row, str(count), ha="center", va="center", color=colour)


def fig_5_confusion_best():
    """Confusion matrix of the best model on the test split."""
    predictions = read_result("test_predictions.csv", "evaluate_models.py")
    best = best_model_name()
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 2.8))
    draw_confusion(axis, painter_confusion(predictions["label"], predictions[best]))
    axis.set_xlabel("Predicted painter")
    axis.set_ylabel("True painter")
    figure.subplots_adjust(left=0.1, right=0.98, top=0.98, bottom=0.15)
    save_figure(figure, f"fig_5_confusion_{best}.png")


def fig_5_confusion_all():
    """Confusion matrices of the four classifiers on the test split."""
    predictions = read_result("test_predictions.csv", "evaluate_models.py")
    figure, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 5.4))
    models = [name for name in MODEL_LABELS if name != "baseline"]
    for axis, name in zip(axes.flat, models):
        draw_confusion(axis, painter_confusion(predictions["label"], predictions[name]))
        axis.set_title(MODEL_LABELS[name], fontsize=FIGURE_FONT_SIZE)
    for axis in axes[1]:
        axis.set_xlabel("Predicted painter")
    for axis in axes[:, 0]:
        axis.set_ylabel("True painter")
    figure.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.08, wspace=0.12, hspace=0.22)
    save_figure(figure, "fig_5_confusion_all.png")


def fig_5_model_comparison():
    """Test accuracy and macro F1 of every model and of the baseline."""
    results = read_result("test_results.csv", "evaluate_models.py").set_index("model").loc[list(MODEL_LABELS)]
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 2.6))
    positions = np.arange(len(results))
    width = 0.36
    bars = [("accuracy", "Accuracy", -1), ("macro_f1", "Macro F1", 1)]
    for column, label, side in bars:
        centres = positions + side * (width / 2 + 0.01)
        axis.bar(centres, results[column], width, color=SCORE_COLOURS[column], label=label)
        for centre, score in zip(centres, results[column]):
            axis.text(centre, score + 0.015, f"{score:.3f}", ha="center", fontsize=7)
    axis.set_xticks(positions, [MODEL_LABELS[name] for name in results.index])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score on the test split")
    style_chart(axis, "y")
    figure.legend(frameon=False, loc="upper center", ncol=len(bars))
    figure.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.10)
    save_figure(figure, "fig_5_model_comparison.png")


def fig_5_feature_importance():
    """The top features by permutation importance (best model) and by impurity (Random Forest)."""
    table = read_result("feature_importance.csv", "evaluate_models.py").set_index("feature")
    best = MODEL_LABELS[best_model_name()]
    panels = [
        ("permutation_mean", f"Permutation importance\n({best}, drop in test accuracy)"),
        ("forest_impurity", "Impurity importance\n(Random Forest, train split)"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 3.9))
    for axis, (column, title) in zip(axes, panels):
        # Largest at the top: barh draws the first value at the bottom.
        top = table[column].sort_values(ascending=False, kind="stable").head(N_IMPORTANT_FEATURES).iloc[::-1]
        colours = [FEATURE_GROUP_COLOURS[feature_group(name)] for name in top.index]
        axis.barh(range(len(top)), top.to_numpy(), height=0.7, color=colours)
        if column == "permutation_mean":
            # The spread over the shuffles shows which drops differ from zero.
            axis.errorbar(top.to_numpy(), range(len(top)), xerr=table.loc[top.index, "permutation_std"],
                          fmt="none", ecolor="0.3", elinewidth=0.7, capsize=1.5)
        axis.set_yticks(range(len(top)), top.index, fontsize=7)
        axis.set_ylim(-0.6, len(top) - 0.4)
        axis.set_xlabel(title)
        style_chart(axis, "x")
    handles = [Rectangle((0, 0), 1, 1, color=colour) for colour in FEATURE_GROUP_COLOURS.values()]
    figure.legend(handles, list(FEATURE_GROUP_COLOURS), frameon=False, loc="upper center", ncol=3)
    figure.subplots_adjust(left=0.215, right=0.98, top=0.93, bottom=0.13, wspace=0.72)
    save_figure(figure, "fig_5_feature_importance.png")


def evidence(experiment):
    """The rows of one experiment of results/learning_evidence.csv."""
    table = read_result("learning_evidence.csv", "learning_evidence.py")
    return table[table["experiment"] == experiment]


def fig_5_learning_curve():
    """Cross-validated accuracy of the best model against the number of training paintings."""
    curve = evidence("learning_curve")
    sizes, means, stds = curve["paintings"], curve["cv_accuracy_mean"], curve["cv_accuracy_std"]
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 2.6))
    axis.fill_between(sizes, means - stds, means + stds, color=EVIDENCE_COLOUR, alpha=0.18, linewidth=0)
    axis.plot(sizes, means, color=EVIDENCE_COLOUR, linewidth=1.5, marker="o", markersize=4)
    for size, mean, std in zip(sizes, means, stds):
        axis.text(size, mean + std + 0.015, f"{mean:.3f}", ha="center", fontsize=7)
    axis.axhline(1 / 3, color="0.4", linewidth=0.8, linestyle="--")
    axis.text(sizes.max(), 1 / 3 + 0.015, "chance level (1/3)", ha="right", fontsize=7)
    axis.set_xticks(sizes, [f"{size}\n({setting})" for size, setting in zip(sizes, curve["setting"])])
    axis.set_ylim(0.25, 1.02)
    axis.set_xlabel("Paintings trained on in each fold")
    axis.set_ylabel("Cross-validated accuracy")
    style_chart(axis, "y")
    figure.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.21)
    save_figure(figure, "fig_5_learning_curve.png")


def fig_5_ablation():
    """Cross-validated accuracy with each feature group alone and with all the features."""
    table = evidence("ablation").iloc[::-1]
    means, stds = table["cv_accuracy_mean"], table["cv_accuracy_std"]
    # Grey for all the features together: they are not one of the groups.
    colours = [FEATURE_GROUP_COLOURS.get(setting, "0.45") for setting in table["setting"]]
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 1.9))
    positions = range(len(table))
    axis.barh(positions, means, xerr=stds, height=0.62, color=colours,
              error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "0.2"})
    for position, mean, std in zip(positions, means, stds):
        axis.text(mean + std + 0.012, position, f"{mean:.3f}", va="center", fontsize=7)
    axis.axvline(1 / 3, color="0.2", linewidth=0.8, linestyle="--")
    axis.text(1 / 3 + 0.008, len(table) - 0.52, "chance level (1/3)", va="bottom", fontsize=7)
    axis.set_yticks(positions, [f"{setting}\n{count} features"
                                for setting, count in zip(table["setting"], table["features"])])
    axis.set_ylim(-0.5, len(table) - 0.2)
    axis.set_xlim(0, 1.05)
    axis.set_xlabel("Cross-validated accuracy (mean and standard deviation over the folds)")
    style_chart(axis, "x")
    figure.subplots_adjust(left=0.36, right=0.98, top=0.98, bottom=0.2)
    save_figure(figure, "fig_5_ablation.png")


def misclassified_examples(predictions, model, n):
    """Up to n wrongly classified paintings of a model, drawn at random with a fixed seed."""
    wrong = predictions[predictions["label"] != predictions[model]]
    if len(wrong) > n:
        # A random draw, so the examples are not picked to suit an argument.
        wrong = wrong.sample(n, random_state=SEED)
    return wrong.sort_values(["label", model, "image_id"])


def fig_5_misclassified():
    """Test paintings that the best model assigns to the wrong painter."""
    predictions = read_result("test_predictions.csv", "evaluate_models.py")
    best = best_model_name()
    examples = misclassified_examples(predictions, best, N_MISCLASSIFIED)
    titles = pd.read_csv(METADATA_CSV).set_index("image_id")["title"]

    figure, axes = plt.subplots(2, N_MISCLASSIFIED // 2, figsize=(FIGURE_WIDTH, 4.4))
    for axis in axes.flat:
        axis.axis("off")
        axis.set_anchor("N")  # wide and tall paintings start at the same height
    for axis, (_, row) in zip(axes.flat, examples.iterrows()):
        axis.imshow(load_rgb(DATASET_DIR / row["label"] / f"{row['image_id']}.jpg"))
        title = textwrap.shorten(str(titles[row["image_id"]]), width=30, placeholder=" …")
        title = title[0].upper() + title[1:]
        axis.set_title(
            f"{title}\nTrue: {PAINTER_NAMES[row['label']]}\nPredicted: {PAINTER_NAMES[row[best]]}",
            fontsize=7, pad=3,
        )
    figure.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.01, wspace=0.06, hspace=0.28)
    save_figure(figure, "fig_5_misclassified.png")


def fig_8_recognition():
    """Simulated photos beside their best gallery painting: three recognised, one unknown."""
    results = read_result("recognition_validation.csv", "evaluate_recognition.py").set_index("query_id")
    titles = read_result("painting_info.csv", "build_painting_info.py").set_index("painting_id")["title"]
    files = pd.read_csv(GALLERY_DIR / GALLERY_CSV_NAME).set_index("painting_id")["file"]

    # The first two examples are wide paintings, so their row is lower.
    figure, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 4.4), gridspec_kw={"height_ratios": [0.42, 0.73]})
    for axis, query_id in zip(axes.flat, RECOGNITION_EXAMPLES):
        best_id, inliers = results.loc[query_id, ["best_id", "best_inliers"]]
        axis.imshow(match_picture(
            QUERIES_DIR / f"{query_id}.jpg", PROJECT_DIR / files[best_id],
            MATCH_LINE_COLOUR, line_width=2, max_lines=MAX_MATCH_LINES,
        ))
        title = textwrap.shorten(titles[best_id], width=45, placeholder=" …")
        if inliers >= MIN_RECOGNITION_INLIERS:
            axis.set_title(f"Recognised: {title}\n{inliers} inliers")
        else:
            axis.set_title(f"Unknown. Rejected candidate: {title}\n{inliers} inliers")
        axis.axis("off")
        axis.set_anchor("N")  # panels of a row start at the same height
    figure.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=0.04, hspace=0.21)
    save_figure(figure, "fig_8_recognition.png")


def inlier_groups(results):
    """Best-match inliers of correct matches, missed known photos and false candidates."""
    known = results["known"]
    accepted = results["best_inliers"] >= MIN_RECOGNITION_INLIERS
    correct = known & accepted & (results["best_id"] == results["source_id"])
    missed = known & ~accepted
    # A known photo accepted as another painting would be in none of the
    # groups; the figure must not hide it.
    if (known & ~correct & ~missed).any():
        raise ValueError("a known photo was accepted as the wrong painting")
    return {
        "correct": results.loc[correct, "best_inliers"],
        "missed": results.loc[missed, "best_inliers"],
        "false": results.loc[~known, "best_inliers"],
    }


def fig_8_inliers():
    """Inliers of the best gallery painting of every validation photo."""
    groups = inlier_groups(read_result("recognition_validation.csv", "evaluate_recognition.py"))
    labels = {
        "false": "False candidate: unknown photo, best gallery painting",
        "missed": "Missed: known photo below the threshold",
        "correct": "Correct match: known photo, right painting",
    }
    colours = {"false": FALSE_COLOUR, "missed": MISSED_COLOUR, "correct": CORRECT_COLOUR}
    # One bar per count up to 9, then bars of equal width on the log axis.
    edges = np.concatenate([np.arange(-0.5, 10), np.geomspace(9.5, 600, 19)[1:]])
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 2.7))
    # Stacked, so the missed photo is not hidden behind the false candidates.
    axis.hist(
        [groups[name] for name in labels], bins=edges, stacked=True,
        color=[colours[name] for name in labels], edgecolor="white", linewidth=0.5,
        label=[f"{label} ({len(groups[name])})" for name, label in labels.items()],
    )
    axis.set_ylim(0, axis.get_ylim()[1] * 1.25)  # room for the legend
    # ymax keeps the line below the legend.
    axis.axvline(MIN_RECOGNITION_INLIERS, ymax=0.72, color="0.2", linewidth=0.9, linestyle="--")
    axis.text(MIN_RECOGNITION_INLIERS * 1.06, axis.get_ylim()[1] * 0.55,
              f"threshold = {MIN_RECOGNITION_INLIERS}", fontsize=7)
    # Logarithmic, with a linear part only below 1 so that 0 can be shown.
    axis.set_xscale("symlog", linthresh=1, linscale=0.5)
    ticks = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500]
    axis.set_xticks(ticks, [str(tick) for tick in ticks])
    axis.set_xticks([], minor=True)
    axis.set_xlim(-0.6, 620)
    axis.set_xlabel("RANSAC inliers of the best gallery painting (logarithmic scale)")
    axis.set_ylabel("Validation photos")
    style_chart(axis, "y")
    axis.legend(frameon=False, loc="upper right", fontsize=7)
    figure.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.16)
    save_figure(figure, "fig_8_inliers.png")


def fig_8_stress():
    """Recognition rate as each distortion gets stronger, one panel per distortion."""
    table = read_result("recognition_stress.csv", "stress_recognition.py")
    figure, axes = plt.subplots(1, len(STRESS_PANELS), figsize=(FIGURE_WIDTH, 1.9), sharey=True)
    for axis, (distortion, (title, tick_format)) in zip(axes, STRESS_PANELS.items()):
        rows = table[table["distortion"] == distortion]
        rates = rows["recognition_rate"] * 100
        # Evenly spaced levels, from the mildest (left) to the hardest.
        positions = np.arange(len(rows))
        axis.plot(positions, rates, color=CORRECT_COLOUR, linewidth=1.5, marker="o", markersize=4)
        for position, rate in zip(positions, rates):
            axis.annotate(f"{rate:.0f}", (position, rate), xytext=(0, 4), textcoords="offset points",
                          ha="center", fontsize=7)
        axis.set_xticks(positions, [tick_format.format(level) for level in rows["level"]])
        axis.set_xlim(-0.4, len(rows) - 0.6)
        axis.set_title(title)
        style_chart(axis, "y")
    axes[0].set_ylim(0, 112)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Recognised photos (%)")
    figure.supxlabel("Level of the distortion, stronger to the right", fontsize=FIGURE_FONT_SIZE, y=0.02)
    figure.subplots_adjust(left=0.075, right=0.99, top=0.82, bottom=0.21, wspace=0.12)
    save_figure(figure, "fig_8_stress.png")


# Figure name on the command line -> function that draws it.
FIGURES = {
    "fig_3_1": fig_3_1,
    "fig_3_2_filters": fig_3_2_filters,
    "fig_3_2_histograms": fig_3_2_histograms,
    "fig_3_2_class_histograms": fig_3_2_class_histograms,
    "fig_3_3_segmentation": fig_3_3_segmentation,
    "fig_3_4_features": fig_3_4_features,
    "fig_3_4_feature_separability": fig_3_4_feature_separability,
    "fig_pipeline": fig_pipeline,
    "fig_5_confusion_best": fig_5_confusion_best,
    "fig_5_confusion_all": fig_5_confusion_all,
    "fig_5_model_comparison": fig_5_model_comparison,
    "fig_5_feature_importance": fig_5_feature_importance,
    "fig_5_learning_curve": fig_5_learning_curve,
    "fig_5_ablation": fig_5_ablation,
    "fig_5_misclassified": fig_5_misclassified,
    "fig_8_recognition": fig_8_recognition,
    "fig_8_inliers": fig_8_inliers,
    "fig_8_stress": fig_8_stress,
}


def recognition_files_exist():
    """True if the gallery and the simulated photos are here; they need the WikiArt archive."""
    photos = [QUERIES_DIR / f"{query_id}.jpg" for query_id in RECOGNITION_EXAMPLES]
    return all(path.exists() for path in [GALLERY_DIR / GALLERY_CSV_NAME, *photos])


def main():
    """Draw every figure, or only the one named on the command line."""
    parser = argparse.ArgumentParser(description="Draw the report figures into figures/.")
    parser.add_argument("figure", nargs="?", choices=sorted(FIGURES), help="draw only this figure")
    arguments = parser.parse_args()

    if arguments.figure is None:
        for name, draw in FIGURES.items():
            if name == "fig_8_recognition" and not recognition_files_exist():
                print(f"skipped {name}: run scripts/build_gallery.py and scripts/make_queries.py first")
                continue
            draw()
    else:
        FIGURES[arguments.figure]()


if __name__ == "__main__":
    main()
