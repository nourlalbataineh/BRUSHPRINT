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
    HOG_CELL,
    HOG_ORIENTATIONS,
    ORIENTATION_BINS,
    PAINTER_NAMES,
    PATCH_SIZE,
    RESULTS_DIR,
    SEED,
)
from brushprint.features import (  # noqa: E402
    LBP_BINS,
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


def feature_group(name):
    """The group a feature column belongs to, from its name."""
    if name.startswith("image_"):
        return "Colour and intensity"
    if name.startswith(("lbp_", "glcm_", "gabor_")):
        return "Texture (LBP, GLCM, Gabor)"
    return "Edges and strokes (HOG, Harris, strokes)"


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
}


def main():
    parser = argparse.ArgumentParser(description="Draw the report figures into figures/.")
    parser.add_argument("figure", nargs="?", choices=sorted(FIGURES), help="draw only this figure")
    arguments = parser.parse_args()

    if arguments.figure is None:
        for draw in FIGURES.values():
            draw()
    else:
        FIGURES[arguments.figure]()


if __name__ == "__main__":
    main()
