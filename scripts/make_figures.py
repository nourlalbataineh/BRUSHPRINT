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
from matplotlib.patches import Rectangle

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
    PAINTER_NAMES,
    PATCH_SIZE,
    RESULTS_DIR,
    SEED,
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


# Figure name on the command line -> function that draws it.
FIGURES = {
    "fig_3_1": fig_3_1,
    "fig_3_2_filters": fig_3_2_filters,
    "fig_3_2_histograms": fig_3_2_histograms,
    "fig_3_2_class_histograms": fig_3_2_class_histograms,
    "fig_3_3_segmentation": fig_3_3_segmentation,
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
