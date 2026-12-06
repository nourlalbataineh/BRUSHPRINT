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

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    BORDER_FRACTION,
    DATASET_DIR,
    EXAMPLE_IMAGES,
    FIGURE_DPI,
    FIGURE_FONT_SIZE,
    FIGURE_FONTS,
    FIGURE_WIDTH,
    FIGURES_DIR,
    PAINTER_NAMES,
    PATCH_SIZE,
)
from brushprint.preprocessing import load_rgb, preprocess  # noqa: E402

# Every figure is drawn at its size in the report, in the report's font, so
# the text prints at exactly the size set here.
plt.rcParams["font.family"] = FIGURE_FONTS
plt.rcParams["font.size"] = FIGURE_FONT_SIZE

# Space in a grid of pictures, in inches.
ROW_LABEL_WIDTH = 0.16  # left strip for the painter names
TITLE_HEIGHT = 0.30     # top strip for column titles of up to two lines
GAP = 0.03              # between pictures
MARGIN = 0.02           # right and bottom edges


def example_path(class_name):
    """Path of the example painting of a class."""
    return DATASET_DIR / class_name / f"{EXAMPLE_IMAGES[class_name]}.jpg"


def picture_grid(n_columns, row_aspects):
    """Create a figure FIGURE_WIDTH wide with a grid of equal-width picture panels.

    row_aspects gives height / width of the pictures in each row, so each row
    is exactly as tall as its pictures and no space is wasted.
    Returns the figure and a 2-D array of axes.
    """
    panel_width = (FIGURE_WIDTH - ROW_LABEL_WIDTH - MARGIN - GAP * (n_columns - 1)) / n_columns
    row_heights = [panel_width * aspect for aspect in row_aspects]
    height = TITLE_HEIGHT + sum(row_heights) + GAP * (len(row_heights) - 1) + MARGIN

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
        right=1 - MARGIN / FIGURE_WIDTH,
        top=1 - TITLE_HEIGHT / height,
        bottom=MARGIN / height,
        wspace=GAP / panel_width,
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


# Figure name on the command line -> function that draws it.
FIGURES = {
    "fig_3_1": fig_3_1,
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
