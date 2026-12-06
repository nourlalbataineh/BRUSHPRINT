"""Draw the report figures into figures/.

Run from the project folder with:
    .venv/bin/python scripts/make_figures.py            # every figure
    .venv/bin/python scripts/make_figures.py fig_3_1    # one figure

Each figure is drawn by one function and saved as a 300 dpi PNG with a white
background. Figures use the three example paintings in EXAMPLE_IMAGES.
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
    FIGURES_DIR,
    PAINTER_NAMES,
    PATCH_SIZE,
)
from brushprint.preprocessing import load_rgb, preprocess  # noqa: E402

DPI = 300


def example_path(class_name):
    """Path of the example painting of a class."""
    return DATASET_DIR / class_name / f"{EXAMPLE_IMAGES[class_name]}.jpg"


def save_figure(figure, file_name):
    """Save a figure as a 300 dpi PNG with a white background and close it."""
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / file_name
    figure.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    print(f"saved {path}")


def show_gray(axis, image, vmax=255, cmap="gray"):
    """Show a single-channel image with a fixed range, so matplotlib does not rescale it."""
    axis.imshow(image, cmap=cmap, vmin=0, vmax=vmax)


def fig_3_1():
    """Preprocessing: one row per example painting, one column per step."""
    columns = [
        "Original",
        "Cropped and resized",
        "Hue (H)",
        "Saturation (S)",
        "Value (V)",
        "Grayscale",
        "Patch positions",
    ]
    figure, axes = plt.subplots(len(EXAMPLE_IMAGES), len(columns), figsize=(14, 4.3))

    for row, class_name in enumerate(EXAMPLE_IMAGES):
        path = example_path(class_name)
        original = load_rgb(path)
        result = preprocess(path, EXAMPLE_IMAGES[class_name])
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
            fill=False, edgecolor="yellow", linewidth=1.2, linestyle="--",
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
                fill=False, edgecolor="yellow", linewidth=0.7,
            ))

        row_axes[0].set_ylabel(PAINTER_NAMES[class_name], fontsize=10)

    for column, title in enumerate(columns):
        axes[0, column].set_title(title, fontsize=9)
    # Ticks are pixel numbers, which say nothing here; the frame is removed
    # with them, but set_ylabel above still shows the row label.
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    figure.tight_layout()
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
