"""Every report figure is drawn at the report's text width."""

import importlib.util

import pytest
from PIL import Image

from brushprint.config import FIGURE_DPI, FIGURE_WIDTH, PROJECT_DIR

SCRIPT_PATH = PROJECT_DIR / "scripts" / "make_figures.py"
EXPECTED_WIDTH = FIGURE_WIDTH * FIGURE_DPI  # pixels


def load_script():
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_figures = load_script()


def test_picture_grid_is_saved_at_report_width(tmp_path, monkeypatch):
    # Runs without the dataset, so CI checks the layout helper too.
    monkeypatch.setattr(make_figures, "FIGURES_DIR", tmp_path)
    figure, axes = make_figures.picture_grid(7, [0.8, 0.75, 0.7])
    assert axes.shape == (3, 7)
    path = make_figures.save_figure(figure, "grid.png")

    with Image.open(path) as image:
        assert abs(image.width - EXPECTED_WIDTH) <= 2


def test_report_style_is_set():
    import matplotlib.pyplot as plt

    from brushprint.config import FIGURE_FONT_SIZE, FIGURE_FONTS

    assert plt.rcParams["font.family"] == FIGURE_FONTS
    assert plt.rcParams["font.size"] == FIGURE_FONT_SIZE
    assert FIGURE_FONT_SIZE >= 7


@pytest.mark.data
@pytest.mark.parametrize("name", sorted(make_figures.FIGURES))
def test_every_figure_is_report_width(name, tmp_path, monkeypatch):
    monkeypatch.setattr(make_figures, "FIGURES_DIR", tmp_path)
    make_figures.FIGURES[name]()

    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) == 1, pngs
    with Image.open(pngs[0]) as image:
        assert abs(image.width - EXPECTED_WIDTH) <= 2
        assert round(image.info["dpi"][0]) == FIGURE_DPI


def test_hog_overlay_draws_coloured_lines_over_the_faded_patch():
    import numpy as np

    flat = np.full((256, 256), 128, np.uint8)
    overlay = make_figures.hog_overlay(flat)
    assert overlay.shape == (256, 256, 3)
    # No gradients: only the faded patch, grey and lighter than the patch.
    assert np.allclose(overlay, overlay[0, 0, 0])
    assert overlay[0, 0, 0] > 128 / 255

    # Vertical stripes: lines in the line colour appear, values stay in 0-1.
    stripes = np.tile(((np.arange(256) // 8) % 2 * 200 + 20).astype(np.uint8), (256, 1))
    overlay = make_figures.hog_overlay(stripes)
    assert 0 <= overlay.min() and overlay.max() <= 1
    line_colour = np.array(make_figures.HOG_LINE_COLOUR)
    is_line = np.all(np.isclose(overlay, line_colour, atol=1e-6), axis=2)
    assert is_line.any()


def test_only_the_recognition_figure_is_skipped_without_the_gallery(tmp_path, monkeypatch, capsys):
    drawn = []
    names = ["fig_3_1", "fig_8_recognition", "fig_8_inliers"]
    figures = {name: lambda name=name: drawn.append(name) for name in names}
    monkeypatch.setattr(make_figures, "FIGURES", figures)
    monkeypatch.setattr(make_figures, "GALLERY_DIR", tmp_path / "gallery")
    monkeypatch.setattr(make_figures, "QUERIES_DIR", tmp_path / "queries")
    monkeypatch.setattr("sys.argv", ["make_figures.py"])
    make_figures.main()
    assert drawn == ["fig_3_1", "fig_8_inliers"]
    assert "skipped fig_8_recognition" in capsys.readouterr().out
