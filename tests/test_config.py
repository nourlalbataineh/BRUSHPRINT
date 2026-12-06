"""Checks that the shared configuration has the values every stage relies on."""

from pathlib import Path

from brushprint import config


def test_project_dir_is_the_repository_root():
    # The package folder must sit directly inside the project folder.
    assert (config.PROJECT_DIR / "brushprint" / "config.py").is_file()


def test_all_paths_are_inside_the_project():
    paths = [
        config.DATA_DIR,
        config.OUTPUT_DIR,
        config.DATASET_DIR,
        config.METADATA_CSV,
        config.FIGURES_DIR,
        config.RESULTS_DIR,
    ]
    for path in paths:
        assert isinstance(path, Path)
        assert path.is_absolute()
        assert path.is_relative_to(config.PROJECT_DIR), path


def test_dataset_and_metadata_live_in_output():
    assert config.DATASET_DIR == config.OUTPUT_DIR / "dataset"
    assert config.METADATA_CSV == config.OUTPUT_DIR / "metadata.csv"


def test_class_names():
    assert config.CLASS_NAMES == ["van_gogh", "monet", "rembrandt"]


def test_seed():
    assert config.SEED == 42


def test_example_images_and_painter_names_cover_every_class():
    assert list(config.EXAMPLE_IMAGES) == config.CLASS_NAMES
    assert list(config.PAINTER_NAMES) == config.CLASS_NAMES


def test_patches_fit_in_the_resized_image():
    assert config.PATCH_SIZE <= config.TARGET_SHORT_SIDE
    assert 0 < config.BORDER_FRACTION < 0.5
    assert config.MAX_PATCH_DRAWS >= config.N_PATCHES
