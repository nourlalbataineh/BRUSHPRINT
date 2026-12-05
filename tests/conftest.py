"""Shared pytest setup: skip dataset tests when the dataset is not available."""

import pytest

from brushprint.config import DATASET_DIR


def pytest_collection_modifyitems(config, items):
    # The image folder is the signal, not metadata.csv: the CSV is committed to
    # the repository, but the images are not, so on GitHub the folder is missing.
    if DATASET_DIR.is_dir():
        return

    skip_data = pytest.mark.skip(reason=f"dataset folder not found: {DATASET_DIR}")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip_data)
