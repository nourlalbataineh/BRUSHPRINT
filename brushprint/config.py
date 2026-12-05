"""Paths and constants shared by every stage of the pipeline."""

from pathlib import Path

# The project folder is the parent of this package, so paths work from any
# working directory (scripts, tests, notebooks).
PROJECT_DIR = Path(__file__).resolve().parent.parent

# WikiArt archive. Read only: nothing in the pipeline writes here.
DATA_DIR = PROJECT_DIR / "Data"

# Everything generated from the archive: the cleaned dataset and large outputs.
OUTPUT_DIR = PROJECT_DIR / "output"
DATASET_DIR = OUTPUT_DIR / "dataset"
METADATA_CSV = OUTPUT_DIR / "metadata.csv"

# Small, committed results: report figures and result tables.
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"

# The three painters, in the order used for labels and figures.
CLASS_NAMES = ["van_gogh", "monet", "rembrandt"]

# One fixed seed for every random choice, so each run gives the same result.
SEED = 42
