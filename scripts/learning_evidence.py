"""Show that the best model really learns, with cross-validation on the train split only.

Run from the project folder with:
    .venv/bin/python scripts/learning_evidence.py

It writes results/learning_evidence.csv with three experiments:
    shuffled_labels   accuracy with the real labels and with shuffled ones
    learning_curve    accuracy with 10% to 100% of the training paintings
    ablation          accuracy with each feature group alone and with all
The test split is never used.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402

from brushprint.config import OUTPUT_DIR, RESULTS_DIR  # noqa: E402
from brushprint.evaluation import (  # noqa: E402
    ablation_test,
    best_model_name,
    learning_curve_test,
    shuffled_label_test,
)
from brushprint.models import (  # noqa: E402
    build_pipelines,
    features_and_labels,
    load_features,
    train_split_only,
)

LEARNING_EVIDENCE_CSV = RESULTS_DIR / "learning_evidence.csv"
MODELS_DIR = OUTPUT_DIR / "models"


def main():
    """Run the three experiments and write their table."""
    X, y = features_and_labels(train_split_only(load_features("train")))
    name = best_model_name()
    # clone keeps the tuned parameters and forgets everything that was learnt.
    tuned_pipeline = clone(joblib.load(MODELS_DIR / f"{name}.joblib"))
    pipeline, grid = build_pipelines()[name]
    print(f"best model: {name}")

    rows = shuffled_label_test(tuned_pipeline, X, y)
    rows += learning_curve_test(tuned_pipeline, X, y)
    rows += ablation_test(pipeline, grid, X, y)

    table = pd.DataFrame(rows)
    table.to_csv(LEARNING_EVIDENCE_CSV, index=False, float_format="%.4f")
    print(table.round(4).to_string(index=False))
    print(f"saved {LEARNING_EVIDENCE_CSV}")


# The guard also keeps the parallel worker processes from running the script again.
if __name__ == "__main__":
    main()
