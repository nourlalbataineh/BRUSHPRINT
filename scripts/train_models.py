"""Tune and train every classifier with cross-validation on the train split only.

Run from the project folder with:
    .venv/bin/python scripts/train_models.py

For each model every parameter combination of its grid is scored with
stratified 5-fold cross-validation, and the best one (highest mean macro F1)
is trained again on the whole train split. It writes:
    results/cv_results.csv         one row per model: best parameters, mean and
                                   standard deviation of accuracy and macro F1
    output/cv_grid.csv             the scores of every combination (not committed)
    output/models/<model>.joblib   the trained pipelines (not committed)
The test split is never used.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import CV_SCORING, OUTPUT_DIR, RESULTS_DIR  # noqa: E402
from brushprint.models import (  # noqa: E402
    best_scores,
    build_baseline,
    build_pipelines,
    features_and_labels,
    load_features,
    train_split_only,
    tune_model,
)

CV_RESULTS_CSV = RESULTS_DIR / "cv_results.csv"
CV_GRID_CSV = OUTPUT_DIR / "cv_grid.csv"
MODELS_DIR = OUTPUT_DIR / "models"
CSV_FLOAT_FORMAT = "%.4f"


def result_row(name, search):
    """One row of the results table: the model, its best parameters and its scores."""
    # "model__C" -> "C": the pipeline step name means nothing to a reader.
    parameters = {key.replace("model__", ""): value for key, value in search.best_params_.items()}
    return {"model": name, "best_parameters": json.dumps(parameters), **best_scores(search)}


def grid_table(name, search):
    """The mean scores of every parameter combination of one model."""
    results = search.cv_results_
    return pd.DataFrame({
        "model": name,
        "parameters": [json.dumps(parameters) for parameters in results["params"]],
        "cv_accuracy_mean": results["mean_test_accuracy"],
        "cv_macro_f1_mean": results[f"mean_test_{CV_SCORING}"],
    })


def main():
    """Tune and train every model, then save the models and their scores."""
    X, y = features_and_labels(train_split_only(load_features("train")))
    print(f"{len(X)} train paintings, {X.shape[1]} features")

    # The baseline has nothing to tune: an empty grid is one combination.
    models = {"baseline": (build_baseline(), {})}
    models.update(build_pipelines())

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    grids = []
    for name, (pipeline, grid) in models.items():
        start = time.time()
        search = tune_model(pipeline, grid, X, y)
        joblib.dump(search.best_estimator_, MODELS_DIR / f"{name}.joblib")
        rows.append(result_row(name, search))
        grids.append(grid_table(name, search))
        print(f"{name}: {len(grids[-1])} combinations in {time.time() - start:.1f} s")

    table = pd.DataFrame(rows)
    table.to_csv(CV_RESULTS_CSV, index=False, float_format=CSV_FLOAT_FORMAT)
    pd.concat(grids).to_csv(CV_GRID_CSV, index=False, float_format=CSV_FLOAT_FORMAT)

    print(table.round(4).to_string(index=False))
    print(f"saved {CV_RESULTS_CSV}, {CV_GRID_CSV} and {len(rows)} models in {MODELS_DIR}")


# The guard also keeps the parallel worker processes from running the script again.
if __name__ == "__main__":
    main()
