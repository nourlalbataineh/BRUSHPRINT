"""Measure the trained models on the test split.

Run from the project folder, after scripts/train_models.py, with:
    .venv/bin/python scripts/evaluate_models.py

The models are only loaded and used to predict; nothing is trained here.
It writes to results/:
    test_results.csv         one row per model: accuracy and macro averages
    test_per_class.csv       precision, recall and F1 of every painter
    test_predictions.csv     the painter predicted by every model for every painting
    test_probabilities.csv   the SVM's probability of each painter for every painting
    feature_importance.csv   permutation importance of the best model and
                             impurity importance of the Random Forest
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import CLASS_NAMES, OUTPUT_DIR, RESULTS_DIR  # noqa: E402
from brushprint.evaluation import (  # noqa: E402
    best_model_name,
    overall_scores,
    per_class_scores,
    permutation_scores,
)
from brushprint.models import build_pipelines, features_and_labels, load_features  # noqa: E402

MODELS_DIR = OUTPUT_DIR / "models"
CSV_FLOAT_FORMAT = "%.4f"


def save_table(table, file_name):
    """Write a result table to results/."""
    path = RESULTS_DIR / file_name
    table.to_csv(path, index=False, float_format=CSV_FLOAT_FORMAT)
    print(f"saved {path}")


def load_models():
    """The trained models: {name: pipeline}, the baseline first."""
    models = {}
    for name in ["baseline", *build_pipelines()]:
        path = MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/train_models.py first")
        models[name] = joblib.load(path)
    return models


def importance_table(best_model, forest, X, y):
    """One row per feature with both importance measures, the most important first."""
    mean, std = permutation_scores(best_model, X, y)
    table = pd.DataFrame({
        "feature": X.columns,
        "permutation_mean": mean,
        "permutation_std": std,
        "forest_impurity": forest.named_steps["model"].feature_importances_,
    })
    return table.sort_values("permutation_mean", ascending=False, kind="stable")


def probability_table(svm, test, X):
    """One row per painting: the SVM's label and its probability for each painter.

    The label comes from the votes of the decision function, the
    probabilities from sigmoids fitted to it, so for a few paintings the most
    probable painter is not the predicted one.
    """
    table = test[["image_id", "label"]].copy()
    table["svm_prediction"] = svm.predict(X)
    probabilities = pd.DataFrame(svm.predict_proba(X), columns=svm.classes_, index=test.index)
    for name in CLASS_NAMES:
        table[f"p_{name}"] = probabilities[name]
    return table


def main():
    """Predict the test split with every saved model and write the score tables."""
    test = load_features("test")
    X, y = features_and_labels(test)
    models = load_models()
    print(f"{len(X)} test paintings, {X.shape[1]} features")

    result_rows = []
    class_tables = []
    predictions = test[["image_id", "label"]].copy()
    for name, model in models.items():
        predicted = model.predict(X)
        predictions[name] = predicted
        result_rows.append({"model": name, **overall_scores(y, predicted)})
        class_table = per_class_scores(y, predicted)
        class_table.insert(0, "model", name)
        class_tables.append(class_table)

    results = pd.DataFrame(result_rows)
    per_class = pd.concat(class_tables)
    best = best_model_name()
    save_table(results, "test_results.csv")
    save_table(per_class, "test_per_class.csv")
    save_table(predictions, "test_predictions.csv")
    save_table(probability_table(models["svm_rbf"], test, X), "test_probabilities.csv")
    save_table(importance_table(models[best], models["random_forest"], X, y), "feature_importance.csv")

    print(results.round(4).to_string(index=False))
    print(f"best model by cross-validation: {best}")
    print(per_class[per_class["model"] == best].round(4).to_string(index=False))


# The guard also keeps the parallel worker processes from running the script again.
if __name__ == "__main__":
    main()
