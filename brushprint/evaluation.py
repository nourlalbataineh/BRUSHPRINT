"""Evaluation: test scores, feature importance and evidence that the models learn.

The functions that measure the learning (shuffled labels, learning curve,
ablation) use cross-validation and are meant for the train split only.
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve

from brushprint.config import (
    CLASS_NAMES,
    CV_FOLDS,
    LABEL_SHUFFLES,
    LEARNING_CURVE_FRACTIONS,
    PERMUTATION_REPEATS,
    RESULTS_DIR,
    SEED,
)
from brushprint.models import best_scores, tune_model

CV_RESULTS_CSV = RESULTS_DIR / "cv_results.csv"

# Feature groups compared in the ablation, by the start of the column name.
FEATURE_GROUPS = {
    "Colour and intensity": ("image_",),
    "Texture (LBP, GLCM, Gabor)": ("lbp_", "glcm_", "gabor_"),
    "Edges and strokes (HOG, Harris, strokes)": ("hog_", "harris_", "edge_", "stroke_"),
}


def feature_group(name):
    """The group a feature column belongs to, from the start of its name."""
    for group, prefixes in FEATURE_GROUPS.items():
        if name.startswith(prefixes):
            return group
    raise ValueError(f"{name!r} does not belong to any feature group")


def group_columns(columns, group):
    """The columns that belong to one feature group, in their original order."""
    return [name for name in columns if name.startswith(FEATURE_GROUPS[group])]


def best_model_name():
    """The model with the highest cross-validated macro F1 (train split).

    The best model is chosen before looking at the test split. Choosing the
    one with the highest test score would make that score too optimistic.
    """
    results = pd.read_csv(CV_RESULTS_CSV).set_index("model")
    return results["cv_macro_f1_mean"].idxmax()


def per_class_scores(y_true, y_pred):
    """Precision, recall, F1 and number of paintings per painter, in the order of CLASS_NAMES."""
    # A painter that is never predicted has no precision (0 / 0); it counts as 0.
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_NAMES, zero_division=0
    )
    return pd.DataFrame({
        "class": CLASS_NAMES, "precision": precision, "recall": recall, "f1": f1, "paintings": support,
    })


def overall_scores(y_true, y_pred):
    """Accuracy, and the plain mean over the painters of precision, recall and F1."""
    classes = per_class_scores(y_true, y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": classes["precision"].mean(),
        "macro_recall": classes["recall"].mean(),
        "macro_f1": classes["f1"].mean(),
    }


def painter_confusion(y_true, y_pred):
    """Confusion matrix: rows are true painters, columns predicted ones, both in CLASS_NAMES order."""
    return confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)


def permutation_scores(model, X, y):
    """Drop in accuracy when one feature is shuffled: its mean and standard deviation.

    Shuffling a column breaks its link with the painter while the trained
    model stays the same, so the drop shows how much the model relies on it.
    """
    result = permutation_importance(
        model, X, y, scoring="accuracy", n_repeats=PERMUTATION_REPEATS, random_state=SEED, n_jobs=-1
    )
    return result.importances_mean, result.importances_std


def cv_folds():
    """The same folds that were used to tune the models."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def evidence_row(experiment, setting, paintings, features, accuracy_mean, accuracy_std):
    """One row of the learning evidence table. paintings is the number trained on in each fold."""
    return {
        "experiment": experiment,
        "setting": setting,
        "paintings": paintings,
        "features": features,
        "cv_accuracy_mean": accuracy_mean,
        "cv_accuracy_std": accuracy_std,
    }


def shuffled_label_test(pipeline, X, y):
    """CV accuracy with the real labels, then with the labels in random order.

    Shuffled labels have no link with the features, so a sound evaluation
    must fall to chance level (1/3). A higher score would reveal a leak.
    """
    train_size = len(X) * (CV_FOLDS - 1) // CV_FOLDS
    rng = np.random.default_rng(SEED)
    rows = []
    for number in range(LABEL_SHUFFLES + 1):
        # Number 0 keeps the real labels, as the reference.
        labels = y.to_numpy() if number == 0 else rng.permutation(y.to_numpy())
        setting = "real labels" if number == 0 else f"shuffle {number}"
        scores = cross_val_score(pipeline, X, labels, scoring="accuracy", cv=cv_folds(), n_jobs=-1)
        rows.append(evidence_row("shuffled_labels", setting, train_size, X.shape[1], scores.mean(), scores.std()))
    return rows


def learning_curve_test(pipeline, X, y):
    """CV accuracy when only a part of the training paintings of each fold is used."""
    sizes, _, scores = learning_curve(
        pipeline, X, y, train_sizes=LEARNING_CURVE_FRACTIONS, cv=cv_folds(),
        scoring="accuracy", shuffle=True, random_state=SEED, n_jobs=-1,
    )
    rows = []
    for fraction, size, fold_scores in zip(LEARNING_CURVE_FRACTIONS, sizes, scores):
        rows.append(evidence_row(
            "learning_curve", f"{fraction:.0%}", int(size), X.shape[1], fold_scores.mean(), fold_scores.std()
        ))
    return rows


def ablation_test(pipeline, grid, X, y):
    """CV accuracy with each feature group on its own, and with all the features.

    The parameters are tuned again for each group: the best ones for 149
    features do not suit 35, which would make small groups look worse.
    """
    train_size = len(X) * (CV_FOLDS - 1) // CV_FOLDS
    selections = {group: group_columns(X.columns, group) for group in FEATURE_GROUPS}
    selections["All features"] = list(X.columns)
    rows = []
    for setting, columns in selections.items():
        scores = best_scores(tune_model(pipeline, grid, X[columns], y))
        rows.append(evidence_row(
            "ablation", setting, train_size, len(columns), scores["cv_accuracy_mean"], scores["cv_accuracy_std"]
        ))
    return rows
