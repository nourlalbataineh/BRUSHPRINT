"""Classifiers: loading the feature table and the pipelines and grids to tune.

Every model is a scikit-learn Pipeline of a StandardScaler and a classifier.
Because the scaler is part of the pipeline, cross-validation fits it again on
the training part of each fold, so the held-out part never influences it.
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from brushprint.config import (
    CV_FOLDS,
    CV_SCORING,
    KNN_NEIGHBOURS,
    KNN_WEIGHTS,
    LR_C,
    LR_MAX_ITER,
    RESULTS_DIR,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF,
    RF_TREES,
    SEED,
    SVM_C,
    SVM_GAMMA,
)

FEATURES_CSV = RESULTS_DIR / "features.csv"

# Columns of the feature table that are not features.
LABEL_COLUMN = "label"
SPLIT_COLUMN = "split"
NON_FEATURE_COLUMNS = ["image_id", LABEL_COLUMN, SPLIT_COLUMN]


def load_features(split):
    """Rows of results/features.csv that belong to one split ("train" or "test")."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', not {split!r}")
    table = pd.read_csv(FEATURES_CSV)
    return table[table[SPLIT_COLUMN] == split].reset_index(drop=True)


def train_split_only(table):
    """Return the table unchanged, or raise ValueError if any row is not a train row.

    Called just before training, so a mistake in loading the data cannot
    silently let test paintings into the models.
    """
    other_rows = int((table[SPLIT_COLUMN] != "train").sum())
    if other_rows > 0:
        raise ValueError(f"{other_rows} rows are not from the train split")
    return table


def features_and_labels(table):
    """Split the table into the feature columns (X) and the painter labels (y)."""
    return table.drop(columns=NON_FEATURE_COLUMNS), table[LABEL_COLUMN]


def scaled_pipeline(classifier):
    """Standardise every feature (mean 0, standard deviation 1), then classify."""
    return Pipeline([("scaler", StandardScaler()), ("model", classifier)])


def build_pipelines():
    """The models to compare: {name: (pipeline, parameter grid)}.

    In a grid, "model__C" means the parameter C of the pipeline step "model".
    """
    return {
        "logistic_regression": (
            scaled_pipeline(LogisticRegression(max_iter=LR_MAX_ITER)),
            {"model__C": LR_C},
        ),
        "knn": (
            scaled_pipeline(KNeighborsClassifier()),
            {"model__n_neighbors": KNN_NEIGHBOURS, "model__weights": KNN_WEIGHTS},
        ),
        "svm_rbf": (
            # probability=True also fits a sigmoid to the decision values of
            # each pair of painters, so the model can give a probability per
            # painter. The predicted labels do not change.
            scaled_pipeline(SVC(kernel="rbf", probability=True, random_state=SEED)),
            {"model__C": SVM_C, "model__gamma": SVM_GAMMA},
        ),
        # Trees do not need scaled features, but scaling does not hurt them and
        # keeps all the models in the same form.
        "random_forest": (
            scaled_pipeline(RandomForestClassifier(n_estimators=RF_TREES, random_state=SEED)),
            {"model__max_depth": RF_MAX_DEPTH, "model__min_samples_leaf": RF_MIN_SAMPLES_LEAF},
        ),
    }


def build_baseline():
    """Always predicts the most frequent class: the score a useful model must beat."""
    return DummyClassifier(strategy="most_frequent")


def tune_model(pipeline, grid, X, y, n_jobs=-1):
    """Try every parameter combination of the grid with cross-validation.

    Returns the fitted GridSearchCV. Its best_estimator_ is the pipeline with
    the highest mean CV_SCORING, trained again on all of X.
    n_jobs is the number of parallel processes (-1: one per processor core).
    """
    # The fixed seed gives every model and every combination the same folds,
    # so their scores can be compared directly.
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        pipeline, grid, scoring=["accuracy", CV_SCORING], refit=CV_SCORING, cv=folds, n_jobs=n_jobs
    )
    return search.fit(X, y)


def best_scores(search):
    """Mean and standard deviation over the folds of the best combination's scores."""
    best = search.best_index_
    results = search.cv_results_
    return {
        "cv_accuracy_mean": results["mean_test_accuracy"][best],
        "cv_accuracy_std": results["std_test_accuracy"][best],
        "cv_macro_f1_mean": results[f"mean_test_{CV_SCORING}"][best],
        "cv_macro_f1_std": results[f"std_test_{CV_SCORING}"][best],
    }
