"""Export the trained SVM as plain arrays for the web console.

Run from the project folder, after scripts/train_models.py, with:
    .venv/bin/python scripts/export_web_model.py <output file>.npz

A saved scikit-learn model only loads in the version that made it. The arrays
load anywhere, and brushprint/web.py computes the same predictions from them.
"""

import sys
from pathlib import Path

import joblib
import numpy as np

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import OUTPUT_DIR  # noqa: E402

MODEL_PATH = OUTPUT_DIR / "models" / "svm_rbf.joblib"


def model_arrays(pipeline):
    """Everything the prediction needs from a fitted StandardScaler and RBF SVC."""
    scaler = pipeline.named_steps["scaler"]
    svm = pipeline.named_steps["model"]
    return {
        "feature_names": np.array(pipeline.feature_names_in_, dtype=str),
        "classes": np.array(svm.classes_, dtype=str),
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "support_vectors": svm.support_vectors_,
        "n_support": svm.n_support_,
        "dual_coef": svm.dual_coef_,
        "intercept": svm.intercept_,
        # With gamma="scale" the number is only known after fitting, and only
        # the private attribute holds it in both cases.
        "gamma": np.array(svm._gamma),
        "prob_a": svm.probA_,
        "prob_b": svm.probB_,
    }


def export_model(out_path):
    """Write the arrays of the trained SVM to an .npz file."""
    np.savez(out_path, **model_arrays(joblib.load(MODEL_PATH)))


def main():
    """Export the model to the file given on the command line."""
    if len(sys.argv) != 2:
        sys.exit("usage: export_web_model.py <output file>.npz")
    export_model(Path(sys.argv[1]))
    print(f"saved {sys.argv[1]}")


if __name__ == "__main__":
    main()
