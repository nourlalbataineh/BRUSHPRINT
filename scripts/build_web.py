"""Build the web console into output/site/ (not committed).

Run from the project folder with:
    .venv/bin/python scripts/build_web.py

It needs scripts/train_models.py, evaluate_models.py, build_gallery.py and
build_painting_info.py to have been run. The site is a copy of web/ plus:
    brushprint.zip         this package, unchanged; it runs in the browser
    data/model.npz         the trained SVM as arrays
    data/gallery*          the features and descriptions of the known paintings
    data/model_card.json   the measured results shown on the screen
    images/                the known paintings, long side 640 pixels
To look at it on this computer:
    .venv/bin/python -m http.server --directory output/site 8000
"""

import json
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

# The script is started as a file. Adding the project folder lets it import the
# brushprint package, and adding scripts/ the two export scripts.
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from export_web_gallery import export_gallery  # noqa: E402
from export_web_model import export_model  # noqa: E402

from brushprint.config import OUTPUT_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402

WEB_DIR = PROJECT_DIR / "web"
SITE_DIR = OUTPUT_DIR / "site"
MODEL_NAME = "svm_rbf"


def model_card():
    """The numbers of the model that the screen shows, all read from results/."""
    scores = pd.read_csv(RESULTS_DIR / "test_results.csv").set_index("model").loc[MODEL_NAME]
    per_class = pd.read_csv(RESULTS_DIR / "test_per_class.csv")
    per_class = per_class[per_class["model"] == MODEL_NAME].set_index("class")
    recognition = pd.read_csv(RESULTS_DIR / "recognition_results.csv")
    known = recognition[recognition["known"]]
    unknown = recognition[~recognition["known"]]
    evidence = pd.read_csv(RESULTS_DIR / "learning_evidence.csv")
    ablation = evidence[evidence["experiment"] == "ablation"]
    info = pd.read_csv(RESULTS_DIR / "painting_info.csv")
    return {
        "model": MODEL_NAME,
        "test_paintings": int(per_class["paintings"].sum()),
        "accuracy": float(scores["accuracy"]),
        "per_class": {
            name: {"precision": float(row["precision"]), "recall": float(row["recall"])}
            for name, row in per_class.iterrows()
        },
        "known_photos": len(known),
        "known_recognised": int((known["outcome"] == "recognised").sum()),
        "unknown_photos": len(unknown),
        "false_accepts": int((unknown["outcome"] != "rejected").sum()),
        "gallery_paintings": len(info),
        "ablation": [
            {"setting": setting, "features": int(features), "accuracy": float(accuracy)}
            for setting, features, accuracy
            in zip(ablation["setting"], ablation["features"], ablation["cv_accuracy_mean"])
        ],
    }


def zip_package(out_path):
    """Pack the Python files of brushprint/ into a zip the browser unpacks."""
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((PROJECT_DIR / "brushprint").glob("*.py")):
            archive.write(path, f"brushprint/{path.name}")


def folder_size(path):
    """Total size in MB of a file or of everything in a folder."""
    files = [path] if path.is_file() else [file for file in path.rglob("*") if file.is_file()]
    return sum(file.stat().st_size for file in files) / 1e6


def main():
    # Built from scratch each time, so no file of an older build stays behind.
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    shutil.copytree(WEB_DIR, SITE_DIR, ignore=shutil.ignore_patterns(".DS_Store"))
    (SITE_DIR / "data").mkdir()

    zip_package(SITE_DIR / "brushprint.zip")
    export_model(SITE_DIR / "data" / "model.npz")
    (SITE_DIR / "data" / "model_card.json").write_text(json.dumps(model_card(), indent=2), encoding="utf-8")
    export_gallery(SITE_DIR)
    # GitHub Pages would otherwise run the files through its Jekyll site builder.
    (SITE_DIR / ".nojekyll").touch()

    for path in sorted(SITE_DIR.iterdir()):
        print(f"{folder_size(path):8.2f} MB  {path.name}")
    print(f"{folder_size(SITE_DIR):8.2f} MB  in total, {SITE_DIR}")


# The guard also keeps the parallel worker processes from running the script again.
if __name__ == "__main__":
    main()
