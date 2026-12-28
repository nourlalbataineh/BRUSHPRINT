"""Build the web console into output/site/ (not committed).

Run from the project folder with:
    .venv/bin/python scripts/build_web.py

It needs scripts/train_models.py, evaluate_models.py, build_gallery.py and
build_painting_info.py to have been run. The site is a copy of web/ plus:
    brushprint.zip         this package, unchanged; it runs in the browser
    data/model.npz         the trained SVM as arrays
    data/gallery*          the features and descriptions of the known paintings
    data/model_card.json   the measured results shown on the screen, and the
                           ranges of the train paintings
    images/                the known paintings, long side 640 pixels
To look at it on this computer:
    .venv/bin/python -m http.server --directory output/site 8000
"""

import hashlib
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

from brushprint.config import (  # noqa: E402
    BORDER_FRACTION,
    CLASS_NAMES,
    OUTPUT_DIR,
    PROJECT_DIR,
    READABLE_FEATURES,
    RESULTS_DIR,
    TARGET_SHORT_SIDE,
    TRAIN_RANGE_QUANTILES,
    TYPICAL_QUANTILES,
)
from brushprint.evaluation import overall_scores, per_class_scores  # noqa: E402
from brushprint.features import FEATURE_GROUPS, feature_group  # noqa: E402
from brushprint.models import features_and_labels, load_features  # noqa: E402
from brushprint.web import outside_features  # noqa: E402

WEB_DIR = PROJECT_DIR / "web"
SITE_DIR = OUTPUT_DIR / "site"
MODEL_NAME = "svm_rbf"


def smallest_short_side():
    """The shortest side, in pixels, of a photo the painter analysis accepts."""
    side = TARGET_SHORT_SIDE
    # The same whole-pixel rounding as preprocessing.crop_border.
    while side - 2 * int(side * BORDER_FRACTION) < TARGET_SHORT_SIDE:
        side += 1
    return side


def feature_group_sizes():
    """{group: number of features}, with the groups of the ablation."""
    X, _ = features_and_labels(load_features("train"))
    groups = [feature_group(name) for name in X.columns]
    return {group: groups.count(group) for group in FEATURE_GROUPS}


def training_profiles(table):
    """What is usual among the train paintings; the other rows of the table are not used.

    "train_range": {feature: [low, high]} over all the train paintings;
    "readable": {feature: its standard deviation, and [low, median, high] of
    each painter}, for the features that explain a prediction.
    """
    train = table[table["split"] == "train"]
    X, _ = features_and_labels(train)
    readable = {}
    for name in READABLE_FEATURES:
        readable[name] = {"std": float(train[name].std())}
        for painter in CLASS_NAMES:
            values = train.loc[train["label"] == painter, name]
            readable[name][painter] = values.quantile(TYPICAL_QUANTILES).tolist()
    return {
        "paintings": len(train),
        "train_range": {name: X[name].quantile(TRAIN_RANGE_QUANTILES).tolist() for name in X.columns},
        "readable": readable,
    }


def typical_outside(table, train_range):
    """How many features of a test painting are usually outside the train range (the median).

    It only describes the test paintings on the screen; nothing is chosen with it.
    """
    test = table[table["split"] == "test"]
    counts = [len(outside_features(row, train_range)) for row in test.to_dict("records")]
    return float(pd.Series(counts).median())


def model_card():
    """The numbers of the model that the screen shows, all from the tables in results/."""
    # The score tables are rounded to 4 decimals. Rounding them again to one
    # decimal of a percentage can be wrong (84.848% is saved as 0.8485 and
    # would show as 84.9%), so the scores are taken from the predictions.
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    per_class = per_class_scores(predictions["label"], predictions[MODEL_NAME])
    accuracy = overall_scores(predictions["label"], predictions[MODEL_NAME])["accuracy"]
    recognition = pd.read_csv(RESULTS_DIR / "recognition_results.csv")
    known = recognition[recognition["known"]]
    unknown = recognition[~recognition["known"]]
    evidence = pd.read_csv(RESULTS_DIR / "learning_evidence.csv")
    ablation = evidence[evidence["experiment"] == "ablation"]
    info = pd.read_csv(RESULTS_DIR / "painting_info.csv")
    features = pd.read_csv(RESULTS_DIR / "features.csv")
    profiles = training_profiles(features)
    profiles["typical_outside"] = typical_outside(features, profiles["train_range"])
    return {
        "model": MODEL_NAME,
        "test_paintings": len(predictions),
        "accuracy": float(accuracy),
        "per_class": {
            name: {"precision": float(precision), "recall": float(recall)}
            for name, precision, recall
            in zip(per_class["class"], per_class["precision"], per_class["recall"])
        },
        "known_photos": len(known),
        "known_recognised": int((known["outcome"] == "recognised").sum()),
        "unknown_photos": len(unknown),
        "false_accepts": int((unknown["outcome"] != "rejected").sum()),
        "gallery_paintings": len(info),
        "smallest_short_side": smallest_short_side(),
        "feature_groups": feature_group_sizes(),
        "ablation": [
            {"setting": setting, "features": int(features), "accuracy": float(accuracy)}
            for setting, features, accuracy
            in zip(ablation["setting"], ablation["features"], ablation["cv_accuracy_mean"])
        ],
        "profiles": profiles,
    }


def zip_package(out_path):
    """Pack the Python files of brushprint/ into a zip the browser unpacks."""
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((PROJECT_DIR / "brushprint").glob("*.py")):
            # A fixed date, so the same code always gives the same zip.
            archive.writestr(
                zipfile.ZipInfo(f"brushprint/{path.name}"), path.read_bytes(), zipfile.ZIP_DEFLATED
            )


def stamp_service_worker():
    """Give the service worker a number that changes whenever a file of the site changes."""
    digest = hashlib.sha256()
    for path in sorted(SITE_DIR.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(SITE_DIR)).encode("utf-8"))
            digest.update(path.read_bytes())
    path = SITE_DIR / "sw.js"
    text = path.read_text(encoding="utf-8")
    if 'const BUILD = "dev";' not in text:
        raise ValueError("web/sw.js has no BUILD line to replace")
    path.write_text(text.replace('const BUILD = "dev";', f'const BUILD = "{digest.hexdigest()[:12]}";'), encoding="utf-8")


def folder_size(path):
    """Total size in MB of a file or of everything in a folder."""
    files = [path] if path.is_file() else [file for file in path.rglob("*") if file.is_file()]
    return sum(file.stat().st_size for file in files) / 1e6


def main():
    """Build the whole site in output/site/."""
    # Built from scratch each time, so no file of an older build stays behind.
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    shutil.copytree(WEB_DIR, SITE_DIR, ignore=shutil.ignore_patterns(".DS_Store"))
    (SITE_DIR / "data").mkdir()

    zip_package(SITE_DIR / "brushprint.zip")
    export_model(SITE_DIR / "data" / "model.npz")
    (SITE_DIR / "data" / "model_card.json").write_text(json.dumps(model_card(), indent=2), encoding="utf-8")
    export_gallery(SITE_DIR)
    stamp_service_worker()
    # GitHub Pages would otherwise run the files through its Jekyll site builder.
    (SITE_DIR / ".nojekyll").touch()

    for path in sorted(SITE_DIR.iterdir()):
        print(f"{folder_size(path):8.2f} MB  {path.name}")
    print(f"{folder_size(SITE_DIR):8.2f} MB  in total, {SITE_DIR}")


# The guard also keeps the parallel worker processes from running the script again.
if __name__ == "__main__":
    main()
