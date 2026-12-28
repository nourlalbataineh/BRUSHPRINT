"""Show the painter classifier and the painting recognition on example images.

Run from the project folder with:
    .venv/bin/python scripts/demo.py classify <image or folder>
    .venv/bin/python scripts/demo.py recognise <image or folder>
    .venv/bin/python scripts/demo.py pick [folder]

classify   the painter the SVM predicts, with its three probabilities. If the
           images are in a folder named after one of the three painters, it
           also prints right or wrong, and the accuracy at the end. Recognition
           is never used here.
recognise  which known painting the image shows, as scripts/identify.py
pick       a random image from one numbered folder of output/demo/, or one
           from each, with the command to run on it
The example images are made by scripts/make_demo.py. Needs
scripts/train_models.py, and for recognise also scripts/build_gallery.py and
scripts/build_painting_info.py, to have been run once.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import joblib
from joblib import Parallel, delayed

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import CLASS_NAMES, DEMO_DIR, PAINTER_NAMES, PROJECT_DIR  # noqa: E402
from scripts.identify import MODEL_PATH, find_matches, predict_painter, print_identity  # noqa: E402

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# The numbered folders of output/demo/: the question each one answers and the
# commands to run on it.
FOLDERS = {
    "01_test_paintings": ("Who painted a painting the classifier has never seen?", ["classify"]),
    "02_picked_from_test": ("Which test paintings are clear, which are close, and which are wrong?", ["classify"]),
    "03_unused_paintings": ("What about paintings that are in neither the dataset nor the gallery?", ["recognise"]),
    "04_other_painters": ("What does the classifier say about other painters?", ["classify"]),
    "05_leonardo": ("Are the Leonardo paintings recognised, and what does the classifier say?", ["recognise", "classify"]),
    "06_sketches_and_early_work": ("Does the classifier work on sketches and early paintings?", ["classify"]),
    "07_recognise_known": ("Which painting is in the photo?", ["recognise"]),
    "08_recognise_unknown": ("Is a painting outside the gallery rejected?", ["recognise"]),
    "09_recognise_hard": ("How strong can a distortion be?", ["recognise"]),
    "10_changed_and_not_paintings": ("What about changed copies, and images that are not paintings?", ["recognise", "classify"]),
    "11_phone": ("What about real photos?", ["recognise"]),
}


def find_images(target):
    """The image files of a folder and its subfolders in order, or the one given file."""
    if target.is_file():
        return [target]
    images = []
    for path in sorted(target.rglob("*")):
        # Files starting with "." are made by macOS and are not images.
        if path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith("."):
            images.append(path)
    return images


# =============================================================================
# CLASSIFY
# =============================================================================

def painter_answer(path, model):
    """(class name, probabilities, features, None), or (None, None, None, message) if there is no answer."""
    # Folders run in parallel, one image per core, so OpenCV must not start
    # its own threads on top.
    cv2.setNumThreads(1)
    try:
        label, probabilities, features = predict_painter(path, model)
    except (ValueError, OSError) as error:
        # Too small, or not an image. The other images still get an answer.
        return None, None, None, str(error)
    return label, probabilities, features, None


def classify(paths, n_jobs=-1):
    """Print the predicted painter of every image; return the class names (None: no answer)."""
    model = joblib.load(MODEL_PATH)
    print("  ".join(f"{PAINTER_NAMES[name]:>9}" for name in CLASS_NAMES) + "   predicted")
    # A generator, so each line appears as soon as its image is ready.
    answers = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(painter_answer)(path, model) for path in paths
    )
    labels = []
    outcomes = []
    for path, (label, probabilities, _, message) in zip(paths, answers):
        labels.append(label)
        if label is None:
            print(f"no prediction for {path.name}: {message}")
            continue
        line = "  ".join(f"{100 * probabilities[name]:8.1f}%" for name in CLASS_NAMES)
        line += f"   {PAINTER_NAMES[label]:<9}"
        if path.parent.name in CLASS_NAMES:
            right = label == path.parent.name
            outcomes.append(right)
            line += "  right" if right else "  WRONG"
        print(f"{line}  {path.name}", flush=True)
    if len(outcomes) > 1:
        print(f"{sum(outcomes)} of {len(outcomes)} right: accuracy {sum(outcomes) / len(outcomes):.3f}")
    return labels


# =============================================================================
# RECOGNISE
# =============================================================================

def photo_matches(path):
    """(matches, None), or (None, message) if the file is not an image."""
    try:
        return find_matches(path), None
    except ValueError as error:
        return None, str(error)


def photo_matches_on_one_core(path):
    """photo_matches with OpenCV on one core, for photos that are matched in parallel."""
    cv2.setNumThreads(1)
    return photo_matches(path)


def recognise(paths):
    """Print which known painting every image shows; return the painting ids (None: unreadable)."""
    if len(paths) == 1:
        # One search uses all the cores by itself.
        searches = [photo_matches(paths[0])]
    else:
        # Several photos are faster side by side, one per core. A generator,
        # so each answer appears as soon as it is ready.
        searches = Parallel(n_jobs=-1, return_as="generator")(
            delayed(photo_matches_on_one_core)(path) for path in paths
        )
    painting_ids = []
    for path, (matches, message) in zip(paths, searches):
        print(f"\n{path.name}")
        if matches is None:
            print(message)
            painting_ids.append(None)
        else:
            painting_ids.append(print_identity(path, matches))
        sys.stdout.flush()
    return painting_ids


# =============================================================================
# PICK
# =============================================================================

def pick_images(folders):
    """One random image from each folder that has any: [(folder name, path)]."""
    picked = []
    for name in folders:
        images = find_images(DEMO_DIR / name)
        if images:
            picked.append((name, random.choice(images)))
    return picked


def print_picks(folders):
    """Print the question and ready-to-run commands for one random image of each folder."""
    for name, path in pick_images(folders):
        question, commands = FOLDERS[name]
        print(f"\n{name}: {question}")
        for command in commands:
            # The quotes keep the brackets in some file names away from the shell.
            print(f'python scripts/demo.py {command} "{path.relative_to(PROJECT_DIR)}"')


def main():
    """Read the command line and run classify, recognise or pick."""
    parser = argparse.ArgumentParser(description="Show the classifier and the recognition on example images.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["classify", "recognise"]:
        commands.add_parser(name).add_argument("target", type=Path, help="an image or a folder")
    commands.add_parser("pick").add_argument("folder", nargs="?", choices=list(FOLDERS))
    arguments = parser.parse_args()

    if arguments.command == "pick":
        if not DEMO_DIR.is_dir():
            sys.exit(f"{DEMO_DIR} not found: run scripts/make_demo.py first")
        print_picks([arguments.folder] if arguments.folder else list(FOLDERS))
        return

    if not arguments.target.exists():
        sys.exit(f"not found: {arguments.target}")
    paths = find_images(arguments.target)
    if not paths:
        sys.exit(f"no JPEG or PNG image in {arguments.target}")
    if arguments.command == "classify":
        # Starting parallel processes takes longer than one image.
        classify(paths, n_jobs=1 if len(paths) == 1 else -1)
    else:
        recognise(paths)


if __name__ == "__main__":
    main()
