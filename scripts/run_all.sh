#!/bin/sh
# Run the whole pipeline on the dataset and write every result and figure.
#
# Run from the project folder with:
#     sh scripts/run_all.sh
#
# It needs the dataset in output/dataset/ (scripts/prepare_dataset.py builds
# it from the WikiArt archive) and replaces the files in results/ and figures/.
# The recognition of known paintings also uses paintings that are not in the
# dataset, so that part runs only when the archive and output/unused/ are here.

set -eu

cd "$(dirname "$0")/.."

PYTHON=".venv/bin/python"

if [ ! -d output/dataset ]; then
    echo "output/dataset/ not found: run scripts/prepare_dataset.py first" >&2
    exit 1
fi

# Print the name of a script, then run it.
run() {
    echo
    echo "=== $*"
    "$PYTHON" "scripts/$@"
}

run class_statistics.py
run stroke_statistics.py
run extract_features.py
run train_models.py
run learning_evidence.py
run evaluate_models.py

if [ -d Data/wikiart ] && [ -d output/unused ]; then
    run build_gallery.py
    run build_painting_info.py
    run make_queries.py
    run evaluate_recognition.py validation
    run evaluate_recognition.py test
    run stress_recognition.py
else
    echo
    echo "=== recognition skipped: Data/wikiart/ or output/unused/ not found"
fi

run make_figures.py
