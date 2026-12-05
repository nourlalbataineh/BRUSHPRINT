"""Unit tests for scripts/prepare_dataset.py on a small synthetic archive.

Each test builds a fake WikiArt archive in a temporary folder, points the
script's path constants at it and runs the real pipeline. No real data is used.
"""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "prepare_dataset.py"

# Genre codes used by wclasses.csv (see GENRE_NAMES in the script).
LANDSCAPE = "133"
PORTRAIT = "135"
SKETCH_AND_STUDY = "137"

# Small images keep the tests fast, so the size rule is lowered to match.
TEST_MIN_SIDE = 64
GOOD_IMAGE_SIZE = 96


def load_script():
    # scripts/ is not a package, so the script is loaded from its file path.
    spec = importlib.util.spec_from_file_location("prepare_dataset", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_dataset = load_script()


# =============================================================================
# BUILDING THE SYNTHETIC ARCHIVE
# =============================================================================

def save_noise_image(path, seed):
    # Random noise with a different seed per file gives every image a clearly
    # different perceptual hash, so only the copies made on purpose are duplicates.
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(GOOD_IMAGE_SIZE, GOOD_IMAGE_SIZE, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, quality=95)


def save_flat_image(path):
    # A large single-colour image at low quality compresses to almost nothing,
    # which is exactly what the bytes-per-pixel rule is meant to catch.
    Image.new("RGB", (1000, 1000), (120, 90, 60)).save(path, quality=10)


def save_truncated_image(path, seed):
    # Cutting a valid JPEG in half gives a file whose header opens fine but
    # whose pixels cannot be decoded, like a download that stopped early.
    save_noise_image(path, seed)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def build_archive(root):
    """Create the fake archive and return (wikiart_dir, manual_exclude_file).

    Expected result with MIN_PER_CLASS = 2:
      van_gogh   4 good + 1 corrupted
      monet      4 good + 1 sketch + 2 identical copies of one painting
      rembrandt  4 good + 1 manually excluded + 1 heavily compressed
    After cleaning: van_gogh 4, monet 5, rembrandt 4, so 4 per class are used.
    """
    wikiart_dir = root / "wikiart"
    label_rows = []

    def add_image(style, file_name, genre, writer, seed=0):
        folder = wikiart_dir / style
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / file_name
        if writer == "noise":
            save_noise_image(path, seed)
        elif writer == "flat":
            save_flat_image(path)
        elif writer == "truncated":
            save_truncated_image(path, seed)
        label_rows.append({"file": f"{style}/{file_name}", "artist": "0", "genre": genre, "style": "0"})
        return path

    for index in range(4):
        add_image("Post_Impressionism", f"vincent-van-gogh_field-{index}-1888.jpg", LANDSCAPE, "noise", 100 + index)
        add_image("Impressionism", f"claude-monet_garden-{index}-1875.jpg", LANDSCAPE, "noise", 200 + index)
        add_image("Baroque", f"rembrandt_portrait-{index}-1650.jpg", PORTRAIT, "noise", 300 + index)

    add_image("Post_Impressionism", "vincent-van-gogh_broken-file.jpg", LANDSCAPE, "truncated", 400)
    add_image("Impressionism", "claude-monet_study-of-a-boat.jpg", SKETCH_AND_STUDY, "noise", 500)

    original = add_image("Impressionism", "claude-monet_pond.jpg", LANDSCAPE, "noise", 600)
    copy_path = original.parent / "claude-monet_pond(1).jpg"
    copy_path.write_bytes(original.read_bytes())
    label_rows.append({"file": "Impressionism/claude-monet_pond(1).jpg", "artist": "0",
                       "genre": LANDSCAPE, "style": "0"})

    add_image("Baroque", "rembrandt_etching-1650.jpg", PORTRAIT, "noise", 700)
    add_image("Baroque", "rembrandt_blurry-scan.jpg", PORTRAIT, "flat")

    pd.DataFrame(label_rows).to_csv(wikiart_dir / "wclasses.csv", index=False)

    manual_exclude_file = root / "manual_exclude.txt"
    manual_exclude_file.write_text(
        "# A line holding only a comment yields no name.\n"
        "\n"
        "rembrandt_etching-1650.jpg  # etching, not an oil painting\n",
        encoding="utf-8",
    )
    return wikiart_dir, manual_exclude_file


# =============================================================================
# FIXTURES AND HELPERS
# =============================================================================

@pytest.fixture
def archive(tmp_path, monkeypatch):
    """Build the archive and point every path constant of the script at tmp_path."""
    wikiart_dir, manual_exclude_file = build_archive(tmp_path)
    output_dir = tmp_path / "output"

    monkeypatch.setattr(prepare_dataset, "TEST_MODE", False)
    monkeypatch.setattr(prepare_dataset, "WIKIART_DIR", wikiart_dir)
    monkeypatch.setattr(prepare_dataset, "LABELS_CSV", wikiart_dir / "wclasses.csv")
    monkeypatch.setattr(prepare_dataset, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(prepare_dataset, "MANUAL_EXCLUDE_FILE", manual_exclude_file)
    monkeypatch.setattr(prepare_dataset, "PROPOSED_EXCLUSIONS_FILE", tmp_path / "no_proposals.txt")
    monkeypatch.setattr(prepare_dataset, "MIN_SIDE", TEST_MIN_SIDE)
    monkeypatch.setattr(prepare_dataset, "MIN_PER_CLASS", 2)
    # The sample figure picks this many images per class, so it must fit 4.
    monkeypatch.setattr(prepare_dataset, "SAMPLE_GRID_COLUMNS", 2)
    return {"wikiart_dir": wikiart_dir, "output_dir": output_dir}


def run_pipeline(output_dir):
    prepare_dataset.main()
    removal_log = pd.read_csv(output_dir / "removal_log.csv")
    metadata = pd.read_csv(output_dir / "metadata.csv")
    return removal_log, metadata


def removal_reason(removal_log, file_name):
    rows = removal_log[removal_log["file"] == file_name]
    assert len(rows) == 1, f"{file_name} should be removed exactly once, found {len(rows)}"
    return rows["reason"].iloc[0]


def fingerprint_folder(folder):
    # Content hash plus modification time of every file: any write, rename or
    # deletion inside the folder changes this dictionary.
    fingerprint = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            fingerprint[str(path.relative_to(folder))] = (digest, path.stat().st_mtime_ns)
    return fingerprint


# =============================================================================
# TESTS
# =============================================================================

def test_unreadable_file_is_removed_as_corrupted(archive):
    removal_log, metadata = run_pipeline(archive["output_dir"])

    assert removal_reason(removal_log, "vincent-van-gogh_broken-file.jpg") == "corrupted"
    assert (archive["output_dir"] / "removed" / "corrupted" / "vincent-van-gogh_broken-file.jpg").exists()
    assert "vincent-van-gogh_broken-file" not in set(metadata["image_id"])


def test_irrelevant_genre_is_removed(archive):
    removal_log, metadata = run_pipeline(archive["output_dir"])

    assert removal_reason(removal_log, "claude-monet_study-of-a-boat.jpg") == "sketch_and_study"
    assert "claude-monet_study-of-a-boat" not in set(metadata["image_id"])


def test_manual_exclusion_is_removed(archive):
    removal_log, metadata = run_pipeline(archive["output_dir"])

    assert removal_reason(removal_log, "rembrandt_etching-1650.jpg") == "manual_exclusion"
    assert "rembrandt_etching-1650" not in set(metadata["image_id"])


def test_text_after_hash_is_ignored_in_name_list(tmp_path):
    name_list = tmp_path / "names.txt"
    name_list.write_text(
        "# only a comment\n"
        "\n"
        "first.jpg  # reason with spaces # and a second hash\n"
        "second.jpg\n"
        "   third.jpg   #no space before the reason\n",
        encoding="utf-8",
    )

    assert prepare_dataset.read_file_name_list(name_list) == {"first.jpg", "second.jpg", "third.jpg"}


def test_identical_images_keep_only_one(archive):
    removal_log, metadata = run_pipeline(archive["output_dir"])

    # Same pixel count, so the shorter name wins the tie.
    assert removal_reason(removal_log, "claude-monet_pond(1).jpg") == "duplicate"
    assert "claude-monet_pond.jpg" not in set(removal_log["file"])
    kept_dataset = (archive["output_dir"] / "dataset" / "monet" / "claude-monet_pond.jpg").exists()
    kept_unused = (archive["output_dir"] / "unused" / "monet" / "claude-monet_pond.jpg").exists()
    assert kept_dataset or kept_unused


def test_heavily_compressed_image_is_removed(archive):
    source = archive["wikiart_dir"] / "Baroque" / "rembrandt_blurry-scan.jpg"
    bytes_per_pixel = source.stat().st_size / (1000 * 1000)
    # Guards the test itself: the synthetic file must really be below the limit.
    assert bytes_per_pixel < prepare_dataset.MIN_BYTES_PER_PIXEL

    removal_log, metadata = run_pipeline(archive["output_dir"])

    assert removal_reason(removal_log, "rembrandt_blurry-scan.jpg") == "low_bytes_per_pixel"
    assert "rembrandt_blurry-scan" not in set(metadata["image_id"])


def test_expected_final_counts(archive):
    removal_log, metadata = run_pipeline(archive["output_dir"])

    counts = pd.read_csv(archive["output_dir"] / "counts.csv").set_index("class")
    assert counts.loc["van_gogh", "before_cleaning"] == 5
    assert counts.loc["monet", "before_cleaning"] == 7
    assert counts.loc["rembrandt", "before_cleaning"] == 6
    assert counts.loc["van_gogh", "after_cleaning"] == 4
    assert counts.loc["monet", "after_cleaning"] == 5
    assert counts.loc["rembrandt", "after_cleaning"] == 4
    assert list(counts["used_in_experiments"]) == [4, 4, 4]

    assert len(metadata) == 12
    assert metadata["image_id"].is_unique
    for class_name in prepare_dataset.CLASS_NAMES:
        files = list((archive["output_dir"] / "dataset" / class_name).iterdir())
        assert len(files) == 4


def test_class_below_minimum_stops_with_clear_error(archive, monkeypatch):
    # Van Gogh has 5 images until the corrupted one is removed in step 4.
    monkeypatch.setattr(prepare_dataset, "MIN_PER_CLASS", 5)

    with pytest.raises(SystemExit) as error:
        prepare_dataset.main()

    message = str(error.value.code)
    assert "ERROR" in message
    assert "class 'van_gogh' has 4 images" in message
    assert "MIN_PER_CLASS = 5" in message
    assert not (archive["output_dir"] / "metadata.csv").exists()


def make_split_records(per_class):
    records = []
    for class_name in prepare_dataset.CLASS_NAMES:
        for index in range(per_class):
            records.append({"class": class_name, "file_name": f"{class_name}_{index:03d}.jpg"})
    return records


def split_of(records):
    return {record["file_name"]: record["split"] for record in records}


def test_split_is_stratified():
    records = make_split_records(per_class=50)
    prepare_dataset.step9_assign_split(records)

    for class_name in prepare_dataset.CLASS_NAMES:
        members = prepare_dataset.records_of_class(records, class_name)
        test_count = sum(1 for record in members if record["split"] == "test")
        assert test_count == round(50 * prepare_dataset.TEST_FRACTION)
        assert len(members) - test_count == 40


def test_split_is_reproducible_with_same_seed():
    first = make_split_records(per_class=50)
    second = make_split_records(per_class=50)
    # Input order must not matter: the script sorts by name before shuffling.
    second.reverse()

    prepare_dataset.step9_assign_split(first)
    prepare_dataset.step9_assign_split(second)

    assert split_of(first) == split_of(second)


def test_split_changes_with_a_different_seed(monkeypatch):
    # Shows the seed really drives the choice, so the test above is meaningful.
    first = make_split_records(per_class=50)
    prepare_dataset.step9_assign_split(first)

    monkeypatch.setattr(prepare_dataset, "SEED", 7)
    second = make_split_records(per_class=50)
    prepare_dataset.step9_assign_split(second)

    assert split_of(first) != split_of(second)


def test_full_run_is_reproducible(archive):
    _, first_metadata = run_pipeline(archive["output_dir"])
    _, second_metadata = run_pipeline(archive["output_dir"])

    pd.testing.assert_frame_equal(first_metadata, second_metadata)
    split_counts = first_metadata.groupby(["class", "split"]).size()
    for class_name in prepare_dataset.CLASS_NAMES:
        assert split_counts[(class_name, "train")] == 3
        assert split_counts[(class_name, "test")] == 1


def test_archive_is_not_modified(archive):
    before = fingerprint_folder(archive["wikiart_dir"])

    run_pipeline(archive["output_dir"])

    assert fingerprint_folder(archive["wikiart_dir"]) == before
