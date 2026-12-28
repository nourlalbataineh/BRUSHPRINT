"""Build the table with a short description of every gallery painting.

Run from the project folder with:
    .venv/bin/python scripts/build_painting_info.py

Every description is one fixed sentence filled in from the WikiArt metadata
(generated_by = template). Descriptions written by hand by the team replace it
(generated_by = team): put them in config/painting_descriptions.csv with the
columns painting_id, description, source.
Writes results/painting_info.csv.
"""

import re
import sys
from pathlib import Path

import pandas as pd

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import (  # noqa: E402
    LEONARDO_PAINTINGS,
    METADATA_CSV,
    PAINTER_NAMES,
    PROJECT_DIR,
    RESULTS_DIR,
    WIKIART_DIR,
)
from scripts.prepare_dataset import GENRE_NAMES, load_genre_codes, parse_title_and_year  # noqa: E402

PAINTING_INFO_CSV = RESULTS_DIR / "painting_info.csv"
TEAM_DESCRIPTIONS_CSV = PROJECT_DIR / "config" / "painting_descriptions.csv"

ARTIST_NAMES = {
    "vincent-van-gogh": "Vincent van Gogh",
    "claude-monet": "Claude Monet",
    "rembrandt": PAINTER_NAMES["rembrandt"],
    "leonardo-da-vinci": "Leonardo da Vinci",
}
STYLE_NAMES = {
    "Post_Impressionism": "Post-Impressionism",
    "Early_Renaissance": "Early Renaissance",
    "High_Renaissance": "High Renaissance",
}
# Words that stay lower case in a title, unless they come first.
SMALL_WORDS = [
    "a", "an", "the", "and", "of", "in", "on", "at", "to", "by", "for", "with", "near", "from",
    "de", "du", "la", "le", "les",
]
ROMAN_NUMERALS = ["ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]
UNKNOWN_VALUE = "unknown"
TEMPLATE_SOURCE = "WikiArt metadata (file name, genre and style)"


def title_case(title):
    """Capitals and apostrophes for a title taken from a file name."""
    # In file names an apostrophe became a space: "artist s house" is
    # "artist's house" and "port d aval" is "port d'aval".
    title = re.sub(r" s\b", "'s", title.lower())
    title = re.sub(r"\b([dl]) (?=\w)", r"\1'", title)

    words = []
    for word in title.split():
        if word in ROMAN_NUMERALS:
            words.append(word.upper())
        elif word in SMALL_WORDS:
            words.append(word)
        elif word.startswith(("d'", "l'")):
            words.append(word[:2] + word[2:].capitalize())
        else:
            words.append(word.capitalize())
    # The first word always starts with a capital, even a small one.
    words[0] = words[0][0].upper() + words[0][1:]
    return " ".join(words)


def template_description(title, artist, year, style, genre):
    """One sentence from the metadata; a missing genre or year is left out."""
    kind = "painting" if genre == UNKNOWN_VALUE else genre
    dated = "" if year == UNKNOWN_VALUE else f", dated {year}"
    return f"'{title}' is a {kind} by {artist}{dated} ({style})."


def info_row(painting_id, title, artist_slug, year, style, genre):
    """The row of one painting, with readable names and a template description."""
    # File names have no accents or hyphens, so titles are only approximate.
    title = title_case(title)
    artist = ARTIST_NAMES[artist_slug]
    year = str(year) if year != "" else UNKNOWN_VALUE
    style = STYLE_NAMES.get(style, style)
    genre = UNKNOWN_VALUE if genre == "unknown_genre" else genre.replace("_", " ")
    return {
        "painting_id": painting_id, "title": title, "artist": artist, "year": year,
        "style": style, "genre": genre,
        "description": template_description(title, artist, year, style, genre),
        "source": TEMPLATE_SOURCE, "generated_by": "template",
    }


def dataset_rows():
    """One description row per painting of the dataset."""
    # Text everywhere, so a missing year stays "" and 1889 is not 1889.0.
    metadata = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    rows = []
    for _, row in metadata.iterrows():
        rows.append(info_row(row["image_id"], row["title"], row["artist"], row["year"], row["style"], row["genre"]))
    return rows


def leonardo_rows():
    """One description row per Leonardo painting, from its file name and WikiArt genre."""
    genre_codes = load_genre_codes()
    rows = []
    for file in LEONARDO_PAINTINGS:
        path = WIKIART_DIR / file
        title, year = parse_title_and_year(path.name)
        genre = GENRE_NAMES[genre_codes[file]]
        rows.append(info_row(path.stem, title, "leonardo-da-vinci", year, path.parent.name, genre))
    return rows


def add_team_descriptions(info, team):
    """Replace the template of every painting that has a hand-written description."""
    unknown_ids = set(team["painting_id"]) - set(info["painting_id"])
    if unknown_ids:
        raise ValueError(f"not in the gallery: {sorted(unknown_ids)}")
    info = info.set_index("painting_id")
    for _, row in team.iterrows():
        columns = ["description", "source", "generated_by"]
        info.loc[row["painting_id"], columns] = [row["description"], row["source"], "team"]
    return info.reset_index()


def main():
    """Write the description table, with the team's own descriptions where there are any."""
    info = pd.DataFrame(dataset_rows() + leonardo_rows())
    if TEAM_DESCRIPTIONS_CSV.exists():
        info = add_team_descriptions(info, pd.read_csv(TEAM_DESCRIPTIONS_CSV))
    info.to_csv(PAINTING_INFO_CSV, index=False)
    print(info["generated_by"].value_counts().to_string())
    print(f"saved {PAINTING_INFO_CSV}")


if __name__ == "__main__":
    main()
