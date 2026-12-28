"""The Python part of scripts/check_web.mjs; it runs under Pyodide, not on its own.

The project folder is mounted at /project and the site's brushprint.zip is
unpacked in /site, so the brushprint imported here is the one the site ships.
"""

import json
import sys
import time

sys.path.insert(0, "/site")
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brushprint import gallery_search, web  # noqa: E402
from brushprint.features import feature_group  # noqa: E402

PROJECT = "/project"
DATA = f"{PROJECT}/output/site/data"
OUT = f"{PROJECT}/output/web_check"


def read_bytes(path):
    """The content of a file as bytes."""
    with open(path, "rb") as file:
        return file.read()


def read_results(name):
    """A table of results/ by its name without .csv."""
    return pd.read_csv(f"{PROJECT}/results/{name}.csv")


def load_parts(check, processes):
    """The answers of every process, in one table."""
    return pd.concat([pd.read_csv(f"{OUT}/{check}_{part}.csv") for part in range(processes)])


async def painter_part(part, processes):
    """Classify every processes-th test painting, exactly as the site does."""
    from decoder import decode  # the site's JPEG decoder, registered by check_web.mjs

    model = web.load_web_model(f"{DATA}/model.npz")
    card = json.loads(read_bytes(f"{DATA}/model_card.json"))
    test = read_results("test_predictions").iloc[part::processes]
    rows = []
    for image_id, label in zip(test["image_id"], test["label"]):
        path = f"{PROJECT}/output/dataset/{label}/{image_id}.jpg"
        pixels, width, height = await decode(path)
        rgba = np.asarray(pixels.to_py(), dtype=np.uint8).reshape(height, width, 4)
        steps = list(web.painter_steps(read_bytes(path), f"{image_id}.jpg", model, card, rgba[:, :, :3].copy()))
        features = {item["name"]: item["value"] for item in steps[5]["data"]["features"]}
        rows.append({"image_id": image_id, "painter": steps[6]["data"]["label"],
                     **steps[6]["data"]["probabilities"], **features})
    pd.DataFrame(rows).to_csv(f"{OUT}/painter_{part}.csv", index=False)


def compare_painter(processes):
    """Compare the painters, probabilities and features of the web console with the saved ones."""
    found = load_parts("painter", processes).set_index("image_id")
    saved = read_results("test_probabilities").set_index("image_id").loc[found.index]
    table = read_results("features").set_index("image_id")
    names = [name for name in table.columns if name not in ("label", "split")]
    train_std = table.loc[table["split"] == "train", names].std()

    different = found.index[found["painter"] != saved["svm_prediction"]]
    print(f"{len(found)} test paintings, painter differs for {len(different)}")
    for image_id in different:
        print(f"  {image_id}: saved {saved.loc[image_id, 'svm_prediction']}, web {found.loc[image_id, 'painter']}")
    gaps = [(found[name] - saved[f"p_{name}"]).abs().max() for name in ("van_gogh", "monet", "rembrandt")]
    print(f"largest probability difference: {max(gaps):.6f}")

    difference = (found[names] - table.loc[found.index, names]).abs()
    summary = pd.DataFrame({
        "largest_difference": difference.max(),
        "in_train_standard_deviations": (difference / train_std).max(),
    })
    print(summary.groupby(feature_group).max().round(6).to_string())


async def recognition_part(part, processes):
    """Recognise every processes-th test photo, exactly as the site does."""
    listing = json.loads(read_bytes(f"{DATA}/gallery.json"))
    files = [read_bytes(f"{DATA}/gallery-{number:02d}.bin") for number in range(listing["files"])]
    gallery = {}
    for painting in listing["paintings"]:
        gallery[painting["id"]] = gallery_search.unpack_features(files[painting["file"]], painting["offset"], painting["points"])

    rows = []
    for query_id in read_results("recognition_results")["query_id"].iloc[part::processes]:
        start = time.time()
        data = read_bytes(f"{PROJECT}/output/queries/{query_id}.jpg")
        query = gallery_search.photo_features(data)
        scores = [score for batch in gallery_search.match_batches(query, gallery) for score in batch]
        found = web.recognition_step(data, [gallery_search.finish_search(query, gallery, scores)], start)["data"]
        best, second = found["candidates"][:2]
        rows.append({"query_id": query_id, "recognised": found["recognised"],
                     "best_id": best["painting_id"], "best_inliers": best["inliers"],
                     "second_inliers": second["inliers"], "seconds": time.time() - start})
        # Saved after every photo, because the whole check takes long.
        pd.DataFrame(rows).to_csv(f"{OUT}/recognition_{part}.csv", index=False)


def compare_recognition(processes):
    """Compare the recognised paintings and inliers of the web console with the saved ones."""
    found = load_parts("recognition", processes).set_index("query_id")
    saved = read_results("recognition_results").set_index("query_id").loc[found.index]
    accepted = saved["outcome"] != "rejected"
    decision = found["recognised"] != accepted
    # The best painting of a rejected photo is chance, so only the accepted ones must agree.
    painting = accepted & (found["best_id"] != saved["best_id"])
    print(f"{len(found)} test photos: decision differs for {decision.sum()}, recognised painting for {painting.sum()}")
    print(found[decision | painting].to_string() if (decision | painting).any() else "all agree")
    gap = (found["best_inliers"] - saved["best_inliers"]).abs()
    print(f"inliers of the best painting: identical for {(gap == 0).sum()}, largest difference {gap.max()}")
    print(f"known photos: at least {found.loc[accepted, 'best_inliers'].min()} inliers; "
          f"unknown photos: at most {found.loc[~accepted, 'best_inliers'].max()}")
    print(f"seconds per photo: median {found['seconds'].median():.0f}")
