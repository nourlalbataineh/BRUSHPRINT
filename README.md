# Three-painter dataset for brushstroke analysis

`prepare_dataset.py` builds a clean, balanced dataset of Van Gogh, Monet and Rembrandt images from the WikiArt archive, for classical computer vision only.

Run it from the project folder:

```
.venv/bin/python prepare_dataset.py
```

It takes about a minute. It never changes `Data/wikiart/`, and it rebuilds `output/` from scratch on every run. Final class sizes are in `output/counts.csv`.

## Class rule

Each class contains **colour reproductions of oil paintings only**. Etchings, drawings, wash drawings, watercolours, pastels and black-and-white photographs of paintings are excluded, even when the archive labels them as portraits or landscapes. They have no brushstrokes, and their ink lines and paper texture would let a classifier recognise the medium instead of the painter. Rembrandt made many etchings and Van Gogh many drawings, so keeping them would also make those two classes easier to separate for the wrong reason.

Monochrome oil sketches (grisailles), such as Rembrandt's *John the Baptist preaching*, are oil paint and stay in.

## Final result

| Class | Before cleaning | After cleaning | Used | Train | Test |
|---|---|---|---|---|---|
| van_gogh | 1889 | 588 | 342 | 274 | 68 |
| monet | 1334 | 1305 | 342 | 274 | 68 |
| rembrandt | 776 | 342 | 342 | 274 | 68 |

`N_PER_CLASS` = 342 (at least 200 required). Rembrandt is the smallest class, so it sets the size of the other two.

| Removal reason | Images | Step |
|---|---|---|
| `sketch_and_study` | 885 | 2 |
| `not_Post_Impressionism` | 486 | 2 |
| `illustration` | 1 | 2 |
| `manual_exclusion` | 343 | 3 |
| `corrupted`, `too_large` | 0 | 4 |
| `low_bytes_per_pixel` | 17 | 5 |
| `duplicate` | 32 | 6 |
| `label_conflict` | 0 | 6 |

The 343 manual exclusions are 33 second photographs of a painting (Van Gogh 3, Monet 13, Rembrandt 17) and 310 works that break the class rule (Van Gogh 42, Monet 2, Rembrandt 266). Rembrandt loses the most: 266 of the 657 Rembrandt images left after step 2 (about 40%) are etchings or drawings.

## Steps

| # | Step | Why it exists |
|---|---|---|
| 1 | Copy every image of the three painters into `dataset/<class>/` | Work on copies so the archive stays untouched. This gives the "before cleaning" count. |
| 2 | Remove `sketch_and_study` and `illustration` genres, Van Gogh works outside `Post_Impressionism`, and files with no label | The project studies painted brushstrokes. Van Gogh's early Realism looks very different from the style the class represents. |
| 3 | Remove files listed in `manual_exclude.txt` | Human decisions the labels cannot express: works that break the class rule, such as etchings labelled "portrait", and second photographs of one painting that the hash missed. |
| 4 | Remove files Pillow cannot fully decode | Opening a file reads only its header; a truncated JPEG shows up only when every pixel is decoded. |
| 5 | Remove images with a shorter side below `MIN_SIDE` or file size per pixel below `MIN_BYTES_PER_PIXEL` | Brushstroke patches need real detail, and heavy compression destroys it. |
| 6 | Remove duplicates using pHash, across all classes. Keep the copy with the most pixels. If a duplicate pair has different classes, remove both as `label_conflict` | A painting in both train and test inflates accuracy. When two painters share an image, at least one label is wrong and we cannot tell which. This gives the "after cleaning" count. |
| 7 | Save review sheets (they remove nothing) | Etchings and near-duplicates need human judgement. See "Review workflow". |
| 8 | Balance: `N_PER_CLASS = min(smallest class, MAX_PER_CLASS)`. Keep the images with the largest shorter side, breaking ties randomly with `SEED`. The rest go to `unused/<class>/` | Equal class sizes stop the classifier favouring one painter. Sharpness or edge content is deliberately not used for ranking, because those depend on painting style and would bias the data. |
| 9 | Assign 20% of each class to test and the rest to train, at random with `SEED` | Splitting inside each class keeps train and test balanced. Each painting has one file, so this is a split by painting. |

The run stops with an error naming the class and count if any class falls below `MIN_PER_CLASS` after any step.

## Settings

| Setting | Value | Why this value | Effect on this archive |
|---|---|---|---|
| `MIN_PER_CLASS` | 200 | Required by the course brief | Checked after every step |
| `MAX_PER_CLASS` | 600 | Project cap on class size | Applies only if the smallest class exceeds 600 |
| `MIN_SIDE` | 500 px | Lower limit on usable size for cutting patches | Removes nothing: every shorter side is 1381 or 1382 px |
| `MIN_BYTES_PER_PIXEL` | 0.05 | Flags heavily compressed JPEGs | Removes 17 images, all Rembrandt |
| `HASH_DISTANCE` | 6 | Catches re-photographed copies of a work without merging similar works | See "Choosing the hash distance" |
| `TEST_FRACTION` | 0.20 | Conventional 80/20 split | Same test count in each class |
| `SEED` | 42 | The value is arbitrary. A fixed seed makes every random choice repeatable | Same selection and split on every run |
| `MAX_IMAGE_PIXELS` | 250 million | Pillow's default can reject genuine large scans. Pillow still refuses anything above 500 MP (about 1.5 GB of memory) | Never triggered: the largest image is 6.7 MP |
| `SATURATION_REVIEW_LIMITS` | Van Gogh 80, Rembrandt 80, Monet 40 | Review cut-off only. Ink and paper have little colour saturation. The first pass at 60 found red-chalk and warm-paper drawings just below 60, so the limit was raised to 80 to catch the rest. Monet's palette is bright, so 40 is already far below his usual range | Removes nothing by itself |
| `DUPLICATE_REVIEW_MAX_DISTANCE` | 10 | Covers the band where the hash alone cannot decide | Removes nothing by itself |

Genre names come from the `$classes` array in the archive's `classes.php`, because `wclasses.csv` stores genres as numbers.

### Choosing the hash distance

A pHash has 64 bits. Each bit records whether a frequency value is above the median, so every hash has exactly 32 ones and distances between hashes are always even. In practice, 7 to 10 means 8 and 10.

We kept 6 after inspecting the pairs just above it. At distance 8, most pairs are the same work photographed twice, but some are different paintings: Van Gogh's sunflower and cypress versions, and even a Rembrandt etching against a Van Gogh still life. Raising the threshold would delete real paintings, so the pairs above 6 are checked by eye and handled through `manual_exclude.txt`.

## Review workflow

Two text files in the project folder hold human decisions. They live outside `output/` so reruns cannot delete them.

- `manual_exclude.txt`: `filename  # reason`, one per line. These images are removed in step 3. Text after `#` is ignored by the script, so every decision carries its reason.
- `proposed_exclusions_round2.txt`: same format. These only draw red borders on the review sheets and remove nothing until copied into `manual_exclude.txt`.

Step 7 writes these sheets to `output/`:

- `review_low_saturation_<class>.png`: every remaining image below that class's saturation limit, lowest first, with its saturation value in the caption.
- `review_duplicates.png`: every pair at Hamming distance 7 to 10, numbered, with pairs involving an excluded image tagged.

**After adding exclusions, always rerun and check the sheets again.** Step 3 runs before step 6, so excluding an image can bring back a copy that step 6 had previously removed in its favour.

## Output files

| File | Contents |
|---|---|
| `output/dataset/<class>/` | Final images |
| `output/unused/<class>/` | Clean images left out by balancing |
| `output/removed/<reason>/` | Rejected images, moved and never deleted |
| `output/removal_log.csv` | file, class, reason for each removal |
| `output/metadata.csv` | image_id, class, artist, title, year, style, genre, width, height, bytes_per_pixel, phash, split |
| `output/counts.csv` | before_cleaning, after_cleaning, used_in_experiments (Table 2 of the report) |
| `output/sample_grid.png` | 3 rows by 4 paintings at 300 dpi (Figure 1 of the report) |

## Limitations to state openly

- **Resolution ranking has almost no effect.** The archive was already resized so every shorter side is 1381 or 1382 px, so step 8 is close to a random selection. These pixel counts also say nothing about the original photograph's resolution.
- **The "most pixels" rule mostly favours elongated images**, for the same reason.
- **Excluding non-paintings relies on visual review.** Van Gogh and Rembrandt images above saturation 80, and Monet images above 40, were not reviewed one by one. Telling an etching from a drawing, or a pastel from a thin oil sketch, was done from screen images, so some reasons in `manual_exclude.txt` may name the wrong medium even though the image is correctly not an oil painting.
- **Duplicate checking relies on pHash and visual review**, so a copy that differs strongly in crop or colour could still be present.
- **Images are never re-saved**, to avoid a second round of JPEG compression. Grayscale or CMYK files are converted to RGB in memory only, so later code must do the same when loading (all current files are RGB).
