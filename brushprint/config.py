"""Paths and constants shared by every stage of the pipeline."""

from pathlib import Path

# The project folder is the parent of this package, so paths work from any
# working directory (scripts, tests, notebooks).
PROJECT_DIR = Path(__file__).resolve().parent.parent

# WikiArt archive. Read only: nothing in the pipeline writes here.
DATA_DIR = PROJECT_DIR / "Data"

# Everything generated from the archive: the cleaned dataset and large outputs.
OUTPUT_DIR = PROJECT_DIR / "output"
DATASET_DIR = OUTPUT_DIR / "dataset"
METADATA_CSV = OUTPUT_DIR / "metadata.csv"

# Small, committed results: report figures and result tables.
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"

# The three painters, in the order used for labels and figures.
CLASS_NAMES = ["van_gogh", "monet", "rembrandt"]

# One fixed seed for every random choice, so each run gives the same result.
SEED = 42

# Duplicate check by local feature matching (scripts/find_duplicates.py).
# A perceptual hash compares whole images, so it misses a detail crop of a
# painting. SIFT keypoints are scale- and rotation-invariant, so a crop still
# matches the full painting, and a crop, resize or re-scan of the same
# painting is a homography: RANSAC counts the matches that agree with one.
MATCH_LONG_SIDE = 640          # long side in pixels before SIFT runs
SIFT_FEATURES = 1000           # keypoints kept per image
RATIO_TEST = 0.75              # Lowe's ratio test: keeps distinctive matches only
MIN_GOOD_MATCHES = 10          # fewer good matches than this: RANSAC is skipped
RANSAC_REPROJ_THRESHOLD = 5.0  # pixels; a match within this distance is an inlier
REVIEW_INLIERS = 12            # a pair with this many inliers is checked by eye
# A pair with at least DUPLICATE_INLIERS inliers is treated as the same
# composition: a re-scan, a crop, or a separately painted near-identical
# version. Every flagged pair is checked by eye before anything is removed.
DUPLICATE_INLIERS = 13

# Example paintings shown in every report figure, one per class, all from the
# train split.
EXAMPLE_IMAGES = {
    "van_gogh": "vincent-van-gogh_wheatfield-with-mountains-in-the-background-1889",
    "monet": "claude-monet_poppy-field-argenteuil",
    "rembrandt": "rembrandt_the-jewish-bride-1666",
}

# Painter names used as labels in figures.
PAINTER_NAMES = {
    "van_gogh": "Van Gogh",
    "monet": "Monet",
    "rembrandt": "Rembrandt",
}

# Preprocessing (brushprint/preprocessing.py).
BORDER_FRACTION = 0.06    # part of the width and height removed on every side
TARGET_SHORT_SIDE = 1024  # pixels; shorter side after resizing
N_PATCHES = 12            # patches per painting for brushstroke analysis
PATCH_SIZE = 256          # pixels; side of a square patch
# A candidate patch is rejected when its mean gradient magnitude is below
# MIN_PATCH_GRADIENT. The gradient is computed with cv2.Sobel (ksize 3, x and
# y combined with cv2.magnitude) on the resized gray image. The value was
# chosen on the train split only.
MIN_PATCH_GRADIENT = 10
# At most this many candidates are drawn per painting. If fewer than N_PATCHES
# pass, the most textured rejected candidates fill the remaining places.
MAX_PATCH_DRAWS = 200
# A candidate is also rejected when it shares more than this fraction of its
# area with any patch already accepted, so the patches spread over the painting.
MAX_PATCH_OVERLAP = 0.5

# Filtering and histograms (brushprint/filtering.py).
# Square kernel sizes are in pixels and must be odd, so the kernel has a centre.
AVERAGE_KERNEL = 5   # mean of a 5x5 neighbourhood
GAUSSIAN_KERNEL = 5  # 5x5 covers about +-2 sigma, where nearly all the weight is
GAUSSIAN_SIGMA = 1.0
MEDIAN_KERNEL = 5
# Unsharp mask: the image plus SHARPEN_AMOUNT times its difference from a
# Gaussian blur (GAUSSIAN_KERNEL, SHARPEN_SIGMA).
SHARPEN_SIGMA = 1.0
SHARPEN_AMOUNT = 1.0
# CLAHE equalizes each of 8 x 8 tiles separately; histogram bins above
# CLAHE_CLIP_LIMIT times the average bin are clipped, which limits contrast gain.
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILES = 8
HISTOGRAM_BINS = 256  # one bin per gray level

# Report figures (scripts/make_figures.py and the dataset sample grid).
# Figures are drawn at the size they have in the report, so 1 pt in the file
# is 1 pt on paper: 6.3 in is the 16 cm text width of A4 with 2.5 cm margins.
FIGURE_WIDTH = 6.3       # inches
FIGURE_DPI = 300
FIGURE_FONT_SIZE = 8     # points, for titles and labels; never below 7
# Matplotlib uses the first font in this list that is installed, so the text
# matches a Times New Roman report and still renders on a machine without it.
FIGURE_FONTS = ["Times New Roman", "Times", "serif"]

# Segmentation of brushstrokes (brushprint/segmentation.py).
# Canny thresholds follow the median gray level of each patch, so one rule
# works on dark (Rembrandt) and light (Monet) paintings alike.
CANNY_LOW_FACTOR = 0.66   # low threshold = 0.66 x median
CANNY_HIGH_FACTOR = 1.33  # high threshold = 1.33 x median
# In a near-black patch CLAHE stretches canvas texture and noise while the
# median stays low, so the median rule alone gives thresholds low enough to
# turn that noise into edges. The high threshold is therefore at least
# MIN_CANNY_HIGH and the low one at least half of it (keeping the 1:2 ratio).
# The value was chosen on train patches: it changes the thresholds of about
# 2% of Van Gogh and Monet patches, where it removes only dark-area noise.
MIN_CANNY_HIGH = 80
# A 3x3 closing (dilation, then erosion) joins edge pieces of the same stroke
# that are one or two pixels apart.
CLOSING_KERNEL = 3
CLOSING_ITERATIONS = 1
# cv2.fitEllipse needs at least 5 contour points.
MIN_ELLIPSE_POINTS = 5
# A stroke is a region enclosed by the closed edges. Regions with an area
# outside these limits (in pixels, on a PATCH_SIZE patch) are not single
# strokes: smaller ones are the tiny gaps left between edges, larger ones are
# several strokes or a flat area merged into one region. The values were
# chosen on the train split only.
MIN_STROKE_AREA = 30
MAX_STROKE_AREA = 2000
# Adaptive Gaussian thresholding, shown in the report only as the alternative
# that was considered: each pixel is compared with the Gaussian-weighted mean
# of its 31 x 31 neighbourhood minus 5.
ADAPTIVE_BLOCK = 31
ADAPTIVE_C = 5

# Feature extraction (brushprint/features.py).
# Colour features use the whole preprocessed image. HSV hue is meaningless on
# grey and dark pixels, and saturation S = (max - min) / max becomes large on
# dark pixels only because max is small, so both are measured only where
# they are defined.
MIN_HUE_SATURATION = 30  # hue only where S >= 30 ...
MIN_COLOUR_VALUE = 40    # ... and V >= 40; saturation only where V >= 40
HUE_BINS = 12            # 30 degrees each; bin 0 is centred on red (0 degrees)
# 16 gray bins, not 256: single gray levels (a dark background, a flat fill)
# make spikes that a classifier could learn instead of the painting.
GRAY_BINS = 16
DARK_LEVEL = 64      # a pixel darker than this counts as dark
BRIGHT_LEVEL = 191   # a pixel brighter than this counts as bright
# Uniform local binary patterns with 8 neighbours at radius 1: P + 2 = 10 codes.
LBP_POINTS = 8
LBP_RADIUS = 1
# Gray-level co-occurrence matrix on the patch quantised to 32 levels, for
# pixel pairs 1 and 3 pixels apart, averaged over four directions.
GLCM_LEVELS = 32
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES = [0, 45, 90, 135]  # degrees
GLCM_PROPERTIES = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
# Gabor filter bank: 2 wavelengths x 4 orientations.
GABOR_WAVELENGTHS = [4, 8]       # pixels per stripe period
GABOR_ANGLES = [0, 45, 90, 135]  # degrees; direction across the stripes
# sigma = 0.56 x wavelength gives a bandwidth of one octave, the usual choice;
# aspect 0.5 makes the filter twice as long along the stripes as across them.
GABOR_SIGMA_FACTOR = 0.56
GABOR_ASPECT = 0.5
# Histogram of oriented gradients: 9 bins of 20 degrees, 32 x 32 pixel cells.
HOG_ORIENTATIONS = 9
HOG_CELL = 32
# Harris corners, cv2.cornerHarris(image, blockSize, ksize, k). The input is
# the CLAHE grayscale patch without smoothing, as float32 divided by 255
# (values 0-1). The response grows with the fourth power of contrast and
# also depends on every setting below, so the threshold is only valid for
# exactly these settings and this input scale.
HARRIS_BLOCK = 2    # blockSize: 2 x 2 neighbourhood summed for each pixel
HARRIS_SOBEL = 3    # ksize: 3 x 3 Sobel derivatives
HARRIS_K = 0.04     # k: the usual value (0.04-0.06)
# A corner is a 3 x 3 local maximum of the response above HARRIS_THRESHOLD.
# 2e-5 is the response of an ideal corner of 30 gray levels contrast: on
# train patches it is the lowest contrast at which near-black patches (pure
# canvas noise) stop producing corners and the counts stop saturating. The
# choice used pixel values only, not class labels.
HARRIS_THRESHOLD = 2e-5
# Stroke shapes are pooled over the painting's patches. With fewer strokes
# than this the medians are not reliable, so the shape features are 0.
MIN_POOLED_STROKES = 20
ORIENTATION_BINS = 8  # 22.5 degrees each; bin 0 is centred on 0 degrees

# Classification (brushprint/models.py). The grids are small on purpose: with
# 789 train paintings a fine grid would mostly fit the noise of the folds.
# C is the inverse of the regularisation strength (small C = simpler model).
LR_C = [0.01, 0.1, 1, 10]
# The solver's default of 100 steps can stop before the solution is reached.
LR_MAX_ITER = 5000
KNN_NEIGHBOURS = [3, 5, 9, 15]
KNN_WEIGHTS = ["uniform", "distance"]
SVM_C = [0.1, 1, 10, 100]
SVM_GAMMA = ["scale", 0.0001, 0.001, 0.01]
# More trees only make the forest more stable, so their number is not tuned.
RF_TREES = 300
RF_MAX_DEPTH = [None, 10, 20]
RF_MIN_SAMPLES_LEAF = [1, 3]
CV_FOLDS = 5
# Macro F1 is the mean of the F1 scores of the three painters, so a model
# cannot look good by ignoring one of them.
CV_SCORING = "f1_macro"

# Evaluation (brushprint/evaluation.py).
# Each feature is shuffled this many times; the mean drop is its importance.
PERMUTATION_REPEATS = 30
# One shuffle of the labels can be lucky, so the test is repeated.
LABEL_SHUFFLES = 10
LEARNING_CURVE_FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.0]

# Explaining one prediction on the web console (brushprint/web.py). The ranges
# come from the train split only (scripts/build_web.py).
TYPICAL_QUANTILES = [0.10, 0.50, 0.90]  # of one painter: the middle 80% and the median
TRAIN_RANGE_QUANTILES = [0.01, 0.99]    # of all train paintings; outside it a value is unusual
# A measure counts as evidence when the painting is closer to the predicted
# painter's median than to the runner-up's by at least this many train
# standard deviations. The strongest MAX_EVIDENCE measures are shown.
MIN_EVIDENCE_SCORE = 0.5
MAX_EVIDENCE = 3
# The features that can be read without knowing the method:
# {feature: (name on the screen, unit, decimals)}. A "%" feature is stored as
# a fraction and shown times 100.
READABLE_FEATURES = {
    "image_value_mean": ("mean brightness", "", 0),
    "image_saturation_mean": ("mean saturation", "", 0),
    "image_dark_fraction": ("dark pixels", "%", 0),
    "image_hue_fraction": ("coloured pixels", "%", 0),
    "edge_density_mean": ("edge density", "%", 0),
    "stroke_area_fraction_mean": ("stroke coverage", "%", 0),
    "stroke_length_median": ("stroke length", "px", 1),
    "stroke_width_median": ("stroke width", "px", 1),
    "stroke_elongation_median": ("stroke elongation", "", 2),
    "stroke_orientation_entropy": ("direction spread", "bits", 2),
    "glcm_contrast_d1_mean": ("texture contrast", "", 1),
    "harris_corner_density_mean": ("corner density", "", 0),
}

# Recognition of known paintings (brushprint/recognition.py).
# The gallery is a lookup table of known paintings: the whole dataset plus the
# finished Leonardo da Vinci paintings below. Leonardo is never a class of the
# painter classifier.
GALLERY_DIR = OUTPUT_DIR / "gallery"
QUERIES_DIR = OUTPUT_DIR / "queries"
# Phone photos, if there are any, in the subfolders known/ and unknown/.
PHOTOS_DIR = OUTPUT_DIR / "photos"
# Example images for a demonstration (scripts/make_demo.py).
DEMO_DIR = OUTPUT_DIR / "demo"
WIKIART_DIR = DATA_DIR / "wikiart"
LEONARDO_CLASS = "leonardo"
# Files in Data/wikiart/, read only.
LEONARDO_PAINTINGS = [
    "Early_Renaissance/leonardo-da-vinci_annunciation-1.jpg",
    "Early_Renaissance/leonardo-da-vinci_madonna-with-a-flower-madonna-benois.jpg",
    "Early_Renaissance/leonardo-da-vinci_portrait-of-a-musician-1485.jpg",
    "Early_Renaissance/leonardo-da-vinci_portrait-of-ginevra-benci.jpg",
    "Early_Renaissance/leonardo-da-vinci_the-baptism-of-christ.jpg",
    "Early_Renaissance/leonardo-da-vinci_the-madonna-of-the-carnation.jpg",
    "Early_Renaissance/leonardo-da-vinci_virgin-of-the-rocks.jpg",
    "High_Renaissance/leonardo-da-vinci_annunciation.jpg",
    "High_Renaissance/leonardo-da-vinci_madonna-litta-madonna-and-the-child(1).jpg",
    "High_Renaissance/leonardo-da-vinci_madonna-with-the-yarnwinder.jpg",
    "High_Renaissance/leonardo-da-vinci_mona-lisa.jpg",
    "High_Renaissance/leonardo-da-vinci_portrait-of-an-unknown-woman-la-belle-ferroniere.jpg",
    "High_Renaissance/leonardo-da-vinci_salvator-mundi-1500.jpg",
    "High_Renaissance/leonardo-da-vinci_st-john-the-baptist.jpg",
    "High_Renaissance/leonardo-da-vinci_the-lady-with-the-ermine-cecilia-gallerani-1496.jpg",
    "High_Renaissance/leonardo-da-vinci_the-last-supper-1495.jpg",
    "High_Renaissance/leonardo-da-vinci_the-virgin-and-child-with-st-anne-1510.jpg",
    "High_Renaissance/leonardo-da-vinci_the-virgin-of-the-rocks.jpg",
]
# The best gallery painting is accepted only with at least this many inliers.
# It is the midpoint, rounded up, between the highest false match (8) and the
# lowest correct match (19) of the validation queries.
MIN_RECOGNITION_INLIERS = 14

# Simulated photos of paintings (scripts/make_queries.py). Each value is drawn
# at random between these limits, with a generator seeded from the query id.
N_KNOWN_QUERIES = 200    # gallery paintings: all of Leonardo, the rest per class
N_UNKNOWN_QUERIES = 200  # paintings that are not in the gallery
QUERY_KEEP_AREA = (0.70, 1.00)     # part of the painting's area left after cropping
QUERY_CORNER_SHIFT = 0.10          # each corner moves by up to this part of the side
QUERY_ROTATION = 10.0              # degrees, in either direction
QUERY_LONG_SIDE = (480, 960)       # pixels, of the whole photo
QUERY_MARGIN = 0.05                # background on every side, part of the painting's long side
QUERY_BRIGHTNESS = (0.80, 1.20)    # factor on every pixel
QUERY_CONTRAST = (0.80, 1.20)      # factor on the difference from the mean
QUERY_BLUR_SIGMA = (0.0, 1.5)      # pixels
QUERY_NOISE_SIGMA = (0.0, 5.0)     # gray levels
QUERY_JPEG_QUALITY = (50, 85)
