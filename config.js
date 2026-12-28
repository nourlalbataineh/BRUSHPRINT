// Constants shared by the page, the workers and scripts/check_web.mjs.

// One fixed Pyodide release (Python 3.14 compiled to WebAssembly), so the site
// always runs the library versions it was checked with.
export const PYODIDE_VERSION = "314.0.8";
export const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

// Python packages each kind of worker needs. The gallery search needs no
// scikit-image, which would also bring in scipy.
export const PAINTER_PACKAGES = ["numpy", "opencv-python", "scikit-image", "matplotlib", "pandas", "Pillow", "joblib"];
export const SEARCH_PACKAGES = ["numpy", "opencv-python", "pandas", "joblib"];

// The gallery search runs in its own workers from the moment a photo is
// dropped. The gallery is in 6 files, so 1, 2, 3 or 6 workers share it evenly.
export const SEARCH_WORKERS = 3;

// Seconds each of the nine steps is on the screen, 96 in total.
export const STEP_SECONDS = [7, 12, 10, 12, 14, 12, 12, 10, 7];

export const MAX_FILE_BYTES = 25_000_000;
