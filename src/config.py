"""Central configuration: paths, dataset subset, and every hyperparameter.

Nothing outside this module is allowed to hard-code an absolute path.  All
notebooks and modules import their settings from here, which is what makes the
project re-runnable both on Google Colab and in a local checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
SEED = RANDOM_STATE

# ---------------------------------------------------------------------------
# GitHub identity (single place to change it)
# ---------------------------------------------------------------------------
#: Repository owner used for public GitHub and Colab URLs. This is distinct from
#: the collaborator account used to push commits.
GITHUB_REPO_OWNER = "grandtokenalgorithm"
GITHUB_REPO = "Pattern-Recognition"
GITHUB_URL = f"https://github.com/{GITHUB_REPO_OWNER}/{GITHUB_REPO}"
COLAB_URL = f"https://colab.research.google.com/github/{GITHUB_REPO_OWNER}/{GITHUB_REPO}/blob/main/notebooks"

# ---------------------------------------------------------------------------
# Where the project lives
# ---------------------------------------------------------------------------
FOLDER_NAME = "RoadDamage_PR"
SHARED_PARENT_NAME = "Pattern Recognition"


def _in_colab() -> bool:
    """True when running inside Google Colab."""
    try:
        import google.colab  # noqa: F401

        return True
    except Exception:
        return False


IN_COLAB = _in_colab()

#: The folder that contains ``src/``, i.e. the Git repository.  It is found from
#: this file's own location, so it is correct both for a GitHub clone and for the
#: copy that lives in Google Drive.
REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Where artifacts are written: Google Drive or the local Colab disk
# ---------------------------------------------------------------------------
#: ``"drive"`` saves artifacts/figures/tables to the Drive project folder so they
#: survive the Colab session; ``"local"`` keeps everything next to the notebooks
#: (useful for a pure GitHub workflow, and for running the project offline).
#: Override without editing this file: ``os.environ["RDD_MODE"] = "local"``.
MODE = os.environ.get("RDD_MODE", "drive").strip().lower()
USE_DRIVE = MODE == "drive"


def find_drive_project() -> Path | None:
    """Locate the project folder inside the mounted Drive, if it is there.

    Order of precedence:
      1. ``/content/drive/MyDrive/RoadDamage_PR``
      2. ``/content/drive/MyDrive/Pattern Recognition/RoadDamage_PR``
      3. Any ``*/RoadDamage_PR`` one level under My Drive (a Drive *shortcut*
         to a shared folder appears this way after mounting).
    """
    my_drive = Path("/content/drive/MyDrive")
    if not my_drive.is_dir():
        return None
    for candidate in [my_drive / FOLDER_NAME, my_drive / SHARED_PARENT_NAME / FOLDER_NAME]:
        if candidate.is_dir():
            return candidate
    for candidate in sorted(my_drive.glob(f"*/{FOLDER_NAME}")):
        if candidate.is_dir():
            return candidate
    return None


def resolve_project_root() -> Path:
    """Folder that holds ``artifacts/`` and ``results/``.

    ``RDD_PROJECT_ROOT`` wins (used for automated runs).  Otherwise the Drive
    folder is used when ``USE_DRIVE`` is on and the folder is actually mounted,
    and the repository itself is used in every other case.
    """
    env_root = os.environ.get("RDD_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    if USE_DRIVE:
        drive_root = find_drive_project()
        if drive_root is not None:
            return drive_root
    return REPO_ROOT


PROJECT_ROOT = resolve_project_root()

#: Local scratch space for the raw dataset and the crops (never committed, never on
#: Drive: the three-country subset is ~1.9 GB).  A fresh Colab session starts empty,
#: which is why every notebook that needs images calls ``download.ensure_raw_data``.
DATA_DIR = Path(os.environ.get("RDD_DATA_DIR", "/content/data" if IN_COLAB else REPO_ROOT / "data"))

RAW_DIR = DATA_DIR                          # <Country>/train/{images,annotations} from the archive
CROPS_DIR = DATA_DIR / "crops"              # cropped damage patches (regenerable)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # metadata CSV, feature arrays, models
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
SRC_DIR = PROJECT_ROOT / "src"

for _directory in (ARTIFACTS_DIR, FIGURES_DIR, TABLES_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


def project_path(*parts: str) -> Path:
    """Build a path inside the project root."""
    return PROJECT_ROOT.joinpath(*parts)


# Convenience paths used by several notebooks
METADATA_CSV = ARTIFACTS_DIR / "metadata.csv"
CLEANING_LOG_JSON = ARTIFACTS_DIR / "cleaning_log.json"
SPLIT_CSV = ARTIFACTS_DIR / "split_assignments.csv"
FEATURES_NPZ = ARTIFACTS_DIR / "features.npz"
SCALER_JOBLIB = ARTIFACTS_DIR / "scaler.joblib"

# ---------------------------------------------------------------------------
# Dataset subset
# ---------------------------------------------------------------------------
#: Countries pulled out of the Figshare archive.  Japan, India and Czech are the
#: three countries the original RDD2020 challenge (InJaCz) used, so results stay
#: comparable with published work.
COUNTRIES = ["Czech", "India", "Japan"]

#: Per-country cap on the number of source images.  The full three-country split
#: is ~21k images and ~25k damage patches, which turns feature extraction and the
#: from-scratch KNN into an hours-long job on a free Colab CPU.  Capping keeps the
#: full pipeline reproducible in one session; the sample is drawn with a fixed
#: seed, so it is identical on every run.
MAX_IMAGES_PER_COUNTRY = 4000

#: Set to True to include background ("No damage") patches sampled outside every
#: bounding box.  Off by default, as the project brief requires.
INCLUDE_NO_DAMAGE_CLASS = False
NO_DAMAGE_SAMPLES_PER_IMAGE = 1

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
#: The four damage classes required by the brief.
TARGET_CLASSES = ["D00", "D10", "D20", "D40"]

CLASS_DISPLAY_NAMES = {
    "D00": "Longitudinal crack (D00)",
    "D10": "Transverse crack (D10)",
    "D20": "Alligator crack (D20)",
    "D40": "Pothole (D40)",
    "NoDamage": "No damage",
}

CLASS_SHORT_NAMES = {
    "D00": "Longitudinal",
    "D10": "Transverse",
    "D20": "Alligator",
    "D40": "Pothole",
    "NoDamage": "No damage",
}

#: RDD2022 also annotates D01/D11 (construction joints), D43/D44 (blurred white
#: lines / manholes) and D50 (crosswalk blur).  They are not part of the four
#: required classes, so they are dropped and counted in the cleaning log.
IGNORED_CLASSES = ["D01", "D11", "D43", "D44", "D50", "D0w0"]

# ---------------------------------------------------------------------------
# Cropping / cleaning
# ---------------------------------------------------------------------------
IMG_SIZE = 128            # every patch is resized to IMG_SIZE x IMG_SIZE
CROP_MARGIN = 0.25        # extra context added on each side, as a fraction of box size
MIN_BOX_SIDE = 24         # boxes with a shorter side below this are dropped (justified in 01_eda)
MIN_CLAMPED_AREA_RATIO = 0.40  # drop boxes mostly outside the image after clamping
JPEG_QUALITY = 95
DROP_PERCEPTUAL_DUPLICATES = True

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)
LBP_RADII = [(8, 1), (16, 2)]      # (P, R) pairs -> 10 + 18 = 28 bins
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES = [0.0, 0.7853981633974483, 1.5707963267948966, 2.356194490192345]  # 0, 45, 90, 135 deg
GLCM_LEVELS = 32
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]
HSV_BINS = [16, 8, 8]              # H, S, V histogram bins -> 32 features
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
DENOISE_KERNEL = 3

# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20        # held out, touched only in notebook 09
VAL_SIZE = 0.15         # inner validation carve-out from the training part
CV_FOLDS = 3            # StratifiedGroupKFold folds used inside the training part

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
KNN_K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]
KNN_DEFAULT_K = 5
KNN_WEIGHTS = "distance"

KMEANS_K_RANGE = list(range(2, 11))
KMEANS_N_INIT = 5
KMEANS_MAX_ITER = 300
KMEANS_TOL = 1e-4

SVM_PARAM_GRID = [
    {"svm__kernel": ["linear"], "svm__C": [0.1, 1.0, 10.0]},
    {"svm__kernel": ["rbf"], "svm__C": [1.0, 10.0], "svm__gamma": ["scale", 0.001]},
]

RF_PARAMS = dict(n_estimators=300, max_depth=None, min_samples_leaf=1,
                 n_jobs=-1, random_state=RANDOM_STATE)
LOGREG_PARAMS = dict(max_iter=2000, n_jobs=-1, random_state=RANDOM_STATE)
DT_PARAMS = dict(max_depth=None, random_state=RANDOM_STATE)
GNB_PARAMS = dict()

#: PCA component counts tried in the dimensionality-reduction study.
PCA_COMPONENTS = [10, 20, 50, 100, 200, 400]

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
FIGURE_DPI = 120
PALETTE = ["#2E5EAA", "#D1495B", "#EDAE49", "#66A182", "#8E6C8A", "#4C4C4C"]
