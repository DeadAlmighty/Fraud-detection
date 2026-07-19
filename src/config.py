"""
config.py
=========
One place for every setting used across the project. Changing a path or a
number here changes it everywhere, so you never hunt through many files.
"""

from pathlib import Path

# --- Folders -------------------------------------------------------------
# The project root is one level up from this src/ folder.
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "creditcard.csv"        # raw dataset (download from Kaggle)
ARTIFACTS = ROOT / "artifacts"             # trained models + saved objects
FIGURES = ROOT / "figures"                 # saved plots for the report/dashboard

# Make sure the output folders exist the moment this module is imported.
ARTIFACTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# --- Reproducibility -----------------------------------------------------
# A fixed random seed means you get the SAME result every time you run it.
RANDOM_STATE = 42

# --- Data split ----------------------------------------------------------
TEST_SIZE = 0.2        # 20% of the data is held back to test the model

# --- Saved file names ----------------------------------------------------
XGB_MODEL = ARTIFACTS / "xgboost_model.joblib"
LGB_MODEL = ARTIFACTS / "lightgbm_model.joblib"
IFOREST_MODEL = ARTIFACTS / "isolation_forest.joblib"
AUTOENCODER_MODEL = ARTIFACTS / "autoencoder.joblib"
AE_THRESHOLD = ARTIFACTS / "autoencoder_threshold.joblib"
SCALER = ARTIFACTS / "scaler.joblib"
FEATURE_NAMES = ARTIFACTS / "feature_names.joblib"
RESULTS_TABLE = ARTIFACTS / "results.csv"
