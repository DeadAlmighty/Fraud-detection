"""
data_cleaning.py
================
STEP: CLEANING & PREPROCESSING (this file does ONE job: prepare the data).

What "cleaning" means here:
  - load the raw CSV
  - check for and drop duplicate rows
  - check for missing values
  - scale the 'Amount' and 'Time' columns (the V1..V28 columns are already
    scaled because they came from PCA)
  - split into train/test, keeping the same fraud ratio in both (stratify)

The scaler is SAVED so the dashboard can transform new transactions the
exact same way the model was trained on.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config


def load_raw():
    """Read the raw creditcard.csv into a DataFrame."""
    if not config.DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {config.DATA_FILE}. Download 'creditcard.csv' from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and put it "
            "in the project folder."
        )
    return pd.read_csv(config.DATA_FILE)


def clean(df):
    """Drop duplicates and confirm there are no missing values."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    missing = int(df.isna().sum().sum())
    print(f"[clean] removed {removed} duplicate rows; missing values: {missing}")
    if missing > 0:
        # This dataset has none, but if it did we'd fill numeric columns here.
        df = df.fillna(df.median(numeric_only=True))
        print("[clean] filled missing values with column medians")
    return df


def preprocess(df, fit_scaler=True):
    """
    Scale Amount and Time. Returns (X, y, scaler).
    If fit_scaler is False you must pass an already-fitted scaler via load_scaler.
    """
    df = df.copy()
    scaler = StandardScaler()
    df[["Amount", "Time"]] = scaler.fit_transform(df[["Amount", "Time"]])
    X = df.drop("Class", axis=1)
    y = df["Class"]
    joblib.dump(scaler, config.SCALER)
    joblib.dump(list(X.columns), config.FEATURE_NAMES)
    print(f"[preprocess] scaled Amount+Time; saved scaler and {len(X.columns)} feature names")
    return X, y, scaler


def split(X, y):
    """Train/test split that keeps the fraud percentage identical in both sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )
    print(f"[split] train={X_train.shape}  test={X_test.shape}")
    return X_train, X_test, y_train, y_test


def get_clean_split():
    """Convenience: run the whole cleaning pipeline and return the split."""
    df = clean(load_raw())
    X, y, _ = preprocess(df)
    return split(X, y)


if __name__ == "__main__":
    # Running this file directly does a quick smoke test of the cleaning step.
    Xtr, Xte, ytr, yte = get_clean_split()
    print("Cleaning pipeline OK.")
