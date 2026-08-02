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


def preprocess_and_split(df):
    """
    Split clean dataframe into train and test sets, then scale Amount and Time
    using ONLY the training set fit to prevent data leakage.
    Returns (X_train, X_test, y_train, y_test).
    """
    df = df.copy()
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[["Amount", "Time"]] = scaler.fit_transform(X_train[["Amount", "Time"]])
    X_test[["Amount", "Time"]] = scaler.transform(X_test[["Amount", "Time"]])

    joblib.dump(scaler, config.SCALER)
    joblib.dump(list(X.columns), config.FEATURE_NAMES)
    print(f"[preprocess] scaled Amount+Time on X_train; saved scaler and {len(X.columns)} feature names")
    print(f"[split] train={X_train.shape}  test={X_test.shape}")
    return X_train, X_test, y_train, y_test


def get_clean_split():
    """Convenience: run the whole cleaning pipeline and return the split."""
    df = clean(load_raw())
    return preprocess_and_split(df)


if __name__ == "__main__":
    # Running this file directly does a quick smoke test of the cleaning step.
    Xtr, Xte, ytr, yte = get_clean_split()
    print("Cleaning pipeline OK.")
