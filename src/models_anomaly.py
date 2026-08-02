"""
models_anomaly.py
=================
STEP: UNSUPERVISED ANOMALY DETECTION MODELS.

These models do NOT learn from fraud labels. Instead they learn what "normal"
looks like, then flag anything that looks weird (an anomaly). This is exactly
what the project guideline asked for (Isolation Forest, Autoencoders) and it is
useful because brand-new fraud patterns have no labels yet.

Two methods:
  1. Isolation Forest - randomly "cuts" the data; unusual points get isolated
     in very few cuts, so a short path = likely anomaly.
  2. Autoencoder - a small neural network that learns to compress and rebuild
     NORMAL transactions. Fraud rebuilds badly (high error), so a high
     reconstruction error = likely fraud.
"""

import numpy as np
import joblib
from sklearn.ensemble import IsolationForest

from . import config


# --------------------------------------------------------------------------
# 1. Isolation Forest
# --------------------------------------------------------------------------
def train_isolation_forest(X_train, y_train):
    """
    Train Isolation Forest on the training data. We set 'contamination' to the
    real fraud rate so the model knows roughly how rare anomalies are.
    """
    contamination = float(y_train.mean())  # ~0.0017
    iforest = IsolationForest(
        n_estimators=200, contamination=contamination,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    iforest.fit(X_train)
    joblib.dump(iforest, config.IFOREST_MODEL)
    print(f"[iforest] trained (contamination={contamination:.4f}) -> "
          f"{config.IFOREST_MODEL.name}")
    return iforest


def isolation_forest_predict(iforest, X):
    """Return 1 for predicted fraud/anomaly, 0 for normal."""
    # sklearn returns -1 for anomalies and 1 for normal; convert to 1/0.
    raw = iforest.predict(X)
    return (raw == -1).astype(int)


def isolation_forest_scores(iforest, X):
    """Higher score = more anomalous (we flip sign so bigger = more fraud-like)."""
    return -iforest.score_samples(X)


# --------------------------------------------------------------------------
# 2. Autoencoder (scikit-learn MLPRegressor - no TensorFlow needed)
# --------------------------------------------------------------------------
def train_autoencoder(X_train, y_train, epochs=10, batch_size=256):
    """Train an MLP autoencoder on NORMAL transactions only, then pick a
    threshold on reconstruction error. Rows above it are flagged as fraud."""
    from sklearn.neural_network import MLPRegressor

    Xv = X_train.values if hasattr(X_train, "values") else X_train
    yv = y_train.values if hasattr(y_train, "values") else y_train
    X_normal = Xv[yv == 0]  # learn "normal" only

    # features -> 14 -> 7 (bottleneck) -> 14 -> features
    ae = MLPRegressor(hidden_layer_sizes=(14, 7, 14), activation="relu",
                      solver="adam", max_iter=max(150, epochs * 15),
                      random_state=config.RANDOM_STATE, early_stopping=True)
    ae.fit(X_normal, X_normal)

    recon = ae.predict(X_normal)
    errors = np.mean(np.square(X_normal - recon), axis=1)
    threshold = float(np.percentile(errors, 99.8))

    joblib.dump(ae, config.AUTOENCODER_MODEL)
    joblib.dump(threshold, config.AE_THRESHOLD)
    print(f"[autoencoder] trained (sklearn MLP); threshold={threshold:.5f} -> "
          f"{config.AUTOENCODER_MODEL.name}")
    return ae, threshold


def autoencoder_errors(ae, X):
    """Mean squared reconstruction error per row (higher = more fraud-like)."""
    Xv = X.values if hasattr(X, "values") else X
    recon = ae.predict(Xv)
    return np.mean(np.square(Xv - recon), axis=1)


def autoencoder_predict(ae, threshold, X):
    """1 if reconstruction error exceeds the threshold, else 0."""
    return (autoencoder_errors(ae, X) > threshold).astype(int)