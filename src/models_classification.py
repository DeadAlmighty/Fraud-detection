"""
models_classification.py
========================
STEP: SUPERVISED CLASSIFICATION MODELS.

These models LEARN FROM LABELS (they are told which past transactions were
fraud). We first fix the class imbalance with SMOTE, then train two strong
gradient-boosted tree models:
  - XGBoost   (with a small hyperparameter search)
  - LightGBM

SMOTE is applied to the TRAINING data only. The test data is left untouched so
our scores stay honest.
"""

import joblib
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from imblearn.over_sampling import SMOTE
import xgboost as xgb

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from . import config


def balance_with_smote(X_train, y_train):
    """Create synthetic fraud examples so the classes are 50/50 for training."""
    smote = SMOTE(random_state=config.RANDOM_STATE)
    X_bal, y_bal = smote.fit_resample(X_train, y_train)
    print(f"[smote] before={dict(y_train.value_counts())}  "
          f"after={dict(y_bal.value_counts())}")
    return X_bal, y_bal


def train_xgboost(X_bal, y_bal, quick=False):
    """
    Train XGBoost. If quick=True we skip the search (faster for testing).
    RandomizedSearchCV tries several settings and keeps the best by F1.
    """
    base = xgb.XGBClassifier(eval_metric="logloss",
                             random_state=config.RANDOM_STATE, n_jobs=-1)
    if quick:
        base.fit(X_bal, y_bal)
        best = base
    else:
        param_dist = {
            "n_estimators": [200, 400, 600],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        }
        cv = StratifiedKFold(n_splits=3, shuffle=True,
                             random_state=config.RANDOM_STATE)
        search = RandomizedSearchCV(base, param_dist, n_iter=8, scoring="f1",
                                    cv=cv, random_state=config.RANDOM_STATE,
                                    n_jobs=-1, verbose=1)
        search.fit(X_bal, y_bal)
        print(f"[xgboost] best params: {search.best_params_}")
        best = search.best_estimator_
    joblib.dump(best, config.XGB_MODEL)
    print(f"[xgboost] saved -> {config.XGB_MODEL.name}")
    return best


def train_lightgbm(X_bal, y_bal):
    """Train a LightGBM classifier (fast, strong on tabular data).

    On some Windows setups LightGBM's native library crashes. We use
    single-threaded training (n_jobs=1) and plain numpy arrays, which avoids
    the known crash, and we catch any remaining failure so the rest of the
    pipeline still runs. Returns the model, or None if it could not train.
    """
    if lgb is None:
        print("[lightgbm] SKIPPED - package is not installed.")
        return None

    try:
        import numpy as np
        X = np.ascontiguousarray(X_bal, dtype=np.float32)
        y = np.ascontiguousarray(y_bal, dtype=np.int32)
        clf = lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                 random_state=config.RANDOM_STATE, n_jobs=1,
                                 num_threads=1, force_col_wise=True,
                                 free_raw_data=False, verbose=-1)
        clf.fit(X, y)
        joblib.dump(clf, config.LGB_MODEL)
        print(f"[lightgbm] saved -> {config.LGB_MODEL.name}")
        return clf
    except Exception as e:
        print(f"[lightgbm] SKIPPED - could not train on this machine ({e})")
        return None
