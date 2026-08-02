"""
train.py
========
THE MAIN PIPELINE. Run this one file to do everything end-to-end:

  1. clean the data            (src/data_cleaning.py)
  2. run EDA and save plots    (src/eda.py)
  3. balance with SMOTE + train XGBoost and LightGBM   (src/models_classification.py)
  4. train Isolation Forest + Autoencoder anomaly detectors (src/models_anomaly.py)
  5. evaluate every model with F1 / AUC-ROC / PR-AUC and save a comparison table
     and all figures   (src/evaluation.py)

Usage:
  python train.py            # full run (with hyperparameter search)
  python train.py --quick    # faster run for testing (skips the search)

After it finishes, launch the dashboard:  streamlit run app.py
"""

import sys

from src import config, eda
from src.data_cleaning import get_clean_split
from src import models_classification as mc
from src import models_anomaly as ma
from src import evaluation as ev


def main(quick=False):
    print("=" * 60)
    print("FRAUD DETECTION - FULL TRAINING PIPELINE")
    print("=" * 60)

    # Step 1+2: EDA (also validates the data loads and cleans)
    eda.run()

    # Step 1 (again, for modelling): get the cleaned train/test split
    X_train, X_test, y_train, y_test = get_clean_split()

    rows = []          # metric rows for the comparison table
    scored_curves = [] # (name, y_true, y_score) for ROC/PR curves

    # Step 3: supervised classifiers on SMOTE-balanced data
    X_bal, y_bal = mc.balance_with_smote(X_train, y_train)

    lgb_model = mc.train_lightgbm(X_bal, y_bal)
    if lgb_model is not None:
        import numpy as np
        X_test_c = np.ascontiguousarray(X_test, dtype=np.float32)
        lgb_proba = lgb_model.predict_proba(X_test_c, num_threads=1)[:, 1]
        lgb_pred = (lgb_proba >= 0.5).astype(int)
        rows.append(ev.score_from_labels("LightGBM", y_test, lgb_pred, lgb_proba))
        ev.confusion_png("LightGBM", y_test, lgb_pred)
        scored_curves.append(("LightGBM", y_test, lgb_proba))
    else:
        print("[train] Continuing without LightGBM (see message above).")

    xgb_model = mc.train_xgboost(X_bal, y_bal, quick=quick)
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    xgb_pred = (xgb_proba >= 0.5).astype(int)
    rows.append(ev.score_from_labels("XGBoost", y_test, xgb_pred, xgb_proba))
    ev.confusion_png("XGBoost", y_test, xgb_pred)
    scored_curves.append(("XGBoost", y_test, xgb_proba))

    # Step 4: unsupervised anomaly detectors (trained on ORIGINAL, not SMOTE)
    iforest = ma.train_isolation_forest(X_train, y_train)
    if_pred = ma.isolation_forest_predict(iforest, X_test)
    if_score = ma.isolation_forest_scores(iforest, X_test)
    rows.append(ev.score_from_labels("Isolation Forest", y_test, if_pred, if_score))
    ev.confusion_png("Isolation Forest", y_test, if_pred)
    scored_curves.append(("Isolation Forest", y_test, if_score))

    try:
        ae, threshold = ma.train_autoencoder(X_train, y_train,
                                             epochs=5 if quick else 10)
        ae_pred = ma.autoencoder_predict(ae, threshold, X_test)
        ae_score = ma.autoencoder_errors(ae, X_test)
        rows.append(ev.score_from_labels("Autoencoder", y_test, ae_pred, ae_score))
        ev.confusion_png("Autoencoder", y_test, ae_pred)
        scored_curves.append(("Autoencoder", y_test, ae_score))
    except Exception as e:
        print(f"[autoencoder] SKIPPED - could not train ({e})")
        print("[train] Continuing without the Autoencoder.")

    # Step 5: curves, SHAP, and the comparison table
    ev.roc_pr_png(scored_curves)
    ev.shap_summary(xgb_model, X_test.sample(min(2000, len(X_test)),
                                             random_state=config.RANDOM_STATE))
    table = ev.save_results_table(rows)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(table.to_string(index=False))
    print("\nDone. Artifacts in artifacts/, figures in figures/.")
    print("Launch the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
