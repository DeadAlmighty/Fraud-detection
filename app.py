"""
app.py  -  Fraud Detection Dashboard (Streamlit)
================================================
Shows EVERYTHING the project does, in five tabs:
  1. Overview         - what the project is and the class-imbalance problem
  2. EDA              - the exploratory plots
  3. Model comparison - F1 / AUC / PR-AUC table + ROC/PR curves for all 4 models
  4. Explainability   - SHAP (why XGBoost flags fraud)
  5. Try it           - single-transaction and batch CSV prediction

Run AFTER training:
  python train.py
  streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib

from src import config

st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_artifacts():
    """Load everything the dashboard needs, if training has been run."""
    art = {}
    art["xgb"] = joblib.load(config.XGB_MODEL) if config.XGB_MODEL.exists() else None
    art["features"] = joblib.load(config.FEATURE_NAMES) if config.FEATURE_NAMES.exists() else None
    art["results"] = pd.read_csv(config.RESULTS_TABLE) if config.RESULTS_TABLE.exists() else None
    return art


A = load_artifacts()

st.title("🛡️ Credit Card Fraud Detection")
st.caption("Four models: XGBoost, LightGBM, Isolation Forest, and an Autoencoder — "
           "with SMOTE, F1/AUC-ROC evaluation, and SHAP explainability.")

if A["xgb"] is None:
    st.warning("No trained model found yet. Run `python train.py` first, then reload.")

tabs = st.tabs(["📊 Overview", "🔎 EDA", "🏆 Model comparison",
                "🧠 Explainability", "🧪 Try it"])

# ----- Tab 1: Overview ----------------------------------------------------
with tabs[0]:
    st.subheader("The problem")
    st.markdown(
        """
        Fraud is under **0.2%** of all transactions. A model that always guessed
        "not fraud" would be 99.8% accurate and catch **zero** fraud — so accuracy
        is the wrong metric. This project instead uses **F1-score**, **AUC-ROC**,
        and **PR-AUC**, and tackles the imbalance two different ways:

        - **Supervised classification** (learns from fraud labels): XGBoost, LightGBM,
          trained on **SMOTE**-balanced data.
        - **Unsupervised anomaly detection** (no labels needed): Isolation Forest and
          an Autoencoder, which learn "normal" and flag the weird stuff.
        """
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Models", "3")
    c2.metric("Imbalance fix", "SMOTE")
    c3.metric("Supervised", "XGB + LGBM")
    c4.metric("Anomaly", "IForest + AE")

# ----- Tab 2: EDA ---------------------------------------------------------
with tabs[1]:
    st.subheader("Exploratory Data Analysis")
    figs = [
        ("eda_class_balance.png", "How rare fraud is (log scale)"),
        ("eda_amount_distribution.png", "Transaction amounts: normal vs fraud"),
        ("eda_correlation.png", "Which features relate to fraud"),
    ]
    shown = False
    for fname, cap in figs:
        p = config.FIGURES / fname
        if p.exists():
            st.image(str(p), caption=cap)
            shown = True
    if not shown:
        st.info("Run `python train.py` (it generates EDA plots into figures/).")

# ----- Tab 3: Model comparison -------------------------------------------
with tabs[2]:
    st.subheader("How the four models compare")
    if A["results"] is not None:
        st.dataframe(A["results"], use_container_width=True)
        st.caption("Higher is better for every column. F1 and PR-AUC matter most here.")
    else:
        st.info("Run training to produce the comparison table.")
    p = config.FIGURES / "roc_pr_curves.png"
    if p.exists():
        st.image(str(p), caption="ROC and Precision-Recall curves (all scoring models)")
    # Confusion matrices
    cms = [f for f in ["cm_xgboost.png", "cm_lightgbm.png",
                       "cm_isolation_forest.png", "cm_autoencoder.png"]
           if (config.FIGURES / f).exists()]
    if cms:
        cols = st.columns(2)
        for i, f in enumerate(cms):
            cols[i % 2].image(str(config.FIGURES / f))

# ----- Tab 4: Explainability ---------------------------------------------
with tabs[3]:
    st.subheader("Why does the model flag fraud? (SHAP)")
    st.write("SHAP shows how each feature pushes a prediction toward or away from fraud — "
             "important for auditors and regulators in finance.")
    p = config.FIGURES / "shap_summary.png"
    if p.exists():
        st.image(str(p), caption="Global SHAP feature importance (XGBoost)")
    else:
        st.info("Run training to generate the SHAP summary.")

# ----- Tab 5: Try it ------------------------------------------------------
with tabs[4]:
    st.subheader("Score transactions with the best model (XGBoost)")
    if A["xgb"] is None or A["features"] is None:
        st.info("Train the model first.")
    else:
        features = A["features"]
        st.markdown("**Single transaction** — adjust the most influential features:")
        key_feats = [f for f in ["Amount", "Time", "V14", "V4", "V12", "V10", "V17", "V11"]
                     if f in features]
        inputs = {f: 0.0 for f in features}
        cols = st.columns(2)
        for i, feat in enumerate(key_feats):
            inputs[feat] = cols[i % 2].slider(feat, -30.0, 30.0, 0.0, 0.1)
        if st.button("Predict", type="primary"):
            row = pd.DataFrame([[inputs[f] for f in features]], columns=features)
            proba = float(A["xgb"].predict_proba(row)[:, 1][0])
            st.metric("Fraud probability", f"{proba*100:.2f}%")
            (st.error if proba >= 0.5 else st.success)(
                "⚠️ Likely FRAUD" if proba >= 0.5 else "✅ Likely legitimate")

        st.divider()
        st.markdown("**Batch scoring** — upload a CSV with the feature columns:")
     