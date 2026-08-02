"""Streamlit dashboard for the credit card fraud detection project.

Run after training:
    python train.py
    streamlit run app.py
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from src import config


st.set_page_config(
    page_title="Credit Card Fraud Detection & Risk Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY_METRICS = ["precision", "recall", "f1", "auc_roc", "pr_auc"]
KEY_FEATURES = ["V14", "V4", "V12", "V10", "V17", "V11", "Amount", "Time"]


@st.cache_resource
def load_artifacts() -> dict:
    """Load saved models, feature names, scaler, and result table."""
    return {
        "xgb": joblib.load(config.XGB_MODEL) if config.XGB_MODEL.exists() else None,
        "lgb": joblib.load(config.LGB_MODEL) if config.LGB_MODEL.exists() else None,
        "iforest": joblib.load(config.IFOREST_MODEL) if config.IFOREST_MODEL.exists() else None,
        "autoencoder": joblib.load(config.AUTOENCODER_MODEL) if config.AUTOENCODER_MODEL.exists() else None,
        "ae_threshold": joblib.load(config.AE_THRESHOLD) if config.AE_THRESHOLD.exists() else None,
        "features": joblib.load(config.FEATURE_NAMES) if config.FEATURE_NAMES.exists() else None,
        "scaler": joblib.load(config.SCALER) if config.SCALER.exists() else None,
        "results": pd.read_csv(config.RESULTS_TABLE) if config.RESULTS_TABLE.exists() else None,
    }


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

        :root {
            --bg-warm: #faf7f2;
            --panel-bg: #ffffff;
            --panel-border: #e2d8cd;
            --text-dark: #2c2521;
            --text-muted: #6f6259;
            --terracotta: #a84320;
            --terracotta-dark: #7d2d14;
            --emerald-warm: #059669;
            --amber-warm: #d97706;
            --crimson-warm: #dc2626;
            --cream-bg: #fffdf9;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }

        .stApp {
            background: linear-gradient(180deg, #faf7f2 0%, #f4efe6 50%, #eee8dd 100%);
            color: var(--text-dark);
        }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }

        h1, h2, h3, h4 {
            color: var(--text-dark) !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em !important;
        }

        h1 {
            font-size: 2.1rem !important;
            margin-bottom: 0.2rem !important;
        }

        /* Hero Banner (Warm Light Edition) */
        .hero-banner {
            background: linear-gradient(135deg, rgba(168, 67, 32, 0.08) 0%, rgba(217, 119, 6, 0.06) 50%, rgba(5, 150, 105, 0.05) 100%), #ffffff;
            border: 1px solid var(--panel-border);
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 8px 24px rgba(100, 75, 50, 0.06);
            margin-bottom: 1.2rem;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: #fdf3eb;
            border: 1px solid #f7d2be;
            color: var(--terracotta);
            font-size: 0.75rem;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 20px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.5rem;
        }

        .hero-badge-dot {
            width: 7px;
            height: 7px;
            background-color: var(--emerald-warm);
            border-radius: 50%;
            box-shadow: 0 0 6px var(--emerald-warm);
        }

        .hero-title {
            color: var(--text-dark);
            font-size: 2.1rem;
            font-weight: 800;
            margin: 0;
        }

        .hero-copy {
            color: var(--text-muted);
            font-size: 0.96rem;
            margin-top: 0.4rem;
            margin-bottom: 0;
            max-width: 950px;
            line-height: 1.55;
        }

        /* Warm Surface Cards */
        .glass-card {
            background: var(--panel-bg);
            border: 1px solid var(--panel-border);
            border-radius: 12px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 6px 18px rgba(100, 75, 50, 0.05);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            height: 100%;
        }

        .glass-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(168, 67, 32, 0.08);
            border-color: #f7d2be;
        }

        .card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.75rem;
        }

        .card-title {
            font-size: 0.82rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--terracotta);
        }

        .card-body {
            color: var(--text-dark);
            font-size: 0.94rem;
            line-height: 1.55;
        }

        /* Status Callouts */
        .risk-callout {
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-top: 0.8rem;
            border-left: 5px solid;
            box-shadow: 0 4px 12px rgba(100, 75, 50, 0.04);
        }

        .risk-low {
            background: #f0fdf4;
            border-color: var(--emerald-warm);
            color: #14532d;
        }

        .risk-watch {
            background: #fffbeb;
            border-color: var(--amber-warm);
            color: #78350f;
        }

        .risk-high {
            background: #fef2f2;
            border-color: var(--crimson-warm);
            color: #7f1d1d;
        }

        /* Metric Displays */
        div[data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid var(--panel-border) !important;
            border-radius: 12px !important;
            padding: 0.85rem 1rem !important;
            box-shadow: 0 4px 14px rgba(100, 75, 50, 0.05) !important;
        }

        div[data-testid="stMetric"] label {
            color: var(--text-muted) !important;
            font-size: 0.8rem !important;
            font-weight: 600 !important;
        }

        div[data-testid="stMetricValue"] {
            color: var(--terracotta) !important;
            font-weight: 800 !important;
            font-size: 1.5rem !important;
        }

        /* Tabs Customization */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid var(--panel-border);
            padding-bottom: 4px;
        }

        .stTabs [data-baseweb="tab"] {
            background: #ffffff;
            border: 1px solid var(--panel-border);
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1rem;
            color: var(--text-muted);
            font-weight: 600;
            font-size: 0.9rem;
            transition: all 0.2s ease;
        }

        .stTabs [aria-selected="true"] {
            color: var(--terracotta) !important;
            background: #fff8f2 !important;
            border-color: var(--terracotta) !important;
        }

        /* Dataframe Container */
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--panel-border);
            border-radius: 10px;
            overflow: hidden;
            background: #ffffff;
        }

        /* Button Styling */
        .stButton button {
            background: linear-gradient(135deg, var(--terracotta) 0%, var(--terracotta-dark) 100%) !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.55rem 1.2rem !important;
            box-shadow: 0 4px 12px rgba(168, 67, 32, 0.2) !important;
            transition: all 0.2s ease !important;
        }

        .stButton button:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 18px rgba(168, 67, 32, 0.35) !important;
        }

        .stDownloadButton button {
            background: linear-gradient(135deg, var(--emerald-warm) 0%, #047857 100%) !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 8px !important;
        }

        /* Form Controls */
        div[data-baseweb="input"], div[data-baseweb="select"] {
            background-color: #ffffff !important;
            border-color: var(--panel-border) !important;
            border-radius: 8px !important;
            color: var(--text-dark) !important;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: #f5efe6 !important;
            border-right: 1px solid var(--panel-border) !important;
        }

        .sidebar-header {
            font-size: 1.1rem;
            font-weight: 800;
            color: var(--terracotta);
            margin-bottom: 1rem;
        }

        .status-pill {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: #ffffff;
            border: 1px solid var(--panel-border);
            padding: 6px 12px;
            border-radius: 8px;
            margin-bottom: 6px;
            font-size: 0.82rem;
            color: var(--text-dark);
        }

        .status-dot-active {
            width: 8px;
            height: 8px;
            background: var(--emerald-warm);
            border-radius: 50%;
        }

        .status-dot-inactive {
            width: 8px;
            height: 8px;
            background: var(--text-muted);
            border-radius: 50%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_value(results: pd.DataFrame | None, metric: str) -> str:
    if results is None or metric not in results.columns or results.empty:
        return "-"
    return f"{results[metric].max():.3f}"


def best_model(results: pd.DataFrame | None) -> pd.Series | None:
    if results is None or results.empty or "f1" not in results.columns:
        return None
    return results.sort_values(["f1", "pr_auc"], ascending=False).iloc[0]


def style_results(results: pd.DataFrame) -> pd.io.formats.style.Styler:
    numeric_cols = [col for col in PRIMARY_METRICS if col in results.columns]
    return (
        results.style.format({col: "{:.4f}" for col in numeric_cols})
        .background_gradient(subset=numeric_cols, cmap="OrRd")
        .set_properties(**{"font-size": "0.92rem"})
    )


def status_for_probability(probability: float) -> tuple[str, str, str]:
    if probability >= 0.75:
        return "High Risk (Fraud Likely)", "risk-high", "Flag transaction for immediate block and security review."
    if probability >= 0.50:
        return "Review Needed (Elevated Risk)", "risk-watch", "Transaction exceeds risk threshold; send for manual review."
    if probability >= 0.25:
        return "Watch List (Moderate Risk)", "risk-watch", "Transaction is below threshold but shows slight anomaly markers."
    return "Low Risk (Legitimate)", "risk-low", "Transaction passes safety check; likely legitimate."


def model_ready_row(features: list[str], values: dict, scaler) -> pd.DataFrame:
    row = pd.DataFrame([[values.get(feature, 0.0) for feature in features]], columns=features)
    if scaler is not None and {"Amount", "Time"}.issubset(row.columns):
        row[["Amount", "Time"]] = scaler.transform(row[["Amount", "Time"]])
    return row


def prepare_batch_frame(
    source: pd.DataFrame,
    features: list[str],
    scaler,
    amount_time_are_raw: bool,
) -> tuple[pd.DataFrame | None, str | None]:
    missing = [feature for feature in features if feature not in source.columns]
    if missing:
        return None, "Missing required columns: " + ", ".join(missing[:8])

    model_frame = source[features].copy()
    if amount_time_are_raw:
        if scaler is None:
            return None, "Raw Amount and Time columns need the saved scaler from training."
        if {"Amount", "Time"}.issubset(model_frame.columns):
            model_frame[["Amount", "Time"]] = scaler.transform(model_frame[["Amount", "Time"]])
    return model_frame, None


def predict_lgb_subprocess(model_frame: pd.DataFrame) -> np.ndarray | None:
    """Run LightGBM prediction in an isolated process space to avoid Windows C++ OpenMP conflicts with XGBoost."""
    import tempfile, subprocess, json, os
    try:
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp_in, \
             tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_out:
            tmp_in_path = tmp_in.name
            tmp_out_path = tmp_out.name

        model_frame.to_csv(tmp_in_path, index=False)

        script = f"""
import json, joblib, numpy as np, pandas as pd
from src import config
model = joblib.load(config.LGB_MODEL)
df = pd.read_csv(r'{tmp_in_path}')
Xv = np.ascontiguousarray(df.to_numpy(), dtype=np.float32)
probs = model.predict_proba(Xv)[:, 1].tolist()
with open(r'{tmp_out_path}', 'w') as f:
    json.dump(probs, f)
"""
        subprocess.run(["python", "-c", script], check=True, capture_output=True, timeout=10)
        with open(tmp_out_path, "r") as f:
            probs = json.load(f)

        try:
            os.remove(tmp_in_path)
            os.remove(tmp_out_path)
        except Exception:
            pass
        return np.array(probs)
    except Exception:
        return None


def predict_scores(model_key: str, model_frame: pd.DataFrame, artifacts: dict):
    model = artifacts.get(model_key)
    if model is None:
        return None
    try:
        if model_key == "xgb":
            return model.predict_proba(model_frame)[:, 1]
        elif model_key == "lgb":
            sub_res = predict_lgb_subprocess(model_frame)
            if sub_res is not None:
                return sub_res
            Xv = np.ascontiguousarray(model_frame.to_numpy(), dtype=np.float32)
            return model.predict_proba(Xv, num_threads=1)[:, 1]
        elif model_key == "iforest":
            raw_scores = model.score_samples(model_frame)
            probs = 1 / (1 + np.exp((raw_scores + 0.38) * 12))
            return probs
        elif model_key == "autoencoder":
            Xv = model_frame.to_numpy() if hasattr(model_frame, "to_numpy") else model_frame
            recon = model.predict(Xv)
            errors = np.mean(np.square(Xv - recon), axis=1)
            thresh = artifacts.get("ae_threshold", 1.0)
            probs = 1 / (1 + np.exp(-(errors - thresh)))
            return probs
    except Exception as exc:
        st.warning(f"Prediction error on {model_key}: {exc}")
        return None
    return None


def predict_all_models(model_frame: pd.DataFrame, artifacts: dict) -> dict[str, float]:
    """Compute predictions across ALL available models for comparative visualization."""
    results = {}
    model_mapping = {
        "XGBoost": "xgb",
        "LightGBM": "lgb",
        "Isolation Forest": "iforest",
        "Autoencoder": "autoencoder",
    }
    for display_name, key in model_mapping.items():
        if artifacts.get(key) is not None:
            scores = predict_scores(key, model_frame, artifacts)
            if scores is not None and len(scores) > 0:
                results[display_name] = float(scores[0])
    return results


def plot_single_comparison(model_scores: dict[str, float]):
    """Render a horizontal bar chart comparing all models for a single transaction."""
    fig, ax = plt.subplots(figsize=(6, 2.5), facecolor="#ffffff")
    models = list(model_scores.keys())
    scores = [model_scores[m] * 100 for m in models]

    colors = []
    for s in scores:
        if s >= 75:
            colors.append("#dc2626")  # crimson
        elif s >= 50:
            colors.append("#d97706")  # amber
        elif s >= 25:
            colors.append("#a84320")  # terracotta
        else:
            colors.append("#059669")  # emerald

    y_pos = np.arange(len(models))
    bars = ax.barh(y_pos, scores, color=colors, height=0.55, edgecolor="none")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, color="#2c2521", fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted Fraud Score (%)", color="#6f6259", fontsize=9)
    ax.set_xlim(0, 100)
    ax.axvline(50, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.8, label="Threshold (50%)")

    for bar, score in zip(bars, scores):
        ax.text(score + 2, bar.get_y() + bar.get_height() / 2, f"{score:.1f}%",
                va="center", color="#2c2521", fontsize=9, fontweight="bold")

    ax.set_facecolor("#fffdf9")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#e2d8cd")
    ax.spines["left"].set_color("#e2d8cd")
    ax.tick_params(colors="#6f6259")
    plt.tight_layout()
    return fig


def plot_batch_comparison(scored_df: pd.DataFrame):
    """Render a batch risk band distribution chart."""
    fig, ax = plt.subplots(figsize=(6.5, 2.8), facecolor="#ffffff")
    band_counts = scored_df["risk_band"].value_counts()

    categories = ["Low Risk", "Watch List", "Review Needed", "High Risk"]
    counts = [band_counts.get(cat, 0) for cat in categories]
    colors = ["#059669", "#a84320", "#d97706", "#dc2626"]

    bars = ax.bar(categories, counts, color=colors, width=0.5, edgecolor="none")
    ax.set_ylabel("Number of Transactions", color="#6f6259", fontsize=9)
    ax.set_title("Batch Transaction Risk Distribution", color="#2c2521", fontsize=11, fontweight="bold", pad=10)

    for bar, count in zip(bars, counts):
        if count > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (max(counts) * 0.02),
                    f"{count:,}", ha="center", va="bottom", color="#2c2521", fontsize=9, fontweight="bold")

    ax.set_facecolor("#fffdf9")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#e2d8cd")
    ax.spines["left"].set_color("#e2d8cd")
    ax.tick_params(colors="#6f6259")
    plt.tight_layout()
    return fig


def show_hero(artifacts: dict) -> None:
    results = artifacts["results"]
    trained_count = len(results) if results is not None else 0
    best = best_model(results)
    best_name = best["model"] if best is not None else "Waiting for Training"

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">
                <span class="hero-badge-dot"></span> System Live & Operational
            </div>
            <h1 class="hero-title">Credit Card Fraud Detection & Risk Analytics</h1>
            <p class="hero-copy">
                An end-to-end Machine Learning pipeline featuring automated data cleaning, SMOTE imbalance resolution,
                supervised boosted classifiers (XGBoost, LightGBM), unsupervised anomaly detectors (Isolation Forest,
                Autoencoder), and real-time transaction risk scoring. Current top performing architecture: <b>{best_name}</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Evaluated Models", f"{trained_count}" if trained_count else "-")
    c2.metric("Top F1-Score", metric_value(results, "f1"))
    c3.metric("Top PR-AUC", metric_value(results, "pr_auc"))
    c4.metric("Class Imbalance", "0.17% Fraud")


def show_overview(results: pd.DataFrame | None) -> None:
    st.subheader("📌 Project Snapshot & Key Insights")
    left, middle, right = st.columns([1, 1, 1])

    with left:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header">
                    <span class="card-title">⚠️ The Challenge</span>
                </div>
                <div class="card-body">
                    Fraud cases represent under <b>0.2%</b> of total credit card volume.
                    Standard accuracy metrics are misleading because a naive model guessing 100% legitimate
                    achieves 99.8% accuracy while missing all fraud.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with middle:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header">
                    <span class="card-title">🛠️ Hybrid Strategy</span>
                </div>
                <div class="card-body">
                    We employ <b>SMOTE oversampling</b> paired with <b>XGBoost</b> and <b>LightGBM</b> for labeled patterns,
                    complemented by <b>Isolation Forest</b> and <b>Deep Autoencoders</b> for novel, unseen zero-day fraud tactics.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        best = best_model(results)
        if best is None:
            message = "Run <code>python train.py</code> to view live benchmark rankings."
        else:
            message = (
                f"<b>{best['model']}</b> leads the pipeline with F1 of <b>{best['f1']:.3f}</b>, "
                f"Recall of <b>{best['recall']:.3f}</b>, and PR-AUC of <b>{best['pr_auc']:.3f}</b>."
            )
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="card-header">
                    <span class="card-title">🎯 Executive Takeaway</span>
                </div>
                <div class="card-body">
                    {message}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.markdown(
        """
        <div class="risk-callout risk-low">
            💡 <b>Evaluation Focus:</b> Primary optimization targets are <b>F1-Score</b> and <b>PR-AUC (Precision-Recall Area Under Curve)</b>.
            These metrics hold the model strictly accountable for catching minority fraud events without flooding operations with false alarms.
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_eda() -> None:
    st.subheader("📊 Exploratory Data Analysis")
    st.markdown('<p style="color: var(--text-muted); margin-top: -0.4rem;">Figures auto-generated during cleaning and initial data exploration.</p>', unsafe_allow_html=True)

    figures = [
        ("eda_class_balance.png", "Class Imbalance (Logarithmic Scale)"),
        ("eda_amount_distribution.png", "Transaction Amount Density by Class"),
        ("eda_correlation.png", "Feature Correlation with Fraud Label"),
    ]
    paths = [(config.FIGURES / name, caption) for name, caption in figures if (config.FIGURES / name).exists()]

    if not paths:
        st.info("Run `python train.py` to generate EDA figures.")
        return

    top = st.columns(2)
    for index, (path, caption) in enumerate(paths[:2]):
        with top[index]:
            st.markdown(f'<div class="glass-card"><b>{caption}</b></div>', unsafe_allow_html=True)
            st.image(str(path), use_container_width=True)

    if len(paths) > 2:
        st.markdown("")
        st.markdown(f'<div class="glass-card"><b>{paths[2][1]}</b></div>', unsafe_allow_html=True)
        st.image(str(paths[2][0]), use_container_width=True)


def show_model_comparison(results: pd.DataFrame | None) -> None:
    st.subheader("📈 Model Performance Benchmark")
    if results is None or results.empty:
        st.info("Run training to populate the benchmark table.")
    else:
        best = best_model(results)
        left, right = st.columns([1.4, 1])
        with left:
            st.dataframe(style_results(results), use_container_width=True, hide_index=True, height=210)
        with right:
            if best is not None:
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <div class="card-header">
                            <span class="card-title">🏆 Top Performer</span>
                        </div>
                        <h3 style="color: var(--terracotta) !important; margin: 0;">{best['model']}</h3>
                        <p style="color: var(--text-muted); margin-top: 0.3rem;">
                            <b>F1:</b> {best['f1']:.4f} &nbsp;|&nbsp; <b>Recall:</b> {best['recall']:.4f}<br>
                            <b>Precision:</b> {best['precision']:.4f} &nbsp;|&nbsp; <b>PR-AUC:</b> {best['pr_auc']:.4f}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    curve_path = config.FIGURES / "roc_pr_curves.png"
    if curve_path.exists():
        st.markdown("")
        st.image(str(curve_path), caption="Comparative ROC & Precision-Recall Curves", use_container_width=True)

    matrices = [
        ("cm_xgboost.png", "XGBoost"),
        ("cm_lightgbm.png", "LightGBM"),
        ("cm_isolation_forest.png", "Isolation Forest"),
        ("cm_autoencoder.png", "Autoencoder"),
    ]
    available = [(config.FIGURES / filename, label) for filename, label in matrices if (config.FIGURES / filename).exists()]
    if available:
        st.markdown("")
        st.subheader("🧩 Confusion Matrices")
        cols = st.columns(min(3, len(available)))
        for index, (path, label) in enumerate(available):
            cols[index % 3].image(str(path), caption=f"Confusion Matrix: {label}", use_container_width=True)


def show_explainability() -> None:
    st.subheader("🔍 Model Explainability & Feature Impact")
    left, right = st.columns([1, 1.4])
    with left:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-header">
                    <span class="card-title">SHAP Feature Attribution</span>
                </div>
                <div class="card-body">
                    SHAP (SHapley Additive exPlanations) breaks down the exact directional impact
                    of key features driving model decisions.
                    <br><br>
                    PCA features such as <b>V14, V4, V12, V10, V17</b> show the strongest separation between legitimate transactions
                    and high-risk fraud anomalies.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        path = config.FIGURES / "shap_summary.png"
        if path.exists():
            st.image(str(path), caption="Global SHAP Summary (XGBoost Feature Importance)", use_container_width=True)
        else:
            st.info("Run `python train.py` to generate the SHAP summary chart.")


def show_single_prediction(artifacts: dict) -> None:
    features = artifacts["features"]
    scaler = artifacts["scaler"]

    st.subheader("⚡ Real-Time Transaction Scoring")

    available_models = {
        "XGBoost": "xgb",
        "LightGBM": "lgb",
        "Isolation Forest": "iforest",
        "Autoencoder": "autoencoder",
    }
    trained_models = {name: key for name, key in available_models.items() if artifacts.get(key) is not None}

    if not trained_models or features is None:
        st.info("Train models first to enable live prediction.")
        return

    selected_model_name = st.selectbox("Select Active Classification Model", list(trained_models.keys()))
    selected_model_key = trained_models[selected_model_name]

    values = {feature: 0.0 for feature in features}
    form_col, result_col = st.columns([1.1, 1])

    with form_col:
        st.markdown("##### 💳 Transaction Parameters")
        amount_col, time_col = st.columns(2)
        if "Amount" in features:
            values["Amount"] = amount_col.number_input("Amount ($ USD)", min_value=0.0, value=89.0, step=10.0)
        if "Time" in features:
            values["Time"] = time_col.number_input("Time (Seconds)", min_value=0.0, value=86000.0, step=1000.0)

        st.markdown("<p style='font-size:0.85rem; color:var(--text-muted); margin-bottom:4px;'>Key Anomaly Indicators (PCA Values)</p>", unsafe_allow_html=True)
        slider_features = [feature for feature in KEY_FEATURES if feature in features and feature not in {"Amount", "Time"}]
        cols = st.columns(2)
        for index, feature in enumerate(slider_features):
            values[feature] = cols[index % 2].slider(feature, -20.0, 20.0, 0.0, 0.1)

        predict_btn = st.button("Evaluate Risk Score", type="primary", use_container_width=True)

    with result_col:
        st.markdown("##### 🎯 Risk Assessment & Model Comparison")
        if predict_btn:
            row = model_ready_row(features, values, scaler)
            scores = predict_scores(selected_model_key, row, artifacts)
            if scores is not None:
                probability = float(scores[0])
                label, css_class, guidance = status_for_probability(probability)

                st.metric(f"Fraud Risk Probability ({selected_model_name})", f"{probability * 100:.2f}%")
                st.progress(min(max(probability, 0.0), 1.0))
                st.markdown(
                    f"""
                    <div class="risk-callout {css_class}">
                        <b>{label}</b><br>{guidance}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # --- MULTI-MODEL COMPARISON CHART ---
                st.markdown("<br><b>📊 Cross-Model Prediction Comparison</b>", unsafe_allow_html=True)
                all_model_scores = predict_all_models(row, artifacts)
                if all_model_scores:
                    fig = plot_single_comparison(all_model_scores)
                    st.pyplot(fig, clear_figure=True)
        else:
            st.markdown(
                """
                <div class="glass-card">
                    Adjust the transaction amount and feature sliders on the left, then click <b>Evaluate Risk Score</b>.
                    <br><br>
                    The dashboard will display the predicted risk probability for the selected model alongside a
                    <b>cross-model comparison chart</b> evaluating all trained architectures simultaneously.
                </div>
                """,
                unsafe_allow_html=True,
            )


def show_batch_prediction(artifacts: dict) -> None:
    features = artifacts["features"]
    scaler = artifacts["scaler"]

    st.divider()
    st.subheader("📦 Batch Transaction Processing & Risk Distribution")

    available_models = {
        "XGBoost": "xgb",
        "LightGBM": "lgb",
        "Isolation Forest": "iforest",
        "Autoencoder": "autoencoder",
    }
    trained_models = {name: key for name, key in available_models.items() if artifacts.get(key) is not None}

    if not trained_models or features is None:
        st.info("Train models first to enable batch scoring.")
        return

    b_col1, b_col2 = st.columns([1.2, 1])
    with b_col1:
        selected_model_name = st.selectbox("Batch Model Classifier", list(trained_models.keys()), key="batch_model_select")
        selected_model_key = trained_models[selected_model_name]
        uploaded = st.file_uploader("Upload CSV Transaction Data", type=["csv"])
        amount_time_are_raw = st.checkbox("Amount and Time columns are raw values (need scaling)", value=True)

    if uploaded is None:
        st.caption("CSV required columns: Time, V1 to V28, and Amount. Target column 'Class' is ignored if present.")
        return

    try:
        source = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return

    model_frame, error = prepare_batch_frame(source, features, scaler, amount_time_are_raw)
    if error:
        st.error(error)
        return

    probabilities = predict_scores(selected_model_key, model_frame, artifacts)
    if probabilities is None:
        st.error("Error generating predictions for the selected model.")
        return

    scored = source.copy()
    scored["fraud_probability"] = probabilities
    scored["risk_band"] = [
        status_for_probability(float(prob))[0].split(" (")[0] for prob in probabilities
    ]

    st.success(f"✅ Successfully evaluated {len(scored):,} transactions using {selected_model_name}.")

    b_left, b_right = st.columns([1.2, 1])
    with b_left:
        st.markdown("<b>Scored Transactions Preview</b>", unsafe_allow_html=True)
        st.dataframe(scored.head(50), use_container_width=True, hide_index=True, height=270)
        st.download_button(
            "⬇️ Download Scored CSV Report",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="fraud_scored_transactions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with b_right:
        fig_batch = plot_batch_comparison(scored)
        st.pyplot(fig_batch, clear_figure=True)


def main() -> None:
    inject_css()
    artifacts = load_artifacts()

    with st.sidebar:
        st.markdown('<div class="sidebar-header">🛡️ System Diagnostics</div>', unsafe_allow_html=True)

        st.markdown("<p style='font-size:0.8rem; color:var(--text-muted);'>Artifact Models Status:</p>", unsafe_allow_html=True)
        models_check = {
            "XGBoost": "xgb",
            "LightGBM": "lgb",
            "Isolation Forest": "iforest",
            "Autoencoder": "autoencoder",
        }
        for name, key in models_check.items():
            is_loaded = artifacts.get(key) is not None
            dot_class = "status-dot-active" if is_loaded else "status-dot-inactive"
            status_text = "READY" if is_loaded else "NOT FOUND"
            st.markdown(
                f"""
                <div class="status-pill">
                    <span>{name}</span>
                    <span style="display:flex; align-items:center; gap:6px;">
                        <span class="{dot_class}"></span>
                        <b style="color:{'#059669' if is_loaded else '#6f6259'};">{status_text}</b>
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Reload Model Artifacts", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

    show_hero(artifacts)

    tabs = st.tabs([
        "📌 Overview",
        "📊 EDA",
        "📈 Model Comparison",
        "🔍 Explainability",
        "⚡ Try It"
    ])
    with tabs[0]:
        show_overview(artifacts["results"])
    with tabs[1]:
        show_eda()
    with tabs[2]:
        show_model_comparison(artifacts["results"])
    with tabs[3]:
        show_explainability()
    with tabs[4]:
        show_single_prediction(artifacts)
        show_batch_prediction(artifacts)


if __name__ == "__main__":
    main()
