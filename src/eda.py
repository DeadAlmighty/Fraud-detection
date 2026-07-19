"""
eda.py
======
STEP: EXPLORATORY DATA ANALYSIS (this file does ONE job: LOOK at the data).

EDA means "get to know the data before modelling". We make and save plots so
they can be shown in the report and on the dashboard. No models here.

Run:  python -m src.eda
"""

import matplotlib
matplotlib.use("Agg")  # save figures to files without needing a screen
import matplotlib.pyplot as plt
import seaborn as sns

from . import config
from .data_cleaning import load_raw, clean

sns.set_style("whitegrid")


def plot_class_balance(df):
    """Bar chart of normal vs fraud (log scale, because fraud is tiny)."""
    plt.figure(figsize=(5, 4))
    counts = df["Class"].value_counts().rename({0: "Normal", 1: "Fraud"})
    sns.barplot(x=counts.index, y=counts.values)
    plt.yscale("log")
    plt.title("Class balance (log scale)")
    plt.ylabel("Number of transactions")
    out = config.FIGURES / "eda_class_balance.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[eda] saved {out.name}")


def plot_amount_distribution(df):
    """Compare transaction amounts for normal vs fraud."""
    plt.figure(figsize=(6, 4))
    sns.histplot(df[df.Class == 0]["Amount"], bins=50, color="green",
                 label="Normal", stat="density")
    sns.histplot(df[df.Class == 1]["Amount"], bins=50, color="red",
                 label="Fraud", stat="density")
    plt.xlim(0, 500); plt.legend(); plt.title("Amount distribution")
    out = config.FIGURES / "eda_amount_distribution.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[eda] saved {out.name}")


def plot_correlation(df):
    """How strongly each feature relates to the fraud label."""
    corr = df.corr()["Class"].drop("Class").sort_values()
    plt.figure(figsize=(6, 8))
    sns.barplot(x=corr.values, y=corr.index)
    plt.title("Feature correlation with fraud")
    out = config.FIGURES / "eda_correlation.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[eda] saved {out.name}")


def run():
    df = clean(load_raw())
    fraud_pct = 100 * df["Class"].mean()
    print(f"[eda] rows={len(df)}  fraud={fraud_pct:.3f}%")
    plot_class_balance(df)
    plot_amount_distribution(df)
    plot_correlation(df)
    print("[eda] done - see the figures/ folder")


if __name__ == "__main__":
    run()
