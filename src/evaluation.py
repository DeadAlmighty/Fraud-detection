"""
evaluation.py
=============
STEP: EVALUATION & EXPLAINABILITY (this file does ONE job: judge the models).

We use metrics that make sense for imbalanced data:
  - F1-score (balance of precision and recall)
  - AUC-ROC (ranking quality)
  - Average precision / PR-AUC (great for rare positives)
Plain accuracy is deliberately NOT the headline, because always guessing
"not fraud" would score 99.8% and catch zero fraud.

It also builds:
  - a confusion matrix image per model
  - a combined ROC + PR curve image
  - a SHAP summary (why XGBoost flags fraud)
  - a results.csv comparing every model
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, precision_recall_curve,
                             average_precision_score)

from . import config

sns.set_style("whitegrid")


def score_from_labels(name, y_true, y_pred, y_score=None):
    """Compute the standard metrics for one model and return a dict row."""
    row = {
        "model": name,
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_score is not None:
        row["auc_roc"] = round(roc_auc_score(y_true, y_score), 4)
        row["pr_auc"] = round(average_precision_score(y_true, y_score), 4)
    else:
        row["auc_roc"] = None
        row["pr_auc"] = None
    print(f"[eval] {name}: {row}")
    return row


def confusion_png(name, y_true, y_pred):
    """Save a labelled confusion matrix image for one model."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Fraud"],
                yticklabels=["Normal", "Fraud"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    safe = name.lower().replace(" ", "_")
    out = config.FIGURES / f"cm_{safe}.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[eval] saved {out.name}")


def roc_pr_png(scored):
    """Combined ROC and Precision-Recall curves for models that give scores.

    scored: list of (name, y_true, y_score) tuples.
    """
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for name, y_true, y_score in scored:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, y_score):.3f})")
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ax[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_true, y_score):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--")
    ax[0].set_title("ROC Curve"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend()
    ax[1].set_title("Precision-Recall Curve"); ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision"); ax[1].legend()
    out = config.FIGURES / "roc_pr_curves.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[eval] saved {out.name}")


def shap_summary(model, X_sample):
    """Save a SHAP summary plot showing which features drive fraud predictions."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        shap.summary_plot(shap_values, X_sample, show=False)
        out = config.FIGURES / "shap_summary.png"
        plt.tight_layout(); plt.savefig(out, bbox_inches="tight"); plt.close()
        print(f"[eval] saved {out.name}")
    except Exception as e:
        print(f"[eval] SHAP skipped ({e})")


def save_results_table(rows):
    """Write the model comparison table to artifacts/results.csv."""
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_TABLE, index=False)
    print(f"[eval] saved comparison table -> {config.RESULTS_TABLE.name}")
    return df
