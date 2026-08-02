# Credit Card Fraud Detection

An internship-ready fraud detection project for highly imbalanced credit card
transaction data. It combines supervised classification, anomaly detection,
clear evaluation metrics, explainability, and a Streamlit dashboard for live
transaction scoring.

## What This Project Shows

| Requirement | Implementation |
| --- | --- |
| Fraud classification | XGBoost trained on SMOTE-balanced data |
| Anomaly detection | Isolation Forest and Autoencoder baselines |
| Class imbalance handling | SMOTE is applied only to the training split |
| Proper evaluation | Precision, recall, F1, AUC-ROC, and PR-AUC |
| Explainability | SHAP summary plot for the XGBoost model |
| Presentation dashboard | Warm, compact Streamlit app with model comparison and scoring |

## Project Structure

```text
fraud-detection/
|-- app.py                         # Streamlit dashboard
|-- train.py                       # End-to-end training pipeline
|-- requirements.txt               # Python dependencies
|-- creditcard.csv                 # Dataset, kept out of git
|-- artifacts/                     # Trained models and result tables
|-- figures/                       # Generated EDA, metrics, and SHAP plots
|-- notebooks/
|   |-- 01_exploratory_data_analysis.ipynb
|   |-- 02_cleaning_and_preprocessing.ipynb
|   |-- 03_modeling.ipynb
|   `-- 04_evaluation.ipynb
`-- src/
    |-- config.py                  # Shared paths and settings
    |-- data_cleaning.py           # Loading, cleaning, scaling, splitting
    |-- eda.py                     # EDA plots
    |-- models_classification.py   # SMOTE, XGBoost, optional LightGBM
    |-- models_anomaly.py          # Isolation Forest and Autoencoder
    `-- evaluation.py              # Metrics, curves, SHAP, result table
```

## Dataset

Use the Kaggle dataset:
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Place `creditcard.csv` in the project root. The dataset has 284,807
transactions, and only about 0.17% are fraud, which makes accuracy a poor
headline metric.

Primary citation:
Dal Pozzolo, A., Caelen, O., Johnson, R.A., Bontempi, G. (2015).
*Calibrating Probability with Undersampling for Unbalanced Classification.*
IEEE Symposium Series on Computational Intelligence.

## How To Run

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

For a faster smoke test:

```bash
python train.py --quick
```

`train.py` creates:

```text
artifacts/
|-- xgboost_model.joblib
|-- isolation_forest.joblib
|-- autoencoder.joblib
|-- autoencoder_threshold.joblib
|-- scaler.joblib
|-- feature_names.joblib
`-- results.csv

figures/
|-- eda_class_balance.png
|-- eda_amount_distribution.png
|-- eda_correlation.png
|-- roc_pr_curves.png
|-- shap_summary.png
`-- cm_*.png
```

## Dashboard Flow For Presentation

1. Start with **Overview** to explain why fraud detection is an imbalanced
   learning problem.
2. Use **EDA** to show that fraud is rare and the amount distribution differs.
3. Use **Model comparison** to explain why F1 and PR-AUC are more useful than
   accuracy.
4. Use **Explainability** to show that SHAP makes the XGBoost model auditable.
5. Use **Try it** to score a transaction or upload a CSV for batch scoring.

## Model Notes

XGBoost is the main supervised model and usually performs best on this dataset.
Isolation Forest and Autoencoder are included to show anomaly detection methods
that can still be useful when labeled fraud examples are limited.

LightGBM is optional because its compiled Windows package can be unreliable on
some machines. The training pipeline skips it gracefully when it is unavailable.
To try it, uncomment the LightGBM line in `requirements.txt`.

## Methods And Citations

- SMOTE: Chawla et al. (2002), *SMOTE: Synthetic Minority Over-sampling
  Technique*, JAIR 16:321-357.
- Isolation Forest: Liu, Ting, Zhou (2008), *Isolation Forest*, IEEE ICDM.
- XGBoost: Chen and Guestrin (2016), *XGBoost: A Scalable Tree Boosting
  System*, KDD.
- SHAP: Lundberg and Lee (2017), *A Unified Approach to Interpreting Model
  Predictions*, NeurIPS.

## Tech Stack

Python, pandas, scikit-learn, imbalanced-learn, XGBoost, SHAP, matplotlib,
seaborn, joblib, and Streamlit.
