# Fraud Detection System

Detect fraudulent credit card transactions in highly imbalanced financial data,
using both **supervised classification** and **unsupervised anomaly detection**,
with explainability and an interactive dashboard.



## What this project does (against the brief)

| Guideline | How it's covered |
|-----------|------------------|
| Anomaly detection **or** classification (Isolation Forest, Autoencoders) | Both: XGBoost (classification) **and** Isolation Forest + Autoencoder (anomaly) |
| Handle class imbalance (SMOTE) | SMOTE on the training set; anomaly models trained on the natural distribution |
| Metrics: F1-score, AUC-ROC | F1, AUC-ROC **and** PR-AUC, precision, recall for every model |
| Explainability | SHAP summary showing which features push a prediction toward fraud |

## Project structure — one file per job

```
fraud-detection/
├── src/
│   ├── config.py                  # all paths + settings in one place
│   ├── data_cleaning.py           # STEP 1: load, clean, scale, split
│   ├── eda.py                     # STEP 2: exploratory plots
│   ├── models_classification.py   # STEP 3: SMOTE + XGBoost (+ optional LightGBM)
│   ├── models_anomaly.py          # STEP 4: Isolation Forest + Autoencoder
│   └── evaluation.py              # STEP 5: metrics, curves, SHAP, results table
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb    # the EDA story, cell by cell
│   ├── 02_cleaning_and_preprocessing.ipynb   # cleaning, scaling, the split
│   ├── 03_modeling.ipynb                     # SMOTE + training the models
│   └── 04_evaluation.ipynb                   # scoring, curves, SHAP, comparison
├── train.py                       # runs the whole pipeline end-to-end
├── app.py                         # Streamlit dashboard (5 tabs)
├── requirements.txt
├── docs/images/                   # screenshots used in this README
├── creditcard.csv                 # dataset — you download this (git-ignored)
├── artifacts/                     # trained models + results.csv (git-ignored)
└── figures/                       # generated plots: confusion, ROC, SHAP (git-ignored)
```

Each `src/` file has a single responsibility, so you can read one part without
wading through everything. `train.py` wires them together.

## The `artifacts/` and `figures/` folders

`train.py` writes its output into two folders:

```
artifacts/
├── xgboost_model.joblib          # trained XGBoost classifier
├── isolation_forest.joblib       # trained Isolation Forest
├── autoencoder.joblib            # trained autoencoder (scikit-learn MLP)
├── autoencoder_threshold.joblib  # error threshold that flags fraud
├── scaler.joblib                 # the fitted Amount/Time scaler
├── feature_names.joblib          # column order the models expect
└── results.csv                   # the model comparison table
```

**Why they look empty on a fresh copy:** `artifacts/`, `figures/`, and
`creditcard.csv` are listed in `.gitignore`, because trained models and the dataset
shouldn't live in git. So a fresh clone/download starts with these empty — that's
expected. **Run `python train.py` and they fill up automatically.** The dashboard
reads from them, so train before launching the app.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(ULB) — ~150 MB, 284,807 transactions, 0.17% fraud. Download `creditcard.csv`
into this folder (git-ignored).

**Primary citation (for a paper):** Dal Pozzolo, A., Caelen, O., Johnson, R.A.,
Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced
Classification.* IEEE Symposium Series on Computational Intelligence.

## How to run

```bash
pip install -r requirements.txt
# put creditcard.csv in this folder

python train.py          # cleans data, trains the models, saves plots + table
#   python train.py --quick   # faster run for a quick test

# launch the dashboard (use the second form if "streamlit" isn't on your PATH):
streamlit run app.py
python -m streamlit run app.py
```

Running `train.py` fills `artifacts/` (models) and `figures/` (plots), which the
dashboard then displays.

## Models — what runs, and two honest notes

- **XGBoost** — the strongest model here (AUC-ROC ≈ 0.97). Trained on SMOTE-balanced data.
- **Isolation Forest** — unsupervised anomaly detector, trained on the natural distribution.
- **Autoencoder** — unsupervised; learns to reconstruct "normal" transactions and
  flags the ones it rebuilds badly. Implemented with scikit-learn's `MLPRegressor`
  (a neural net) rather than TensorFlow, so it needs no heavy GPU libraries and
  installs cleanly on any machine.
- **LightGBM** — included as an optional second classifier. Its compiled Windows
  binary crashes on some CPUs; if that happens the pipeline **skips it and keeps
  going** rather than failing, so you still get a full comparison. Uncomment it in
  `requirements.txt` to try it.

## Metrics — why not accuracy?

Fraud is <0.2% of rows, so a model that always says "not fraud" scores 99.8%
accuracy and catches nothing. This project leads with **F1**, **AUC-ROC** and
**PR-AUC**, which reflect real detection performance on rare events.

## Methods & citations

- **SMOTE:** Chawla et al. (2002), *SMOTE: Synthetic Minority Over-sampling
  Technique*, JAIR 16:321-357.
- **Isolation Forest:** Liu, Ting, Zhou (2008), *Isolation Forest*, IEEE ICDM.
- **XGBoost:** Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*, KDD.
- **SHAP:** Lundberg & Lee (2017), *A Unified Approach to Interpreting Model
  Predictions*, NeurIPS.

## Tech stack

Python, pandas, scikit-learn, imbalanced-learn, XGBoost, SHAP, Streamlit.
(Autoencoder uses scikit-learn's MLPRegressor; LightGBM optional.)