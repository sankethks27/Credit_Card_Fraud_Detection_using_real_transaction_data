# Phase 21 · Project 16 — Credit Card Fraud Detection

## Project Results

### Customer Segmentation Dashboard

![credit card fraud detection](reports/figures/12_credit_card_fraud_overview.png)

End-to-end advanced data science portfolio project. Use **real anonymized ULB/Worldline credit card transactions** with Python, Pandas, classification and imbalanced machine learning. Historical educational experiment only.

## Quick start — Windows PowerShell
1. Extract the complete project ZIP; open PowerShell in the folder containing run_project.py. Install 64-bit Python 3.12 if needed. The source and cleaned data are included as compressed files; no external download or Kaggle login is required. Allow at least 1 GB disk space and several GB memory.
2. Run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Open `notebooks/Credit_Card_Fraud_Detection.ipynb`. Read saved executed output, or Kernel → Restart Kernel and Run All Cells. Direct use of virtual-environment Python avoids “jupyter is not recognized.” Open the HTML report in a browser without Python.

Rebuild the entire pipeline and full cleaned feature table:
```powershell
.\.venv\Scripts\python.exe run_project.py --materialize
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.predict
```
Without --materialize, the pipeline rebuilds all analysis artifacts and compact processed manifests, leaving the already included full cleaned CSV untouched. To rebuild the executed notebook and HTML:
```powershell
.\.venv\Scripts\python.exe -m src.build_notebook --execute
```
If socket creation is restricted, add --in-process to the final command. Linux/macOS: create environment with python3.12 -m venv .venv and replace the Python path with ./.venv/bin/python. Install requirements with network access; all data and models are offline.

## Data files
- `data/original/creditcardfraud.zip`: untouched original Kaggle v3 archive, single member creditcard.csv (150.8 MB, 284,807 records with 492 frauds). No need to extract for Python; pandas.read_csv(path, compression="zip"). Exact ZIP/CSV checksums in manifest.
- `data/processed/creditcard_clean.csv.gz`: full compressed cleaned feature table, 283,726 rows and 473 frauds, plus one-based source row and split. Read using pandas.read_csv(path) or compression="gzip". Preserves original decimal strings. Decompress with 7-Zip if a plain CSV is desired.
- `cleaned_transaction_index.csv.gz` and `original_row_audit.csv.gz`: compact traceability of retained and removed rows.
- `data/ATTRIBUTION.md`: source license ODbL/DBCL, attribution, source links and adaptation details.
- No customer/card ID, original principal component meanings, verified currency or absolute transaction dates. Data covers only two historical days.

## Experiment
Exact duplicate records removed; chronological quantile cutoffs 120393 and 145234 seconds; time ties remain together. Train 170235 (342 fraud), validation 56745 (57), test 56746 (74). Time and row reference excluded from predictors. Use all 28 anonymized components and Amount. Compare 8 predefined models/baselines, including class weighting and training-only undersampling 20:1. Select using validation average precision and choose F2 threshold using same validation. Test left untouched until fixed. Report threshold and default, prior baseline, ranking and error metrics, conditional row bootstrap, calibration and alert workload.

| Test metric | Validation cutoff | Default cutoff | Prior baseline |
|---|---:|---:|---:|
| AP | 0.7929 | 0.7929 | 0.0013 |
| ROC-AUC | 0.9810 | 0.9810 | 0.5000 |
| Accuracy | 99.9436% | 99.8167% | 99.8696% |
| Precision | 81.82% | 40.00% | 0% |
| Recall | 72.97% | 81.08% | 0% |
| F1 | 0.7714 | 0.5357 | 0 |
| F2 | 0.7459 | 0.6726 | 0 |
| Fraud alerts | 54 | 60 | 0 |
| Genuine alerts | 12 | 90 | 0 |
| Missed frauds | 20 | 14 | 74 |

Balanced histogram gradient boosting selected (validation AP .772837; balanced logistic .772670). Differences are tiny, no statistical proof of superiority. Test AP .792874 and AUC .980973; Brier .001534 slightly worse than prior .001303. Scores not calibrated probabilities. No financial recommendation, live card-scoring tool or production approval.

## Files and directories
- notebooks/: executed notebook, true outputs; reports/: HTML export, all audit/analysis/validation/test tables, bootstrap draws, model summaries, findings/test log.
- reports/figures/: 12 PNG visuals, including results overview.
- src/: data validation and split, model training and evaluation, charts, verified saved-score replay, notebook builder.
- models/: selected fitted classifier, majority baseline, checksum/version/input metadata. Never load untrusted joblib files.
- tests/: automated source, data, split, model, metric and notebook checks.
- data dictionary, methodology, model card and portfolio learning guide; requirements and configuration; file integrity manifest SHA-256.

Historical dataset is not representative of current fraud patterns. Labels and PCA creation timing are unknown. No card independence, true online latency, representative external evaluation, verified loss costs or decision governance. Keep original data attribution and share-alike obligations. Do not use to authorize or block actual payments.


## Public Fraud Analytics Dashboard

🚀 Launch the public metrics dashboard:

https://sanketh-credit-card-fraud-detection.streamlit.app/

### Dashboard Features

- Historical model performance
- Precision, Recall, F1 and ROC-AUC
- Confusion matrix visualization
- Validation vs independent test comparison
- Model card and limitations
- Aggregate metrics CSV download

### Deployment Architecture

This is a metrics-only public application.

No trained model, original transaction dataset,
or transaction prediction functionality is hosted.

Built with Python and Streamlit.
