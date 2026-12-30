"""Create, execute and export the project notebook with genuine outputs."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from .prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 16 — Credit Card Fraud Detection
**Phase 21 | Advanced | Real transaction data, imbalanced classification and machine learning**

**Question:** Evaluate whether a classifier trained on earlier anonymized card transactions can identify fraud in later transactions.

Dataset: ULB Machine Learning Group and Worldline, Credit Card Fraud Detection, Kaggle v3; two days of European cardholder transactions from September 2013, 284,807 records and 492 fraud labels. V1–V28 are anonymized principal components. The original archive is included and verified against its published CSV checksum. This is a historical educational benchmark, not a live fraud system. It contains no card IDs, original feature meanings, label-availability timestamps or operational outcomes. See the data attribution and license details."""),
code("""from pathlib import Path
import sys
ROOT=Path.cwd()
if not (ROOT/'src').exists(): ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
from IPython.display import display, Image
from src.prepare import prepare, REPORTS, FEATURES, config
from src.model import train
from src.visualize import main as make_charts
from src.predict import replay_test,load_saved
def table(name): display(pd.read_csv(REPORTS/name))
def chart(name): display(Image(filename=str(REPORTS/'figures'/name)))
cfg=config()
clean,quality=prepare()
display(pd.Series(quality).to_frame('value'))
table('column_audit.csv')"""),
md("""## 1. Data integrity and class imbalance
The unaltered Kaggle ZIP and original CSV checksum are verified. All numeric inputs are finite; no missing values. Remove 1,081 exact repeated rows, preserving source-row traceability. Identical values are not proof of duplicate transaction identities. Cleaned dataset: 283,726 rows, 473 frauds and 283,253 genuine. Keep original archive, full cleaned compressed CSV, and row audit. Absolute elapsed Time is reserved for chronological split and aggregate audit, not a predictor. Amount and 28 PCA inputs are allowed."""),
code("""table('class_balance.csv')
print('Predictor count:',len(FEATURES))
print('Raw fraud prevalence:',quality['source_fraud_rate'])
print('Cleaned prevalence:',quality['clean_fraud_rate'])
print('Retained source rows:',len(clean))"""),
md("""## 2. Chronological train, validation and later test
Use the 60th and 80th elapsed-time quantiles of deduplicated rows as boundaries. Equal times stay in one split. The splits have their original class proportions, not artificially equal class counts. Split times are relative, not calendar timestamps. No card IDs are available, so we cannot guarantee card-independent partitions or delayed-label realism."""),
code("""table('split_summary.csv')
assert clean[clean.split=='train'].Time.max()<clean[clean.split=='validation'].Time.min()
assert clean[clean.split=='validation'].Time.max()<clean[clean.split=='test'].Time.min()
print('Chronological boundaries verified.')"""),
md("""## 3. Exploratory data analysis on training data
Explore amount and anonymized component summaries only on training data; training correlation is descriptive. Source class prevalence and temporal counts are audited. Correlations are not causal, and original transaction characteristics are not recoverable from the anonymized component names."""),
code("""t=pd.read_csv(REPORTS/'training_descriptive_statistics.csv')
display(t[t.feature=='Amount'])
display(t.groupby('class').size().rename('summarized_features'))
print('Complete feature summary and correlation matrix saved in reports/.')"""),
md("""## 4. Imbalanced machine learning
Compare eight fixed, predefined candidates: prior baseline, logistic regression, class-weighted logistic regression, undersampled logistic regression, undersampled random forest, undersampled extra trees, histogram gradient boosting, and class-weighted histogram gradient boosting. The majority undersample is training only (20 genuine per fraud, all training frauds preserved); validation and test not resampled. Logistic preprocessing is fit only on its training input. All parameters are defined before validation, no test selection. Choose model with highest validation average precision. Same validation set chooses F2 cutoff (recall-weighted); this is not an independent final evaluation."""),
code("""summary=train(clean)
make_charts()
table('training_resampling.csv')
comparison=pd.read_csv(REPORTS/'validation_model_comparison.csv')
display(comparison[['model','imbalance_method','training_rows','average_precision','roc_auc','selected']])
for f in ['01_source_and_cleaning.png','02_chronological_split.png','03_split_class_balance.png','04_training_resampling.png','05_validation_model_comparison.png']: chart(f)"""),
md("""## 5. Validation threshold
Maximize F2 on validation to emphasize recall relative to precision; ties favor the larger threshold. Do not infer a cost optimum: false alert costs, chargeback costs, approval effects and decision constraints are not observed. Model scores are not calibrated probabilities, especially for class-weighted or resampled models."""),
code("""table('validation_cutoff_metrics.csv')
sweep=pd.read_csv(REPORTS/'validation_threshold_sweep.csv')
display(sweep[sweep.chosen])
chart('06_validation_threshold.png')
print('Frozen cutoff:',summary['threshold'])"""),
md("""## 6. Untouched later test evaluation
Evaluate the selected classifier and the prior majority baseline. Report both default and validation-selected cutoffs. Average precision (AP, not trapezoidal PR area) is the primary ranking metric; AP baseline is positive prevalence. ROC-AUC, precision, recall, F1/F2, balanced accuracy, confusion counts, Brier and log loss supplement AP. A high accuracy alone is misleading for a fraud rate near 0.13%."""),
code("""table('test_metrics.csv')
for f in ['07_test_confusion_matrices.png','08_test_pr_roc.png','09_test_metric_tradeoffs.png']: chart(f)"""),
md("""## 7. Uncertainty, calibration and workload
300 fixed-model row bootstrap replicates describe conditional sampling uncertainty. Rows may be dependent (unknown cards and fraud campaigns); these intervals ignore model selection and training variability. Calibration bins are illustrative. Amount totals in source units describe alerted or missed transactions, not proven losses avoided; source currency is not established and fraud amount is not necessarily financial loss."""),
code("""table('test_bootstrap_intervals.csv')
table('test_calibration.csv')
table('test_alert_workload.csv')
chart('10_test_uncertainty.png')
chart('11_calibration_and_workload.png')"""),
md("""## 8. Saved pipeline verification
Load only project-provided models after verifying the version and checksum. Replay on the held-out feature table; compare scores to saved output. No real payment-scoring interface, payment blocking, or customer-level recommendations are provided."""),
code("""print('Replay verified rows:',replay_test(clean))
m,meta=load_saved()
print('Selected model:',meta['selected_model'])
print('Feature allowlist exact:',list(m.feature_names_in_)==FEATURES)
print('SHA-256:',meta['model_sha256'])"""),
md("""## 9. Findings and portfolio summary
The selected balanced histogram gradient boosting model substantially improves ranking over a constant prior baseline on the later portion of the same historical dataset. Its validation AP differs very slightly from balanced logistic regression and the selection is not evidence of a statistically reliable advantage. At the validation-selected cutoff, 54 of 74 frauds are detected and 12 genuine transactions are flagged; default cutoff catches 60 with 90 false alerts. Even this strong retrospective performance does not establish production readiness: unknown label delays, card dependence, PCA preprocessing provenance, distribution drift and the short observation window require prospective validation. The Brier score is slightly worse than the prior baseline, indicating probability quality is not established."""),
code("""chart('12_credit_card_fraud_overview.png')
r=pd.read_csv(REPORTS/'test_metrics.csv').iloc[0]
assert quality['source_shape']==[284807,31]
assert (quality['clean_rows'],quality['clean_frauds'])==(283726,473)
assert list(m.feature_names_in_)==FEATURES
assert (r.tn,r.fp,r.fn,r.tp)==(56660,12,20,54)
assert replay_test(clean)==56746
print('Notebook reconciliation checks: PASS')"""),
md("""## Supporting material
README, data dictionary, methodology, model card, learning guide, original and cleaned data, saved models, report tables, diagnostic images and tests are bundled. For real deployment research, collect appropriate independent prospective data, verify label latency and feature availability, validate at the card or account level under authorized conditions, assess cost and calibration, and obtain operational governance review. Do not use this historical study to block transactions.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','file_extension':'.py','mimetype':'text/x-python'}})
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Credit_Card_Fraud_Detection.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Credit_Card_Fraud_Detection"}})
        (ROOT/"reports/Credit_Card_Fraud_Detection.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
