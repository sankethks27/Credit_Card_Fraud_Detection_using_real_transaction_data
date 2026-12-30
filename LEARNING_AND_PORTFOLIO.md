# Portfolio learning guide

## Skills demonstrated
Data provenance and integrity; numeric data auditing and exact-repeat handling; chronological split; train-only EDA; extreme class imbalance; class weights and random undersampling; logistic regression, forests, boosting and prior baseline; validation AP selection and F2 threshold; precision–recall, ROC, confusion matrix; bootstrap intervals, calibration and alert burden; reproducible model files, documentation and automated tests.

## Interview questions
1. Why use AP instead of accuracy? Genuine transactions dominate; a majority predictor can exceed 99.8% accuracy and miss every fraud.
2. Why chronological holdout? Reduce mixing later and earlier records; still not proof of future performance without time/ID/label provenance.
3. How is leakage prevented? Exclude Class, elapsed Time and row/split fields from inputs; process weighting and sampling only within training; choose model/cutoff only from validation; test once choices fixed.
4. Why not resample test? Changing natural prevalence changes precision/AP and alert burden.
5. Class weights vs undersampling? Weights retain all rows; undersampling discards many genuine observations and may reduce information, but makes rare-positive fitting tractable. Neither automatically calibrates scores.
6. Why separate ranking and thresholds? AP/AUC measure score ranking while precision/recall change with cutoff. F2 makes a recall-weighted educational tradeoff, not business cost.
7. Why not claim high accuracy proves deployment? Strong benchmark ranking, but historic sample, uncertainty, missed frauds, false alerts and unvalidated calibration.
8. How would you extend responsibly? Independent future data, verified feature and label timing, card-group validation, monitored cost and calibration, governance and security review.

Suggested resume bullet: Built a reproducible imbalanced fraud-classification benchmark using 284,807 real anonymized transactions, comparing eight candidate models with chronological holdout, training-only resampling/class weights, AP-based validation selection and test AP 0.793, precision 81.8%, recall 73.0%; documented uncertainty and deployment limitations.

Honor ODbL/DBCL attribution and share-alike obligations for data redistribution. Do not imply a current bank deployment or financial savings.
