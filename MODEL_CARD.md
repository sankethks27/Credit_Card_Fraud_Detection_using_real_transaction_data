# Model card — historical fraud-classification benchmark

**Selected:** Balanced histogram gradient boosting, scikit-learn HistGradientBoostingClassifier, max_iter 80, max_leaf_nodes 15, min_samples_leaf 30, learning_rate 0.1, class_weight balanced, random_state 42, early_stopping False. Also save fitted prior baseline. Input fields V1–V28 and Amount only; preprocessing for other linear candidates fit on training only. Model name, schema, source checksum, artifact checksums, exact version and frozen threshold in models/model_metadata.json.

**Intended use:** offline educational study and saved-score replay. Not actual payment-blocking, live risk scoring, customer profiling, evasion testing, or production fraud decisions. No scoring web API, account identifiers or payment credentials provided.

**Data:** ULB/Worldline anonymized historical real transactions, September 2013; ODbL/DBCL. Original 284,807, 492 frauds; exact repeats removed, 283,726 retained and 473 frauds; chronological training 170,235, validation 56,745, later test 56,746. Time excluded as feature; no card identifiers or label timing available. Unknown currency and raw PCA fit timing.

**Validation selection:** AP 0.772837, just above weighted logistic 0.772670. Validation F2 threshold rule yields 51 alerts (43 fraud, 8 genuine); no independent validation of model selection and cutoff, but later test untouched. Score not calibrated risk. See model metadata for exact threshold.

**Test performance:** AP 0.792874 (95% conditional row-bootstrap interval [0.7119,0.8679]); ROC-AUC 0.980973 ([0.9658,0.9913]). At validation cutoff: accuracy .999436, precision .818182 ([.7226,.9084]), recall .729730 ([.6364,.8231]), F1 .771429 ([.6922,.8400]), F2 .745856. TN 56,660, FP 12, FN 20, TP 54. Default cutoff TP 60, FP 90, FN 14. Majority baseline AP .001304, accuracy .998696, no detections. Brier .001534 vs prior .001303. Row intervals may understate uncertainty because card dependence unknown.

**Requirements and checks:** pinned scikit-learn version, SHA-256 verified before load; only trust project-provided model. Saved replay uses benchmark test records only, not arbitrary transaction uploads.

**Risks:** rare positives, false positives and false negatives, uncertainty, data drift, unknown original features and pipeline/label availability, no external validation, no demographic information, no compliance or operational cost model. Class weighting changes score calibration. Use results only to learn and compare methods, not decide actual payment authorization.
