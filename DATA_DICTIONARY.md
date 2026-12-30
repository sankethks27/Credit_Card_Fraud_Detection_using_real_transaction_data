# Data dictionary

Original source: ULB/Worldline Credit Card Fraud Detection; 31 numeric columns.

| Field | Type / meaning | Use |
|---|---|---|
| Time | Numeric elapsed seconds from first source transaction | Chronological split, aggregate audit only |
| V1–V28 | Numeric, anonymized principal component values | Predictor fields; no claimed original meanings |
| Amount | Numeric transaction amount as supplied; currency not established | Predictor |
| Class | Integer 1 = labeled fraud, 0 = labeled genuine | Binary target only |

Every V1 through V28 is a separate input column. Refer to the Kaggle source for the confidentiality explanation. No card/customer ID, merchant name, geographical metadata, raw timestamp, fraud kind or decision reason provided. Source has no missing values.

## Added processed fields
- **source_row_number**: one-based position in original CSV, not a transaction identity; excluded from model.
- **split**: train, validation or test based on elapsed-time boundary; excluded from model.
- **hour**: integer elapsed hour, generated in memory for descriptive aggregation, not a model feature; not stored in full clean CSV.
- **retained, duplicate_removed**: boolean traceability fields in original_row_audit.csv.gz.
- **actual, selected_score, selected_cutoff_class, default_cutoff_class, baseline_score**: scored anonymous test record order; model score not calibrated probability.

No synthetic source records, no missing-value replacement needed. Exact duplicate across all 31 original fields removed, first original row retained. Exact repeats need not be the same transaction, so removal is an analytical choice and is recorded. No conflicting labels among identical retained predictor-plus-Time rows in the cleaned source.
