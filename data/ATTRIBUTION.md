# Data source, provenance and license

**Source:** Worldline and Machine Learning Group, Université Libre de Bruxelles (ULB), *Credit Card Fraud Detection*, Kaggle dataset `mlg-ulb/creditcardfraud` version 3 (API metadata last updated 2018-03-23): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The authors describe real European credit-card transactions occurring during two days in September 2013. 284,807 transaction records, 492 fraud labels (0.172%). Features V1–V28 are anonymized principal components; Time, Amount and Class are described by the source. Original feature identities, card IDs, currency and more context are not supplied. Kaggle API metadata is bundled unedited.

**Download:** https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud
**Metadata:** https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud

- Archive `original/creditcardfraud.zip`: 69,155,672 bytes, SHA-256 `a0360ce715992212e9ac72d8ccdca97f4be87dc1fdf2bed011358f7ab409a28a`.
- Single member `creditcard.csv`: 150,828,752 bytes, SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`, MD5 `e90efcb83d69faf99fcab8b0255024de`. This matches the publicly reported checksum of the same CSV in Zenodo record https://doi.org/10.5281/zenodo.7395559. We use the original source archive, not the mirror's license.
- The source metadata license is “Database: Open Database, Contents: Database Contents”. The Credit Card Fraud Detection database and adaptations are made available under the Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1.0/. Any rights in individual contents are licensed under the Database Contents License 1.0: https://opendatacommons.org/licenses/dbcl/1.0/. Preserve attribution, notices and applicable share-alike obligations. This educational package imposes no claim of ownership of the source or author endorsement.

**Changes:** Remove 1,081 exact repeated rows (19 labeled fraud), keep first original row, no fabricated data or feature values. Full cleaned compressed CSV preserves the original decimal text and adds source_row_number (source position, not card/customer identifier), split (chronological). Source time remains for splitting/audit only. The row audit documents every removed row. Training-only undersampling and class weighting are experimental training procedures; no validation/test resampling. No synthetic source or cleaned records. Derived database files made available under same ODbL/DBCL terms.

Recommended use: offline educational reproducibility only. Not a live scoring or payment authorization system.
