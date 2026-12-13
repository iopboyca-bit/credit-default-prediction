# UCI Default of Credit Card Clients

> **Minimal Git allowlist boundary:** this file records dataset provenance and observed local inspection results. The workbook-inspection helper scripts/inspect_workbook.py is intentionally excluded from the Git allowlist. The command below is for the full private local workspace only; it is not runnable from a clean minimal clone.

Retrieved November 27, 2026; UCI license listing rechecked December 3, 2026.

Dataset attribution: Yeh, I. C. (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository. DOI: [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). This project transformed, processed, and analyzed the original dataset; changes include feature selection, preprocessing, data partitioning, model fitting, calibration, and aggregate analysis. This project is not endorsed by UCI or the original dataset authors.

From the project root in PowerShell, these commands reproduce the original download and inspection on a fresh checkout:

```powershell
New-Item -ItemType Directory -Force data/raw
curl.exe -fL 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip' -o data/raw/uci-350.zip
Expand-Archive data/raw/uci-350.zip data/raw
.\.venv\Scripts\python.exe -m pip install xlrd==2.0.2
.\.venv\Scripts\python.exe scripts/inspect_workbook.py
```

Observed SHA-256 of the ZIP: 56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602.
Observed SHA-256 of the original XLS: 30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933.

The Data sheet uses two header rows. In pandas use header=1. Each of the 30,000 rows represents one client in Taiwan. The 25 columns comprise a unique ID, 23 predictors and one binary next-month default label. ID is reserved for tracking and splitting. The target is 1 for default and 0 otherwise. The workbook contains 6,636 positive and 23,364 negative labels, with zero empty data cells. Category codes still need review against the source definitions.

| Columns | Meaning at prediction time |
| --- | --- |
| LIMIT_BAL | Credit limit in New Taiwan dollars |
| SEX, EDUCATION, MARRIAGE, AGE | Demographic fields for later bias and model-design review |
| PAY_0, PAY_2 through PAY_6 | Monthly repayment-status codes, September through April 2005 |
| BILL_AMT1 through BILL_AMT6 | Monthly bill amounts in New Taiwan dollars, September through April |
| PAY_AMT1 through PAY_AMT6 | Monthly amounts paid in New Taiwan dollars, September through April |

Use information available through September to predict the following month's recorded default. All rows share one historical observation window, so a random client holdout evaluates generalization within that cohort. Before outcome-guided exploration, reserve and record the holdout. Its labels must stay out of model and threshold selection.
