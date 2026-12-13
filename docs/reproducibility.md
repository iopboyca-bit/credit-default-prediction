# Reproducibility Guide
> **Minimal Git allowlist boundary:** this guide records procedures for the full private local workspace. Most data, split, training, calibration, subgroup, Stage 10 and Stage 11 scripts and artifacts are intentionally excluded from the minimal Git allowlist. Do not interpret the full-workspace commands below as runnable from a clean clone. The static dashboard HTML is a checked-in snapshot; rebuilding it requires local-only aggregate inputs.

## Checks available from a clean minimal checkout

From the repository root, create the project environment and install the pinned dependencies:

    py -3.15 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m pip check
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe -m py_compile scripts/artifact_guard.py dashboard/build_dashboard.py

Tests that need excluded implementation scripts are explicitly skipped in a clean checkout and run only when the full local workspace is present. The Stage 10 evaluator and recovery runner are not imported, compiled, or executed by the minimal CI workflow.


## 1. Scope and integrity rules

This guide describes the project environment, data preparation, training-only validation, Stage 11 explainability and local dashboard.

**The Stage 10 final holdout has already been evaluated once. Do not run --evaluate-holdout, delete or reset a lock, or use holdout predictions for further analysis.** The saved Stage 10 report and aggregate metrics are the final holdout evidence.

The original access lock records the first failed attempt (HOLDOUT_ACCESS_STARTED). A separate authorized-recovery lock records COMPLETED_ONE_TIME_HOLDOUT_EVALUATION, 6,000 rows scored and the matching metrics/report hashes. Both are historical integrity records and must remain unchanged. The freeze manifest records the model's pre-holdout frozen state; it is not itself the completion record.

## 2. Verified environment

The local project was inspected on Windows 10 Pro, 64-bit, CPU-only, with 8 GB RAM.

| Component | Verified version |
|---|---|
| Python | 3.15.0 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| xlrd | 2.0.2 |
| SHAP | Not installed |
| Streamlit | Not installed |

Use the project-local environment. Do not install packages system-wide. The pinned dependency list is requirements.txt.

## 3. Environment setup

From PowerShell in the repository root:

    py -3.15 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

If the virtual environment already exists, activate it or use the explicit interpreter path above. Confirm versions with:

    .\.venv\Scripts\python.exe -c "import sklearn, pandas, numpy, scipy, matplotlib, joblib; print(sklearn.__version__, pandas.__version__, numpy.__version__, scipy.__version__, matplotlib.__version__, joblib.__version__)"

## 4. Dataset acquisition and split reconstruction

Source: UCI Default of Credit Card Clients, DOI 10.24432/C55S3H, CC BY 4.0. The original workbook is not committed to Git.

Use the following acquisition and split commands only in a fresh reproduction workspace. Workbook inspection was a historical pre-split check on the full dataset.

    New-Item -ItemType Directory -Force data/raw
    curl.exe -fL 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip' -o data/raw/uci-350.zip
    Expand-Archive data/raw/uci-350.zip data/raw
    .\.venv\Scripts\python.exe scripts/reserve_holdout.py
    .\.venv\Scripts\python.exe scripts/audit_splits.py
    .\.venv\Scripts\python.exe scripts/verify_preprocessing.py

reserve_holdout.py reconstructs the stratified 80/20 customer split using random_state=42. It writes the 24,000-customer training CSV and the ID/partition manifest; it does not write holdout customer rows to the training CSV. Existing split files are checked against the deterministic output and are not silently overwritten.

audit_splits.py creates or verifies the saved five-fold grouped training manifest. Identical 19-predictor profiles remain in one fold. The expected hashes are documented in the existing validation and freeze files. If a hash or split check fails, stop and investigate; do not regenerate or replace frozen files to force a pass.

## 4A. Synthetic-only automated tests and output safeguards

Run the test suite before reproduction work:

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

The tests use synthetic inputs, fake workbook objects and temporary directories. They do not read the workbook, customer records, training split, holdout rows or customer-level predictions, and they do not fit a model. The GitHub Actions workflow at `.github/workflows/tests.yml` runs this suite, checks dependency consistency and compiles the Python sources.

Stage 6, Stage 7, Stage 11 and dashboard generators refuse to replace existing outputs unless --overwrite is explicitly supplied. Stage 8 and Stage 9 report files are immutable because their hashes are part of the Stage 10 freeze evidence; the scripts reject attempts to replace those reports even when --overwrite is passed. Their other generated outputs require explicit --overwrite for intentional regeneration. Never overwrite frozen evidence, model files, splits, locks or evaluation artifacts.
## 5. Training-only experiment sequence

Stage 6 and Stage 7 may be regenerated in the canonical working copy only when intentionally replacing their existing training-only outputs:

    .\.venv\Scripts\python.exe scripts/run_stage6_baselines.py --overwrite
    .\.venv\Scripts\python.exe scripts/run_stage7_tree_models.py --overwrite

Stage 8 and Stage 9 are completed, frozen development evidence. Their report files are immutable because their hashes are part of the Stage 10 freeze record. Do not rerun either stage in this canonical working copy. If a new development run is necessary, use a separate scratch copy with the existing frozen report outputs preserved elsewhere and absent from the scratch output paths; run the Stage 8 and Stage 9 scripts there only after checking the input and output provenance.

These scripts reproduce the prior-only/Logistic Regression baseline, tree-model comparison, nested calibration/threshold analysis and training-only subgroup audit. They use the 24,000-customer training partition and saved grouped folds. Stage 8 is the most computationally intensive of these steps; run one stage at a time on an 8 GB laptop.

Do not use the final holdout for model selection, feature selection, calibration or threshold changes.

## 6. Stage 10 boundary

The saved Stage 10 artifacts document:

- Frozen Random Forest + sigmoid candidate.
- Frozen threshold 0.2719772296953887.
- Final one-time holdout evaluation on 6,000 customers.
- Aggregate metrics, bootstrap intervals, confusion counts and subgroup diagnostics.

The --evaluate-holdout option is not a reproduction command. Do not execute it. Do not remove the lock files or modify the frozen model, threshold, metrics, evaluation report or recovery audit.

The Stage 10 --prepare command writes a new freeze manifest using exclusive file creation. The original manifest already exists in this project; do not run --prepare in this working copy.

## 7. Stage 11 feature importance

The script uses the frozen model artifact when it is present and verifies its hash against the freeze manifest. It calculates:

- Impurity importance from the frozen Random Forest, aggregating the 85 encoded contributions to the 19 original financial predictors.
- Permutation importance on each untouched validation fold from the saved five-fold grouped training split. The model is refitted on the other four folds with the same frozen Random Forest configuration. One original predictor is shuffled at a time; the scoring measure is average precision; five repeats are used per fold.
- No holdout rows, holdout predictions or holdout labels are read.

Run locally:

    .\.venv\Scripts\python.exe scripts/run_stage11_feature_importance.py --overwrite

In a fresh clone, the model binary is absent because data/ is Git-ignored. Rebuild the frozen architecture and sigmoid calibrator in memory from training-only folds, then calculate importance (use `--overwrite` only if the Stage 11 reports already exist):

    .\.venv\Scripts\python.exe scripts/run_stage11_feature_importance.py --rebuild-frozen-model --overwrite

The rebuild option does not write over the Stage 10 freeze manifest or model artifact. It checks that the training-only OOF procedure reproduces the frozen threshold; if it does not, it stops. It never evaluates the holdout.

Expected Stage 11 outputs:

- reports/stage11_impurity_importance.csv
- reports/stage11_permutation_importance.csv
- reports/stage11_permutation_importance_by_fold.csv
- reports/stage11_feature_importance.csv
- reports/stage11_impurity_importance.png
- reports/stage11_permutation_importance.png
- reports/stage11_feature_importance.md
- reports/stage11_feature_importance_run.json

SHAP was not installed in the verified environment and was not installed for this stage.

## 8. Dashboard

The dashboard is a static, self-contained HTML file built with Python's standard library. It does not require Streamlit, Flask, a database or a network connection. It reads only aggregate Stage 10 metrics, aggregate subgroup counts/rates, and saved figure files. It does not read customer-level prediction records.

After Stage 11 feature-importance outputs exist:

    .\.venv\Scripts\python.exe dashboard\build_dashboard.py --overwrite
    Start-Process .\dashboard\index.html

Optional local HTTP server:

    .\.venv\Scripts\python.exe -m http.server 8765 --directory dashboard

Then open http://127.0.0.1:8765 in a browser. Stop the server with Ctrl+C.

Expected dashboard output: dashboard/index.html.

## 9. Random seeds

| Operation | Seed |
|---|---:|
| Stratified outer customer split | 42 |
| Saved five-fold grouped split | 42 |
| Logistic Regression / tree estimators | 42 |
| Sigmoid calibrator | 42 |
| Frozen threshold tie handling | Highest threshold among F1 ties |
| Stage 10 bootstrap resampling | 20261127 |
| Stage 11 fold permutation repeats | 42 + fold number |

The saved fold manifest is authoritative; do not regenerate it during routine reproduction if it already exists and verifies.

## 10. Expected key outputs

| Output | Purpose |
|---|---|
| reports/stage6_baseline_comparison.md | Dummy and Logistic Regression baseline |
| reports/stage7_tree_model_comparison.md | Random Forest and Gradient Boosting comparison |
| reports/stage8_calibration_threshold_analysis.md | Nested training-only calibration and threshold analysis |
| reports/stage9_subgroup_fairness_audit.md | Training-only subgroup diagnostics |
| reports/stage10_final_holdout_evaluation.md | Final one-time holdout report |
| reports/stage10_final_holdout_metrics.json | Machine-readable aggregate holdout metrics |
| reports/stage10_holdout_*.png | Saved final evaluation figures |
| reports/model_card.md | Model identity, use boundaries and limitations |
| reports/stage11_feature_importance.md | Explainability methodology and results |
| reports/stage11_*.csv | Aggregate feature-importance outputs |
| dashboard/index.html | Self-contained local dashboard |

The data/ directory is Git-ignored and contains local raw inputs, training splits, fold manifests, model binaries and customer-level predictions. Do not add customer-level records or raw data to the public repository. The aggregate reports and dashboard do not require customer-level prediction files.

## 11. Verification checklist

- [ ] Confirm the Python interpreter is .venv\Scripts\python.exe.
- [ ] Confirm pinned package versions.
- [ ] Verify the original workbook hash before regenerating splits.
- [ ] Verify training and fold hashes before feature importance.
- [ ] Confirm the Stage 10 frozen threshold is unchanged.
- [ ] Confirm Stage 11 feature importance uses only the 19 financial predictors.
- [ ] Confirm permutation importance uses only saved grouped training-validation folds.
- [ ] Confirm no Stage 10 holdout file is opened by the Stage 11 script.
- [ ] Confirm dashboard inputs contain aggregate metrics only.
- [ ] Run Python syntax checks and build the dashboard after the importance run.

## 12. Known limitations

- The historical final holdout cannot be reused as a fresh test set.
- Rebuilding the model requires the UCI workbook and local training/fold files.
- The exact holdout predictions and model binary are intentionally excluded from Git.
- A fresh clone can reproduce training-only feature importance through the explicit rebuild option; it must not rerun the one-time holdout evaluation.
- The dataset is historical and single-country; temporal and external generalization are unknown.
- SHAP and Streamlit are absent and were not installed.
- Feature importance is not causal explanation.
- This guide does not establish production readiness, legal compliance or fairness certification.
