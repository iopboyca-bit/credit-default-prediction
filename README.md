# Credit Default Prediction Using Machine Learning

A study of next-month credit-card default using the UCI Default of Credit Card Clients dataset, comparing classifiers and assessing probability calibration.

> **Portfolio scope:** educational research and model-evaluation demonstration. This is not a production credit-scoring, underwriting, lending, or customer-decision system.

## Project overview

This project evaluates whether historical credit-limit, repayment-status, bill and payment information can help rank customers by the probability of default in the following month. The work progresses from dataset provenance and preprocessing through training-only model comparison, calibration, subgroup diagnostics, a one-time final holdout evaluation, and portfolio documentation.

The final selected model is a **Random Forest with sigmoid calibration**. Its configuration and threshold were frozen using training-only evidence before the final holdout was evaluated.

## Business problem

Credit-risk teams need to distinguish customers with different default risks. A useful model should do more than classify at an arbitrary 0.50 cutoff: it should rank risk, produce probabilities that can be assessed for calibration, and make the precision/recall trade-off explicit.

This project treats that as a supervised-learning research question. It does not define a lending policy, credit eligibility rule, customer treatment, or business cost function.

## Dataset and provenance

- **Source:** Yeh, I. (2009), *Default of Credit Card Clients*.
- **Repository:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
- **DOI:** [10.24432/C55S3H](https://doi.org/10.24432/C55S3H).
- **License:** CC BY 4.0 (UCI listing rechecked 2026-12-03; retain attribution before redistribution).
- **Cohort:** 30,000 credit-card clients in Taiwan, with a historical observation window in 2005.
- **Outcome:** whether the client defaulted in the following month.
- **Original workbook:** 25 columns: an identifier, 23 predictors and one binary target.

The frozen split contains 24,000 training customers and 6,000 final-holdout customers. It is a stratified random customer split from the same historical cohort, not a time-forward or external test.

Dataset attribution: Yeh, I. C. (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository. DOI: [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). This project transformed, processed, and analyzed the original dataset; changes include feature selection, preprocessing, data partitioning, model fitting, calibration, and aggregate analysis. This project is not endorsed by UCI or the original dataset authors.

## Project objectives

1. Establish dataset provenance and reproducible local preparation.
2. Exclude identifiers and demographic variables from the primary predictor set.
3. Prevent preprocessing and duplicate-profile leakage across validation folds.
4. Compare a prior-only baseline, Logistic Regression and tree-based models.
5. Evaluate calibration and select a threshold using training-only out-of-fold predictions.
6. Freeze one candidate before the one-time final holdout evaluation.
7. Report overall and subgroup diagnostics with explicit limitations.
8. Add reproducible feature-importance analysis, a model card and a local portfolio dashboard.

## Data preprocessing

The primary model uses exactly **19 financial predictors**:

- Credit limit: LIMIT_BAL.
- Six monthly bill amounts: BILL_AMT1–BILL_AMT6.
- Six monthly payment amounts: PAY_AMT1–PAY_AMT6.
- Six monthly repayment-status codes: PAY_0, PAY_2–PAY_6.

ID is used only for joins, split integrity and fold alignment. The target is never a predictor. SEX, EDUCATION, MARRIAGE and AGE are excluded from model fitting and retained only for descriptive subgroup audits.

Preprocessing is fitted inside each training fold:

- The 13 amount fields use training-fold median imputation and standard scaling.
- The six repayment-status fields use a fixed one-hot vocabulary from -2 through 9 (12 indicators per month).
- The resulting representation has 85 columns: 13 scaled amount features and 72 status indicators.
- Signed bill amounts and distinct customer rows are retained. No resampling, class weighting, feature clipping or row deletion was used; raw probabilities are clipped only for numerical stability in the sigmoid logit transform.

The detailed preprocessing implementation remains in the full local workspace and is intentionally outside this minimal Git allowlist.

## Leakage prevention and validation

The validation design has two levels:

1. **Outer split:** 24,000 training customers and 6,000 reserved final-holdout customers, stratified by outcome with seed 42. The holdout was used once after the candidate, calibrator and threshold were frozen.
2. **Training-only development:** five saved StratifiedGroupKFold folds. Customers with identical values across all 19 financial predictors are kept in the same fold. Each training customer is in one validation fold.

Every fold fits a fresh preprocessing-and-model pipeline using only that fold's training partition. Stage 8 adds four-fold inner grouped cross-fitting within each outer training partition so calibration and threshold selection do not use the outer validation labels.

The final sigmoid calibrator and threshold were fitted using training-only out-of-fold predictions. No holdout-driven fitting, feature selection, recalibration, threshold selection or model selection occurred.

The validation implementation and fold manifests remain in the full local workspace and are intentionally outside this minimal Git allowlist.

## Models compared

| Stage | Model / variant | Training-only evidence |
|---|---|---|
| 6 | Dummy prior baseline | Mean AP 0.2212; ROC-AUC 0.5000 |
| 6 | L2 Logistic Regression | Mean AP 0.5431; ROC-AUC 0.7685 |
| 7 | Random Forest, raw probabilities | Mean AP 0.5553; ROC-AUC 0.7830 |
| 7 | Gradient Boosting, raw probabilities | Mean AP 0.5505; ROC-AUC 0.7763 |
| 8 | Random Forest + sigmoid | Mean AP 0.5553; ROC-AUC 0.7830; Brier 0.1342; log loss 0.4275; selected-threshold F1 0.5434; recall 0.5664 |

Stage 8 compared raw, sigmoid and isotonic probability variants for Logistic Regression, Random Forest and Gradient Boosting. The values above are training-only outer-fold development estimates, not final-holdout results.

## Model selection rationale

Random Forest had the strongest mean AP and ROC-AUC among the compared model families. Random Forest + sigmoid also had the best mean Brier score and log loss among the nine model/calibration variants. Its selected-threshold outer-fold F1 was 0.5434 with recall 0.5664.

Stage 9 subgroup diagnostics were considered before freezing the candidate. The observed subgroup differences remain limitations to disclose; they were not used to tune group-specific thresholds.

The frozen configuration is:

- 200 trees.
- max_features = sqrt.
- min_samples_leaf = 10.
- class_weight = None.
- random_state = 42.
- Sigmoid logistic recalibration on clipped raw-probability logits.
- Frozen threshold: **0.2719772296953887**.

## Final holdout performance

These are measured results from the one-time evaluation of the reserved 6,000-customer holdout on 2026-11-27. They are not cross-validation estimates.

| Metric | Final holdout |
|---|---:|
| Average Precision | **0.5516** |
| ROC-AUC | **0.7735** |
| Precision | **0.5123** |
| Recall | **0.5825** |
| F1 | **0.5451** |
| Specificity | **0.8425** |
| Balanced accuracy | **0.7125** |
| Accuracy | **0.7850** |
| Brier score | **0.1357** |
| Log loss | **0.4325** |
| ECE (10 fixed-width bins) | **0.0115** |

Bootstrap 95% percentile intervals (1,000 resamples) were: AP 0.5243–0.5789; precision 0.4879–0.5382; recall 0.5571–0.6095; F1 0.5243–0.5669; Brier 0.1301–0.1416. These describe sampling uncertainty and were not used to select or tune the model.

### Confusion matrix at the frozen threshold

| Actual \ Predicted | Nondefault | Default |
|---|---:|---:|
| Nondefault | TN = 3,937 | FP = 736 |
| Default | FN = 554 | TP = 773 |

The model identified 773 of the 1,327 actual defaults (recall 58.25%) and missed 554. It also flagged 736 nondefault customers as defaults. Of 1,509 positive predictions, 773 were true positives (precision 51.23%). These counts describe the historical holdout only; they are not proposed customer actions.

## Calibration and threshold selection

The sigmoid calibrator was fitted to clipped-logit Random Forest probabilities generated out of fold on the 24,000 training customers. The threshold was selected to maximize binary F1 for the default class on those same training-only calibrated OOF probabilities, with the highest threshold chosen in a tie.

The frozen threshold of 0.271977 is lower than 0.50. On the final holdout, the predeclared 0.50 reference had precision 0.6575, recall 0.3617 and F1 0.4667. The frozen threshold achieved higher recall and F1 but lower precision and specificity. This is an analytical trade-off, not a validated business-cost decision or lending policy.

The final holdout Brier score was 0.1357, log loss 0.4325 and ten-bin ECE 0.0115. ECE depends on binning and should not be treated as a standalone guarantee of calibration.

## Fairness and subgroup limitations

Demographic variables were excluded from model predictors and used only for subgroup diagnostics. The same frozen threshold was applied to all groups. Adequately supported groups required at least 200 customers and at least 20 defaults and 20 nondefaults.

| Subgroup attribute | Recall gap | Specificity gap |
|---|---:|---:|
| Sex code | 0.0037 | 0.0296 |
| Education group | 0.0619 | 0.0634 |
| Age band | 0.0772 | 0.0307 |
| Sex × age | 0.0827 | 0.0740 |
| Marriage group | 0.0263 | 0.0076 |

These are descriptive max-minus-min gaps among adequately supported groups. Age-band and sex-by-age recall differences warrant particular attention. Excluding demographic columns does not remove proxy effects in financial-history variables. Sparse groups are unstable and should not be overinterpreted. This analysis is **not legal fairness certification** and does not establish suitability in any jurisdiction.

## Explainability

Stage 11 reports:

- Random Forest impurity importance from the frozen model, aggregated from the 85 transformed columns back to the 19 original financial predictors.
- Permutation importance using the five saved grouped training-validation folds, with average-precision decrease as the scoring measure.
- Reproducible CSV outputs and figures.

The training-only permutation ranking was led by PAY_0 (mean average-precision decrease 0.1623; across-fold SD 0.0111), followed by PAY_2 (0.0229), LIMIT_BAL (0.0095), PAY_AMT1 (0.0089) and PAY_3 (0.0078). Impurity importance also ranked PAY_0 first (0.2286) and PAY_2 second (0.1148). These are model- and dataset-specific predictive associations, not causal drivers. The detailed Stage 11 report and predictor-level tables remain in the full local workspace and are intentionally outside this minimal Git allowlist. SHAP was not installed in the existing environment, so it was not run and no package was installed. Feature importance is descriptive, sensitive to correlated predictors and preprocessing, and does not establish causality.

## Local results dashboard

A static, self-contained HTML dashboard displays the final aggregate metrics, confusion matrix, Stage 10 precision-recall and reliability figures, feature-importance charts, and subgroup diagnostics. It does not load customer-level predictions.

Build and open it from PowerShell:

    .\.venv\Scripts\python.exe dashboard\build_dashboard.py
    Start-Process .\dashboard\index.html

No Streamlit or other dashboard package is required. The checked-in HTML is a self-contained snapshot. Rebuilding it requires local-only aggregate Stage 10 inputs and saved figures, which are intentionally excluded from this Git allowlist; the builder is therefore a full-local-workspace utility, not a clean-clone build command.

## Installation

Verified local environment: Windows 10 Pro, 64-bit Python 3.15.0, CPU-only, 8 GB RAM. Dependencies are pinned in requirements.txt.

From the project root in PowerShell:

    py -3.15 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Do not install project packages system-wide.

## Automated synthetic-only tests and output safeguards

Run the isolated test suite with the project environment:

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

These tests use synthetic arrays, fake workbook objects and temporary CSV files. They do not load the project dataset, read holdout rows, execute Stage 10, or modify frozen artifacts. The GitHub Actions workflow at **.github/workflows/tests.yml** runs the synthetic-only suite, checks pinned dependency consistency, and compiles only allowlisted Python sources. In a clean minimal checkout, integration tests whose implementation scripts are intentionally excluded report explicit skips; those tests run when the full private local workspace is present. The Stage 10 evaluator is never imported or executed by this test suite.

Stage 6, Stage 7, Stage 11 and dashboard generators refuse existing outputs by default; use `--overwrite` only when intentionally regenerating non-frozen outputs. Stage 8 and Stage 9 report files are immutable freeze inputs; their other outputs require explicit `--overwrite`, but the canonical checkout contains the frozen reports and must not rerun those stages. Use a separate scratch copy for a new Stage 8/9 development run.
## Reproduction commands

The following acquisition, split, training and Stage 11 commands are for the full private local workspace only. Their implementation scripts and data are intentionally excluded from the minimal Git allowlist. A clean clone of this allowlist is a documentation/dashboard snapshot, not a full model-reproduction package. See **docs/dataset.md** for dataset provenance:

Use the following acquisition and split commands only in a fresh reproduction workspace. Workbook inspection was a historical pre-split check on the full dataset.

    New-Item -ItemType Directory -Force data/raw
    curl.exe -fL 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip' -o data/raw/uci-350.zip
    Expand-Archive data/raw/uci-350.zip data/raw
    .\.venv\Scripts\python.exe scripts/reserve_holdout.py
    .\.venv\Scripts\python.exe scripts/audit_splits.py
    .\.venv\Scripts\python.exe scripts/verify_preprocessing.py

Stage 6 and Stage 7 use explicit overwrite authorization when regenerating their existing training-only outputs:

    .\.venv\Scripts\python.exe scripts/run_stage6_baselines.py --overwrite
    .\.venv\Scripts\python.exe scripts/run_stage7_tree_models.py --overwrite

Stage 8 and Stage 9 reports are frozen evidence used by the Stage 10 freeze record. Their scripts refuse to replace those reports even with `--overwrite`. Do not rerun them in this canonical working copy. If a new development reproduction is needed, use a separate scratch copy and keep the canonical Stage 8/9 reports untouched.

Reproduce Stage 11 explainability (the explicit flag is required when the reviewed outputs already exist):

    .\.venv\Scripts\python.exe scripts/run_stage11_feature_importance.py --overwrite

If the frozen model binary is not present in a fresh checkout, use the training-only rebuild option. It rebuilds the frozen architecture and sigmoid calibration from the training partition and grouped folds, checks the resulting threshold against the saved freeze manifest, and does not read or score the holdout:

    .\.venv\Scripts\python.exe scripts/run_stage11_feature_importance.py --rebuild-frozen-model --overwrite

Build the dashboard (the explicit flag authorizes replacement of the existing HTML output):

    .\.venv\Scripts\python.exe dashboard\build_dashboard.py --overwrite
    Start-Process .\dashboard\index.html

**Do not run the Stage 10 --evaluate-holdout command.** The reserved holdout was already evaluated once, and its final aggregate results are preserved in **reports/stage10_final_holdout_evaluation.md** and **reports/stage10_final_holdout_metrics.json**. Re-evaluating it would violate the frozen one-time protocol. The Stage 10 lock and recovery audit files are historical integrity records and must not be deleted or reset.

## Minimal Git allowlist structure

The intentionally limited Git candidate contains the 16 named FAI-005 files plus the single owner-authorized root LICENSE file. No other allowlist entries have been added:

    credit-default-prediction/
    ├── LICENSE
    ├── .gitignore
    ├── README.md
    ├── requirements.txt
    ├── .github/
    │   └── workflows/tests.yml
    ├── dashboard/
    │   ├── build_dashboard.py
    │   └── index.html
    ├── docs/
    │   ├── dataset.md
    │   └── reproducibility.md
    ├── reports/
    │   └── model_card.md
    ├── scripts/
    │   └── artifact_guard.py
    └── tests/
        └── six approved synthetic test modules

Raw data, customer-level records, split/fold manifests, model binaries, frozen Stage 10 evidence and evaluation/recovery scripts, detailed preprocessing/validation scripts, and detailed Stage 11 artifacts remain local-only. The minimal Git candidate is not a complete source-code reproduction package.
## Limitations and future improvements

- The dataset is a single historical Taiwanese cohort; it does not establish performance in current populations, other countries, or future economic conditions.
- The outer holdout is a random customer split, not a temporal or external validation.
- The target represents one recorded next-month default outcome; it is not a complete credit-risk or loss model.
- No validated business cost matrix or policy-defined recall target was supplied. The F1 threshold is a transparent analytical choice, not a decision policy.
- Calibration and subgroup metrics can shift under population drift and different base rates.
- Demographic exclusion does not eliminate proxy effects. Subgroup differences require deeper, jurisdiction-specific review.
- Correlated predictors can share or mask permutation importance. Impurity importance can favor variables with more possible split points. Neither method is causal.
- No external validation, prospective test, production monitoring, legal review, security review or deployment approval has been completed.

Potential future research includes time-based validation on a newer dataset, external replication, cost-sensitive evaluation with a justified cost matrix, uncertainty and drift analysis, deeper subgroup error analysis, and independently reviewed governance. Any revised model needs a new independent evaluation dataset.

## License and publication status

The original code authored for this project is licensed under the MIT License; see the root LICENSE file. Copyright (c) 2026 Oussama Kouiti. The MIT grant applies to this project's original code and does not relicense the UCI dataset or third-party dependencies, which remain subject to their own terms. The official UCI dataset page was checked on 2026-12-03 and lists the *Default of Credit Card Clients* dataset under CC BY 4.0. The dataset citation and DOI are provided above; any redistribution must retain appropriate attribution under the dataset license.

The raw dataset, customer-level records, split/fold manifests, model binaries, Stage 10 frozen evaluation evidence, and Stage 10 evaluator/recovery scripts remain excluded from the Git candidate. Choosing MIT does not authorize staging, committing, pushing, publishing, redistributing the dataset, or releasing dataset-derived artifacts. The repository remains uncommitted and unpublished; any public release requires a separate explicit owner authorization and a final review of dataset terms, attribution, privacy, and included artifacts.
## Release candidate scope

This review candidate contains the approved documentation, aggregate dashboard and selected safety tests. It does not include the raw dataset, frozen split, model binaries, customer-level outputs or training and final-evaluation scripts. Commands requiring those private files are for the complete local research workspace, not this distribution candidate. Publication remains subject to owner approval.
