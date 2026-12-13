# Model Card — Credit Default Prediction

**Model:** Random Forest + sigmoid calibration  
**Version:** Stage 10 frozen model; Stage 11 documentation  
**Evaluation date:** 2026-11-27  
**Project status:** Educational research / portfolio demonstration

## 1. Model identity

A binary classifier estimates the probability of next-month default for a customer in the UCI Default of Credit Card Clients historical Taiwan cohort. The selected model is a scikit-learn preprocessing pipeline containing a Random Forest classifier, followed by a separate sigmoid logistic recalibration model.

**Intended use:** educational research, reproducible machine-learning demonstrations, model comparison, calibration analysis and discussion of model limitations.

**Explicitly not intended for:** production credit scoring, loan approval or rejection, underwriting, credit-limit setting, interest-rate or pricing decisions, collections, eligibility decisions, or any automated or human-assisted customer-level lending decision.

This is not a production credit-scoring or lending decision system.

## 2. Model architecture

### Base estimator

- RandomForestClassifier
- n_estimators = 200
- max_features = sqrt
- min_samples_leaf = 10
- class_weight = None
- n_jobs = -1
- random_state = 42

### Preprocessing

The pipeline uses the 19 financial predictors listed below. The 13 amount fields are median-imputed and standardized using statistics fitted on the relevant training partition. The six repayment-status fields are one-hot encoded with a fixed vocabulary from -2 to 9, producing 72 status indicators. The full representation has 85 columns.

### Calibration

A logistic regression sigmoid map is fitted to clipped-logit raw Random Forest probabilities generated out of fold on the training partition:

- C = 1e6
- solver = lbfgs
- max_iter = 2000
- tol = 1e-8
- random_state = 42

The sigmoid calibrator and final Random Forest are fitted without using the final holdout. Calibration is evaluated using Brier score, log loss and ten-bin expected calibration error (ECE).

## 3. Dataset characteristics

- Source: Yeh, I. (2009), UCI Default of Credit Card Clients.
- DOI: https://doi.org/10.24432/C55S3H
- License recorded in project provenance: CC BY 4.0.

Dataset attribution: Yeh, I. C. (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository. DOI: [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). This project transformed, processed, and analyzed the original dataset; changes include feature selection, preprocessing, data partitioning, model fitting, calibration, and aggregate analysis. This project is not endorsed by UCI or the original dataset authors.
- 30,000 historical credit-card clients in Taiwan.
- Historical observation window in 2005.
- Binary target: recorded default in the following month.
- Training partition: 24,000 customers.
- Reserved final holdout: 6,000 customers.
- Final holdout default prevalence: 22.1167% (1,327 of 6,000).

The final holdout is a stratified random customer split from the same cohort. It is not a temporal, geographic or external validation set.

## 4. Features

### Included (19 financial predictors)

- LIMIT_BAL
- BILL_AMT1–BILL_AMT6
- PAY_AMT1–PAY_AMT6
- PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6

### Excluded from model fitting

- ID: identifier only; used for split integrity and joins.
- Target (default payment next month): outcome only.
- SEX, EDUCATION, MARRIAGE, AGE: excluded from predictors and retained for descriptive subgroup analysis.

Excluding demographic columns does not eliminate proxy information or guarantee equal outcomes across groups.

## 5. Training and calibration procedure

1. Reserve a stratified 20% final holdout before model selection; train on the remaining 80%.
2. Use the saved five-fold grouped validation manifest for training-only comparisons. Customers with identical profiles across the 19 financial predictors remain in one fold.
3. Fit preprocessing inside each model-fitting fold.
4. Compare a prior-only baseline, L2 Logistic Regression, Random Forest and Gradient Boosting.
5. Use nested grouped training-only validation to compare raw, sigmoid and isotonic probability variants.
6. Select Random Forest + sigmoid based on training-only ranking and probability metrics, selected-threshold F1 and the documented subgroup audit.
7. Generate one raw out-of-fold Random Forest probability per training customer, fit the sigmoid calibrator on those training-only OOF predictions, and select the F1-maximizing threshold. Highest threshold wins ties.
8. Fit the final Random Forest on all 24,000 training customers.
9. Freeze the model, calibrator, threshold, protocol and input hashes before the one-time final holdout evaluation.

No holdout-driven feature selection, fitting, calibration, threshold tuning or model selection was performed.

## 6. Evaluation protocol

- Development estimates: five saved grouped training folds; Stage 8 uses four inner grouped folds inside each outer training partition.
- Final evaluation: one-time evaluation of the reserved 6,000-customer holdout after the model, calibration and threshold were frozen.
- Primary classification threshold: 0.2719772296953887.
- Secondary reference threshold: 0.50, descriptive only.
- Subgroup audits: one common threshold for all groups; no group-specific thresholds.
- Bootstrap intervals: 1,000 customer-level resamples of the already generated holdout predictions; no model refitting or tuning.

The holdout is not to be reopened or rescored. Its saved report, metrics JSON and recovery lock are the final evaluation evidence.

## 7. Final holdout performance

These values are measured on the one-time 6,000-customer final holdout, not cross-validation estimates.

| Metric | Result |
|---|---:|
| Average Precision | 0.5516 |
| ROC-AUC | 0.7735 |
| Precision | 0.5123 |
| Recall | 0.5825 |
| F1 | 0.5451 |
| Specificity | 0.8425 |
| Balanced accuracy | 0.7125 |
| Accuracy | 0.7850 |
| Brier score | 0.1357 |
| Log loss | 0.4325 |
| ECE (10 fixed-width bins) | 0.0115 |

Confusion counts at the frozen threshold:

|  | Predicted nondefault | Predicted default |
|---|---:|---:|
| Actual nondefault | TN 3,937 | FP 736 |
| Actual default | FN 554 | TP 773 |

The threshold identifies 773 of 1,327 defaults and misses 554. It also produces 736 false positives. The observed trade-off is specific to this historical cohort and the chosen analytical threshold.

### Bootstrap 95% percentile intervals

| Metric | Interval |
|---|---:|
| Average Precision | 0.5243–0.5789 |
| Precision | 0.4879–0.5382 |
| Recall | 0.5571–0.6095 |
| F1 | 0.5243–0.5669 |
| Brier score | 0.1301–0.1416 |

## 8. Threshold rationale

The threshold 0.2719772296953887 maximized F1 on the training-only calibrated OOF predictions; the highest threshold was selected among ties. No business cost matrix or policy-defined target was provided.

At 0.50 on the final holdout, precision was 0.6575, recall 0.3617 and F1 0.4667. At the frozen threshold, precision was 0.5123, recall 0.5825 and F1 0.5451. The lower threshold increases recall and F1 at the cost of more false positives and lower specificity. It is not a validated lending policy.

## 9. Subgroup diagnostics

Demographic variables were excluded from model predictors. The same frozen threshold was used across all groups. Adequately supported groups required at least 200 customers and at least 20 defaults and 20 nondefaults.

| Attribute | Recall gap | Specificity gap |
|---|---:|---:|
| Sex code | 0.0037 | 0.0296 |
| Education group | 0.0619 | 0.0634 |
| Age band | 0.0772 | 0.0307 |
| Sex × age | 0.0827 | 0.0740 |
| Marriage group | 0.0263 | 0.0076 |

These are descriptive max-minus-min differences among adequately supported groups. The age-band and sex-by-age recall gaps warrant attention. Low-support groups are unstable and are not included in these supported-group gap comparisons.

This is not legal fairness certification, a complete fairness evaluation, or proof that the model is fair. Demographic exclusion does not prevent proxy effects through financial history.

## 10. Potential biases and limitations

- Historical data from one country and one observation period may not represent current applicants, other jurisdictions or future economic conditions.
- Random customer holdout performance does not establish temporal or external generalization.
- Historical outcome labels can encode institutional, socioeconomic and measurement processes.
- Financial-history variables may proxy for protected or sensitive characteristics.
- Group metrics depend on group support, base rates, metric choice and the selected threshold.
- Calibration can deteriorate under population or economic drift.
- No causal analysis, prospective evaluation, external replication, operational monitoring or governance review has been completed.
- Feature importance does not establish causal drivers of default.

## 11. Explainability

Stage 11 provides:

- Impurity-based Random Forest importance, with the 85 transformed-column contributions aggregated to the original 19 predictor variables.
- Permutation importance calculated on untouched validation folds from the saved five-fold grouped training split, using average-precision decrease and five repeats per fold.
- CSV outputs, figures and a methodology report.

In the completed training-only run, PAY_0 ranked first under both methods. Its permutation mean average-precision decrease was 0.1623 (across-fold SD 0.0111); PAY_2 was 0.0229, LIMIT_BAL 0.0095, PAY_AMT1 0.0089 and PAY_3 0.0078. Impurity importance assigned 0.2286 to PAY_0 and 0.1148 to PAY_2. These are model- and dataset-specific predictive associations, not causal drivers. SHAP was not installed in the existing virtual environment. It was not installed or run. Both impurity and permutation importance are descriptive, can be affected by correlated predictors, and must not be interpreted causally.

## 12. Appropriate and inappropriate uses

**Appropriate**
- Teaching and learning supervised classification.
- Demonstrating leakage-aware validation and probability calibration.
- Reproducing historical benchmark experiments.
- Discussing threshold trade-offs and subgroup diagnostics.
- Comparing explainability methods on a public educational dataset.

**Inappropriate**
- Making, recommending or supporting real customer lending decisions.
- Approving, rejecting, pricing or limiting credit.
- Collections, fraud accusations or customer treatment.
- Ranking identifiable real applicants.
- Claiming legal compliance, fairness certification, causal explanations or production readiness.

## 13. Ethical considerations

Any real credit-risk application requires a legitimate purpose, current and representative data, jurisdiction-specific legal review, meaningful notice and contestability, robust privacy and security controls, independent validation, subgroup and proxy analysis, calibrated uncertainty, monitoring, documented governance and human accountability. None of these deployment requirements is established by this educational project.

## 14. Key artifacts

- Final evaluation: reports/stage10_final_holdout_evaluation.md
- Aggregate metrics: reports/stage10_final_holdout_metrics.json
- Frozen configuration: reports/stage10_model_freeze.json
- Evaluation protocol: reports/stage10_final_evaluation_protocol.md
- Preprocessing: docs/preprocessing.md
- Validation: docs/validation.md
- Explainability: reports/stage11_feature_importance.md
- Reproduction: docs/reproducibility.md
