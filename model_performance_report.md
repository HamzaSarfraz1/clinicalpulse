# ClinicalPulse - Model Performance Report

Generated from the live `models/champion_model.json` produced by `python
-m ml.train` (run completed 2026-12-30T05:48:07Z). Re-run training and
regenerate this report after ingesting more trials — these numbers will
shift as the dataset grows.

## Dataset Statistics

| Metric | Value |
| --- | --- |
| Total processed trials | 1,269 |
| Successes (label = 1, `COMPLETED`) | 1,030 (81.2%) |
| Failures (label = 0, `TERMINATED`/`WITHDRAWN`/`SUSPENDED`) | 239 (18.8%) |
| Train / test split | 1,015 / 254 (80/20, stratified on label) |

The dataset is meaningfully imbalanced toward successful trials (roughly
4.3:1), which is why accuracy alone is a weak signal here — F1 and
AUC-ROC (both used below) are more informative, and is also why the
confusion matrices below show every model struggling far more with the
minority class (failures) than the majority class (successes).

## Model Results

All three models were trained on the same 7 numeric features plus
one-hot encoded `enrollment_bucket` (10 feature columns total): `phase`,
`enrollment_count`, `trial_duration_days`, `sponsor_class`,
`historical_sponsor_success_rate`, `condition_success_rate`,
`num_locations`, `enrollment_bucket_{small,medium,large}`.

| Model | Accuracy | F1 | AUC-ROC | Confusion Matrix (rows=true, cols=pred) |
| --- | --- | --- | --- | --- |
| XGBoost (GridSearchCV-tuned) | 0.8661 | 0.9220 | 0.8197 | `[[19, 29], [5, 201]]` |
| **CatBoost (champion)** | **0.8622** | **0.9195** | **0.8426** | `[[19, 29], [6, 200]]` |
| PyTorch feedforward NN | 0.8031 | 0.8884 | 0.7113 | `[[5, 43], [7, 199]]` |

Reading the confusion matrices as `[[TN, FP], [FN, TP]]` (0 = failure, 1 =
success): all three models catch most successes (high TP), but recall on
the minority failure class is the real differentiator — XGBoost and
CatBoost correctly flag 19/48 actual failures, while the PyTorch NN
catches only 5/48, instead calling most of them (43) false successes.

## Which Model Won, and Why

**CatBoost is the champion**, selected automatically by `ml/train.py`'s
`select_champion()` on **AUC-ROC** (ties broken on F1). AUC-ROC was
chosen as the selection metric specifically because of the class
imbalance above: accuracy rewards a model for defaulting to "success" on
everything, but AUC-ROC measures how well a model ranks true failures
below true successes across every possible decision threshold,
independent of the 81/19 split. On that metric CatBoost's 0.8426 edges
out XGBoost's 0.8197, despite XGBoost having a marginally higher raw
accuracy (0.8661 vs. 0.8622) and F1 (0.9220 vs. 0.9195) — exactly the
scenario AUC-ROC-based selection exists to catch.

The PyTorch NN is a clear third across every metric. This is expected
for this problem: a 10-feature tabular dataset with only ~1,000 training
rows plays to the strengths of gradient-boosted trees (which handle
non-linear feature interactions and small-data regimes natively) and
away from a plain feedforward network's strengths (which typically needs
far more data, or stronger regularization/architecture tuning than the
3-layer dropout network here, to beat trees on tabular problems).

`ml/predict.py`, the API's `/trials/{id}/predict`, and `streaming/consumer.py`
all serve predictions from this CatBoost champion.

## SHAP Analysis: What Predicts Trial Success

Each model's SHAP values were computed over a sample of the test set
(`ml/train.py`'s `compute_and_save_shap`) and reduced to mean |SHAP value|
per feature — a model-agnostic importance score comparable across all
three model types. Ranked by the two accurate tree models (XGBoost,
CatBoost), which agree closely:

| Rank | Feature | Mean \|SHAP\| (XGBoost) | Mean \|SHAP\| (CatBoost) |
| --- | --- | --- | --- |
| 1 | `enrollment_count` | 1.404 | 1.162 |
| 2 | `trial_duration_days` | 0.578 | 0.530 |
| 3 | `num_locations` | 0.383 | 0.320 |
| 4 | `condition_success_rate` | 0.276 | 0.265 |
| 5 | `historical_sponsor_success_rate` | 0.252 | 0.237 |
| 6 | `phase` | 0.192 | 0.251 |
| 7 | `sponsor_class` | 0.038 | 0.102 |
| 8 | `enrollment_bucket` (one-hot, combined) | ~0.000 | 0.190 |

**Findings:**

- **`enrollment_count` is the single strongest predictor by a wide
  margin** in both tree models — more than double the next-ranked
  feature. Enrollment size captures a lot of latent information about a
  trial (funding level, sponsor confidence, statistical power) in one
  number.
- **`trial_duration_days` and `num_locations` are consistently the
  second and third most important features.** Longer-running,
  multi-site trials carry different risk than short, single-site ones —
  intuitively, both cut in multiple directions (a longer trial has more
  time to fail, but may also reflect a more deliberately-run program).
- **The two "track record" features — `condition_success_rate` and
  `historical_sponsor_success_rate` — land in the middle of the
  pack**, confirming that history matters but is a weaker signal than a
  trial's own basic parameters. This matches the intuition behind
  computing both as *leave-one-out* rates in `processing/spark_pipeline.py`:
  they summarize real prior outcomes, not the trial's own circumstances.
- **`phase` and `sponsor_class` matter less than expected** given how
  central they are to how trials are usually described. `enrollment_bucket`
  (the categorical bucketing of `enrollment_count`) contributes almost
  nothing on top of the raw count it's derived from in XGBoost, and only
  a little in CatBoost — the continuous value already carries that
  signal, making the bucket largely redundant.
- The PyTorch NN's SHAP magnitudes are roughly an order of magnitude
  smaller across every feature, consistent with its far lower AUC-ROC:
  a less-confident model's predictions are less sensitive to any single
  input, which shows up directly as smaller SHAP attributions. Its
  feature *ranking* broadly agrees with the tree models' on the top 3,
  which is reassuring even though its overall performance lags.

See `dashboard/app.py`'s Model Performance page for the equivalent charts
(ROC curves, confusion matrix heatmaps, and per-model feature importance
bars), or `GET /models/performance` for the raw JSON this report was
built from.
