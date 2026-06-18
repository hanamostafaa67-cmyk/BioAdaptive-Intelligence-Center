# Louvre Strict Validation Summary

## Leakage check

- `target_mode`, `target_angle`, and `openness` in input features: none.
- Encoded target-like feature names found in the input feature list: none.
- `solar_score` is too direct for a fair supervised result. The dataset defines `target_mode` from fixed `solar_score` bands, and the reconstructed band rule matches 100.0% of rows.

Solar-score bands by class:

| target_mode | min | max | mean | count |
| --- | --- | --- | --- | --- |
| open | 121.04 | 499.83 | 383.367 | 141 |
| balanced | 500.03 | 748.03 | 635.33 | 267 |
| shaded | 750.33 | 1049.86 | 884.113 | 353 |
| closed | 1051.17 | 1349.19 | 1170.344 | 239 |

## Stricter louvre result

The strict comparison was run twice: once with the current feature list including `solar_score`, and once with `solar_score` removed. The report CSV contains random split, stratified 5-fold CV, unseen-days holdout, unseen-month holdout, and unseen-orientation holdout results for Decision Tree, Random Forest, Gradient Boosting, KNN, Logistic Regression, and SVM.

Best strict random split without `solar_score`: **Random Forest**, accuracy **98.50%**, weighted F1 **98.50%**.

Best strict 5-fold CV without `solar_score`: **Random Forest**, accuracy **96.60%**, weighted F1 **96.60%**.

Best strict unseen-days holdout without `solar_score`: **Random Forest**, accuracy **98.02%**, weighted F1 **98.01%**.

Selected strict presentation candidate: **Random Forest** on **unseen_days_holdout**, accuracy **98.02%**, weighted F1 **98.01%**, precision **98.09%**, recall **98.02%**.

The selected confusion matrix contains **198 correct predictions out of 202**.

The day-level features `day`, `day_of_year`, `day_sin`, and `day_cos` were retained to improve the earlier month-only weather logic.

### Why Random Forest was selected

Random Forest had the best strict unseen-days performance and was more robust than a single Decision Tree.

### Why Decision Tree is still useful for explanation

The Decision Tree remains a useful explainability reference because its threshold rules resemble readable architectural logic. It is not the final validated model.

Decision Tree with `solar_score`:

| evaluation | accuracy | weighted_f1 | weighted_precision | weighted_recall |
| --- | --- | --- | --- | --- |
| random_train_test_split | 1.0 | 1.0 | 1.0 | 1.0 |
| unseen_days_holdout | 1.0 | 1.0 | 1.0 | 1.0 |
| unseen_month_1_holdout | 1.0 | 1.0 | 1.0 | 1.0 |
| unseen_orientation_3_holdout | 1.0 | 1.0 | 1.0 | 1.0 |
| stratified_5_fold_cv | 0.998 | 0.998 | 0.998 | 0.998 |

Decision Tree without `solar_score`:

| evaluation | accuracy | weighted_f1 | weighted_precision | weighted_recall |
| --- | --- | --- | --- | --- |
| random_train_test_split | 0.945 | 0.9441 | 0.9474 | 0.945 |
| unseen_days_holdout | 0.9109 | 0.9109 | 0.917 | 0.9109 |
| unseen_month_1_holdout | 0.9277 | 0.9278 | 0.9293 | 0.9277 |
| unseen_orientation_3_holdout | 0.9585 | 0.9586 | 0.9592 | 0.9585 |
| stratified_5_fold_cv | 0.944 | 0.944 | 0.9444 | 0.944 |

## Recommendation

Avoid presenting the raw 100% louvre accuracy as a general ML performance claim. It is explainable because `solar_score` is the same continuous score used to create the target labels. For website or presentation use, present the strict no-`solar_score` validation number instead, and mention that the model predicts louvre modes from environmental/context features rather than from the target-defining score.


## Final combined recommendation

- Louvre: use **Random Forest** with strict no-`solar_score` validation. Present a realistic accuracy of **98.02%** from **unseen_days_holdout** rather than the original 100% result.
- Vertical farming: use **K-Means** and present silhouette **0.190**, ARI **0.724**, mapped agreement **88.07%**.
- The 100% louvre accuracy should be avoided as a headline number or explained carefully as a rules-aligned result caused by including `solar_score`, which directly defines the target bands.
