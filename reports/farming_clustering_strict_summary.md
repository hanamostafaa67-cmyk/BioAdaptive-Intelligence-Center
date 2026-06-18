# Vertical Farming Clustering Strict Summary

The clustering comparison used the same raw and engineered farming sensor features, with the `simulated_condition` column used only for evaluation.

| method | n_clusters_excluding_noise | noise_rows | silhouette_score | adjusted_rand_index | mapped_agreement | matched_condition_modes | interpretability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K-Means | 7 | 0 | 0.1902 | 0.7235 | 0.8807 | 7 | strong: seven clusters map to seven condition modes |
| Gaussian Mixture Model | 7 | 0 | 0.0967 | 0.4446 | 0.722 | 7 | strong: seven clusters map to seven condition modes |
| Agglomerative Clustering | 7 | 0 | 0.1794 | 0.6709 | 0.8627 | 7 | strong: seven clusters map to seven condition modes |
| DBSCAN | 0 | 1500 |  | 0.0 | 0.3213 | 1 | weak: noise/outliers reduce direct seven-mode mapping |

## Diagnostic chart outputs

- Pairwise separation charts: `reports/farming_pairwise_charts/`
- Sensor-by-condition charts: `reports/farming_condition_charts/`
- Centroid / condition explanation table: `reports/farming_cluster_centroids.csv`

Some clusters appear close because growing problems can happen together. For example, heat stress and dry soil may overlap, and low water can lead to dry soil. The system keeps conditions separate when they require different actions, such as irrigation versus a tank refill alert.

### Why close clusters are acceptable

Plant stress conditions can overlap in sensor space while still requiring distinct operational responses. Keeping the seven modes separate preserves those action differences.

## Recommendation

Selected clustering model: **K-Means**.

Recommended metrics to present: silhouette **0.190**, adjusted Rand index **0.724**, mapped agreement **88.07%**, with interpretability noted as: strong: seven clusters map to seven condition modes.

### Why K-Means was selected

K-Means gave the best overall alignment with the seven actionable growing conditions, matched all **7/7** modes, and provides centroids that connect clearly to control rules.

The seven-mode story should be presented as simulation-validated clustering against known prototype condition labels, not as proof from field-labelled production data.


## Final combined recommendation

- Louvre: use **Random Forest** with strict no-`solar_score` validation. Present a realistic accuracy of **98.02%** from **unseen_days_holdout** rather than the original 100% result.
- Vertical farming: use **K-Means** and present silhouette **0.190**, ARI **0.724**, mapped agreement **88.07%**.
- The 100% louvre accuracy should be avoided as a headline number or explained carefully as a rules-aligned result caused by including `solar_score`, which directly defines the target bands.
