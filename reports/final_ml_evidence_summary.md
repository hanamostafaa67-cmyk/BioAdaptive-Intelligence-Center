# Final ML Evidence Summary

## Louvre facade

**Final selected model:** Random Forest  
**Validation:** strict unseen-days holdout without `solar_score`  
**Accuracy:** 98.0%  
**Weighted F1-score:** 98.0%  
**Confusion matrix result:** 198 correct predictions out of 202

Decision Tree, Random Forest, Gradient Boosting, KNN, Logistic Regression, and SVM were compared. Random Forest was selected for the best strict validation performance and greater robustness than a single Decision Tree.

### Why Random Forest was selected

Random Forest performed best when complete days were excluded from training. This is the realistic result to use on the website and in presentations.

### Why Decision Tree is still useful for explanation

Decision Tree is retained only as an explainability reference because threshold-style rules are easy to connect to architectural logic. It is not the final validated model.

`solar_score` was checked because it directly defined the target bands and could make performance look unrealistically perfect. The stricter result does not rely on it. The added `day`, `day_of_year`, `day_sin`, and `day_cos` features retain the improvement over month-only weather logic.

## Vertical farming

**Final selected clustering model:** K-Means  
**Silhouette score:** 0.190  
**Adjusted Rand index:** 0.724  
**Mapped agreement:** 88.1%  
**Matched condition modes:** 7/7

K-Means, Gaussian Mixture Model, Agglomerative Clustering, and DBSCAN were compared.

### Why K-Means was selected

K-Means gave the best overall alignment with the seven actionable growing conditions and its centroids connect clearly to control rules.

### Why close clusters are acceptable

Plant stress conditions naturally overlap: heat stress and dry soil may occur together, and low water can lead to dry soil. The seven modes stay separate because they trigger different actions, such as irrigation versus a tank refill alert.

## Presentation recommendation

Present the louvre result as **98.0% strict unseen-days accuracy with Random Forest**. Do not present the earlier perfect Decision Tree result as final model performance.
