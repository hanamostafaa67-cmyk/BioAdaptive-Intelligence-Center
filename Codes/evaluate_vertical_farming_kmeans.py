"""Evaluate the vertical farming K-Means model for k=2 through k=10."""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from train_vertical_farming_model import add_engineered_features


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "vertical_farming_dataset.csv"
MODEL_PATH = ROOT / "models" / "vertical_farming_model_bundle.pkl"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def majority_mapped_agreement(labels, clusters):
    frame = pd.DataFrame({"label": labels, "cluster": clusters})
    mapping = {}
    for cluster_id, group in frame.groupby("cluster"):
        mapping[int(cluster_id)] = group["label"].value_counts().idxmax()
    mapped = frame["cluster"].map(mapping)
    return float((mapped == frame["label"]).mean()), mapping


def main():
    if not DATA_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError("Train the vertical farming model before running evaluation.")

    bundle = joblib.load(MODEL_PATH)
    df = add_engineered_features(pd.read_csv(DATA_PATH))
    X = df[bundle["features"]]
    X_scaled = bundle["scaler"].transform(X)

    rows = []
    for k in range(2, 11):
        candidate = KMeans(n_clusters=k, random_state=42, n_init=20)
        clusters = candidate.fit_predict(X_scaled)
        rows.append({
            "k": k,
            "inertia": float(candidate.inertia_),
            "silhouette_score": float(silhouette_score(X_scaled, clusters)),
        })

    selected_clusters = bundle["kmeans"].predict(X_scaled)
    selected_silhouette = float(silhouette_score(X_scaled, selected_clusters))
    cluster_distribution = pd.Series(selected_clusters).value_counts().sort_index().to_dict()

    ari = None
    agreement = None
    majority_map = None
    label_column = next(
        (column for column in ["simulated_condition", "condition_mode", "target_mode"] if column in df.columns),
        None,
    )
    if label_column:
        ari = float(adjusted_rand_score(df[label_column], selected_clusters))
        agreement, majority_map = majority_mapped_agreement(df[label_column], selected_clusters)

    evaluation = {
        "selected_k": 7,
        "why_k_7": "Seven clusters match the seven interpretable operating conditions used by the research prototype, while the k sweep documents the statistical trade-off.",
        "silhouette_score": selected_silhouette,
        "inertia": float(bundle["kmeans"].inertia_),
        "adjusted_rand_index": ari,
        "mapped_cluster_agreement": agreement,
        "label_column": label_column,
        "cluster_distribution": {str(key): int(value) for key, value in cluster_distribution.items()},
        "majority_cluster_label_map": {str(key): value for key, value in (majority_map or {}).items()},
        "k_comparison": rows,
    }

    pd.DataFrame(rows).to_csv(REPORTS / "vertical_farming_kmeans_k2_to_k10.csv", index=False)
    pd.DataFrame(
        [{"cluster": key, "rows": value} for key, value in cluster_distribution.items()]
    ).to_csv(REPORTS / "vertical_farming_cluster_distribution.csv", index=False)
    (REPORTS / "vertical_farming_kmeans_evaluation.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )

    figure, axis_left = plt.subplots(figsize=(8, 5))
    axis_left.plot([row["k"] for row in rows], [row["inertia"] for row in rows], "o-", color="#2f80c9")
    axis_left.set_xlabel("Number of clusters (k)")
    axis_left.set_ylabel("Inertia", color="#2f80c9")
    axis_left.tick_params(axis="y", labelcolor="#2f80c9")
    axis_right = axis_left.twinx()
    axis_right.plot([row["k"] for row in rows], [row["silhouette_score"] for row in rows], "s--", color="#16845b")
    axis_right.set_ylabel("Silhouette score", color="#16845b")
    axis_right.tick_params(axis="y", labelcolor="#16845b")
    axis_left.axvline(7, color="#df7845", linestyle=":", label="Selected k=7")
    axis_left.legend(loc="upper right")
    figure.suptitle("Vertical Farming K-Means Evaluation")
    figure.tight_layout()
    figure.savefig(REPORTS / "vertical_farming_kmeans_elbow.png", dpi=180)
    plt.close(figure)

    bundle_metrics = bundle.setdefault("metrics", {})
    bundle_metrics.update({
        "silhouette_score": round(selected_silhouette, 4),
        "inertia": float(bundle["kmeans"].inertia_),
        "adjusted_rand_index": None if ari is None else round(ari, 4),
        "mapped_cluster_agreement": None if agreement is None else round(agreement, 4),
        "cluster_distribution": evaluation["cluster_distribution"],
        "k_comparison": rows,
        "why_k_7": evaluation["why_k_7"],
    })
    joblib.dump(bundle, MODEL_PATH)

    print(json.dumps(evaluation, indent=2))
    print(f"Saved evaluation reports to: {REPORTS}")


if __name__ == "__main__":
    main()
