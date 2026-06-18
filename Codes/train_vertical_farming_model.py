r"""
Train the Smart Vertical Farming unsupervised clustering model.

This model is intentionally different from the louvre model:
- Louvres: supervised Decision Tree, because labelled target states exist.
- Vertical farming: unsupervised K-Means, because sensor readings are grouped
  into condition modes without needing a predefined label for every row.

Run:
    venv\Scripts\python.exe Codes\train_vertical_farming_model.py
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "vertical_farming_dataset.csv"
MODEL_PATH = ROOT / "models" / "vertical_farming_model_bundle.pkl"


RAW_FEATURES = [
    "temperature",
    "humidity",
    "light_lux",
    "radiation",
    "soil_moisture",
    "water_level",
    "ec_salinity",
    "ph",
    "co2",
    "rack_level",
    "tray_position",
    "plant_density",
    "month",
    "hour",
]

ENGINEERED_FEATURES = [
    "heat_stress_score",
    "dryness_score",
    "low_light_score",
    "salinity_score",
    "water_risk_score",
    "humidity_risk_score",
]

FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


def clamp01(x):
    return np.maximum(0, np.minimum(1, x))


def add_engineered_features(df):
    df = df.copy()
    df["heat_stress_score"] = clamp01((df["temperature"] - 28) / 12) + clamp01((df["radiation"] - 550) / 450)
    df["dryness_score"] = clamp01((45 - df["soil_moisture"]) / 40)
    df["low_light_score"] = clamp01((8500 - df["light_lux"]) / 8000)
    df["salinity_score"] = clamp01((df["ec_salinity"] - 2.2) / 3.0)
    df["water_risk_score"] = clamp01((35 - df["water_level"]) / 35)
    df["humidity_risk_score"] = clamp01((df["humidity"] - 78) / 20)
    return df


def centroid_to_mode(row):
    """Map an unsupervised cluster centroid to a human-readable condition mode."""
    if row["water_level"] < 32:
        return "low_water"
    if row["ec_salinity"] > 2.9:
        return "high_salinity"
    if row["temperature"] > 31.5 and row["radiation"] > 520:
        return "heat_stress"
    if row["soil_moisture"] < 34:
        return "dry_soil"
    if row["light_lux"] < 6200:
        return "low_light"
    if row["humidity"] > 77:
        return "high_humidity"
    return "normal_growth"


ACTION_RULES = {
    "normal_growth": {
        "fan": False,
        "misting": False,
        "irrigation_level": "NORMAL",
        "irrigation_seconds": 4,
        "led_level": "NORMAL",
        "nutrient_pump": False,
        "phone_alert": "Normal growth conditions. Keep monitoring sensors.",
    },
    "heat_stress": {
        "fan": True,
        "misting": True,
        "irrigation_level": "HIGH",
        "irrigation_seconds": 8,
        "led_level": "LOW",
        "nutrient_pump": False,
        "phone_alert": "Heat stress detected. Fan, misting, and irrigation activated.",
    },
    "dry_soil": {
        "fan": False,
        "misting": False,
        "irrigation_level": "HIGH",
        "irrigation_seconds": 10,
        "led_level": "NORMAL",
        "nutrient_pump": False,
        "phone_alert": "Dry soil detected. Increase irrigation cycle.",
    },
    "low_light": {
        "fan": False,
        "misting": False,
        "irrigation_level": "NORMAL",
        "irrigation_seconds": 4,
        "led_level": "HIGH",
        "nutrient_pump": False,
        "phone_alert": "Low light detected. Increase LED grow light level.",
    },
    "high_salinity": {
        "fan": False,
        "misting": False,
        "irrigation_level": "FLUSH",
        "irrigation_seconds": 12,
        "led_level": "NORMAL",
        "nutrient_pump": True,
        "phone_alert": "High salinity detected. Start nutrient/water adjustment.",
    },
    "low_water": {
        "fan": False,
        "misting": False,
        "irrigation_level": "STOP",
        "irrigation_seconds": 0,
        "led_level": "NORMAL",
        "nutrient_pump": False,
        "phone_alert": "Low tank water level. Refill tank before irrigation.",
    },
    "high_humidity": {
        "fan": True,
        "misting": False,
        "irrigation_level": "LOW",
        "irrigation_seconds": 2,
        "led_level": "NORMAL",
        "nutrient_pump": False,
        "phone_alert": "High humidity detected. Fan activated, misting disabled.",
    },
}


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}. Run make_vertical_farming_dataset.py first.")

    df = pd.read_csv(DATA_PATH)
    df = add_engineered_features(df)

    X = df[FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 7 clusters are used because the simulated growing environment has several possible stress modes.
    kmeans = KMeans(n_clusters=7, random_state=42, n_init=20)
    clusters = kmeans.fit_predict(X_scaled)
    df["cluster"] = clusters

    centroids_scaled = kmeans.cluster_centers_
    centroids = pd.DataFrame(scaler.inverse_transform(centroids_scaled), columns=FEATURES)
    cluster_mode_map = {}
    for cluster_id, row in centroids.iterrows():
        cluster_mode_map[int(cluster_id)] = centroid_to_mode(row)

    df["condition_mode"] = df["cluster"].map(cluster_mode_map)

    # A small Decision Tree surrogate is trained only to explain the cluster result in readable rules.
    # The unsupervised K-Means model remains the main condition-discovery method.
    surrogate_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
    surrogate_tree.fit(X, df["condition_mode"])

    sil = float(silhouette_score(X_scaled, clusters))
    mode_counts = df["condition_mode"].value_counts().to_dict()

    bundle = {
        "model_type": "unsupervised_kmeans_with_decision_tree_surrogate",
        "features": FEATURES,
        "raw_features": RAW_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "scaler": scaler,
        "kmeans": kmeans,
        "cluster_mode_map": cluster_mode_map,
        "surrogate_tree": surrogate_tree,
        "action_rules": ACTION_RULES,
        "metrics": {
            "silhouette_score": round(sil, 4),
            "n_clusters": 7,
            "rows": int(len(df)),
            "mode_counts": mode_counts,
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    # Save the enriched dataset for the dashboard.
    enriched_path = ROOT / "data" / "vertical_farming_dataset_enriched.csv"
    df.to_csv(enriched_path, index=False)

    print("Training complete.")
    print(f"Saved model bundle to: {MODEL_PATH}")
    print(f"Saved enriched dataset to: {enriched_path}")
    print("Silhouette score:", round(sil, 4))
    print("Cluster mode map:")
    print(json.dumps(cluster_mode_map, indent=2))
    print("Mode counts:")
    print(json.dumps(mode_counts, indent=2))


if __name__ == "__main__":
    main()
