from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

csv_path = DATA_DIR / "vertical_farming_gh.csv"
if not csv_path.exists():
    raise FileNotFoundError(
        f"Missing {csv_path}. Export from Grasshopper first, or run scripts/make_sample_gh_csv.py"
    )

df = pd.read_csv(csv_path)
print("Original rows:", len(df))

required_columns = [
    "month", "hour", "rack_level", "tray_position", "plant_density",
    "temperature", "humidity", "light_lux", "radiation",
    "soil_moisture", "water_level", "ec_salinity", "ph", "co2"
]
missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# Data cleaning
df = df.dropna()
df = df[
    (df["temperature"].between(0, 50)) &
    (df["humidity"].between(0, 100)) &
    (df["light_lux"].between(0, 1200)) &
    (df["radiation"].between(0, 1000)) &
    (df["soil_moisture"].between(0, 100)) &
    (df["water_level"].between(0, 100)) &
    (df["ec_salinity"].between(0, 8)) &
    (df["ph"].between(3, 10)) &
    (df["co2"].between(300, 1200))
].copy()

print("Clean rows:", len(df))

# Feature engineering
df["dryness_index"] = 100 - df["soil_moisture"]
df["heat_stress_index"] = df["temperature"] + ((100 - df["humidity"]) * 0.1)
df["salinity_risk"] = (df["ec_salinity"] > 3).astype(int)
df["low_light_risk"] = (df["light_lux"] < 300).astype(int)
df["humidity_risk"] = (df["humidity"] > 70).astype(int)

clean_path = DATA_DIR / "vertical_farming_clean.csv"
df.to_csv(clean_path, index=False)

features = [
    "month", "hour", "rack_level", "tray_position", "plant_density",
    "temperature", "humidity", "light_lux", "radiation",
    "soil_moisture", "water_level", "ec_salinity", "ph", "co2",
    "dryness_index", "heat_stress_index", "salinity_risk",
    "low_light_risk", "humidity_risk"
]

X = df[features]

# Unsupervised K-Means clustering
kmeans_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(n_clusters=6, random_state=42, n_init=10))
])

df["cluster"] = kmeans_pipeline.fit_predict(X)

X_scaled = kmeans_pipeline.named_steps["scaler"].transform(X)
silhouette = silhouette_score(X_scaled, df["cluster"])

print("\nK-MEANS EVALUATION")
print("------------------")
print("Silhouette Score:", round(silhouette, 3))
print("Cluster Counts:")
print(df["cluster"].value_counts().sort_index())

cluster_summary = df.groupby("cluster")[[
    "temperature", "humidity", "light_lux", "radiation", "soil_moisture",
    "water_level", "ec_salinity", "ph", "co2", "dryness_index", "heat_stress_index"
]].mean()

cluster_summary.to_csv(DATA_DIR / "cluster_summary.csv")
print("\nCluster Summary:")
print(cluster_summary)

def name_cluster(row):
    # Priority matters. This converts each cluster center into an understandable mode.
    if row["ec_salinity"] > 3:
        return "high_salinity"
    if row["soil_moisture"] < 25:
        return "dry_soil"
    if row["light_lux"] < 300:
        return "low_light"
    if row["temperature"] > 33 and row["humidity"] < 45:
        return "heat_stress"
    if row["humidity"] > 70:
        return "high_humidity"
    return "normal_growth"

cluster_to_mode = {
    int(cluster_id): name_cluster(row)
    for cluster_id, row in cluster_summary.iterrows()
}

print("\nCluster to Condition Mode:")
print(cluster_to_mode)

df["condition_mode"] = df["cluster"].map(cluster_to_mode)
df.to_csv(DATA_DIR / "vertical_farming_with_clusters.csv", index=False)

# Decision tree to make the cluster result easy to explain as if-conditions
X2 = df[features]
y2 = df["condition_mode"]

X_train, X_test, y_train, y_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)

decision_tree_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("tree", DecisionTreeClassifier(max_depth=5, random_state=42))
])

decision_tree_pipeline.fit(X_train, y_train)
pred = decision_tree_pipeline.predict(X_test)

print("\nDECISION TREE EVALUATION")
print("------------------------")
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred))

actions = {
    "normal_growth": {
        "fan": False, "misting": False,
        "irrigation_level": "MEDIUM", "irrigation_seconds": 4,
        "led_level": "MEDIUM", "nutrient_pump": True,
        "phone_alert": "Stable growing condition."
    },
    "heat_stress": {
        "fan": True, "misting": True,
        "irrigation_level": "HIGH", "irrigation_seconds": 8,
        "led_level": "LOW", "nutrient_pump": True,
        "phone_alert": "Heat stress detected. Fan, misting, and irrigation activated."
    },
    "low_light": {
        "fan": False, "misting": False,
        "irrigation_level": "MEDIUM", "irrigation_seconds": 4,
        "led_level": "HIGH", "nutrient_pump": True,
        "phone_alert": "Low light detected. Grow light intensity increased."
    },
    "dry_soil": {
        "fan": False, "misting": False,
        "irrigation_level": "HIGH", "irrigation_seconds": 10,
        "led_level": "MEDIUM", "nutrient_pump": True,
        "phone_alert": "Dry root zone detected. Irrigation increased."
    },
    "high_humidity": {
        "fan": True, "misting": False,
        "irrigation_level": "LOW", "irrigation_seconds": 2,
        "led_level": "LOW", "nutrient_pump": True,
        "phone_alert": "High humidity detected. Ventilation activated."
    },
    "high_salinity": {
        "fan": True, "misting": False,
        "irrigation_level": "FLUSH", "irrigation_seconds": 12,
        "led_level": "MEDIUM", "nutrient_pump": False,
        "phone_alert": "High salinity detected. Nutrient pump stopped and flushing started."
    }
}

model_bundle = {
    "features": features,
    "kmeans_model": kmeans_pipeline,
    "decision_tree_model": decision_tree_pipeline,
    "cluster_to_mode": cluster_to_mode,
    "actions": actions,
    "metrics": {
        "silhouette_score": float(silhouette),
        "decision_tree_accuracy": float(accuracy_score(y_test, pred))
    }
}

pkl_path = MODEL_DIR / "vertical_farming_model_bundle.pkl"
joblib.dump(model_bundle, pkl_path)

print("\nSAVED:")
print(pkl_path)

# Visualizations for website/dashboard
plt.figure()
plt.scatter(df["temperature"], df["soil_moisture"], c=df["cluster"])
plt.xlabel("Temperature")
plt.ylabel("Soil Moisture")
plt.title("Vertical Farming Clusters: Temperature vs Soil Moisture")
plt.savefig(DATA_DIR / "cluster_temperature_soil.png", dpi=200, bbox_inches="tight")

plt.figure()
plt.scatter(df["light_lux"], df["humidity"], c=df["cluster"])
plt.xlabel("Light Level")
plt.ylabel("Humidity")
plt.title("Vertical Farming Clusters: Light vs Humidity")
plt.savefig(DATA_DIR / "cluster_light_humidity.png", dpi=200, bbox_inches="tight")

print("Charts saved in data folder.")
