"""
Shared helper functions for vertical farming prediction.
Used by both the API and Streamlit dashboard.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "vertical_farming_model_bundle.pkl"


def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def add_engineered_values(payload):
    values = dict(payload)

    temperature = float(values["temperature"])
    humidity = float(values["humidity"])
    light_lux = float(values["light_lux"])
    radiation = float(values["radiation"])
    soil_moisture = float(values["soil_moisture"])
    water_level = float(values["water_level"])
    ec_salinity = float(values["ec_salinity"])

    values["heat_stress_score"] = clamp01((temperature - 28) / 12) + clamp01((radiation - 550) / 450)
    values["dryness_score"] = clamp01((45 - soil_moisture) / 40)
    values["low_light_score"] = clamp01((8500 - light_lux) / 8000)
    values["salinity_score"] = clamp01((ec_salinity - 2.2) / 3.0)
    values["water_risk_score"] = clamp01((35 - water_level) / 35)
    values["humidity_risk_score"] = clamp01((humidity - 78) / 20)

    return values


def load_bundle(model_path=MODEL_PATH):
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model bundle not found: {model_path}. Train it first.")
    return joblib.load(model_path)


def predict_vertical_farming(payload, bundle=None):
    if bundle is None:
        bundle = load_bundle()

    values = add_engineered_values(payload)
    features = bundle["features"]

    row = pd.DataFrame([{feature: values[feature] for feature in features}])
    scaled = bundle["scaler"].transform(row)
    cluster = int(bundle["kmeans"].predict(scaled)[0])
    mode = bundle["cluster_mode_map"].get(cluster, "normal_growth")
    actions = dict(bundle["action_rules"].get(mode, bundle["action_rules"]["normal_growth"]))

    # Risk values are helpful for dashboard cards.
    risks = {
        "heat_stress_score": round(float(values["heat_stress_score"]), 3),
        "dryness_score": round(float(values["dryness_score"]), 3),
        "low_light_score": round(float(values["low_light_score"]), 3),
        "salinity_score": round(float(values["salinity_score"]), 3),
        "water_risk_score": round(float(values["water_risk_score"]), 3),
        "humidity_risk_score": round(float(values["humidity_risk_score"]), 3),
    }

    # Simple distance-based confidence for presentation purposes.
    distances = bundle["kmeans"].transform(scaled)[0]
    nearest = float(np.min(distances))
    second = float(np.partition(distances, 1)[1])
    confidence = 1.0 - (nearest / (second + 1e-9))
    confidence = max(0.0, min(1.0, confidence))

    return {
        "condition_mode": mode,
        "cluster": cluster,
        "actions": actions,
        "risk_scores": risks,
        "confidence": round(confidence, 3),
    }
