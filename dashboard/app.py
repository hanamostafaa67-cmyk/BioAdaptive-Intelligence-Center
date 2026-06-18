from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODEL_PATH = BASE / "models" / "vertical_farming_model_bundle.pkl"

st.set_page_config(page_title="Smart Vertical Farming ML", layout="wide")
st.title("Smart Vertical Farming ML Dashboard")
st.caption("Adaptive Agricultural Research Center — Unsupervised clustering + action package")

if not MODEL_PATH.exists():
    st.error("Model not found. Train it first: python scripts/train_vertical_farming_from_gh.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["kmeans_model"]
features = bundle["features"]
cluster_to_mode = bundle["cluster_to_mode"]
actions = bundle["actions"]

tab1, tab2, tab3 = st.tabs(["Dataset + EDA", "Prediction", "Model Info"])

with tab1:
    csv_path = DATA_DIR / "vertical_farming_with_clusters.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        st.subheader("Dataset preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("Correlation matrix")
        numeric = df.select_dtypes(include="number")
        corr = numeric.corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticklabels(corr.columns)
        fig.colorbar(im)
        st.pyplot(fig)

        st.subheader("Cluster scatter")
        fig2, ax2 = plt.subplots()
        ax2.scatter(df["temperature"], df["soil_moisture"], c=df["cluster"])
        ax2.set_xlabel("Temperature")
        ax2.set_ylabel("Soil Moisture")
        st.pyplot(fig2)
    else:
        st.warning("Run training first to generate vertical_farming_with_clusters.csv.")

with tab2:
    st.subheader("Live prediction")

    col1, col2, col3 = st.columns(3)
    with col1:
        month = st.slider("Month", 1, 12, 6)
        hour = st.slider("Hour", 6, 18, 12)
        rack_level = st.slider("Rack Level", 1, 4, 2)
        tray_position = st.slider("Tray Position", 1, 3, 2)
        plant_density = st.slider("Plant Density", 0.4, 1.0, 0.7)
    with col2:
        temperature = st.slider("Temperature", 5.0, 50.0, 30.0)
        humidity = st.slider("Humidity", 0.0, 100.0, 55.0)
        light_lux = st.slider("Light Lux", 0.0, 1200.0, 500.0)
        radiation = st.slider("Radiation", 0.0, 1000.0, 450.0)
    with col3:
        soil_moisture = st.slider("Soil Moisture", 0.0, 100.0, 45.0)
        water_level = st.slider("Water Level", 0.0, 100.0, 80.0)
        ec_salinity = st.slider("EC / Salinity", 0.0, 8.0, 1.7)
        ph = st.slider("pH", 3.0, 10.0, 6.5)
        co2 = st.slider("CO₂", 300.0, 1200.0, 600.0)

    row = {
        "month": month,
        "hour": hour,
        "rack_level": rack_level,
        "tray_position": tray_position,
        "plant_density": plant_density,
        "temperature": temperature,
        "humidity": humidity,
        "light_lux": light_lux,
        "radiation": radiation,
        "soil_moisture": soil_moisture,
        "water_level": water_level,
        "ec_salinity": ec_salinity,
        "ph": ph,
        "co2": co2
    }
    row["dryness_index"] = 100 - row["soil_moisture"]
    row["heat_stress_index"] = row["temperature"] + ((100 - row["humidity"]) * 0.1)
    row["salinity_risk"] = 1 if row["ec_salinity"] > 3 else 0
    row["low_light_risk"] = 1 if row["light_lux"] < 300 else 0
    row["humidity_risk"] = 1 if row["humidity"] > 70 else 0

    X = pd.DataFrame([row])[features]
    cluster = int(model.predict(X)[0])
    mode = cluster_to_mode.get(cluster, "normal_growth")
    action_package = actions[mode]

    st.metric("Predicted Cluster", cluster)
    st.metric("Condition Mode", mode)

    st.write("### Actions")
    st.json(action_package)

with tab3:
    st.subheader("Model bundle")
    st.write("Features used:")
    st.code("\\n".join(features))
    st.write("Cluster mapping:")
    st.json(cluster_to_mode)
    if "metrics" in bundle:
        st.write("Metrics:")
        st.json(bundle["metrics"])
