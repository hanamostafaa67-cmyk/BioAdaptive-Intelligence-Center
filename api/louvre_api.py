from pathlib import Path
from calendar import monthrange
from datetime import date
import math
from flask import Flask, request, jsonify
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "louvre_model_bundle.pkl"

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing model file: {MODEL_PATH}. Train it first using Codes/train_louvre_model.py"
    )

bundle = joblib.load(MODEL_PATH)
features = bundle["features"]
model = bundle["model"]
angle_map = bundle["angle_map"]
openness_map = bundle["openness_map"]

def prepare_row(data):
    radiation = float(data.get("radiation", 700))
    daylight = float(data.get("daylight", 800))
    outdoor_temperature = float(data.get("outdoor_temperature", 35))
    orientation_code = int(float(data.get("orientation_code", 3)))
    hour = float(data.get("hour", 12))
    month = float(data.get("month", 6))
    month_int = int(month)
    day = int(float(data.get("day", 15)))
    day = max(1, min(day, monthrange(2025, month_int)[1]))
    day_of_year = date(2025, month_int, day).timetuple().tm_yday

    solar_score = radiation + outdoor_temperature * 8
    heat_risk = radiation * 0.6 + outdoor_temperature * 10
    glare_risk = 1 if daylight > 800 else 0
    west_afternoon_risk = 1 if orientation_code == 3 and hour >= 13 else 0
    summer_risk = 1 if int(month) in [5, 6, 7, 8, 9] else 0

    row = {
        "month": month,
        "day": day,
        "day_of_year": day_of_year,
        "day_sin": math.sin(2 * math.pi * day_of_year / 365),
        "day_cos": math.cos(2 * math.pi * day_of_year / 365),
        "hour": hour,
        "orientation_code": orientation_code,
        "sun_altitude": float(data.get("sun_altitude", 60)),
        "sun_azimuth": float(data.get("sun_azimuth", 180)),
        "radiation": radiation,
        "daylight": daylight,
        "outdoor_temperature": outdoor_temperature,
        "panel_row": float(data.get("panel_row", 3)),
        "panel_column": float(data.get("panel_column", 10)),
        "solar_score": solar_score,
        "heat_risk": heat_risk,
        "glare_risk": glare_risk,
        "west_afternoon_risk": west_afternoon_risk,
        "summer_risk": summer_risk
    }

    return pd.DataFrame([row])[features]

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "Louvre ML API is running", "endpoint": "/predict_louvre"})

@app.route("/predict_louvre", methods=["POST"])
def predict_louvre():
    data = request.get_json(force=True)
    row = prepare_row(data)

    mode = model.predict(row)[0]
    angle = angle_map.get(mode, 35)
    openness = openness_map.get(mode, 65)

    return jsonify({
        "mode": mode,
        "angle": angle,
        "openness": openness
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True, port=5001)
