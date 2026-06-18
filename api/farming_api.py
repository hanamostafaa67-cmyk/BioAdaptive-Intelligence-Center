"""
Flask API for Smart Vertical Farming ML prediction.

Run:
    venv\Scripts\python.exe api\farming_api.py

Endpoint:
    POST http://127.0.0.1:5000/predict_vertical_farming
"""

from flask import Flask, request, jsonify
from vertical_farming_predictor import load_bundle, predict_vertical_farming

app = Flask(__name__)
bundle = load_bundle()


@app.get("/")
def home():
    return jsonify({
        "status": "Smart Vertical Farming API is running",
        "endpoint": "/predict_vertical_farming",
        "model": "vertical_farming_model_bundle.pkl",
    })


@app.post("/predict_vertical_farming")
def predict():
    try:
        payload = request.get_json(force=True)
        result = predict_vertical_farming(payload, bundle=bundle)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
