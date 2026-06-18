"""
Test request for the Smart Vertical Farming API.

First run:
    venv\Scripts\python.exe api\farming_api.py

Then in another CMD:
    venv\Scripts\python.exe scripts\test_vertical_farming_api_request.py
"""

import requests

url = "http://127.0.0.1:5000/predict_vertical_farming"

payload = {
    "temperature": 37,
    "humidity": 42,
    "light_lux": 12000,
    "radiation": 820,
    "soil_moisture": 24,
    "water_level": 65,
    "ec_salinity": 1.7,
    "ph": 6.2,
    "co2": 720,
    "rack_level": 2,
    "tray_position": 3,
    "plant_density": 0.75,
    "month": 7,
    "hour": 14
}

response = requests.post(url, json=payload, timeout=10)
print(response.status_code)
print(response.json())
