import requests

url = "http://127.0.0.1:5001/predict_louvre"

payload = {
    "month": 6,
    "hour": 14,
    "orientation_code": 3,
    "sun_altitude": 60,
    "sun_azimuth": 180,
    "radiation": 900,
    "daylight": 950,
    "outdoor_temperature": 38,
    "panel_row": 3,
    "panel_column": 10
}

response = requests.post(url, json=payload)
print(response.status_code)
print(response.json())
