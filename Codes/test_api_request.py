import requests

url = "http://127.0.0.1:5000/predict_vertical_farming"

payload = {
    "month": 6,
    "hour": 13,
    "rack_level": 2,
    "tray_position": 2,
    "plant_density": 0.7,
    "temperature": 38,
    "humidity": 28,
    "light_lux": 850,
    "radiation": 800,
    "soil_moisture": 18,
    "water_level": 70,
    "ec_salinity": 2.0,
    "ph": 6.5,
    "co2": 500
}

response = requests.post(url, json=payload)
print(response.status_code)
print(response.json())
