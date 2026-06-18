import csv
import random
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = BASE / "data" / "vertical_farming_gh.csv"
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

def clamp(value, low, high):
    return max(low, min(high, value))

def make_row(mode_id):
    month = random.randint(1, 12)
    hour = random.randint(6, 18)
    rack_level = random.randint(1, 4)
    tray_position = random.randint(1, 3)
    plant_density = round(random.uniform(0.4, 1.0), 2)

    if mode_id == 0:      # normal_growth
        temperature = random.gauss(25, 2)
        humidity = random.gauss(55, 7)
        light_lux = random.gauss(550, 80)
        radiation = random.gauss(450, 90)
        soil_moisture = random.gauss(45, 8)
        water_level = random.gauss(80, 10)
        ec_salinity = random.gauss(1.7, 0.3)
        ph = random.gauss(6.4, 0.25)
        co2 = random.gauss(600, 80)
    elif mode_id == 1:    # heat_stress
        temperature = random.gauss(37, 3)
        humidity = random.gauss(28, 6)
        light_lux = random.gauss(850, 100)
        radiation = random.gauss(800, 120)
        soil_moisture = random.gauss(28, 8)
        water_level = random.gauss(70, 12)
        ec_salinity = random.gauss(2.0, 0.4)
        ph = random.gauss(6.5, 0.3)
        co2 = random.gauss(500, 70)
    elif mode_id == 2:    # low_light
        temperature = random.gauss(23, 2)
        humidity = random.gauss(58, 7)
        light_lux = random.gauss(180, 50)
        radiation = random.gauss(180, 60)
        soil_moisture = random.gauss(42, 8)
        water_level = random.gauss(75, 10)
        ec_salinity = random.gauss(1.8, 0.3)
        ph = random.gauss(6.4, 0.25)
        co2 = random.gauss(650, 90)
    elif mode_id == 3:    # dry_soil
        temperature = random.gauss(30, 3)
        humidity = random.gauss(40, 7)
        light_lux = random.gauss(600, 90)
        radiation = random.gauss(550, 100)
        soil_moisture = random.gauss(14, 5)
        water_level = random.gauss(65, 15)
        ec_salinity = random.gauss(2.0, 0.4)
        ph = random.gauss(6.5, 0.3)
        co2 = random.gauss(560, 80)
    elif mode_id == 4:    # high_humidity
        temperature = random.gauss(27, 2)
        humidity = random.gauss(82, 6)
        light_lux = random.gauss(420, 70)
        radiation = random.gauss(350, 70)
        soil_moisture = random.gauss(55, 8)
        water_level = random.gauss(80, 10)
        ec_salinity = random.gauss(1.9, 0.3)
        ph = random.gauss(6.6, 0.25)
        co2 = random.gauss(720, 100)
    else:                 # high_salinity
        temperature = random.gauss(29, 3)
        humidity = random.gauss(48, 7)
        light_lux = random.gauss(520, 80)
        radiation = random.gauss(500, 90)
        soil_moisture = random.gauss(38, 8)
        water_level = random.gauss(75, 10)
        ec_salinity = random.gauss(4.2, 0.5)
        ph = random.gauss(7.1, 0.35)
        co2 = random.gauss(590, 80)

    return [
        month, hour, rack_level, tray_position, plant_density,
        round(clamp(temperature, 5, 50), 2),
        round(clamp(humidity, 0, 100), 2),
        round(clamp(light_lux, 0, 1200), 2),
        round(clamp(radiation, 0, 1000), 2),
        round(clamp(soil_moisture, 0, 100), 2),
        round(clamp(water_level, 0, 100), 2),
        round(clamp(ec_salinity, 0, 8), 2),
        round(clamp(ph, 3, 10), 2),
        round(clamp(co2, 300, 1200), 2)
    ]

headers = [
    "month", "hour", "rack_level", "tray_position", "plant_density",
    "temperature", "humidity", "light_lux", "radiation",
    "soil_moisture", "water_level", "ec_salinity", "ph", "co2"
]

random.seed(42)
rows = []
for i in range(1200):
    rows.append(make_row(i % 6))

with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(rows)

print(f"Saved sample Grasshopper-style CSV to: {DATA_PATH}")
