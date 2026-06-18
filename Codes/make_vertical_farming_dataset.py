"""
Generate a synthetic vertical farming sensor dataset.

This dataset is intentionally simulation-driven for the first prototype.
It represents sensor readings from a vertical farming rack inside the
Adaptive Agricultural Research Center.

Run:
    venv\Scripts\python.exe scripts\make_vertical_farming_dataset.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "vertical_farming_dataset.csv"


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def generate_dataset(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n):
        scenario = rng.choice(
            ["normal", "heat_stress", "dry_soil", "low_light", "high_salinity", "low_water", "high_humidity"],
            p=[0.32, 0.16, 0.16, 0.13, 0.11, 0.07, 0.05],
        )

        month = int(rng.integers(1, 13))
        hour = int(rng.integers(6, 23))
        rack_level = int(rng.integers(1, 5))
        tray_position = int(rng.integers(1, 7))
        plant_density = round(float(rng.uniform(0.45, 1.0)), 2)

        # Base healthy ranges
        temperature = rng.normal(25, 2.5)
        humidity = rng.normal(62, 8)
        light_lux = rng.normal(10500, 2300)
        radiation = rng.normal(380, 130)
        soil_moisture = rng.normal(58, 12)
        water_level = rng.normal(72, 15)
        ec_salinity = rng.normal(1.6, 0.45)
        ph = rng.normal(6.2, 0.35)
        co2 = rng.normal(650, 120)

        # Scenario shifts
        if scenario == "heat_stress":
            temperature += rng.uniform(7, 13)
            humidity -= rng.uniform(8, 18)
            radiation += rng.uniform(180, 420)
            soil_moisture -= rng.uniform(5, 18)

        elif scenario == "dry_soil":
            soil_moisture -= rng.uniform(25, 42)
            temperature += rng.uniform(2, 6)
            water_level -= rng.uniform(5, 20)

        elif scenario == "low_light":
            light_lux -= rng.uniform(5500, 8500)
            radiation -= rng.uniform(120, 280)
            humidity += rng.uniform(2, 10)

        elif scenario == "high_salinity":
            ec_salinity += rng.uniform(1.4, 2.8)
            ph += rng.uniform(0.15, 0.65)
            soil_moisture -= rng.uniform(3, 12)

        elif scenario == "low_water":
            water_level -= rng.uniform(45, 68)
            soil_moisture -= rng.uniform(8, 24)

        elif scenario == "high_humidity":
            humidity += rng.uniform(18, 30)
            temperature -= rng.uniform(0, 3)
            co2 += rng.uniform(80, 180)

        row = {
            "temperature": round(clamp(temperature, 12, 45), 2),
            "humidity": round(clamp(humidity, 20, 98), 2),
            "light_lux": round(clamp(light_lux, 500, 18000), 2),
            "radiation": round(clamp(radiation, 40, 1000), 2),
            "soil_moisture": round(clamp(soil_moisture, 5, 95), 2),
            "water_level": round(clamp(water_level, 3, 100), 2),
            "ec_salinity": round(clamp(ec_salinity, 0.4, 5.5), 2),
            "ph": round(clamp(ph, 4.8, 8.5), 2),
            "co2": round(clamp(co2, 350, 1200), 2),
            "rack_level": rack_level,
            "tray_position": tray_position,
            "plant_density": plant_density,
            "month": month,
            "hour": hour,
            # This is kept only for human evaluation / dashboard explanation.
            # The clustering model does not need this as a training target.
            "simulated_condition": scenario,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to: {DATA_PATH}")
    print(df.head())


if __name__ == "__main__":
    main()
