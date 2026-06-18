"""Add reproducible day-level weather variation to the louvre dataset.

The original Grasshopper export is kept structurally intact: existing columns are
not renamed. Four calendar columns are added and the three weather variables are
modulated by a deterministic daily pattern. Target labels are then recalculated
from the same solar-score bands used by the original dataset.
"""

from calendar import monthrange
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "louvre_dataset.csv"

ANGLE_MAP = {"open": 15, "balanced": 35, "shaded": 60, "closed": 80}
OPENNESS_MAP = {"open": 85, "balanced": 65, "shaded": 40, "closed": 20}


def mode_from_solar_score(score):
    if score < 500:
        return "open"
    if score < 750:
        return "balanced"
    if score < 1050:
        return "shaded"
    return "closed"


def add_day_features(df):
    df = df.copy()
    original_has_day = "day" in df.columns

    if not original_has_day:
        # Cycle through valid days within every month so all seasons contain
        # multiple daily observations without assuming a particular year.
        df["day"] = (
            df.groupby("month").cumcount()
            % df["month"].map(lambda month: monthrange(2025, int(month))[1])
        ) + 1

        day_phase = 2 * np.pi * (df["day"] - 1) / df["month"].map(
            lambda month: monthrange(2025, int(month))[1]
        )
        row_phase = 2 * np.pi * (np.arange(len(df)) % 17) / 17

        # A smooth cloud/clear-sky cycle plus a smaller deterministic variation
        # makes identical months contain visibly different daily conditions.
        solar_factor = 0.94 + 0.10 * np.sin(day_phase + df["month"] * 0.43) + 0.025 * np.cos(row_phase)
        daylight_factor = 0.95 + 0.09 * np.sin(day_phase + df["month"] * 0.43) + 0.02 * np.sin(row_phase)
        temperature_delta = 2.2 * np.sin(day_phase - 0.8) + 0.6 * np.cos(row_phase)

        df["radiation"] = (df["radiation"] * solar_factor).clip(0, 1000).round(2)
        df["daylight"] = (df["daylight"] * daylight_factor).clip(0, 1200).round(2)
        df["outdoor_temperature"] = (df["outdoor_temperature"] + temperature_delta).clip(0, 60).round(2)

    df["day"] = df.apply(
        lambda row: min(int(row["day"]), monthrange(2025, int(row["month"]))[1]),
        axis=1,
    )
    df["day_of_year"] = df.apply(
        lambda row: date(2025, int(row["month"]), int(row["day"])).timetuple().tm_yday,
        axis=1,
    )
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365).round(6)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365).round(6)

    df["solar_score"] = (df["radiation"] + df["outdoor_temperature"] * 8).round(2)
    df["target_mode"] = df["solar_score"].map(mode_from_solar_score)
    df["target_angle"] = df["target_mode"].map(ANGLE_MAP)
    df["openness"] = df["target_mode"].map(OPENNESS_MAP)

    # Keep the original column order and insert the four new calendar values
    # directly after month for easy inspection in CSV and Streamlit.
    day_columns = ["day", "day_of_year", "day_sin", "day_cos"]
    base_columns = [column for column in df.columns if column not in day_columns]
    month_index = base_columns.index("month") + 1
    ordered_columns = base_columns[:month_index] + day_columns + base_columns[month_index:]
    return df[ordered_columns]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing louvre dataset: {DATA_PATH}")
    df = add_day_features(pd.read_csv(DATA_PATH))
    df.to_csv(DATA_PATH, index=False)
    print(f"Updated {DATA_PATH}")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print("Added: day, day_of_year, day_sin, day_cos")


if __name__ == "__main__":
    main()
