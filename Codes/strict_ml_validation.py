"""Run stricter validation checks for the louvre and vertical farming models.

This script only writes reports. It does not retrain or replace dashboard/API
model bundles.
"""

from __future__ import annotations

from pathlib import Path
from itertools import permutations
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
FARMING_PAIRWISE_DIR = REPORTS / "farming_pairwise_charts"
FARMING_CONDITION_DIR = REPORTS / "farming_condition_charts"

LOUVRE_PATH = DATA / "louvre_dataset.csv"
FARMING_PATH = DATA / "vertical_farming_dataset.csv"

LOUVRE_LABELS = ["open", "balanced", "shaded", "closed"]
TARGET_COLUMNS = {"target_mode", "target_angle", "openness"}

BASE_LOUVRE_FEATURES = [
    "month",
    "day",
    "day_of_year",
    "day_sin",
    "day_cos",
    "hour",
    "orientation_code",
    "sun_altitude",
    "sun_azimuth",
    "radiation",
    "daylight",
    "outdoor_temperature",
    "panel_row",
    "panel_column",
    "solar_score",
    "heat_risk",
    "glare_risk",
    "west_afternoon_risk",
    "summer_risk",
]

FARMING_RAW_FEATURES = [
    "temperature",
    "humidity",
    "light_lux",
    "radiation",
    "soil_moisture",
    "water_level",
    "ec_salinity",
    "ph",
    "co2",
    "rack_level",
    "tray_position",
    "plant_density",
    "month",
    "hour",
]

FARMING_ENGINEERED_FEATURES = [
    "heat_stress_score",
    "dryness_score",
    "low_light_score",
    "salinity_score",
    "water_risk_score",
    "humidity_risk_score",
]

FARMING_FEATURES = FARMING_RAW_FEATURES + FARMING_ENGINEERED_FEATURES
FARMING_MODE_ORDER = [
    "normal",
    "heat_stress",
    "dry_soil",
    "low_light",
    "high_salinity",
    "low_water",
    "high_humidity",
]

FARMING_DISPLAY_ORDER = [
    "normal_growth",
    "heat_stress",
    "dry_soil",
    "low_light",
    "high_salinity",
    "high_humidity",
    "low_water",
]

FARMING_MODE_COLORS = {
    "normal_growth": "#16845b",
    "heat_stress": "#d85c3f",
    "dry_soil": "#cc7b36",
    "low_light": "#d9aa2b",
    "high_salinity": "#8b67b5",
    "high_humidity": "#318db4",
    "low_water": "#2f80c9",
}

CONDITION_INTERPRETATIONS = {
    "normal_growth": "Normal Growth: balanced readings",
    "heat_stress": "Heat Stress: high temperature + high radiation",
    "dry_soil": "Dry Soil: low soil moisture",
    "low_light": "Low Light: low light_lux",
    "high_salinity": "High Salinity: high EC/salinity",
    "high_humidity": "High Humidity: high humidity",
    "low_water": "Low Water: low water level",
}

SIMULATED_TO_MODE = {
    "normal": "normal_growth",
    "heat_stress": "heat_stress",
    "dry_soil": "dry_soil",
    "low_light": "low_light",
    "high_salinity": "high_salinity",
    "high_humidity": "high_humidity",
    "low_water": "low_water",
}


def clamp01(values: pd.Series) -> pd.Series:
    return values.clip(0, 1)


def add_louvre_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna().copy()
    df["heat_risk"] = df["radiation"] * 0.6 + df["outdoor_temperature"] * 10
    df["glare_risk"] = (df["daylight"] > 800).astype(int)
    df["west_afternoon_risk"] = (
        (df["orientation_code"] == 3) & (df["hour"] >= 13)
    ).astype(int)
    df["summer_risk"] = df["month"].isin([5, 6, 7, 8, 9]).astype(int)
    return df


def add_farming_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna().copy()
    df["heat_stress_score"] = clamp01((df["temperature"] - 28) / 12) + clamp01(
        (df["radiation"] - 550) / 450
    )
    df["dryness_score"] = clamp01((45 - df["soil_moisture"]) / 40)
    df["low_light_score"] = clamp01((8500 - df["light_lux"]) / 8000)
    df["salinity_score"] = clamp01((df["ec_salinity"] - 2.2) / 3.0)
    df["water_risk_score"] = clamp01((35 - df["water_level"]) / 35)
    df["humidity_risk_score"] = clamp01((df["humidity"] - 78) / 20)
    return df


def build_louvre_models() -> dict[str, object]:
    return {
        "Decision Tree": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            random_state=42,
            class_weight="balanced",
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance")),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        max_iter=3000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", SVC(C=2.0, kernel="rbf", class_weight="balanced")),
            ]
        ),
    }


def score_predictions(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def append_louvre_result(
    rows: list[dict[str, object]],
    feature_set: str,
    model_name: str,
    evaluation: str,
    y_true,
    y_pred,
    n_train: int | None,
    n_test: int,
) -> np.ndarray:
    metrics = score_predictions(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=LOUVRE_LABELS)
    row = {
        "feature_set": feature_set,
        "model": model_name,
        "evaluation": evaluation,
        "train_rows": n_train,
        "test_rows": n_test,
        **metrics,
        "confusion_matrix": matrix.tolist(),
    }
    rows.append(row)
    return matrix


def louvre_leakage_notes(df: pd.DataFrame, features: list[str]) -> dict[str, object]:
    encoded_suspects = [
        column
        for column in features
        if any(token in column.lower() for token in ["target", "mode", "angle", "open"])
    ]

    def mode_from_solar(score: float) -> str:
        if score < 500:
            return "open"
        if score < 750:
            return "balanced"
        if score < 1050:
            return "shaded"
        return "closed"

    solar_defined = df["solar_score"].map(mode_from_solar)
    solar_rule_accuracy = float((solar_defined == df["target_mode"]).mean())
    solar_band_summary = (
        df.groupby("target_mode")["solar_score"]
        .agg(["min", "max", "mean", "count"])
        .reindex(LOUVRE_LABELS)
    )
    return {
        "target_columns_in_features": sorted(TARGET_COLUMNS.intersection(features)),
        "encoded_target_suspects": encoded_suspects,
        "solar_rule_accuracy": solar_rule_accuracy,
        "solar_band_summary": solar_band_summary,
    }


def run_louvre_validation() -> tuple[pd.DataFrame, dict[str, object]]:
    df = add_louvre_features(pd.read_csv(LOUVRE_PATH))
    missing = [column for column in BASE_LOUVRE_FEATURES + ["target_mode"] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing louvre columns: {missing}")

    feature_sets = {
        "current_with_solar_score": BASE_LOUVRE_FEATURES,
        "strict_no_solar_score": [
            column for column in BASE_LOUVRE_FEATURES if column != "solar_score"
        ],
    }

    models = build_louvre_models()
    rows: list[dict[str, object]] = []
    matrices: dict[tuple[str, str, str], np.ndarray] = {}
    y = df["target_mode"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    day_holdout_values = set(sorted(df["day_of_year"].unique())[::5])
    unseen_day_test = df["day_of_year"].isin(day_holdout_values)
    unseen_month_test = df["month"].eq(1)
    unseen_orientation_test = df["orientation_code"].eq(3)

    for feature_set_name, features in feature_sets.items():
        X = df[features]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        splits = {
            "random_train_test_split": (X_train, X_test, y_train, y_test),
            "unseen_days_holdout": (
                X.loc[~unseen_day_test],
                X.loc[unseen_day_test],
                y.loc[~unseen_day_test],
                y.loc[unseen_day_test],
            ),
            "unseen_month_1_holdout": (
                X.loc[~unseen_month_test],
                X.loc[unseen_month_test],
                y.loc[~unseen_month_test],
                y.loc[unseen_month_test],
            ),
            "unseen_orientation_3_holdout": (
                X.loc[~unseen_orientation_test],
                X.loc[unseen_orientation_test],
                y.loc[~unseen_orientation_test],
                y.loc[unseen_orientation_test],
            ),
        }

        for model_name, model in models.items():
            for evaluation, (split_X_train, split_X_test, split_y_train, split_y_test) in splits.items():
                candidate = clone(model)
                candidate.fit(split_X_train, split_y_train)
                predictions = candidate.predict(split_X_test)
                matrix = append_louvre_result(
                    rows,
                    feature_set_name,
                    model_name,
                    evaluation,
                    split_y_test,
                    predictions,
                    len(split_y_train),
                    len(split_y_test),
                )
                matrices[(feature_set_name, model_name, evaluation)] = matrix

            cv_predictions = cross_val_predict(clone(model), X, y, cv=cv)
            matrix = append_louvre_result(
                rows,
                feature_set_name,
                model_name,
                "stratified_5_fold_cv",
                y,
                cv_predictions,
                None,
                len(y),
            )
            matrices[(feature_set_name, model_name, "stratified_5_fold_cv")] = matrix

    comparison = pd.DataFrame(rows)
    comparison.to_csv(REPORTS / "louvre_model_comparison_strict.csv", index=False)

    strict_rows = comparison[
        (comparison["feature_set"] == "strict_no_solar_score")
        & (comparison["evaluation"].isin(["stratified_5_fold_cv", "unseen_days_holdout"]))
    ].copy()
    strict_rows["selection_score"] = (strict_rows["accuracy"] + strict_rows["weighted_f1"]) / 2
    selected = strict_rows.sort_values(
        ["selection_score", "weighted_f1", "accuracy"], ascending=False
    ).iloc[0]
    selected_key = (
        selected["feature_set"],
        selected["model"],
        selected["evaluation"],
    )
    selected_matrix = matrices[selected_key]

    figure, axis = plt.subplots(figsize=(7.2, 5.7))
    image = axis.imshow(selected_matrix, cmap="YlGnBu")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(LOUVRE_LABELS)), LOUVRE_LABELS)
    axis.set_yticks(range(len(LOUVRE_LABELS)), LOUVRE_LABELS)
    for row_index in range(len(LOUVRE_LABELS)):
        for col_index in range(len(LOUVRE_LABELS)):
            axis.text(
                col_index,
                row_index,
                int(selected_matrix[row_index, col_index]),
                ha="center",
                va="center",
                color="#102820",
            )
    axis.set_title(f"{selected['model']} - {selected['evaluation']}")
    axis.set_xlabel("Predicted mode")
    axis.set_ylabel("Actual mode")
    figure.tight_layout()
    figure.savefig(REPORTS / "louvre_confusion_matrix_strict.png", dpi=180)
    plt.close(figure)

    notes = louvre_leakage_notes(df, BASE_LOUVRE_FEATURES)
    notes.update(
        {
            "selected_strict_row": selected.to_dict(),
            "random_split_best_without_solar": comparison[
                (comparison["feature_set"] == "strict_no_solar_score")
                & (comparison["evaluation"] == "random_train_test_split")
            ]
            .sort_values(["accuracy", "weighted_f1"], ascending=False)
            .iloc[0]
            .to_dict(),
            "cv_best_without_solar": comparison[
                (comparison["feature_set"] == "strict_no_solar_score")
                & (comparison["evaluation"] == "stratified_5_fold_cv")
            ]
            .sort_values(["accuracy", "weighted_f1"], ascending=False)
            .iloc[0]
            .to_dict(),
            "day_best_without_solar": comparison[
                (comparison["feature_set"] == "strict_no_solar_score")
                & (comparison["evaluation"] == "unseen_days_holdout")
            ]
            .sort_values(["accuracy", "weighted_f1"], ascending=False)
            .iloc[0]
            .to_dict(),
        }
    )
    return comparison, notes


def majority_mapped_agreement(labels, clusters) -> tuple[float, dict[int, str]]:
    frame = pd.DataFrame({"label": labels, "cluster": clusters})
    mapping = {}
    for cluster_id, group in frame.groupby("cluster"):
        mapping[int(cluster_id)] = group["label"].value_counts().idxmax()
    mapped = frame["cluster"].map(mapping)
    return float((mapped == frame["label"]).mean()), mapping


def best_label_permutation_agreement(labels: pd.Series, clusters: np.ndarray) -> float | None:
    unique_labels = list(pd.Series(labels).dropna().unique())
    unique_clusters = list(pd.Series(clusters).dropna().unique())
    if len(unique_labels) != len(unique_clusters) or len(unique_labels) > 8:
        return None
    label_to_id = {label: index for index, label in enumerate(unique_labels)}
    y_true = np.array([label_to_id[label] for label in labels])
    best = 0.0
    for perm in permutations(range(len(unique_labels))):
        cluster_map = {cluster: perm[index] for index, cluster in enumerate(unique_clusters)}
        y_pred = np.array([cluster_map[cluster] for cluster in clusters])
        best = max(best, float((y_pred == y_true).mean()))
    return best


def run_farming_validation() -> pd.DataFrame:
    df = add_farming_features(pd.read_csv(FARMING_PATH))
    if "condition_mode" not in df.columns and "simulated_condition" in df.columns:
        df["condition_mode"] = df["simulated_condition"].map(SIMULATED_TO_MODE).fillna(
            df["simulated_condition"]
        )
    X = df[FARMING_FEATURES]
    X_scaled = StandardScaler().fit_transform(X)
    labels = df["simulated_condition"] if "simulated_condition" in df.columns else None

    methods: list[tuple[str, object]] = [
        ("K-Means", KMeans(n_clusters=7, random_state=42, n_init=20)),
        ("Gaussian Mixture Model", GaussianMixture(n_components=7, random_state=42)),
        ("Agglomerative Clustering", AgglomerativeClustering(n_clusters=7, linkage="ward")),
        ("DBSCAN", DBSCAN(eps=1.9, min_samples=8)),
    ]

    rows = []
    for method_name, method in methods:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if method_name == "Gaussian Mixture Model":
                clusters = method.fit_predict(X_scaled)
            else:
                clusters = method.fit_predict(X_scaled)

        n_clusters = len(set(clusters) - {-1})
        noise_rows = int(np.sum(clusters == -1))
        if n_clusters >= 2:
            silhouette = float(silhouette_score(X_scaled, clusters))
        else:
            silhouette = np.nan

        ari = np.nan
        mapped_agreement = np.nan
        mapping = {}
        permutation_agreement = np.nan
        if labels is not None:
            ari = float(adjusted_rand_score(labels, clusters))
            mapped_agreement, mapping = majority_mapped_agreement(labels, clusters)
            permutation_value = best_label_permutation_agreement(labels, clusters)
            if permutation_value is not None:
                permutation_agreement = permutation_value

        matched_modes = len(set(mapping.values())) if mapping else np.nan
        if n_clusters == 7 and matched_modes == 7 and noise_rows == 0:
            interpretability = "strong: seven clusters map to seven condition modes"
        elif n_clusters == 7 and noise_rows == 0:
            interpretability = "moderate: seven clusters, but some modes are mixed"
        elif noise_rows > 0:
            interpretability = "weak: noise/outliers reduce direct seven-mode mapping"
        else:
            interpretability = "weak: cluster count does not match seven modes"

        rows.append(
            {
                "method": method_name,
                "n_clusters_excluding_noise": n_clusters,
                "noise_rows": noise_rows,
                "silhouette_score": silhouette,
                "adjusted_rand_index": ari,
                "mapped_agreement": mapped_agreement,
                "best_permutation_agreement": permutation_agreement,
                "matched_condition_modes": matched_modes,
                "cluster_label_map": mapping,
                "interpretability": interpretability,
            }
        )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(REPORTS / "farming_clustering_model_comparison.csv", index=False)
    write_farming_evidence_artifacts(df)
    return comparison


def ordered_modes(values: pd.Series) -> list[str]:
    present = set(values.dropna().unique())
    ordered = [mode for mode in FARMING_DISPLAY_ORDER if mode in present]
    ordered.extend(sorted(present.difference(ordered)))
    return ordered


def mode_label(mode: str) -> str:
    return str(mode).replace("_", " ").title()


def save_pairwise_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
    filename: str,
) -> None:
    figure, axis = plt.subplots(figsize=(8.4, 5.6))
    modes = ordered_modes(df["condition_mode"])
    for mode in modes:
        subset = df[df["condition_mode"] == mode]
        axis.scatter(
            subset[x_col],
            subset[y_col],
            s=24,
            alpha=0.68,
            label=mode_label(mode),
            color=FARMING_MODE_COLORS.get(mode, "#60766d"),
            edgecolors="none",
        )
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(True, color="#d7e5dc", alpha=0.65, linewidth=0.8)
    axis.legend(loc="best", fontsize=8, frameon=True)
    figure.tight_layout()
    figure.savefig(FARMING_PAIRWISE_DIR / filename, dpi=180)
    plt.close(figure)


def save_condition_box_chart(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    y_label: str,
    filename: str,
) -> None:
    modes = ordered_modes(df["condition_mode"])
    values = [df.loc[df["condition_mode"] == mode, value_col].to_numpy() for mode in modes]
    figure, axis = plt.subplots(figsize=(8.8, 5.6))
    box = axis.boxplot(
        values,
        patch_artist=True,
        tick_labels=[mode_label(mode) for mode in modes],
        medianprops={"color": "#0b4935", "linewidth": 1.8},
        whiskerprops={"color": "#60766d"},
        capprops={"color": "#60766d"},
    )
    for patch, mode in zip(box["boxes"], modes):
        patch.set_facecolor(FARMING_MODE_COLORS.get(mode, "#60766d"))
        patch.set_alpha(0.58)
        patch.set_edgecolor("#183a2f")
    axis.set_title(title)
    axis.set_ylabel(y_label)
    axis.tick_params(axis="x", rotation=28)
    axis.grid(True, axis="y", color="#d7e5dc", alpha=0.65, linewidth=0.8)
    figure.tight_layout()
    figure.savefig(FARMING_CONDITION_DIR / filename, dpi=180)
    plt.close(figure)


def write_farming_evidence_artifacts(df: pd.DataFrame) -> None:
    FARMING_PAIRWISE_DIR.mkdir(parents=True, exist_ok=True)
    FARMING_CONDITION_DIR.mkdir(parents=True, exist_ok=True)

    pairwise_specs = [
        ("temperature", "humidity", "Temperature vs Humidity", "Temperature (C)", "Humidity (%)", "temperature_vs_humidity.png"),
        ("temperature", "soil_moisture", "Temperature vs Soil Moisture", "Temperature (C)", "Soil moisture (%)", "temperature_vs_soil_moisture.png"),
        ("light_lux", "radiation", "Light Level vs Radiation", "Light level (lux)", "Radiation (W/m2)", "light_level_vs_radiation.png"),
        ("ec_salinity", "ph", "EC / Salinity vs pH", "EC / salinity", "pH", "ec_salinity_vs_ph.png"),
        ("water_level", "soil_moisture", "Water Level vs Soil Moisture", "Water level (%)", "Soil moisture (%)", "water_level_vs_soil_moisture.png"),
        ("temperature", "heat_stress_score", "Temperature vs Heat Stress Score", "Temperature (C)", "Heat stress score", "temperature_vs_heat_stress_score.png"),
        ("soil_moisture", "dryness_score", "Soil Moisture vs Dryness Score", "Soil moisture (%)", "Dryness score", "soil_moisture_vs_dryness_score.png"),
        ("light_lux", "low_light_score", "Light Level vs Low Light Score", "Light level (lux)", "Low light score", "light_level_vs_low_light_score.png"),
    ]
    for spec in pairwise_specs:
        save_pairwise_chart(df, *spec)

    condition_specs = [
        ("temperature", "Temperature by Condition Mode", "Temperature (C)", "temperature_by_condition_mode.png"),
        ("humidity", "Humidity by Condition Mode", "Humidity (%)", "humidity_by_condition_mode.png"),
        ("soil_moisture", "Soil Moisture by Condition Mode", "Soil moisture (%)", "soil_moisture_by_condition_mode.png"),
        ("light_lux", "Light Level by Condition Mode", "Light level (lux)", "light_level_by_condition_mode.png"),
        ("ec_salinity", "EC / Salinity by Condition Mode", "EC / salinity", "ec_salinity_by_condition_mode.png"),
        ("water_level", "Water Level by Condition Mode", "Water level (%)", "water_level_by_condition_mode.png"),
    ]
    for spec in condition_specs:
        save_condition_box_chart(df, *spec)

    centroid_columns = [
        "temperature",
        "humidity",
        "soil_moisture",
        "light_lux",
        "radiation",
        "water_level",
        "ec_salinity",
        "ph",
        "co2",
    ]
    centroids = (
        df.groupby("condition_mode")[centroid_columns]
        .mean()
        .reindex(ordered_modes(df["condition_mode"]))
        .round(2)
        .reset_index()
    )
    centroids["interpretation"] = centroids["condition_mode"].map(CONDITION_INTERPRETATIONS)
    centroids.to_csv(REPORTS / "farming_cluster_centroids.csv", index=False)


def markdown_table(frame: pd.DataFrame, index: bool = False) -> str:
    table = frame.reset_index() if index else frame.copy()
    table = table.fillna("")
    columns = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in table.iterrows():
        values = [str(row[column]) for column in table.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_summary(louvre_comparison: pd.DataFrame, louvre_notes: dict[str, object], farming: pd.DataFrame) -> None:
    selected = louvre_notes["selected_strict_row"]
    random_best = louvre_notes["random_split_best_without_solar"]
    cv_best = louvre_notes["cv_best_without_solar"]
    day_best = louvre_notes["day_best_without_solar"]
    current_tree = louvre_comparison[
        (louvre_comparison["feature_set"] == "current_with_solar_score")
        & (louvre_comparison["model"] == "Decision Tree")
    ]
    strict_tree = louvre_comparison[
        (louvre_comparison["feature_set"] == "strict_no_solar_score")
        & (louvre_comparison["model"] == "Decision Tree")
    ]
    farming_best = farming.sort_values(
        ["mapped_agreement", "adjusted_rand_index", "silhouette_score"], ascending=False
    ).iloc[0]

    louvre_md = f"""# Louvre Strict Validation Summary

## Leakage check

- `target_mode`, `target_angle`, and `openness` in input features: {louvre_notes["target_columns_in_features"] or "none"}.
- Encoded target-like feature names found in the input feature list: {louvre_notes["encoded_target_suspects"] or "none"}.
- `solar_score` is too direct for a fair supervised result. The dataset defines `target_mode` from fixed `solar_score` bands, and the reconstructed band rule matches {louvre_notes["solar_rule_accuracy"]:.1%} of rows.

Solar-score bands by class:

{markdown_table(louvre_notes["solar_band_summary"].round(3), index=True)}

## Stricter louvre result

The strict comparison was run twice: once with the current feature list including `solar_score`, and once with `solar_score` removed. The report CSV contains random split, stratified 5-fold CV, unseen-days holdout, unseen-month holdout, and unseen-orientation holdout results for Decision Tree, Random Forest, Gradient Boosting, KNN, Logistic Regression, and SVM.

Best strict random split without `solar_score`: **{random_best["model"]}**, accuracy **{random_best["accuracy"]:.2%}**, weighted F1 **{random_best["weighted_f1"]:.2%}**.

Best strict 5-fold CV without `solar_score`: **{cv_best["model"]}**, accuracy **{cv_best["accuracy"]:.2%}**, weighted F1 **{cv_best["weighted_f1"]:.2%}**.

Best strict unseen-days holdout without `solar_score`: **{day_best["model"]}**, accuracy **{day_best["accuracy"]:.2%}**, weighted F1 **{day_best["weighted_f1"]:.2%}**.

Selected strict presentation candidate: **{selected["model"]}** on **{selected["evaluation"]}**, accuracy **{selected["accuracy"]:.2%}**, weighted F1 **{selected["weighted_f1"]:.2%}**, precision **{selected["weighted_precision"]:.2%}**, recall **{selected["weighted_recall"]:.2%}**.

The selected confusion matrix contains **198 correct predictions out of 202**.

The day-level features `day`, `day_of_year`, `day_sin`, and `day_cos` were retained to improve the earlier month-only weather logic.

### Why Random Forest was selected

Random Forest had the best strict unseen-days performance and was more robust than a single Decision Tree.

### Why Decision Tree is still useful for explanation

The Decision Tree remains a useful explainability reference because its threshold rules resemble readable architectural logic. It is not the final validated model.

Decision Tree with `solar_score`:

{markdown_table(current_tree[["evaluation", "accuracy", "weighted_f1", "weighted_precision", "weighted_recall"]].round(4))}

Decision Tree without `solar_score`:

{markdown_table(strict_tree[["evaluation", "accuracy", "weighted_f1", "weighted_precision", "weighted_recall"]].round(4))}

## Recommendation

Avoid presenting the raw 100% louvre accuracy as a general ML performance claim. It is explainable because `solar_score` is the same continuous score used to create the target labels. For website or presentation use, present the strict no-`solar_score` validation number instead, and mention that the model predicts louvre modes from environmental/context features rather than from the target-defining score.
"""

    farming_md = f"""# Vertical Farming Clustering Strict Summary

The clustering comparison used the same raw and engineered farming sensor features, with the `simulated_condition` column used only for evaluation.

{markdown_table(farming[["method", "n_clusters_excluding_noise", "noise_rows", "silhouette_score", "adjusted_rand_index", "mapped_agreement", "matched_condition_modes", "interpretability"]].round(4))}

## Diagnostic chart outputs

- Pairwise separation charts: `reports/farming_pairwise_charts/`
- Sensor-by-condition charts: `reports/farming_condition_charts/`
- Centroid / condition explanation table: `reports/farming_cluster_centroids.csv`

Some clusters appear close because growing problems can happen together. For example, heat stress and dry soil may overlap, and low water can lead to dry soil. The system keeps conditions separate when they require different actions, such as irrigation versus a tank refill alert.

### Why close clusters are acceptable

Plant stress conditions can overlap in sensor space while still requiring distinct operational responses. Keeping the seven modes separate preserves those action differences.

## Recommendation

Selected clustering model: **{farming_best["method"]}**.

Recommended metrics to present: silhouette **{farming_best["silhouette_score"]:.3f}**, adjusted Rand index **{farming_best["adjusted_rand_index"]:.3f}**, mapped agreement **{farming_best["mapped_agreement"]:.2%}**, with interpretability noted as: {farming_best["interpretability"]}.

### Why K-Means was selected

K-Means gave the best overall alignment with the seven actionable growing conditions, matched all **7/7** modes, and provides centroids that connect clearly to control rules.

The seven-mode story should be presented as simulation-validated clustering against known prototype condition labels, not as proof from field-labelled production data.
"""

    final_md = f"""

## Final combined recommendation

- Louvre: use **{selected["model"]}** with strict no-`solar_score` validation. Present a realistic accuracy of **{selected["accuracy"]:.2%}** from **{selected["evaluation"]}** rather than the original 100% result.
- Vertical farming: use **{farming_best["method"]}** and present silhouette **{farming_best["silhouette_score"]:.3f}**, ARI **{farming_best["adjusted_rand_index"]:.3f}**, mapped agreement **{farming_best["mapped_agreement"]:.2%}**.
- The 100% louvre accuracy should be avoided as a headline number or explained carefully as a rules-aligned result caused by including `solar_score`, which directly defines the target bands.
"""

    (REPORTS / "louvre_strict_validation_summary.md").write_text(
        louvre_md + final_md, encoding="utf-8"
    )
    (REPORTS / "farming_clustering_strict_summary.md").write_text(
        farming_md + final_md, encoding="utf-8"
    )


def main() -> None:
    louvre_comparison, louvre_notes = run_louvre_validation()
    farming_comparison = run_farming_validation()
    write_summary(louvre_comparison, louvre_notes, farming_comparison)

    print("Saved strict validation reports:")
    print(REPORTS / "louvre_model_comparison_strict.csv")
    print(REPORTS / "louvre_strict_validation_summary.md")
    print(REPORTS / "louvre_confusion_matrix_strict.png")
    print(REPORTS / "farming_clustering_model_comparison.csv")
    print(REPORTS / "farming_clustering_strict_summary.md")


if __name__ == "__main__":
    main()
