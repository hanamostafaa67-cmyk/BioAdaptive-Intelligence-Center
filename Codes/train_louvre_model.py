"""Compare supervised louvre classifiers and save the selected model bundle."""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "louvre_dataset.csv"
CLEAN_PATH = ROOT / "data" / "louvre_clean.csv"
MODEL_PATH = ROOT / "models" / "louvre_model_bundle.pkl"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

FEATURES = [
    "month", "day", "day_of_year", "day_sin", "day_cos", "hour",
    "orientation_code", "sun_altitude", "sun_azimuth", "radiation",
    "daylight", "outdoor_temperature", "panel_row", "panel_column",
    "solar_score", "heat_risk", "glare_risk", "west_afternoon_risk",
    "summer_risk",
]
LABELS = ["open", "balanced", "shaded", "closed"]


def build_models():
    return {
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=8, random_state=42, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance")),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(C=2.0, kernel="rbf", class_weight="balanced")),
        ]),
    }


def select_model(results):
    """Prefer an interpretable tree when its predictive quality is competitive."""
    best_score = max((row["accuracy"] + row["weighted_f1"]) / 2 for row in results)
    tree = next(row for row in results if row["model"] == "Decision Tree")
    tree_score = (tree["accuracy"] + tree["weighted_f1"]) / 2
    if best_score - tree_score <= 0.02:
        return "Decision Tree", "Selected for comparable accuracy/F1 and the clearest threshold-based architectural explanation."
    winner = max(results, key=lambda row: (row["accuracy"] + row["weighted_f1"], row["cv_accuracy"]))
    return winner["model"], "Selected for the strongest combined test accuracy, weighted F1-score, and cross-validation result."


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing file: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = FEATURES[:14] + ["target_angle", "target_mode", "openness", "solar_score"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Run Codes/add_louvre_day_features.py first.")

    df = df.dropna().copy()
    df["heat_risk"] = df["radiation"] * 0.6 + df["outdoor_temperature"] * 10
    df["glare_risk"] = (df["daylight"] > 800).astype(int)
    df["west_afternoon_risk"] = ((df["orientation_code"] == 3) & (df["hour"] >= 13)).astype(int)
    df["summer_risk"] = df["month"].isin([5, 6, 7, 8, 9]).astype(int)
    df.to_csv(CLEAN_PATH, index=False)

    X = df[FEATURES]
    y = df["target_mode"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = build_models()
    results = []
    predictions = {}
    fitted_models = {}
    for name, candidate in models.items():
        candidate.fit(X_train, y_train)
        prediction = candidate.predict(X_test)
        fitted_models[name] = candidate
        predictions[name] = prediction
        results.append({
            "model": name,
            "accuracy": float(accuracy_score(y_test, prediction)),
            "weighted_f1": float(f1_score(y_test, prediction, average="weighted", zero_division=0)),
            "weighted_precision": float(precision_score(y_test, prediction, average="weighted", zero_division=0)),
            "weighted_recall": float(recall_score(y_test, prediction, average="weighted", zero_division=0)),
            "cv_accuracy": float(cross_val_score(candidate, X, y, cv=cv, scoring="accuracy").mean()),
        })

    selected_name, selection_reason = select_model(results)
    selected_model = fitted_models[selected_name]
    selected_prediction = predictions[selected_name]
    selected_metrics = next(row for row in results if row["model"] == selected_name)
    matrix = confusion_matrix(y_test, selected_prediction, labels=LABELS)

    comparison = pd.DataFrame(results).sort_values(
        ["weighted_f1", "accuracy", "cv_accuracy"], ascending=False
    )
    comparison.to_csv(REPORTS / "louvre_model_comparison.csv", index=False)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        REPORTS / "louvre_selected_confusion_matrix.csv"
    )

    figure, axis = plt.subplots(figsize=(7, 5.5))
    image = axis.imshow(matrix, cmap="YlGnBu")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(LABELS)), LABELS)
    axis.set_yticks(range(len(LABELS)), LABELS)
    for row in range(len(LABELS)):
        for column in range(len(LABELS)):
            axis.text(column, row, matrix[row, column], ha="center", va="center", color="#102820")
    axis.set_title(f"{selected_name} Confusion Matrix")
    axis.set_xlabel("Predicted mode")
    axis.set_ylabel("Actual mode")
    figure.tight_layout()
    figure.savefig(REPORTS / "louvre_selected_confusion_matrix.png", dpi=180)
    plt.close(figure)

    evaluation = {
        "selected_model": selected_name,
        "selection_reason": selection_reason,
        "labels": LABELS,
        "selected_metrics": selected_metrics,
        "confusion_matrix": matrix.tolist(),
        "comparison": results,
        "test_rows": int(len(y_test)),
        "training_rows": int(len(y_train)),
    }
    (REPORTS / "louvre_model_evaluation.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )

    bundle = {
        "features": FEATURES,
        "model": selected_model,
        "angle_map": {"open": 15, "balanced": 35, "shaded": 60, "closed": 80},
        "openness_map": {"open": 85, "balanced": 65, "shaded": 40, "closed": 20},
        "metrics": {
            "accuracy": selected_metrics["accuracy"],
            "weighted_f1": selected_metrics["weighted_f1"],
            "weighted_precision": selected_metrics["weighted_precision"],
            "weighted_recall": selected_metrics["weighted_recall"],
            "cv_accuracy": selected_metrics["cv_accuracy"],
        },
        "selected_model_name": selected_name,
        "selection_reason": selection_reason,
        "model_comparison": results,
        "confusion_matrix": matrix.tolist(),
        "class_labels": LABELS,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected: {selected_name}")
    print(selection_reason)
    print(f"Saved bundle: {MODEL_PATH}")
    print(f"Saved reports: {REPORTS}")


if __name__ == "__main__":
    main()
