"""
XGBoost Solar PV Energy Forecasting

Location: Jiri, Nepal
System capacity: 1 MWp
Forecast horizon: One day ahead
Author: Rabin Prakash Dahal
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "jiri_solar_cleaned.csv"

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(
    DATA_FILE,
    parse_dates=["date"]
)

df = df.sort_values("date").reset_index(drop=True)

print("Dataset shape:", df.shape)
print("Start date:", df["date"].min())
print("End date:", df["date"].max())


# ==================================================
# 3. Feature selection
# ==================================================

features = [
    "solar_radiation",
    "temp",
    "humidity",
    "wind_speed",
    "rainfall",
    "energy_kwh",
    "energy_lag1",
    "energy_lag7",
    "energy_roll7",
    "month",
    "dayofyear",
    "day_sin",
    "day_cos"
]

target = "energy_target"

required_columns = features + [target, "date"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)


# ==================================================
# 4. Chronological split
# ==================================================

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Exclude boundary rows to avoid target overlap

train = df.iloc[:train_end - 1].copy()

val = df.iloc[
    train_end:val_end - 1
].copy()

test = df.iloc[val_end:].copy()

X_train = train[features]
y_train = train[target]

X_val = val[features]
y_val = val[target]

X_test = test[features]
y_test = test[target]

print("\nDATASET SPLIT")

for name, subset in [
    ("Training", train),
    ("Validation", val),
    ("Testing", test)
]:
    print(
        f"{name}: {len(subset)} samples | "
        f"{subset['date'].min().date()} to "
        f"{subset['date'].max().date()}"
    )


# ==================================================
# 5. XGBoost model
# ==================================================

model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=50,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# ==================================================
# 6. Model training
# ==================================================

print("\nTraining XGBoost model...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print("Training completed.")

print("Best iteration:", model.best_iteration)


# ==================================================
# 7. Predictions
# ==================================================

pred = model.predict(X_test)

pred = np.maximum(pred, 0)

# Persistence baseline

baseline = test["energy_kwh"].to_numpy()


# ==================================================
# 8. Evaluation function
# ==================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual, predicted
    )

    mean_actual = np.mean(actual)

    nmae = (
        100 * mae / mean_actual
        if mean_actual > 0 else np.nan
    )

    nrmse = (
        100 * rmse / mean_actual
        if mean_actual > 0 else np.nan
    )

    return {
        "MAE_kWh": float(mae),
        "RMSE_kWh": float(rmse),
        "R2": float(r2),
        "NMAE_percent": float(nmae),
        "NRMSE_percent": float(nrmse)
    }


# ==================================================
# 9. Model evaluation
# ==================================================

xgb_metrics = calculate_metrics(
    y_test, pred
)

baseline_metrics = calculate_metrics(
    y_test, baseline
)

baseline_rmse = baseline_metrics["RMSE_kWh"]

skill_score = (
    1 - xgb_metrics["RMSE_kWh"] / baseline_rmse
    if baseline_rmse > 0 else np.nan
)

xgb_metrics["RMSE_skill_score"] = float(
    skill_score
)

print("\n" + "=" * 50)
print("XGBOOST RESULTS")
print("=" * 50)

for key, value in xgb_metrics.items():
    print(f"{key:20s}: {value:.4f}")

print("\nPERSISTENCE BASELINE")

for key, value in baseline_metrics.items():
    print(f"{key:20s}: {value:.4f}")


# ==================================================
# 10. Save evaluation metrics
# ==================================================

metrics = {
    "XGBoost": xgb_metrics,
    "Persistence": baseline_metrics
}

with open(
    RESULTS_DIR / "xgb_metrics.json",
    "w"
) as f:

    json.dump(metrics, f, indent=4)


# ==================================================
# 11. Save predictions
# ==================================================

results = pd.DataFrame({
    "forecast_date":
        test["date"].to_numpy()
        + np.timedelta64(1, "D"),

    "actual_energy_kwh":
        y_test.to_numpy(),

    "predicted_energy_kwh":
        pred,

    "persistence_energy_kwh":
        baseline,

    "residual_kwh":
        y_test.to_numpy() - pred
})

results.to_csv(
    RESULTS_DIR / "xgb_test_predictions.csv",
    index=False
)


# ==================================================
# 12. Actual vs predicted time series
# ==================================================

plt.figure(figsize=(14, 6))

plt.plot(
    results["forecast_date"],
    results["actual_energy_kwh"],
    label="Physics-based reference",
    linewidth=1
)

plt.plot(
    results["forecast_date"],
    results["predicted_energy_kwh"],
    label="XGBoost prediction",
    linewidth=1,
    alpha=0.8
)

plt.xlabel("Date")
plt.ylabel("Daily energy (kWh)")
plt.title("XGBoost Solar PV Energy Forecast")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgb_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ==================================================
# 13. Scatter plot
# ==================================================

plt.figure(figsize=(7, 7))

plt.scatter(
    y_test,
    pred,
    alpha=0.4,
    s=15
)

minimum = min(y_test.min(), pred.min())
maximum = max(y_test.max(), pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Reference energy (kWh)")
plt.ylabel("Predicted energy (kWh)")

plt.title(
    f"XGBoost Prediction Performance\n"
    f"R² = {xgb_metrics['R2']:.3f}"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgb_scatter.png",
    dpi=300
)

plt.close()


# ==================================================
# 14. Feature importance
# ==================================================

importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE")
print(importance)

importance.to_csv(
    RESULTS_DIR / "xgb_feature_importance.csv",
    header=["importance"]
)

plt.figure(figsize=(10, 7))

importance.sort_values().plot(
    kind="barh"
)

plt.xlabel("Feature importance")
plt.title("XGBoost Feature Importance")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgb_feature_importance.png",
    dpi=300
)

plt.close()


# ==================================================
# 15. Residual distribution
# ==================================================

plt.figure(figsize=(9, 5))

plt.hist(
    results["residual_kwh"],
    bins=50,
    edgecolor="black",
    alpha=0.75
)

plt.xlabel("Prediction residual (kWh)")
plt.ylabel("Frequency")
plt.title("XGBoost Residual Distribution")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgb_residual_distribution.png",
    dpi=300
)

plt.close()


# ==================================================
# 16. Save trained model
# ==================================================

joblib.dump(
    model,
    BASE_DIR / "xgb_model.pkl"
)

joblib.dump(
    features,
    BASE_DIR / "xgb_features.pkl"
)

# Native XGBoost model format

model.save_model(
    BASE_DIR / "xgb_model.json"
)

print("\nModel saved successfully.")
print("Results directory:", RESULTS_DIR)
print("Figures directory:", FIGURES_DIR)
