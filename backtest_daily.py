"""
30-Day Rolling-Origin Solar PV Forecast Backtesting

Models:
    1. XGBoost
    2. LSTM
    3. Persistence
    4. Historical climatology

Author: Rabin Prakash Dahal
Location: Jiri, Nepal
Plant capacity: 1 MWp
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results_daily"
FIGURES_DIR = BASE_DIR / "figures_daily"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

FORECAST_HORIZON = 30
ORIGIN_STEP = 1

WEATHER_FEATURES = [
    "solar_radiation",
    "temp",
    "humidity",
    "wind_speed",
    "rainfall"
]

MODEL_NAMES = [
    "XGBoost",
    "LSTM",
    "Persistence",
    "Climatology"
]

COLORS = {
    "XGBoost": "royalblue",
    "LSTM": "darkorange",
    "Persistence": "gray",
    "Climatology": "seagreen"
}


# ==================================================
# 2. LOAD HISTORICAL DATA
# ==================================================

print("\nLoading historical dataset...")

df = pd.read_csv(
    BASE_DIR / "jiri_solar_cleaned.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():

    raise ValueError("Duplicate historical dates found.")

df = df.set_index("date")

# Reference energy indexed by its target date.
# energy_target represents the next day's energy.

reference = pd.Series(
    df["energy_target"].to_numpy(),
    index=df.index + pd.Timedelta(days=1),
    name="reference_energy"
)

print("Historical records:", len(df))

print(
    "Historical period:",
    df.index.min().date(),
    "to",
    df.index.max().date()
)


# ==================================================
# 3. LOAD TRAINED MODELS
# ==================================================

print("\nLoading trained models...")

xgb_model = joblib.load(
    BASE_DIR / "xgb_model.pkl"
)

xgb_features = list(joblib.load(
    BASE_DIR / "xgb_features.pkl"
))

lstm_model = tf.keras.models.load_model(
    BASE_DIR / "lstm_model.keras",
    compile=False
)

lstm_feature_scaler = joblib.load(
    BASE_DIR / "lstm_feature_scaler.pkl"
)

lstm_target_scaler = joblib.load(
    BASE_DIR / "lstm_target_scaler.pkl"
)

with open(BASE_DIR / "lstm_metadata.json") as f:

    metadata = json.load(f)

lstm_features = metadata["features"]

SEQUENCE_LENGTH = metadata["sequence_length"]

print("XGBoost features:", len(xgb_features))
print("LSTM features:", len(lstm_features))
print("LSTM sequence length:", SEQUENCE_LENGTH)


# ==================================================
# 4. IDENTIFY COMMON TEST PERIOD
# ==================================================

xgb_test = pd.read_csv(
    RESULTS_DIR / "xgb_test_predictions.csv",
    parse_dates=["forecast_date"]
)

lstm_test = pd.read_csv(
    RESULTS_DIR / "lstm_test_predictions.csv",
    parse_dates=["forecast_date"]
)

common_test_dates = pd.DatetimeIndex(

    sorted(
        set(xgb_test["forecast_date"])
        .intersection(lstm_test["forecast_date"])
    )

)

if len(common_test_dates) == 0:

    raise ValueError("No common test dates found.")

TEST_START = common_test_dates.min()
TEST_END = common_test_dates.max()

common_test_set = set(common_test_dates)

print(
    "\nTest period:",
    TEST_START.date(),
    "to",
    TEST_END.date()
)


# ==================================================
# 5. SEASONAL FEATURES
# ==================================================

def seasonal_features(date):

    day = date.dayofyear

    angle = (
        2 * np.pi * (day - 1) / 365.25
    )

    return {

        "month": date.month,

        "dayofyear": day,

        "year": date.year,

        "day_sin": np.sin(angle),

        "day_cos": np.cos(angle)

    }


# ==================================================
# 6. HISTORICAL CLIMATOLOGY
# ==================================================

def build_climatology(history):

    """
    Calculate climatology using observations
    available at the forecast origin only.
    """

    history = history.copy()

    history["calendar_month"] = history.index.month

    history["calendar_day"] = history.index.day

    columns = WEATHER_FEATURES + ["energy_kwh"]

    daily = history.groupby(
        ["calendar_month", "calendar_day"]
    )[columns].mean()

    monthly = history.groupby(
        "calendar_month"
    )[columns].mean()

    return daily, monthly


def climatology_for_date(date, daily, monthly):

    key = (date.month, date.day)

    if key in daily.index:

        return daily.loc[key]

    return monthly.loc[date.month]


# ==================================================
# 7. RECURSIVE XGBOOST FORECAST
# ==================================================

def forecast_xgboost(
    origin,
    history,
    daily_climatology,
    monthly_climatology
):

    current = history.iloc[-1].to_dict()

    energy_history = deque(

        history["energy_kwh"].tail(30).tolist(),

        maxlen=30

    )

    predictions = []

    for horizon in range(
        1, FORECAST_HORIZON + 1
    ):

        X = pd.DataFrame(
            [current],
            columns=xgb_features
        )

        prediction = float(
            xgb_model.predict(X)[0]
        )

        prediction = max(0.0, prediction)

        predictions.append(prediction)

        forecast_date = (
            origin + pd.Timedelta(days=horizon)
        )

        energy_history.append(prediction)

        weather = climatology_for_date(
            forecast_date,
            daily_climatology,
            monthly_climatology
        )

        for feature in WEATHER_FEATURES:

            current[feature] = float(
                weather[feature]
            )

        current["energy_kwh"] = energy_history[-1]

        current["energy_lag1"] = energy_history[-2]

        current["energy_lag7"] = energy_history[-8]

        current["energy_roll7"] = np.mean(
            list(energy_history)[-7:]
        )

        current.update(
            seasonal_features(forecast_date)
        )

    return np.array(predictions)


# ==================================================
# 8. RECURSIVE LSTM FORECAST
# ==================================================

def forecast_lstm(
    origin,
    history,
    daily_climatology,
    monthly_climatology
):

    sequence = history[
        lstm_features
    ].tail(SEQUENCE_LENGTH).copy()

    predictions = []

    for horizon in range(
        1, FORECAST_HORIZON + 1
    ):

        scaled = lstm_feature_scaler.transform(
            sequence
        )

        X = scaled.reshape(

            1,

            SEQUENCE_LENGTH,

            len(lstm_features)

        ).astype(np.float32)

        # Direct inference avoids repeated
        # model.predict() overhead.

        scaled_prediction = lstm_model(
            X,
            training=False
        ).numpy()

        prediction = float(

            lstm_target_scaler.inverse_transform(
                scaled_prediction.reshape(-1, 1)
            )[0, 0]

        )

        prediction = max(0.0, prediction)

        predictions.append(prediction)

        forecast_date = (
            origin + pd.Timedelta(days=horizon)
        )

        weather = climatology_for_date(
            forecast_date,
            daily_climatology,
            monthly_climatology
        )

        new_row = {

            feature: float(weather[feature])

            for feature in WEATHER_FEATURES

        }

        new_row["energy_kwh"] = prediction

        new_row.update(
            seasonal_features(forecast_date)
        )

        new_row = pd.DataFrame(
            [new_row],
            columns=lstm_features
        )

        sequence = pd.concat(

            [sequence.iloc[1:], new_row],

            ignore_index=True

        )

    return np.array(predictions)


# ==================================================
# 9. GENERATE VALID FORECAST ORIGINS
# ==================================================

first_origin = (
    TEST_START - pd.Timedelta(days=1)
)

last_origin = (
    TEST_END
    - pd.Timedelta(days=FORECAST_HORIZON)
)

candidate_origins = pd.date_range(

    first_origin,

    last_origin,

    freq=f"{ORIGIN_STEP}D"

)

origins = []

for origin in candidate_origins:

    required_history = pd.date_range(

        end=origin,

        periods=max(SEQUENCE_LENGTH, 30),

        freq="D"

    )

    forecast_dates = pd.date_range(

        origin + pd.Timedelta(days=1),

        periods=FORECAST_HORIZON,

        freq="D"

    )

    valid_history = required_history.isin(
        df.index
    ).all()

    valid_reference = forecast_dates.isin(
        reference.index
    ).all()

    valid_test = all(

        date in common_test_set

        for date in forecast_dates

    )

    if (
        valid_history
        and valid_reference
        and valid_test
    ):

        origins.append(origin)

if not origins:

    raise ValueError("No valid forecast origins found.")

print("\nValid forecast origins:", len(origins))

print(
    "First origin:",
    origins[0].date()
)

print(
    "Last origin:",
    origins[-1].date()
)


# ==================================================
# 10. RUN ROLLING-ORIGIN BACKTEST
# ==================================================

records = []

print("\nStarting 30-day backtesting...\n")

for index, origin in enumerate(origins, start=1):

    # No future observations are included.

    history = df.loc[:origin].copy()

    daily, monthly = build_climatology(history)

    dates = pd.date_range(

        origin + pd.Timedelta(days=1),

        periods=FORECAST_HORIZON,

        freq="D"

    )

    xgb_predictions = forecast_xgboost(

        origin,

        history,

        daily,

        monthly

    )

    lstm_predictions = forecast_lstm(

        origin,

        history,

        daily,

        monthly

    )

    persistence_predictions = np.full(

        FORECAST_HORIZON,

        history["energy_kwh"].iloc[-1]

    )

    climatology_predictions = np.array([

        climatology_for_date(
            date,
            daily,
            monthly
        )["energy_kwh"]

        for date in dates

    ])

    # Future reference values are accessed
    # only after forecasts have been generated.

    actual = reference.loc[dates].to_numpy()

    for i, date in enumerate(dates):

        records.append({

            "forecast_origin": origin,

            "forecast_date": date,

            "horizon": i + 1,

            "Reference": actual[i],

            "XGBoost": xgb_predictions[i],

            "LSTM": lstm_predictions[i],

            "Persistence": persistence_predictions[i],

            "Climatology": climatology_predictions[i]

        })

    if index % 10 == 0 or index == len(origins):

        print(

            f"Completed {index}/{len(origins)} "

            f"origins | {origin.date()}",

            flush=True

        )

predictions = pd.DataFrame(records)

predictions.to_csv(

    RESULTS_DIR / "backtest_30days_predictions.csv",

    index=False

)

print("\nTotal forecast observations:", len(predictions))


# ==================================================
# 11. EVALUATION FUNCTION
# ==================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    mean_actual = np.mean(actual)

    return {

        "MAE_kWh": float(mae),

        "RMSE_kWh": float(rmse),

        "R2": float(r2),

        "NMAE_percent": float(
            100 * mae / mean_actual
        ),

        "NRMSE_percent": float(
            100 * rmse / mean_actual
        )

    }


# ==================================================
# 12. METRICS BY FORECAST HORIZON
# ==================================================

horizon_records = []

for horizon in range(
    1, FORECAST_HORIZON + 1
):

    subset = predictions[
        predictions["horizon"] == horizon
    ]

    actual = subset["Reference"]

    persistence_rmse = np.sqrt(

        mean_squared_error(
            actual,
            subset["Persistence"]
        )

    )

    climatology_rmse = np.sqrt(

        mean_squared_error(
            actual,
            subset["Climatology"]
        )

    )

    for model in MODEL_NAMES:

        metrics = calculate_metrics(
            actual,
            subset[model]
        )

        metrics["RMSE_skill_persistence"] = (

            1 - metrics["RMSE_kWh"]
            / persistence_rmse

        )

        metrics["RMSE_skill_climatology"] = (

            1 - metrics["RMSE_kWh"]
            / climatology_rmse

        )

        horizon_records.append({

            "horizon": horizon,

            "model": model,

            "samples": len(subset),

            **metrics

        })

horizon_metrics = pd.DataFrame(
    horizon_records
)

horizon_metrics.to_csv(

    RESULTS_DIR / "backtest_30days_horizon_metrics.csv",

    index=False

)


# ==================================================
# 13. OVERALL DAILY FORECAST METRICS
# ==================================================

overall_records = []

actual = predictions["Reference"]

persistence_rmse = np.sqrt(

    mean_squared_error(
        actual,
        predictions["Persistence"]
    )

)

climatology_rmse = np.sqrt(

    mean_squared_error(
        actual,
        predictions["Climatology"]
    )

)

for model in MODEL_NAMES:

    metrics = calculate_metrics(

        actual,

        predictions[model]

    )

    metrics["RMSE_skill_persistence"] = (

        1 - metrics["RMSE_kWh"]
        / persistence_rmse

    )

    metrics["RMSE_skill_climatology"] = (

        1 - metrics["RMSE_kWh"]
        / climatology_rmse

    )

    overall_records.append({

        "model": model,

        **metrics

    })

overall_metrics = pd.DataFrame(
    overall_records
)

overall_metrics.to_csv(

    RESULTS_DIR / "backtest_30days_overall_metrics.csv",

    index=False

)


# ==================================================
# 14. CUMULATIVE 30-DAY ENERGY METRICS
# ==================================================

cumulative = predictions.groupby(
    "forecast_origin"
)[["Reference"] + MODEL_NAMES].sum()

cumulative_records = []

for model in MODEL_NAMES:

    metrics = calculate_metrics(

        cumulative["Reference"],

        cumulative[model]

    )

    cumulative_records.append({

        "model": model,

        **metrics

    })

cumulative_metrics = pd.DataFrame(
    cumulative_records
)

cumulative_metrics.to_csv(

    RESULTS_DIR / "backtest_30days_cumulative_metrics.csv",

    index=False

)

cumulative.to_csv(

    RESULTS_DIR / "backtest_30days_cumulative_energy.csv"

)


# ==================================================
# 15. SAVE EXPERIMENT METADATA
# ==================================================

experiment = {

    "forecast_horizon_days": FORECAST_HORIZON,

    "origin_step_days": ORIGIN_STEP,

    "number_of_origins": len(origins),

    "forecast_observations": len(predictions),

    "first_origin": str(origins[0].date()),

    "last_origin": str(origins[-1].date()),

    "test_start": str(TEST_START.date()),

    "test_end": str(TEST_END.date()),

    "sequence_length": SEQUENCE_LENGTH,

    "weather_method": "Historical climatology",

    "reference": "Physics-based PV energy estimates",

    "models_retrained": False

}

with open(

    RESULTS_DIR / "backtest_30days_metadata.json",

    "w"

) as f:

    json.dump(experiment, f, indent=4)


# ==================================================
# 16. SCIENTIFIC FIGURES
# ==================================================

plt.rcParams.update({

    "font.size": 12,

    "axes.labelsize": 13,

    "axes.titlesize": 15,

    "legend.fontsize": 11

})


# --------------------------------------------------
# Figure 1: RMSE vs forecast horizon
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for model in MODEL_NAMES:

    subset = horizon_metrics[
        horizon_metrics["model"] == model
    ]

    ax.plot(

        subset["horizon"],

        subset["RMSE_kWh"],

        label=model,

        color=COLORS[model],

        linewidth=2

    )

ax.set_xlabel("Forecast Horizon (Days)")
ax.set_ylabel("RMSE (kWh)")
ax.set_title("Forecast Error vs Prediction Horizon")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES_DIR / "backtest_rmse_vs_horizon.png",

    dpi=300

)

plt.close(fig)


# --------------------------------------------------
# Figure 2: MAE vs forecast horizon
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for model in MODEL_NAMES:

    subset = horizon_metrics[
        horizon_metrics["model"] == model
    ]

    ax.plot(

        subset["horizon"],

        subset["MAE_kWh"],

        label=model,

        color=COLORS[model],

        linewidth=2

    )

ax.set_xlabel("Forecast Horizon (Days)")
ax.set_ylabel("MAE (kWh)")
ax.set_title("Mean Absolute Error vs Forecast Horizon")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES_DIR / "backtest_mae_vs_horizon.png",

    dpi=300

)

plt.close(fig)


# --------------------------------------------------
# Figure 3: Skill relative to persistence
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for model in MODEL_NAMES:

    subset = horizon_metrics[
        horizon_metrics["model"] == model
    ]

    ax.plot(

        subset["horizon"],

        100 * subset["RMSE_skill_persistence"],

        label=model,

        color=COLORS[model],

        linewidth=2

    )

ax.axhline(
    0,
    color="black",
    linestyle="--"
)

ax.set_xlabel("Forecast Horizon (Days)")
ax.set_ylabel("RMSE Skill Score (%)")
ax.set_title("Forecast Skill Relative to Persistence")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES_DIR / "backtest_skill_persistence.png",

    dpi=300

)

plt.close(fig)


# --------------------------------------------------
# Figure 4: Skill relative to climatology
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for model in MODEL_NAMES:

    subset = horizon_metrics[
        horizon_metrics["model"] == model
    ]

    ax.plot(

        subset["horizon"],

        100 * subset["RMSE_skill_climatology"],

        label=model,

        color=COLORS[model],

        linewidth=2

    )

ax.axhline(
    0,
    color="black",
    linestyle="--"
)

ax.set_xlabel("Forecast Horizon (Days)")
ax.set_ylabel("RMSE Skill Score (%)")
ax.set_title("Forecast Skill Relative to Climatology")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES_DIR / "backtest_skill_climatology.png",

    dpi=300

)

plt.close(fig)


# --------------------------------------------------
# Figure 5: Overall model comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

positions = np.arange(len(MODEL_NAMES))

width = 0.35

ax.bar(

    positions - width / 2,

    overall_metrics["MAE_kWh"],

    width,

    label="MAE"

)

ax.bar(

    positions + width / 2,

    overall_metrics["RMSE_kWh"],

    width,

    label="RMSE"

)

ax.set_xticks(positions)
ax.set_xticklabels(MODEL_NAMES)
ax.set_ylabel("Error (kWh)")
ax.set_title("Overall 30-Day Forecast Performance")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(

    FIGURES_DIR / "backtest_model_comparison.png",

    dpi=300

)

plt.close(fig)


# --------------------------------------------------
# Figure 6: Cumulative energy comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(

    cumulative.index,

    cumulative["Reference"] / 1000,

    color="black",

    label="Reference",

    linewidth=2

)

for model in MODEL_NAMES:

    ax.plot(

        cumulative.index,

        cumulative[model] / 1000,

        label=model,

        color=COLORS[model],

        alpha=0.8

    )

ax.set_xlabel("Forecast Origin")
ax.set_ylabel("30-Day Energy (MWh)")
ax.set_title("Cumulative 30-Day Energy Prediction")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(

    FIGURES_DIR / "backtest_cumulative_energy.png",

    dpi=300

)

plt.close(fig)


# ==================================================
# 17. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)

print("OVERALL DAILY FORECAST PERFORMANCE")

print("=" * 70)

print(

    overall_metrics.round(4).to_string(index=False)

)

print("\n" + "=" * 70)

print("CUMULATIVE 30-DAY ENERGY PERFORMANCE")

print("=" * 70)

print(

    cumulative_metrics.round(4).to_string(index=False)

)

print("\n" + "=" * 70)

print("SELECTED FORECAST HORIZONS")

print("=" * 70)

print(

    horizon_metrics[

        horizon_metrics["horizon"].isin(
            [1, 7, 14, 21, 30]
        )

    ][[

        "horizon",

        "model",

        "MAE_kWh",

        "RMSE_kWh",

        "R2"

    ]].round(4).to_string(index=False)

)

print("\nBacktesting completed successfully.")

print("Results saved in:", RESULTS_DIR)

print("Figures saved in:", FIGURES_DIR)
