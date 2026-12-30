"""
Recursive LSTM Solar PV Energy Forecasting

Location: Jiri, Nepal
System capacity: 1 MWp
Historical sequence: 30 days
Forecast horizon: 30 days
Weather scenario: Historical daily climatology

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import os
import json

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from tensorflow.keras.models import load_model


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "jiri_solar_cleaned.csv"

MODEL_FILE = BASE_DIR / "lstm_model.keras"

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

FORECAST_DAYS = 30

WEATHER_FEATURES = [
    "solar_radiation",
    "temp",
    "humidity",
    "wind_speed",
    "rainfall"
]


# ==================================================
# 2. Load historical data
# ==================================================

df = pd.read_csv(
    DATA_FILE,
    parse_dates=["date"]
)

df = df.sort_values("date").reset_index(drop=True)

print("Historical records:", len(df))
print("Start date:", df["date"].min())
print("End date:", df["date"].max())


# ==================================================
# 3. Load trained model and preprocessing objects
# ==================================================

model = load_model(
    MODEL_FILE,
    compile=False
)

feature_scaler = joblib.load(
    BASE_DIR / "lstm_feature_scaler.pkl"
)

target_scaler = joblib.load(
    BASE_DIR / "lstm_target_scaler.pkl"
)

features = joblib.load(
    BASE_DIR / "lstm_features.pkl"
)

with open(
    BASE_DIR / "lstm_metadata.json",
    "r"
) as f:

    metadata = json.load(f)

SEQ_LEN = metadata["sequence_length"]

print("\nSequence length:", SEQ_LEN)
print("Number of features:", len(features))

print("\nModel features:")

for feature in features:
    print(" -", feature)


# ==================================================
# 4. Validate input data
# ==================================================

missing_columns = [
    feature for feature in features
    if feature not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if len(df) < SEQ_LEN:

    raise ValueError(
        "Insufficient historical observations."
    )

recent_dates = df["date"].tail(
    SEQ_LEN
).to_numpy(dtype="datetime64[D]")

if not np.all(
    np.diff(recent_dates)
    == np.timedelta64(1, "D")
):

    raise ValueError(
        "Historical sequence contains missing days."
    )


# ==================================================
# 5. Historical weather climatology
# ==================================================

df["calendar_month"] = df["date"].dt.month
df["calendar_day"] = df["date"].dt.day

climatology = df.groupby(
    ["calendar_month", "calendar_day"]
)[WEATHER_FEATURES].mean()

monthly_climatology = df.groupby(
    "calendar_month"
)[WEATHER_FEATURES].mean()


def get_weather(date):

    key = (
        date.month,
        date.day
    )

    if key in climatology.index:

        weather = climatology.loc[key]

    else:

        weather = monthly_climatology.loc[
            date.month
        ]

    return weather.to_dict()


# ==================================================
# 6. Initialize historical sequence
# ==================================================

current_seq = df[features].tail(
    SEQ_LEN
).copy().reset_index(drop=True)

current_date = pd.Timestamp(
    df["date"].iloc[-1]
)

predictions = []


# ==================================================
# 7. Recursive 30-day forecasting
# ==================================================

print("\nGenerating 30-day LSTM forecast...")

for step in range(1, FORECAST_DAYS + 1):

    # ----------------------------------------------
    # Scale historical input sequence
    # ----------------------------------------------

    scaled_sequence = feature_scaler.transform(
        current_seq[features]
    )

    X = np.expand_dims(
        scaled_sequence,
        axis=0
    ).astype(np.float32)

    # ----------------------------------------------
    # Predict next-day scaled energy
    # ----------------------------------------------

    pred_scaled = model.predict(
        X,
        verbose=0
    )[0, 0]

    # ----------------------------------------------
    # Convert prediction back to kWh
    # ----------------------------------------------

    prediction = target_scaler.inverse_transform(
        np.array([[pred_scaled]])
    )[0, 0]

    prediction = max(
        float(prediction),
        0.0
    )

    # ----------------------------------------------
    # Forecast date
    # ----------------------------------------------

    forecast_date = (
        current_date
        + pd.Timedelta(days=1)
    )

    predictions.append({

        "date": forecast_date,

        "forecast_horizon_days": step,

        "energy_forecast_kwh": prediction

    })

    print(
        f"Day {step:02d} | "
        f"{forecast_date.date()} | "
        f"{prediction:.2f} kWh"
    )

    # ----------------------------------------------
    # Estimate future meteorological conditions
    # ----------------------------------------------

    future_weather = get_weather(
        forecast_date
    )

    new_row = future_weather.copy()

    # Predicted energy becomes historical input

    new_row["energy_kwh"] = prediction

    # Update seasonal features

    new_row["day_sin"] = np.sin(
        2 * np.pi
        * (forecast_date.dayofyear - 1)
        / 365.25
    )

    new_row["day_cos"] = np.cos(
        2 * np.pi
        * (forecast_date.dayofyear - 1)
        / 365.25
    )

    # ----------------------------------------------
    # Update the 30-day sequence
    # ----------------------------------------------

    new_row_df = pd.DataFrame(
        [new_row],
        columns=features
    )

    current_seq = pd.concat(
        [
            current_seq.iloc[1:],
            new_row_df
        ],
        ignore_index=True
    )

    current_date = forecast_date


# ==================================================
# 8. Export forecast
# ==================================================

out = pd.DataFrame(predictions)

out.to_csv(
    BASE_DIR / "lstm_forecast_30days.csv",
    index=False
)

out.to_csv(
    RESULTS_DIR / "lstm_forecast_30days.csv",
    index=False
)


# ==================================================
# 9. Forecast statistics
# ==================================================

print("\n" + "=" * 50)
print("30-DAY LSTM FORECAST SUMMARY")
print("=" * 50)

print(
    "Forecast start:",
    out["date"].min().date()
)

print(
    "Forecast end:",
    out["date"].max().date()
)

print(
    f"Mean daily energy: "
    f"{out['energy_forecast_kwh'].mean():.2f} kWh"
)

print(
    f"Minimum daily energy: "
    f"{out['energy_forecast_kwh'].min():.2f} kWh"
)

print(
    f"Maximum daily energy: "
    f"{out['energy_forecast_kwh'].max():.2f} kWh"
)

print(
    f"Total 30-day energy: "
    f"{out['energy_forecast_kwh'].sum()/1000:.2f} MWh"
)


# ==================================================
# 10. Historical and forecast visualization
# ==================================================

history = df.tail(60)

plt.figure(figsize=(14, 6))

plt.plot(
    history["date"],
    history["energy_kwh"],
    label="Historical reference energy",
    linewidth=1.5
)

plt.plot(
    out["date"],
    out["energy_forecast_kwh"],
    linestyle="--",
    marker="o",
    markersize=3,
    linewidth=2,
    label="LSTM forecast"
)

plt.axvline(
    df["date"].max(),
    linestyle=":",
    label="Forecast origin"
)

plt.xlabel("Date")
plt.ylabel("Daily energy (kWh)")

plt.title(
    "30-Day LSTM Solar PV Energy Forecast — Jiri, Nepal"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "lstm_forecast_30days.png",
    dpi=300
)

plt.close()

print("\nLSTM forecast saved successfully.")
