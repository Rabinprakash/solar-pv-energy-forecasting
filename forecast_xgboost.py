"""
Recursive XGBoost Solar PV Energy Forecasting

Location: Jiri, Nepal
System capacity: 1 MWp
Forecast horizon: 30 days
Weather scenario: Historical daily climatology

Author: Rabin Prakash Dahal
"""

from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "jiri_solar_cleaned.csv"

MODEL_FILE = BASE_DIR / "xgb_model.pkl"

FEATURE_FILE = BASE_DIR / "xgb_features.pkl"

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

if len(df) < 30:
    raise ValueError("Insufficient historical data.")

print("Historical records:", len(df))
print("Start date:", df["date"].min())
print("End date:", df["date"].max())


# ==================================================
# 3. Load trained XGBoost model
# ==================================================

model = joblib.load(MODEL_FILE)

features = joblib.load(FEATURE_FILE)

print("\nModel features:")

for feature in features:
    print(" -", feature)


# ==================================================
# 4. Historical weather climatology
# ==================================================

# Group by calendar month and day.
# This avoids shifting dates during leap years.

df["calendar_month"] = df["date"].dt.month
df["calendar_day"] = df["date"].dt.day

climatology = df.groupby(
    ["calendar_month", "calendar_day"]
)[WEATHER_FEATURES].mean()

monthly_climatology = df.groupby(
    "calendar_month"
)[WEATHER_FEATURES].mean()


def get_weather(date):

    key = (date.month, date.day)

    if key in climatology.index:

        weather = climatology.loc[key]

    else:

        weather = monthly_climatology.loc[
            date.month
        ]

    return weather.to_dict()


# ==================================================
# 5. Initialize historical energy sequence
# ==================================================

energy_history = deque(
    df["energy_kwh"].tail(30).tolist(),
    maxlen=30
)

current = df.iloc[-1].copy()

current_date = pd.Timestamp(
    current["date"]
)

predictions = []


# ==================================================
# 6. Recursive 30-day forecast
# ==================================================

print("\nGenerating 30-day forecast...")

for step in range(1, FORECAST_DAYS + 1):

    # ----------------------------------------------
    # Construct input using information at day t
    # ----------------------------------------------

    current["energy_kwh"] = energy_history[-1]

    current["energy_lag1"] = energy_history[-2]

    current["energy_lag7"] = energy_history[-8]

    current["energy_roll7"] = np.mean(
        list(energy_history)[-7:]
    )

    current["month"] = current_date.month

    current["dayofyear"] = current_date.dayofyear

    current["day_sin"] = np.sin(
        2 * np.pi
        * (current_date.dayofyear - 1)
        / 365.25
    )

    current["day_cos"] = np.cos(
        2 * np.pi
        * (current_date.dayofyear - 1)
        / 365.25
    )

    # ----------------------------------------------
    # Predict energy for day t+1
    # ----------------------------------------------

    X = pd.DataFrame(
        [{feature: current[feature]
          for feature in features}]
    )

    prediction = float(
        model.predict(X)[0]
    )

    prediction = max(prediction, 0.0)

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
    # Advance the historical energy sequence
    # ----------------------------------------------

    energy_history.append(prediction)

    current_date = forecast_date

    current["date"] = current_date

    # ----------------------------------------------
    # Estimate weather for the new current day
    # ----------------------------------------------

    future_weather = get_weather(
        current_date
    )

    for feature, value in future_weather.items():

        current[feature] = value


# ==================================================
# 7. Save forecast
# ==================================================

out = pd.DataFrame(predictions)

out.to_csv(
    BASE_DIR / "xgb_forecast_30days.csv",
    index=False
)

out.to_csv(
    RESULTS_DIR / "xgb_forecast_30days.csv",
    index=False
)


# ==================================================
# 8. Forecast statistics
# ==================================================

print("\n" + "=" * 50)
print("30-DAY XGBOOST FORECAST SUMMARY")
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
# 9. Historical and forecast visualization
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
    label="XGBoost forecast",
    linewidth=2
)

plt.axvline(
    df["date"].max(),
    linestyle=":",
    label="Forecast origin"
)

plt.xlabel("Date")
plt.ylabel("Daily energy (kWh)")

plt.title(
    "30-Day Solar PV Energy Forecast — Jiri, Nepal"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgb_forecast_30days.png",
    dpi=300
)

plt.close()

print("\nForecast saved successfully.")
