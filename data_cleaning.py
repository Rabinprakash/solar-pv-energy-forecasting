"""
Solar PV Energy Modelling and Data Preprocessing
Location: Jiri, Nepal

Data source: NASA POWER (MERRA-2 and CERES)
System capacity: 1 MWp
Author: Rabin Prakash Dahal
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "jiri.csv"
OUTPUT_FILE = BASE_DIR / "jiri_solar_cleaned.csv"

LATITUDE = 27.6797
LONGITUDE = 86.1672

PLANT_CAPACITY_KW = 1000
NOMINAL_EFF = 0.20
PERF_RATIO = 0.75
GAMMA = 0.004
NOCT = 45

STC_IRRADIANCE = 1000
STC_TEMPERATURE = 25

PLANT_AREA = (
    PLANT_CAPACITY_KW * 1000
    / (NOMINAL_EFF * STC_IRRADIANCE)
)


# ==================================================
# 2. Detect NASA POWER header
# ==================================================

header_row = None

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if line.strip().startswith("YEAR,MO,DY"):
            header_row = i
            break

if header_row is None:
    raise ValueError("NASA POWER CSV header not found.")

print("Header found at line:", header_row + 1)


# ==================================================
# 3. Load dataset
# ==================================================

df = pd.read_csv(
    INPUT_FILE,
    skiprows=header_row,
    na_values=[-999, -999.0]
)

df.columns = df.columns.str.strip()

print("Original dataset shape:", df.shape)


# ==================================================
# 4. Create datetime
# ==================================================

df["date"] = pd.to_datetime({
    "year": df["YEAR"],
    "month": df["MO"],
    "day": df["DY"]
})

df = df.sort_values("date")

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")


# ==================================================
# 5. Rename meteorological variables
# ==================================================

df = df.rename(columns={
    "WS2M": "wind_speed",
    "T2M": "temp",
    "RH2M": "humidity",
    "ALLSKY_SFC_SW_DWN": "solar_radiation",
    "PRECTOTCORR": "rainfall"
})

weather_columns = [
    "wind_speed",
    "temp",
    "humidity",
    "solar_radiation",
    "rainfall"
]

df = df[["date"] + weather_columns]

# Ensure continuous daily time series
df = df.set_index("date").asfreq("D")

print("\nMissing values:")
print(df.isna().sum())


# ==================================================
# 6. Physical data validation
# ==================================================

df.loc[df["solar_radiation"] < 0,
       "solar_radiation"] = np.nan

df.loc[df["wind_speed"] < 0,
       "wind_speed"] = np.nan

df.loc[df["rainfall"] < 0,
       "rainfall"] = np.nan

df.loc[
    ~df["humidity"].between(0, 100),
    "humidity"
] = np.nan

df = df.reset_index()


# ==================================================
# 7. Calendar features
# ==================================================

df["month"] = df["date"].dt.month
df["dayofyear"] = df["date"].dt.dayofyear
df["year"] = df["date"].dt.year

# Cyclical seasonal features

df["day_sin"] = np.sin(
    2 * np.pi * (df["dayofyear"] - 1) / 365.25
)

df["day_cos"] = np.cos(
    2 * np.pi * (df["dayofyear"] - 1) / 365.25
)


# ==================================================
# 8. Astronomical daylight duration
# ==================================================

latitude_rad = np.radians(LATITUDE)

declination = np.radians(
    23.45 * np.sin(
        2 * np.pi * (284 + df["dayofyear"]) / 365
    )
)

sunset_angle = np.arccos(
    np.clip(
        -np.tan(latitude_rad) * np.tan(declination),
        -1,
        1
    )
)

df["daylight_hours"] = (
    24 / np.pi
) * sunset_angle


# ==================================================
# 9. Average daylight solar irradiance
# ==================================================

# Daily irradiation: kWh/m²/day
# Average daylight irradiance: kW/m²

df["G_avg"] = (
    df["solar_radiation"]
    / df["daylight_hours"]
)

# Convert to W/m²

df["G_avg_Wm2"] = df["G_avg"] * 1000


# ==================================================
# 10. Solar cell temperature (NOCT model)
# ==================================================

df["T_Cell"] = (
    df["temp"]
    + (NOCT - 20)
    * df["G_avg_Wm2"] / 800
)


# ==================================================
# 11. Temperature-dependent efficiency
# ==================================================

df["temp_efficiency_factor"] = (
    1 - GAMMA * (
        df["T_Cell"] - STC_TEMPERATURE
    )
).clip(lower=0)

df["panel_efficiency"] = (
    NOMINAL_EFF
    * df["temp_efficiency_factor"]
)


# ==================================================
# 12. Physics-based daily PV energy production
# ==================================================

df["energy_kwh"] = (
    df["solar_radiation"]
    * PLANT_AREA
    * df["panel_efficiency"]
    * PERF_RATIO
).clip(lower=0)


# ==================================================
# 13. Time-series features
# ==================================================

df["energy_lag1"] = df["energy_kwh"].shift(1)

df["energy_lag7"] = df["energy_kwh"].shift(7)

df["energy_roll7"] = (
    df["energy_kwh"].rolling(7).mean()
)


# ==================================================
# 14. Next-day prediction target
# ==================================================

df["energy_target"] = df["energy_kwh"].shift(-1)


# ==================================================
# 15. Final cleanup
# ==================================================

df = df.dropna().reset_index(drop=True)


# ==================================================
# 16. Export processed dataset
# ==================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# 17. Dataset summary
# ==================================================

print("\n" + "=" * 50)
print("SOLAR PV DATASET CREATED SUCCESSFULLY")
print("=" * 50)

print(f"Plant capacity: {PLANT_CAPACITY_KW} kWp")
print(f"Active panel area: {PLANT_AREA:.2f} m²")
print(f"Latitude: {LATITUDE}")
print(f"Longitude: {LONGITUDE}")

print("\nDataset shape:", df.shape)
print("Start date:", df["date"].min())
print("End date:", df["date"].max())

print("\nDaily energy statistics (kWh):")
print(df["energy_kwh"].describe())

print(
    f"\nMean daily energy: "
    f"{df['energy_kwh'].mean():.2f} kWh"
)

print(
    f"Estimated annual energy: "
    f"{df['energy_kwh'].mean() * 365.25 / 1000:.2f} MWh"
)

capacity_factor = (
    df["energy_kwh"].mean()
    / (PLANT_CAPACITY_KW * 24)
)

print(f"Capacity factor: {capacity_factor:.2%}")

print("\nOutput file:", OUTPUT_FILE)
print("\nFirst five records:")
print(df.head())
