"""
LSTM Solar PV Energy Forecasting

Location: Jiri, Nepal
System capacity: 1 MWp
Historical sequence: 30 days
Forecast horizon: One day ahead
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import os
import json

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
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

SEQ_LEN = 30
BATCH_SIZE = 32
EPOCHS = 100

tf.keras.utils.set_random_seed(RANDOM_STATE)


# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(
    DATA_FILE,
    parse_dates=["date"]
)

df = df.sort_values("date").reset_index(drop=True)

features = [
    "solar_radiation",
    "temp",
    "humidity",
    "wind_speed",
    "rainfall",
    "energy_kwh",
    "day_sin",
    "day_cos"
]

target = "energy_target"

df = df.dropna(
    subset=features + [target]
).reset_index(drop=True)

print("Dataset shape:", df.shape)
print("Start date:", df["date"].min())
print("End date:", df["date"].max())


# ==================================================
# 3. Chronological split
# ==================================================

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end - 1]

val = df.iloc[
    train_end:val_end - 1
]

test = df.iloc[val_end:]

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
# 4. Feature scaling
# ==================================================

# Fit scalers ONLY on training data

feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

feature_scaler.fit(
    train[features]
)

target_scaler.fit(
    train[[target]]
)

scaled_features = feature_scaler.transform(
    df[features]
)

scaled_target = target_scaler.transform(
    df[[target]]
).ravel()


# ==================================================
# 5. Create historical sequences
# ==================================================

X = []
y = []
indices = []

dates = df["date"].to_numpy(
    dtype="datetime64[D]"
)

for i in range(SEQ_LEN - 1, len(df)):

    start = i - SEQ_LEN + 1

    # Skip sequences containing missing calendar days
    window_dates = dates[start:i + 1]

    if not np.all(
        np.diff(window_dates)
        == np.timedelta64(1, "D")
    ):
        continue

    X.append(
        scaled_features[start:i + 1]
    )

    y.append(
        scaled_target[i]
    )

    indices.append(i)

X = np.asarray(X, dtype=np.float32)

y = np.asarray(y, dtype=np.float32)

indices = np.asarray(indices)


# ==================================================
# 6. Split sequences
# ==================================================

train_mask = indices < train_end - 1

val_mask = (
    (indices >= train_end)
    & (indices < val_end - 1)
)

test_mask = indices >= val_end

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

X_test = X[test_mask]
y_test = y[test_mask]

test_indices = indices[test_mask]

print("\nSEQUENCE SHAPES")

print("X_train:", X_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)


# ==================================================
# 7. LSTM architecture
# ==================================================

model = Sequential([

    Input(
        shape=(SEQ_LEN, len(features))
    ),

    LSTM(
        64,
        return_sequences=True
    ),

    Dropout(0.2),

    LSTM(32),

    Dropout(0.2),

    Dense(
        16,
        activation="relu"
    ),

    Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

model.summary()


# ==================================================
# 8. Training callbacks
# ==================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6
    ),

    ModelCheckpoint(
        filepath=str(
            BASE_DIR / "lstm_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True
    )
]


# ==================================================
# 9. Train model
# ==================================================

print("\nTraining LSTM model...")

history = model.fit(

    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=callbacks,

    shuffle=False,

    verbose=1
)

print("\nTraining completed.")

best_epoch = int(
    np.argmin(
        history.history["val_loss"]
    ) + 1
)

print("Best epoch:", best_epoch)


# ==================================================
# 10. Generate predictions
# ==================================================

pred_scaled = model.predict(
    X_test,
    verbose=0
)

pred = target_scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).ravel()

pred = np.maximum(pred, 0)

actual = df.iloc[
    test_indices
][target].to_numpy()

baseline = df.iloc[
    test_indices
]["energy_kwh"].to_numpy()


# ==================================================
# 11. Evaluation function
# ==================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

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
# 12. Model evaluation
# ==================================================

lstm_metrics = calculate_metrics(
    actual,
    pred
)

baseline_metrics = calculate_metrics(
    actual,
    baseline
)

lstm_metrics["RMSE_skill_score"] = float(
    1 - (
        lstm_metrics["RMSE_kWh"]
        / baseline_metrics["RMSE_kWh"]
    )
)

print("\n" + "=" * 50)
print("LSTM RESULTS")
print("=" * 50)

for key, value in lstm_metrics.items():
    print(f"{key:20s}: {value:.4f}")

print("\nPERSISTENCE BASELINE")

for key, value in baseline_metrics.items():
    print(f"{key:20s}: {value:.4f}")


# ==================================================
# 13. Save evaluation metrics
# ==================================================

metrics = {
    "LSTM": lstm_metrics,
    "Persistence": baseline_metrics,
    "best_epoch": best_epoch
}

with open(
    RESULTS_DIR / "lstm_metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ==================================================
# 14. Save test predictions
# ==================================================

results = pd.DataFrame({

    "forecast_date":
        df.iloc[test_indices]["date"].to_numpy()
        + np.timedelta64(1, "D"),

    "actual_energy_kwh":
        actual,

    "predicted_energy_kwh":
        pred,

    "persistence_energy_kwh":
        baseline,

    "residual_kwh":
        actual - pred
})

results.to_csv(
    RESULTS_DIR / "lstm_test_predictions.csv",
    index=False
)


# ==================================================
# 15. Save training history
# ==================================================

history_df = pd.DataFrame(
    history.history
)

history_df.index += 1

history_df.to_csv(
    RESULTS_DIR / "lstm_training_history.csv",
    index_label="epoch"
)


# ==================================================
# 16. Training and validation loss
# ==================================================

plt.figure(figsize=(10, 6))

plt.plot(
    history_df.index,
    history_df["loss"],
    label="Training loss"
)

plt.plot(
    history_df.index,
    history_df["val_loss"],
    label="Validation loss"
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label=f"Best epoch: {best_epoch}"
)

plt.xlabel("Epoch")
plt.ylabel("Scaled MSE")
plt.title("LSTM Learning Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "lstm_learning_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# 17. Reference vs predicted energy
# ==================================================

plt.figure(figsize=(14, 6))

plt.plot(
    results["forecast_date"],
    actual,
    label="Physics-based reference",
    linewidth=1
)

plt.plot(
    results["forecast_date"],
    pred,
    label="LSTM prediction",
    linewidth=1,
    alpha=0.8
)

plt.xlabel("Date")
plt.ylabel("Daily energy (kWh)")
plt.title("LSTM Solar PV Energy Forecast")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "lstm_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ==================================================
# 18. Scatter plot
# ==================================================

plt.figure(figsize=(7, 7))

plt.scatter(
    actual,
    pred,
    alpha=0.4,
    s=15
)

minimum = min(
    actual.min(),
    pred.min()
)

maximum = max(
    actual.max(),
    pred.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Reference energy (kWh)")
plt.ylabel("Predicted energy (kWh)")

plt.title(
    f"LSTM Prediction Performance\n"
    f"R² = {lstm_metrics['R2']:.3f}"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "lstm_scatter.png",
    dpi=300
)

plt.close()


# ==================================================
# 19. Residual distribution
# ==================================================

plt.figure(figsize=(9, 5))

plt.hist(
    actual - pred,
    bins=50,
    edgecolor="black",
    alpha=0.75
)

plt.xlabel("Prediction residual (kWh)")
plt.ylabel("Frequency")
plt.title("LSTM Residual Distribution")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "lstm_residual_distribution.png",
    dpi=300
)

plt.close()


# ==================================================
# 20. Save model and preprocessing objects
# ==================================================

model.save(
    BASE_DIR / "lstm_model.keras"
)

joblib.dump(
    feature_scaler,
    BASE_DIR / "lstm_feature_scaler.pkl"
)

joblib.dump(
    target_scaler,
    BASE_DIR / "lstm_target_scaler.pkl"
)

joblib.dump(
    features,
    BASE_DIR / "lstm_features.pkl"
)

metadata = {
    "sequence_length": SEQ_LEN,
    "features": features,
    "target": target,
    "forecast_horizon_days": 1,
    "plant_capacity_kwp": 1000
}

with open(
    BASE_DIR / "lstm_metadata.json",
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )

print("\nLSTM model saved successfully.")
print("Results directory:", RESULTS_DIR)
print("Figures directory:", FIGURES_DIR)
