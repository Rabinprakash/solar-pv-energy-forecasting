# ☀️ Solar PV Energy Forecasting Using XGBoost and LSTM

### A Physics-Informed 1 MWp Case Study in Jiri, Nepal

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1.4-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

## Project Overview

This project integrates physics-based photovoltaic energy modelling, meteorological data analysis, machine learning and deep learning to investigate solar energy forecasting for a hypothetical 1 MWp photovoltaic system in Jiri, Dolakha, Nepal.

XGBoost and Long Short-Term Memory (LSTM) models are developed and evaluated for one-day-ahead forecasting, recursive 30-day forecasting and cumulative energy estimation.

## Study Area

| Parameter | Value |
|---|---|
| Location | Jiri, Dolakha, Nepal |
| Latitude | 27.6797° N |
| Longitude | 86.1672° E |
| NASA POWER grid elevation | 2153.06 m |
| Installed capacity | 1 MWp |
| Active module area | 5000 m² |
| Module efficiency | 20% |
| Performance ratio | 0.75 |
| Meteorological data source | NASA POWER |
| Raw data period | 2006–2026 |
| Cleaned modelling records | 7,298 |

## Methodology

The computational workflow consists of:

1. NASA POWER meteorological data preprocessing.
2. Physics-based photovoltaic energy estimation.
3. Meteorological, seasonal and historical feature engineering.
4. Chronological training, validation and testing.
5. XGBoost regression modelling.
6. LSTM sequence modelling.
7. Recursive 30-day energy forecasting.
8. Rolling-origin backtesting.
9. Persistence and climatology baseline comparisons.
10. Interactive Streamlit visualization.

## Physics-Based Energy Model

Daily photovoltaic energy generation is estimated using solar irradiation, module area, temperature-dependent efficiency and a system performance ratio.

The model incorporates:

- Astronomical daylight duration.
- Solar irradiance estimation.
- Nominal Operating Cell Temperature (NOCT).
- Temperature-dependent photovoltaic efficiency.
- System performance losses.

The resulting energy estimates provide the reference targets for machine learning.

## Machine Learning Models

### XGBoost

- 13 input features.
- Gradient-boosted decision trees.
- Chronological validation.
- Early stopping.
- Feature importance analysis.

### LSTM

- 30-day input sequences.
- Eight input features.
- Stacked LSTM layers.
- Dropout regularization.
- Training-only feature and target normalization.
- Early stopping and adaptive learning rate.

## One-Day-Ahead Forecasting Results

| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| XGBoost | 419.18 | 573.66 | 0.4944 |
| LSTM | 441.17 | 583.99 | 0.4760 |
| Persistence | 460.18 | 647.32 | 0.3562 |

![XGBoost evaluation](figures/xgb_actual_vs_predicted.png)

![LSTM evaluation](figures/lstm_actual_vs_predicted.png)

## Rolling-Origin Backtesting

Two experiments are conducted to investigate multi-step forecasting performance and sensitivity to forecast-origin sampling.

| Configuration | Daily | Weekly |
|---|---:|---:|
| Forecast origins | 1,066 | 153 |
| Forecast horizon | 30 days | 30 days |
| Predictions per model | 31,980 | 4,590 |
| Origin interval | 1 day | 7 days |

Future meteorological inputs are estimated using historical climatology available at each forecast origin.

### Overall Daily Forecasting Performance

| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| XGBoost | 564.68 | 740.93 | 0.1769 |
| LSTM | 558.57 | 730.30 | 0.2003 |
| Persistence | 776.23 | 1028.41 | -0.5857 |
| Climatology | 575.58 | 762.20 | 0.1290 |

![Forecast horizon evaluation](figures_daily/backtest_rmse_vs_horizon.png)

### Cumulative 30-Day Energy Forecasting

| Model | MAE (MWh) | RMSE (MWh) | NRMSE |
|---|---:|---:|---:|
| XGBoost | 5.817 | 7.200 | 7.47% |
| LSTM | 5.702 | 7.227 | 7.50% |
| Persistence | 17.209 | 22.712 | 23.58% |
| Climatology | 7.122 | 8.663 | 8.99% |

![Cumulative energy evaluation](figures_daily/backtest_cumulative_energy.png)

## Key Findings

- XGBoost achieves the lowest one-day-ahead prediction RMSE.
- LSTM achieves the lowest pooled daily RMSE across 30-day forecast horizons.
- LSTM reduces overall daily RMSE by approximately 29% relative to persistence and 4.18% relative to climatology.
- XGBoost and LSTM achieve approximately 7.5% normalized RMSE for cumulative 30-day energy.
- Both models outperform persistence and climatology in the reported overall evaluations.
- Daily and weekly backtesting produce consistent main conclusions.

## Interactive Dashboard

The Streamlit dashboard provides seven analytical sections:

- Project overview
- Historical meteorological and energy analysis
- 30-day energy forecasting
- Model performance
- Model diagnostics
- Scientific methodology
- Rolling-origin backtesting analysis

The dashboard supports interactive visualization, forecast-origin selection, model comparisons, sensitivity analysis and CSV downloads.

## Installation

Python 3.11 is recommended.

```bash
conda create -n solar_pv python=3.11 -y
conda activate solar_pv
pip install -r requirements.txt
```

## Launch the Dashboard

```bash
python -m streamlit run app.py
```

## Reproduce the Computational Workflow

```bash
python data_cleaning.py
python train_xgboost.py
CUDA_VISIBLE_DEVICES=-1 python train_lstm.py
python forecast_xgboost.py
python forecast_lstm.py
python backtest_30days.py
python backtest_daily.py
```

Daily backtesting may require substantial computational time.

## Technologies

Python, NumPy, Pandas, Scikit-learn, XGBoost, TensorFlow, Keras, Matplotlib, Plotly, Streamlit and Joblib.

## Scientific Limitations

- Energy generation is physically estimated rather than measured at an operational solar power plant.
- Horizontal solar irradiation is used instead of detailed plane-of-array irradiation.
- Shading, snow accumulation, inverter clipping and detailed terrain effects are not explicitly modelled.
- Future weather inputs are climatological estimates rather than operational weather forecasts.
- Overlapping forecast windows are not statistically independent.
- Small differences between model errors do not establish statistical significance.
- Results represent historical forecasting experiments rather than guaranteed operational performance.

## Data Source

NASA Prediction Of Worldwide Energy Resources (POWER) Project.

https://power.larc.nasa.gov/

## Author

**Rabin Prakash Dahal**

Physics | Computational Modelling | Machine Learning | Data Science

University of Tübingen, Germany

Research interests include computational physics, scientific machine learning, time-series forecasting and renewable energy modelling.
