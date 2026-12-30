"""
Interactive Rolling-Origin Backtesting Dashboard

Solar PV Energy Forecasting
Location: Jiri, Nepal
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


BASE_DIR = Path(__file__).resolve().parent

MODEL_NAMES = [
    "XGBoost",
    "LSTM",
    "Persistence",
    "Climatology"
]

COLORS = {
    "XGBoost": "#2563EB",
    "LSTM": "#F97316",
    "Persistence": "#94A3B8",
    "Climatology": "#16A34A",
    "Reference": "#111827"
}


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_backtest_data(directory):

    directory = Path(directory)

    prefix = "backtest_30days_"

    overall = pd.read_csv(
        directory / f"{prefix}overall_metrics.csv"
    )

    horizon = pd.read_csv(
        directory / f"{prefix}horizon_metrics.csv"
    )

    cumulative_metrics = pd.read_csv(
        directory / f"{prefix}cumulative_metrics.csv"
    )

    cumulative_energy = pd.read_csv(
        directory / f"{prefix}cumulative_energy.csv",
        parse_dates=["forecast_origin"]
    )

    predictions = pd.read_csv(
        directory / f"{prefix}predictions.csv",
        parse_dates=[
            "forecast_origin",
            "forecast_date"
        ]
    )

    with open(
        directory / f"{prefix}metadata.json"
    ) as f:

        metadata = json.load(f)

    return (
        overall,
        horizon,
        cumulative_metrics,
        cumulative_energy,
        predictions,
        metadata
    )


# ==================================================
# MAIN DASHBOARD
# ==================================================

def render_backtesting_dashboard():

    st.header("Rolling-Origin Backtesting")

    st.markdown("""
    Evaluation of recursive solar PV energy forecasts
    over horizons of 1–30 days using historical
    forecast origins and climatological weather inputs.
    """)

    experiment = st.radio(

        "Select backtesting experiment",

        [
            "Daily Backtesting",
            "Weekly Backtesting"
        ],

        horizontal=True,

        key="backtest_experiment"

    )

    directory = (

        BASE_DIR / "results_daily"

        if experiment == "Daily Backtesting"

        else BASE_DIR / "results"

    )

    try:

        (
            overall,
            horizon,
            cumulative_metrics,
            cumulative_energy,
            predictions,
            metadata
        ) = load_backtest_data(directory)

    except (FileNotFoundError, ValueError) as error:

        st.error(
            f"Unable to load backtesting results: {error}"
        )

        return

    best_daily = overall.loc[
        overall["RMSE_kWh"].idxmin()
    ]

    best_cumulative = cumulative_metrics.loc[
        cumulative_metrics["RMSE_kWh"].idxmin()
    ]


    # ==============================================
    # 1. EXPERIMENT OVERVIEW
    # ==============================================

    st.subheader("Experiment Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "Forecast Origins",

        f"{metadata['number_of_origins']:,}"

    )

    c2.metric(

        "Forecast Horizon",

        f"{metadata['forecast_horizon_days']} days"

    )

    c3.metric(

        "Predictions per Model",

        f"{metadata['forecast_observations']:,}"

    )

    c4.metric(

        "Origin Interval",

        f"{metadata['origin_step_days']} day(s)"

    )

    st.caption(

        f"Forecast origins: {metadata['first_origin']} "
        f"to {metadata['last_origin']} | "
        "Models evaluated without retraining."

    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "Best Daily Model",

        best_daily["model"]

    )

    c2.metric(

        "Lowest Daily RMSE",

        f"{best_daily['RMSE_kWh']:.2f} kWh"

    )

    c3.metric(

        "Best Cumulative Model (RMSE)",

        best_cumulative["model"]

    )

    c4.metric(

        "Lowest Cumulative NRMSE",

        f"{best_cumulative['NRMSE_percent']:.2f}%"

    )

    st.divider()


    # ==============================================
    # 2. OVERALL MODEL PERFORMANCE
    # ==============================================

    st.subheader("Overall Forecast Performance")

    st.dataframe(

        overall.round(4),

        width="stretch",

        hide_index=True

    )

    comparison = overall.melt(

        id_vars="model",

        value_vars=[
            "MAE_kWh",
            "RMSE_kWh"
        ],

        var_name="Metric",

        value_name="Error"

    )

    fig = px.bar(

        comparison,

        x="model",

        y="Error",

        color="Metric",

        barmode="group",

        title="Overall Daily Prediction Errors",

        labels={
            "model": "Forecasting Model",
            "Error": "Error (kWh)"
        },

        text_auto=".1f"

    )

    fig.update_layout(height=450)

    st.plotly_chart(

        fig,

        width="stretch",

        key="bt_overall_errors"

    )


    # ==============================================
    # 3. FORECAST HORIZON ANALYSIS
    # ==============================================

    st.divider()

    st.subheader("Forecast Accuracy by Horizon")

    c1, c2 = st.columns(2)

    with c1:

        selected_models = st.multiselect(

            "Select forecasting models",

            MODEL_NAMES,

            default=MODEL_NAMES,

            key="bt_selected_models"

        )

    with c2:

        metric = st.selectbox(

            "Select evaluation metric",

            [
                "RMSE_kWh",
                "MAE_kWh",
                "R2",
                "NRMSE_percent",
                "NMAE_percent"
            ],

            key="bt_horizon_metric"

        )

    horizon_range = st.slider(

        "Forecast horizon range",

        min_value=1,

        max_value=30,

        value=(1, 30),

        key="bt_horizon_range"

    )

    filtered = horizon[

        horizon["model"].isin(selected_models)

        & horizon["horizon"].between(
            horizon_range[0],
            horizon_range[1]
        )

    ].sort_values("horizon")

    metric_labels = {

        "RMSE_kWh": "RMSE (kWh)",

        "MAE_kWh": "MAE (kWh)",

        "R2": "R²",

        "NRMSE_percent": "NRMSE (%)",

        "NMAE_percent": "NMAE (%)"

    }

    fig = px.line(

        filtered,

        x="horizon",

        y=metric,

        color="model",

        color_discrete_map=COLORS,

        markers=True,

        title="Model Performance vs Forecast Horizon",

        labels={

            "horizon": "Forecast Horizon (Days)",

            metric: metric_labels[metric],

            "model": "Model"

        }

    )

    fig.update_layout(

        height=500,

        hovermode="x unified"

    )

    st.plotly_chart(

        fig,

        width="stretch",

        key="bt_horizon_chart"

    )


    # ==============================================
    # 4. FORECAST SKILL
    # ==============================================

    st.divider()

    st.subheader("Forecast Skill Against Baselines")

    baseline = st.radio(

        "Select baseline",

        ["Persistence", "Climatology"],

        horizontal=True,

        key="bt_skill_baseline"

    )

    skill_column = (

        "RMSE_skill_persistence"

        if baseline == "Persistence"

        else "RMSE_skill_climatology"

    )

    skill = filtered.copy()

    skill["Skill_percent"] = (

        100 * skill[skill_column]

    )

    fig = px.line(

        skill,

        x="horizon",

        y="Skill_percent",

        color="model",

        color_discrete_map=COLORS,

        markers=True,

        title=f"Forecast Skill Relative to {baseline}",

        labels={

            "horizon": "Forecast Horizon (Days)",

            "Skill_percent": "RMSE Skill (%)",

            "model": "Model"

        }

    )

    fig.add_hline(

        y=0,

        line_dash="dash",

        line_color="gray"

    )

    fig.update_layout(

        height=450,

        hovermode="x unified"

    )

    st.plotly_chart(

        fig,

        width="stretch",

        key="bt_skill_chart"

    )

    st.latex(

        r"S = 1 - "

        r"\frac{RMSE_{model}}{RMSE_{baseline}}"

    )

    st.caption(

        "Positive skill indicates improvement over "
        "the selected baseline. Negative skill "
        "indicates higher prediction error."

    )


    # ==============================================
    # 5. CUMULATIVE ENERGY PERFORMANCE
    # ==============================================

    st.divider()

    st.subheader("Cumulative 30-Day Energy Forecasting")

    cumulative_display = cumulative_metrics.copy()

    cumulative_display["MAE_MWh"] = (

        cumulative_display["MAE_kWh"] / 1000

    )

    cumulative_display["RMSE_MWh"] = (

        cumulative_display["RMSE_kWh"] / 1000

    )

    st.dataframe(

        cumulative_display[[

            "model",

            "MAE_MWh",

            "RMSE_MWh",

            "R2",

            "NMAE_percent",

            "NRMSE_percent"

        ]].round(4),

        width="stretch",

        hide_index=True

    )

    fig = go.Figure()

    for model in ["Reference"] + MODEL_NAMES:

        fig.add_trace(

            go.Scatter(

                x=cumulative_energy["forecast_origin"],

                y=cumulative_energy[model] / 1000,

                mode="lines",

                name=model,

                line=dict(

                    color=COLORS[model],

                    width=3 if model == "Reference" else 2

                )

            )

        )

    fig.update_layout(

        title="Cumulative 30-Day Energy by Forecast Origin",

        xaxis_title="Forecast Origin",

        yaxis_title="Energy (MWh)",

        height=550,

        hovermode="x unified"

    )

    st.plotly_chart(

        fig,

        width="stretch",

        key="bt_cumulative_energy"

    )

    fig = px.bar(

        cumulative_display,

        x="model",

        y="NRMSE_percent",

        color="model",

        color_discrete_map=COLORS,

        text_auto=".2f",

        title="Normalized Cumulative Energy Error",

        labels={

            "model": "Model",

            "NRMSE_percent": "NRMSE (%)"

        }

    )

    fig.update_layout(

        height=400,

        showlegend=False

    )

    st.plotly_chart(

        fig,

        width="stretch",

        key="bt_cumulative_nrmse"

    )


    # ==============================================
    # 6. INDIVIDUAL FORECAST INSPECTION
    # ==============================================

    st.divider()

    st.subheader("Inspect Individual Historical Forecasts")

    origins = sorted(

        predictions["forecast_origin"]
        .dt.strftime("%Y-%m-%d")
        .unique()

    )

    origin = st.selectbox(

        "Select forecast origin",

        origins,

        index=len(origins) - 1,

        key=f"bt_origin_{experiment}"

    )

    selected = predictions[

        predictions["forecast_origin"]

        == pd.Timestamp(origin)

    ].sort_values("forecast_date")

    fig = go.Figure()

    for model in ["Reference"] + MODEL_NAMES:

        fig.add_trace(

            go.Scatter(

                x=selected["forecast_date"],

                y=selected[model],

                mode="lines+markers",

                name=model,

                line=dict(

                    color=COLORS[model],

                    width=3 if model == "Reference" else 2

                )

            )

        )

    fig.update_layout(

        title=f"30-Day Forecast from {origin}",

        xaxis_title="Forecast Date",

        yaxis_title="Daily Energy (kWh)",

        height=500,

        hovermode="x unified"

    )

    st.plotly_chart(

        fig,

        width="stretch",

        key="bt_individual_forecast"

    )

    totals = (

        selected[["Reference"] + MODEL_NAMES]

        .sum() / 1000

    )

    columns = st.columns(5)

    for column, model in zip(

        columns,

        ["Reference"] + MODEL_NAMES

    ):

        column.metric(

            model,

            f"{totals[model]:.2f} MWh"

        )

    with st.expander("View individual forecast data"):

        st.dataframe(

            selected.round(2),

            width="stretch",

            hide_index=True

        )


    # ==============================================
    # 7. SENSITIVITY ANALYSIS
    # ==============================================

    st.divider()

    st.subheader("Daily vs Weekly Sensitivity Analysis")

    try:

        weekly = pd.read_csv(

            BASE_DIR / "results"

            / "backtest_30days_overall_metrics.csv"

        )

        daily = pd.read_csv(

            BASE_DIR / "results_daily"

            / "backtest_30days_overall_metrics.csv"

        )

        weekly["Experiment"] = "Weekly"

        daily["Experiment"] = "Daily"

        sensitivity = pd.concat(

            [weekly, daily],

            ignore_index=True

        )

        fig = px.bar(

            sensitivity,

            x="model",

            y="RMSE_kWh",

            color="Experiment",

            barmode="group",

            text_auto=".1f",

            title="Sensitivity to Forecast-Origin Sampling",

            labels={

                "model": "Model",

                "RMSE_kWh": "RMSE (kWh)"

            }

        )

        fig.update_layout(height=450)

        st.plotly_chart(

            fig,

            width="stretch",

            key="bt_sensitivity"

        )

        sensitivity_table = sensitivity.pivot(

            index="model",

            columns="Experiment",

            values="RMSE_kWh"

        )

        sensitivity_table["Difference_kWh"] = (

            sensitivity_table["Daily"]

            - sensitivity_table["Weekly"]

        )

        st.dataframe(

            sensitivity_table.round(3),

            width="stretch"

        )

        st.info(

            "The daily and weekly experiments show "
            "similar overall XGBoost and LSTM errors, "
            "supporting robustness against changes "
            "in forecast-origin sampling."

        )

    except (FileNotFoundError, ValueError):

        st.warning(

            "Both experiments are required for "
            "the sensitivity comparison."

        )


    # ==============================================
    # 8. DOWNLOAD RESULTS
    # ==============================================

    st.divider()

    st.subheader("Download Backtesting Results")

    c1, c2, c3 = st.columns(3)

    c1.download_button(

        "Download All Predictions",

        predictions.to_csv(index=False),

        file_name="backtest_predictions.csv",

        mime="text/csv",

        key="bt_download_predictions"

    )

    c2.download_button(

        "Download Horizon Metrics",

        horizon.to_csv(index=False),

        file_name="backtest_horizon_metrics.csv",

        mime="text/csv",

        key="bt_download_horizon"

    )

    c3.download_button(

        "Download Cumulative Metrics",

        cumulative_metrics.to_csv(index=False),

        file_name="backtest_cumulative_metrics.csv",

        mime="text/csv",

        key="bt_download_cumulative"

    )


    # ==============================================
    # 9. SCIENTIFIC METHODOLOGY
    # ==============================================

    st.divider()

    st.subheader("Backtesting Methodology")

    st.markdown("""

    **Rolling-origin evaluation**

    Each forecast starts from a historical date and
    recursively predicts energy for the following
    30 days.

    **Information availability**

    Historical observations are available through
    the forecast origin. Future meteorological
    inputs are generated from historical climatology
    calculated using data available at that origin.

    **Persistence baseline**

    Future daily energy is assumed equal to energy
    at the forecast origin.

    **Climatology baseline**

    Future daily energy is estimated using the
    historical mean for the corresponding
    calendar day.

    **Cumulative energy**

    Daily energy predictions are summed over
    the complete 30-day forecast window.

    """)

    st.latex(

        r"E_{30} = \sum_{h=1}^{30} E_h"

    )

    st.warning("""

    Scientific limitations:

    - Reference energy is physically modelled,
      not measured plant generation.
    - Future weather is climatological rather than
      operational numerical weather prediction.
    - Overlapping forecast windows are not
      statistically independent.
    - Small performance differences between models
      do not establish statistical significance.
    - Results represent historical backtesting,
      not guaranteed future operational accuracy.

    """)
