"""
Solar PV Energy Forecasting and Analytics Dashboard

Location: Jiri, Dolakha, Nepal
System capacity: 1 MWp
Models: XGBoost and LSTM
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json
import calendar

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from backtesting_dashboard import render_backtesting_dashboard


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Solar PV Energy Analytics",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

PLANT_CAPACITY = 1000  # kWp

COLORS = {
    "XGBoost": "#2563EB",
    "LSTM": "#F97316",
    "Persistence": "#94A3B8",
    "Reference": "#16A34A"
}


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 18px;
    border-radius: 12px;
}

h1 {
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. DATA LOADING
# ==================================================

@st.cache_data
def load_csv(path):

    data = pd.read_csv(path)

    for column in ["date", "forecast_date"]:

        if column in data.columns:

            data[column] = pd.to_datetime(
                data[column]
            )

    return data


@st.cache_data
def load_json(path):

    with open(path, "r") as f:

        return json.load(f)


try:

    df = load_csv(
        BASE_DIR / "jiri_solar_cleaned.csv"
    ).sort_values("date")

    xgb = load_csv(
        BASE_DIR / "xgb_forecast_30days.csv"
    )

    lstm = load_csv(
        BASE_DIR / "lstm_forecast_30days.csv"
    )

    xgb_metrics = load_json(
        RESULTS_DIR / "xgb_metrics.json"
    )

    lstm_metrics = load_json(
        RESULTS_DIR / "lstm_metrics.json"
    )

    xgb_test = load_csv(
        RESULTS_DIR / "xgb_test_predictions.csv"
    )

    lstm_test = load_csv(
        RESULTS_DIR / "lstm_test_predictions.csv"
    )

except (FileNotFoundError, ValueError) as error:

    st.error(f"Unable to load project data: {error}")
    st.stop()


# ==================================================
# 4. PREPARE DATA
# ==================================================

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

df["capacity_factor"] = (
    df["energy_kwh"]
    / (PLANT_CAPACITY * 24)
    * 100
)

compare = pd.merge(

    xgb[["date", "energy_forecast_kwh"]].rename(
        columns={
            "energy_forecast_kwh": "XGBoost"
        }
    ),

    lstm[["date", "energy_forecast_kwh"]].rename(
        columns={
            "energy_forecast_kwh": "LSTM"
        }
    ),

    on="date",
    how="inner",
    validate="one_to_one"

).sort_values("date")

if len(compare) != 30:

    st.warning(
        "The forecast files do not contain "
        "30 matching dates."
    )

compare["Difference_kWh"] = (
    compare["XGBoost"] - compare["LSTM"]
)

compare["Ensemble"] = (
    compare["XGBoost"] + compare["LSTM"]
) / 2


# ==================================================
# 5. METRICS TABLE
# ==================================================

metrics = pd.DataFrame({

    "XGBoost": xgb_metrics["XGBoost"],

    "LSTM": lstm_metrics["LSTM"],

    "Persistence": xgb_metrics["Persistence"]

}).T

metrics.loc[
    "Persistence", "RMSE_skill_score"
] = 0.0


# ==================================================
# 6. TEST PREDICTION ALIGNMENT
# ==================================================

test_compare = pd.merge(

    xgb_test[[
        "forecast_date",
        "actual_energy_kwh",
        "predicted_energy_kwh",
        "persistence_energy_kwh"
    ]].rename(columns={
        "actual_energy_kwh": "Reference",
        "predicted_energy_kwh": "XGBoost",
        "persistence_energy_kwh": "Persistence"
    }),

    lstm_test[[
        "forecast_date",
        "predicted_energy_kwh",
        "actual_energy_kwh"
    ]].rename(columns={
        "predicted_energy_kwh": "LSTM",
        "actual_energy_kwh": "LSTM_reference"
    }),

    on="forecast_date",
    how="inner",
    validate="one_to_one"

).sort_values("forecast_date")

if (
    len(test_compare) != len(xgb_test)
    or len(test_compare) != len(lstm_test)
):

    st.warning(
        "Test dates differ between models. "
        "Saved metrics may not be directly comparable."
    )

if not np.allclose(
    test_compare["Reference"],
    test_compare["LSTM_reference"]
):

    st.error(
        "The models have different reference targets."
    )

    st.stop()


# ==================================================
# 7. PLOTLY SETTINGS
# ==================================================

def display_chart(fig):

    fig.update_layout(
        height=450,
        margin=dict(l=20, r=20, t=55, b=20),
        hovermode="x unified",
        legend_title_text=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def download_csv(data, filename, label):

    st.download_button(
        label=label,
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


# ==================================================
# 8. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("☀️ Solar PV Analytics")

    st.markdown("### Project information")

    st.write("**Location:** Jiri, Nepal")
    st.write("**Latitude:** 27.6797° N")
    st.write("**Longitude:** 86.1672° E")
    st.write("**Capacity:** 1 MWp")
    st.write("**Data source:** NASA POWER")
    st.write("**Models:** XGBoost and LSTM")

    st.divider()

    st.markdown("### Historical period")

    st.write(
        f"{df['date'].min():%d %b %Y} — "
        f"{df['date'].max():%d %b %Y}"
    )

    st.divider()

    st.markdown("### Author")

    st.write("Rabin Prakash Dahal")
    st.caption(
        "Physics | Computational Modelling | "
        "Machine Learning | Data Science"
    )


# ==================================================
# 9. MAIN HEADER
# ==================================================

st.title(
    "Solar PV Energy Forecasting and Analytics"
)

st.markdown(
    "**A physics-based machine learning study "
    "of a hypothetical 1 MWp solar PV system "
    "in Jiri, Nepal.**"
)

st.info(
    "Energy values are physics-based estimates, "
    "not measured power plant generation. "
    "The 30-day forecasts are historical "
    "climatology-based scenarios."
)


# ==================================================
# 10. DASHBOARD TABS
# ==================================================

tabs = st.tabs([

    "🏠 Overview",

    "📊 Historical Analysis",

    "📈 30-Day Forecast",

    "🎯 Model Performance",

    "🔬 Model Diagnostics",

    "📖 Methodology",

    "📉 Backtesting Analysis"

])


# ==================================================
# TAB 1: OVERVIEW
# ==================================================

with tabs[0]:

    st.header("Project Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Installed Capacity",
        "1 MWp"
    )

    c2.metric(
        "Historical Records",
        f"{len(df):,}"
    )

    c3.metric(
        "Mean Daily Energy",
        f"{df['energy_kwh'].mean():,.0f} kWh"
    )

    c4.metric(
        "Mean Capacity Factor",
        f"{df['capacity_factor'].mean():.2f}%"
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Modelled Energy",
        f"{df['energy_kwh'].sum()/1e6:,.2f} GWh"
    )

    c2.metric(
        "Best Model by Test RMSE",
        metrics["RMSE_kWh"].idxmin()
    )

    c3.metric(
        "Forecast Horizon",
        "30 Days"
    )

    st.subheader("Study Location")

    location = pd.DataFrame({
        "lat": [27.6797],
        "lon": [86.1672]
    })

    st.map(location, zoom=8)

    st.subheader("Long-Term Energy Trend")

    monthly = (
        df.set_index("date")["energy_kwh"]
        .resample("MS")
        .mean()
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="date",
        y="energy_kwh",
        title="Monthly Mean Daily Energy",
        labels={
            "date": "Date",
            "energy_kwh": "Energy (kWh/day)"
        }
    )

    display_chart(fig)


# ==================================================
# TAB 2: HISTORICAL ANALYSIS
# ==================================================

with tabs[1]:

    st.header("Historical Solar Energy Analysis")

    selected_years = st.slider(

        "Select year range",

        min_value=int(df["year"].min()),

        max_value=int(df["year"].max()),

        value=(
            int(df["year"].min()),
            int(df["year"].max())
        )
    )

    filtered = df[
        df["year"].between(*selected_years)
    ].copy()

    max_point = filtered.loc[
        filtered["energy_kwh"].idxmax()
    ]

    min_point = filtered.loc[
        filtered["energy_kwh"].idxmin()
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean Daily Energy",
        f"{filtered['energy_kwh'].mean():,.0f} kWh"
    )

    c2.metric(
        "Maximum Daily Energy",
        f"{max_point['energy_kwh']:,.0f} kWh"
    )

    c3.metric(
        "Minimum Daily Energy",
        f"{min_point['energy_kwh']:,.0f} kWh"
    )

    c4.metric(
        "Mean Capacity Factor",
        f"{filtered['capacity_factor'].mean():.2f}%"
    )

    fig = px.line(
        filtered,
        x="date",
        y="energy_kwh",
        title="Daily Modelled Energy Generation"
    )

    fig.add_scatter(
        x=[max_point["date"]],
        y=[max_point["energy_kwh"]],
        mode="markers",
        name="Maximum",
        marker=dict(color="red", size=12)
    )

    fig.add_scatter(
        x=[min_point["date"]],
        y=[min_point["energy_kwh"]],
        mode="markers",
        name="Minimum",
        marker=dict(color="blue", size=12)
    )

    fig.update_yaxes(title="Energy (kWh)")

    fig.update_xaxes(
        title="Date",
        rangeslider_visible=True
    )

    display_chart(fig)

    # Monthly seasonal climatology

    seasonal = (
        filtered.groupby("month")["energy_kwh"]
        .mean()
        .reset_index()
    )

    seasonal["Month"] = seasonal["month"].map(
        lambda m: calendar.month_abbr[m]
    )

    fig = px.bar(
        seasonal,
        x="Month",
        y="energy_kwh",
        title="Seasonal Mean Daily Energy",
        labels={
            "energy_kwh": "Energy (kWh/day)"
        },
        color="energy_kwh",
        color_continuous_scale="YlOrRd"
    )

    display_chart(fig)

    # Annual energy

    annual = filtered.groupby("year").agg(
        energy_kwh=("energy_kwh", "sum"),
        records=("date", "nunique")
    ).reset_index()

    annual["Energy_MWh"] = (
        annual["energy_kwh"] / 1000
    )

    annual["Expected_days"] = annual["year"].map(
        lambda y: 366 if calendar.isleap(y) else 365
    )

    annual["Coverage_percent"] = (
        100 * annual["records"]
        / annual["Expected_days"]
    )

    annual["Capacity_factor_percent"] = (
        100 * annual["energy_kwh"]
        / (PLANT_CAPACITY * 24 * annual["records"])
    )

    fig = px.bar(
        annual,
        x="year",
        y="Energy_MWh",
        title="Annual Energy for Available Days",
        hover_data=[
            "records",
            "Coverage_percent"
        ],
        labels={
            "year": "Year",
            "Energy_MWh": "Energy (MWh)"
        }
    )

    display_chart(fig)

    st.caption(
        "Incomplete calendar years are not "
        "extrapolated to full-year production."
    )

    fig = px.line(
        annual,
        x="year",
        y="Capacity_factor_percent",
        markers=True,
        title="Annual Capacity Factor",
        labels={
            "Capacity_factor_percent":
                "Capacity Factor (%)"
        }
    )

    display_chart(fig)

    st.subheader("Annual Energy Statistics")

    st.dataframe(
        annual.round(2),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        annual,
        "annual_energy_statistics.csv",
        "Download Annual Statistics"
    )


# ==================================================
# TAB 3: 30-DAY FORECAST
# ==================================================

with tabs[2]:

    st.header("30-Day Solar Energy Forecast")

    st.caption(
        f"Forecast period: "
        f"{compare['date'].min():%d %b %Y} — "
        f"{compare['date'].max():%d %b %Y}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "XGBoost Total",
        f"{compare['XGBoost'].sum()/1000:.2f} MWh"
    )

    c2.metric(
        "LSTM Total",
        f"{compare['LSTM'].sum()/1000:.2f} MWh"
    )

    c3.metric(
        "XGBoost Daily Mean",
        f"{compare['XGBoost'].mean():,.0f} kWh"
    )

    c4.metric(
        "LSTM Daily Mean",
        f"{compare['LSTM'].mean():,.0f} kWh"
    )

    show_ensemble = st.checkbox(
        "Show experimental ensemble average",
        value=False
    )

    fig = go.Figure()

    for name in ["XGBoost", "LSTM"]:

        fig.add_trace(go.Scatter(

            x=compare["date"],

            y=compare[name],

            mode="lines+markers",

            name=name,

            line=dict(
                color=COLORS[name],
                width=3
            )
        ))

    if show_ensemble:

        fig.add_trace(go.Scatter(
            x=compare["date"],
            y=compare["Ensemble"],
            name="Unvalidated ensemble",
            line=dict(dash="dash")
        ))

    fig.update_layout(
        title="Daily Forecast Comparison",
        xaxis_title="Forecast Date",
        yaxis_title="Energy (kWh)"
    )

    display_chart(fig)

    # Historical context

    fig = go.Figure()

    history = df.tail(60)

    fig.add_trace(go.Scatter(
        x=history["date"],
        y=history["energy_kwh"],
        name="Historical Reference",
        line=dict(color=COLORS["Reference"])
    ))

    for name in ["XGBoost", "LSTM"]:

        fig.add_trace(go.Scatter(
            x=compare["date"],
            y=compare[name],
            name=name,
            line=dict(
                color=COLORS[name],
                dash="dash"
            )
        ))

    fig.update_layout(
        title="Historical Energy and Future Scenario",
        yaxis_title="Energy (kWh)"
    )

    display_chart(fig)

    # Cumulative forecast

    cumulative = compare[[
        "date", "XGBoost", "LSTM"
    ]].copy()

    for name in ["XGBoost", "LSTM"]:

        cumulative[name] = (
            cumulative[name].cumsum() / 1000
        )

    fig = px.line(
        cumulative,
        x="date",
        y=["XGBoost", "LSTM"],
        title="Cumulative Forecast Energy",
        color_discrete_map=COLORS,
        labels={"value": "Energy (MWh)"}
    )

    display_chart(fig)

    st.subheader("Forecast Data")

    st.dataframe(
        compare.round(2),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        compare,
        "solar_forecast_comparison.csv",
        "Download Forecast Comparison"
    )

    st.warning(
        "These forecasts use historical weather "
        "climatology rather than live meteorological "
        "forecasts. Multi-step predictive accuracy "
        "has not yet been validated."
    )


# ==================================================
# TAB 4: MODEL PERFORMANCE
# ==================================================

with tabs[3]:

    st.header("Machine Learning Model Performance")

    best_model = metrics["RMSE_kWh"].idxmin()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Best Model",
        best_model
    )

    c2.metric(
        "Best RMSE",
        f"{metrics.loc[best_model, 'RMSE_kWh']:.2f} kWh"
    )

    c3.metric(
        "Best R²",
        f"{metrics['R2'].max():.4f}"
    )

    c4.metric(
        "Common Test Predictions",
        f"{len(test_compare):,}"
    )

    st.subheader("Evaluation Metrics")

    display_metrics = metrics.copy()

    display_metrics["RMSE_skill_score"] *= 100

    display_metrics = display_metrics.rename(
        columns={
            "RMSE_skill_score": "RMSE_skill_percent"
        }
    )

    st.dataframe(
        display_metrics.round(4),
        use_container_width=True
    )

    metric_plot = metrics.reset_index().rename(
        columns={"index": "Model"}
    )

    fig = px.bar(
        metric_plot,
        x="Model",
        y=["MAE_kWh", "RMSE_kWh"],
        barmode="group",
        title="Prediction Error Comparison",
        labels={"value": "Error (kWh)"}
    )

    display_chart(fig)

    fig = px.bar(
        metric_plot,
        x="Model",
        y="R2",
        color="Model",
        color_discrete_map=COLORS,
        title="Coefficient of Determination (R²)",
        text_auto=".4f"
    )

    display_chart(fig)

    st.subheader("Reference vs Predicted Energy")

    available_days = len(test_compare)

    days = st.slider(
        "Number of test days to display",
        min_value=1,
        max_value=available_days,
        value=min(90, available_days)
    )

    selected = test_compare.tail(days)

    fig = px.line(
        selected,
        x="forecast_date",
        y=[
            "Reference",
            "XGBoost",
            "LSTM",
            "Persistence"
        ],
        color_discrete_map=COLORS,
        labels={"value": "Energy (kWh)"},
        title="One-Day-Ahead Test Predictions"
    )

    display_chart(fig)

    download_csv(
        display_metrics.reset_index().rename(
            columns={"index": "Model"}
        ),
        "model_evaluation_metrics.csv",
        "Download Model Metrics"
    )

    st.caption(
        "These metrics evaluate one-day-ahead "
        "predictions, not 30-day recursive forecasts."
    )


# ==================================================
# TAB 5: MODEL DIAGNOSTICS
# ==================================================

with tabs[4]:

    st.header("Model Diagnostics")

    # XGBoost feature importance

    importance_file = (
        RESULTS_DIR / "xgb_feature_importance.csv"
    )

    if importance_file.exists():

        importance = load_csv(importance_file)

        st.subheader("XGBoost Feature Importance")

        # Use the first two columns of the saved table

        feature_col = importance.columns[0]
        importance_col = importance.columns[1]

        importance = importance.sort_values(
            importance_col
        )

        fig = px.bar(
            importance,
            x=importance_col,
            y=feature_col,
            orientation="h",
            title="Relative Feature Importance",
            color=importance_col,
            color_continuous_scale="Blues"
        )

        fig.update_layout(height=550)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Feature importance describes model "
            "usage, not physical causality."
        )

    # LSTM learning curve

    history_file = (
        RESULTS_DIR / "lstm_training_history.csv"
    )

    if history_file.exists():

        history = load_csv(history_file)

        st.subheader("LSTM Learning Curves")

        best_epoch = lstm_metrics.get(
            "best_epoch", 0
        )

        st.metric(
            "Best Validation Epoch",
            best_epoch
        )

        fig = px.line(
            history,
            x="epoch",
            y=["loss", "val_loss"],
            title="Training and Validation Loss",
            labels={
                "epoch": "Epoch",
                "value": "Scaled MSE"
            }
        )

        if best_epoch:

            fig.add_vline(
                x=best_epoch,
                line_dash="dash",
                annotation_text="Best Epoch"
            )

        display_chart(fig)

    # Residual analysis

    st.subheader("Prediction Residuals")

    residuals = pd.DataFrame({

        "XGBoost": (
            test_compare["Reference"]
            - test_compare["XGBoost"]
        ),

        "LSTM": (
            test_compare["Reference"]
            - test_compare["LSTM"]
        )

    })

    fig = px.histogram(
        residuals,
        x=["XGBoost", "LSTM"],
        barmode="overlay",
        opacity=0.65,
        nbins=50,
        title="Residual Distributions",
        color_discrete_map=COLORS,
        labels={"value": "Residual (kWh)"}
    )

    display_chart(fig)

    # Prediction scatter plots

    st.subheader("Reference vs Prediction Scatter")

    c1, c2 = st.columns(2)

    for name, column in zip(
        ["XGBoost", "LSTM"],
        [c1, c2]
    ):

        with column:

            fig = px.scatter(
                test_compare,
                x="Reference",
                y=name,
                opacity=0.5,
                title=name
            )

            low = min(
                test_compare["Reference"].min(),
                test_compare[name].min()
            )

            high = max(
                test_compare["Reference"].max(),
                test_compare[name].max()
            )

            fig.add_trace(go.Scatter(
                x=[low, high],
                y=[low, high],
                mode="lines",
                name="Perfect Prediction",
                line=dict(dash="dash")
            ))

            fig.update_layout(
                xaxis_title="Reference Energy (kWh)",
                yaxis_title="Predicted Energy (kWh)"
            )

            display_chart(fig)


# ==================================================
# TAB 6: METHODOLOGY
# ==================================================

with tabs[5]:

    st.header("Scientific Methodology")

    st.subheader("1. Meteorological Dataset")

    st.markdown("""
    Historical daily meteorological data were obtained
    from NASA POWER for Jiri, Nepal.

    Input variables include:

    - Solar irradiation
    - Ambient temperature
    - Relative humidity
    - Wind speed
    - Precipitation
    """)

    st.subheader("2. Physical System Parameters")

    parameters = pd.DataFrame({

        "Parameter": [
            "Installed capacity",
            "Reference module efficiency",
            "Active module area",
            "Performance ratio",
            "Temperature coefficient",
            "Nominal operating cell temperature"
        ],

        "Value": [
            "1 MWp",
            "20%",
            "5,000 m²",
            "0.75",
            "0.004 / °C",
            "45 °C"
        ]
    })

    st.dataframe(
        parameters,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("3. Cell Temperature Model")

    st.latex(
        r"T_c = T_a + "
        r"\frac{NOCT-20}{800}G"
    )

    st.markdown("""
    Here, G represents approximate mean daylight
    irradiance in W/m².
    """)

    st.subheader("4. Temperature-Dependent Efficiency")

    st.latex(
        r"\eta(T_c) = "
        r"\eta_{ref}[1-\gamma(T_c-25)]"
    )

    st.subheader("5. Daily PV Energy Generation")

    st.latex(
        r"E = H \times A \times \eta(T_c) \times PR"
    )

    st.markdown("""
    - H: Daily solar irradiation (kWh/m²)
    - A: Active module area (m²)
    - η: Temperature-dependent module efficiency
    - PR: Performance ratio for other system losses
    """)

    st.subheader("6. Capacity Factor")

    st.latex(
        r"CF = \frac{E}{P_{rated}\times24}"
        r"\times100\%"
    )

    st.subheader("7. Machine Learning Models")

    st.markdown("""
    **XGBoost**

    Gradient-boosted decision trees using meteorological,
    seasonal and historical energy features.

    **LSTM**

    A recurrent neural network using a 30-day historical
    sequence and eight input features.

    **Persistence**

    A baseline model assuming tomorrow's energy
    equals today's energy.
    """)

    st.subheader("8. Evaluation Metrics")

    st.latex(
        r"MAE = \frac{1}{n}"
        r"\sum_{i=1}^{n}|y_i-\hat{y}_i|"
    )

    st.latex(
        r"RMSE = \sqrt{\frac{1}{n}"
        r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
    )

    st.latex(
        r"R^2 = 1 - "
        r"\frac{\sum(y_i-\hat{y}_i)^2}"
        r"{\sum(y_i-\bar{y})^2}"
    )

    st.latex(
        r"Skill = 1 - "
        r"\frac{RMSE_{model}}{RMSE_{persistence}}"
    )

    st.subheader("9. Scientific Limitations")

    st.markdown("""
    - Energy generation is physically estimated,
      not measured at an operational PV plant.
    - Horizontal irradiation is used rather than
      detailed plane-of-array irradiation.
    - Shading, snow accumulation, inverter clipping
      and detailed terrain effects are not modelled.
    - Future meteorological inputs are based on
      historical daily climatology.
    - Recursive forecasts may accumulate errors
      and underestimate daily variability.
    - The experimental ensemble is not independently
      validated.
    - Multi-step forecasting accuracy is evaluated separately
      using daily and weekly rolling-origin backtesting.
    - Overlapping forecast windows are not statistically independent.
    """)

    st.subheader("10. Conclusion")

    st.markdown(f"""
    Both machine learning models outperform the
    persistence baseline in the reported one-day-ahead
    evaluation.

    **{best_model}** achieves the lowest reported RMSE
    of **{metrics.loc[best_model, 'RMSE_kWh']:.2f} kWh**.

    The results illustrate the potential of combining
    physical modelling, meteorological data and
    machine learning for renewable energy analysis.
    """)



# ==================================================
# TAB 7: BACKTESTING ANALYSIS
# ==================================================

with tabs[6]:

    render_backtesting_dashboard()


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; opacity:0.7;">
        Solar PV Energy Forecasting Project |
        Developed by Rabin Prakash Dahal |
        Physics and Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
