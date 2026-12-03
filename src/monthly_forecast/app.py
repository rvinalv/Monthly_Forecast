
import io
import joblib
import yaml
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from monthly_forecast.data.loader import load_data
from monthly_forecast.train import train
from monthly_forecast.predict import predict


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Sales Forecast",
    page_icon="📊",
    layout="wide",
)

ROOT_DIR = Path(__file__).parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yml"


# ==========================================================
# LOAD CONFIGURATION
# ==========================================================

@st.cache_data
def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_data(ttl=3600)
def get_data():
    return load_data()


try:
    config = load_config()
except Exception as e:
    st.error(f"Failed to load configuration: {e}")
    st.stop()


# ==========================================================
# SESSION STATE
# ==========================================================

STATE_DEFAULTS = {
    "model_result": None,
    "model_version": None,
    "model_metrics": None,
    "prediction_df": None,
    "run_config": None,
    "is_saved": False,
    "reports": [],
}

for key, value in STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare historical or future data.

    Keeps series identifiers for the training function.
    The target column is preserved when present.
    """

    df = df.copy()

    if "provShare" in df.columns:
        df = df.dropna(subset=["provShare"])

    if "MiladiDate" not in df.columns:
        raise ValueError("MiladiDate column is missing.")

    df["MiladiDate"] = pd.to_datetime(
        df["MiladiDate"],
        errors="coerce"
    )

    df = df.dropna(subset=["MiladiDate"])

    df["year"] = df["MiladiDate"].dt.year
    df["month"] = df["MiladiDate"].dt.month

    df = df.drop(
        columns=[
            "MiladiDate",
            "ShMonth",
            "StrategicRank",
        ],
        errors="ignore",
    )

    return df.reset_index(drop=True)


def calculate_metrics(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    r2 = (
        r2_score(y_true, y_pred)
        if len(y_true) > 1
        else np.nan
    )

    denominator = np.sum(np.abs(y_true))

    wmape = (
        np.sum(np.abs(y_true - y_pred)) / denominator * 100
        if denominator != 0
        else np.nan
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "WMAPE": wmape,
    }


def get_model_parameters(cfg, model_name):
    """
    Generate model parameter widgets dynamically
    from config.yml.
    """

    parameters = cfg["models"][model_name]["parameters"]

    selected_params = {}

    for name, specification in parameters.items():

        param_type = specification["type"]
        default = specification["default"]

        label = name.replace("_", " ").title()

        if param_type == "categorical":

            options = specification["options"]

            default_index = options.index(default)

            selected_params[name] = st.sidebar.selectbox(
                label,
                options=options,
                index=default_index,
                key=f"param_{model_name}_{name}",
            )

        elif param_type == "boolean":

            selected_params[name] = st.sidebar.checkbox(
                label,
                value=default,
                key=f"param_{model_name}_{name}",
            )

        elif param_type in ("int", "optional_int"):

            if param_type == "optional_int":

                use_value = st.sidebar.checkbox(
                    f"Set {label}",
                    value=default is not None,
                    key=f"use_{model_name}_{name}",
                )

                if not use_value:
                    selected_params[name] = None
                    continue

            selected_params[name] = st.sidebar.number_input(
                label,
                min_value=specification.get("min"),
                max_value=specification.get("max"),
                value=(
                    default
                    if default is not None
                    else specification.get("min", 2)
                ),
                step=1,
                key=f"param_{model_name}_{name}",
            )

        elif param_type in ("float", "optional_float"):

            if param_type == "optional_float":

                use_value = st.sidebar.checkbox(
                    f"Set {label}",
                    value=default is not None,
                    key=f"use_{model_name}_{name}",
                )

                if not use_value:
                    selected_params[name] = None
                    continue

            selected_params[name] = st.sidebar.number_input(
                label,
                min_value=specification.get("min"),
                max_value=specification.get("max"),
                value=(
                    float(default)
                    if default is not None
                    else float(specification.get("min", 0.1))
                ),
                step=float(specification.get("step", 0.01)),
                format="%.5f",
                key=f"param_{model_name}_{name}",
            )

    return selected_params


def get_column_name(df, candidates):
    """Find the first available column from candidate names."""

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"None of these columns exist: {candidates}"
    )


def filter_series(df, brand_id, province_id, sku_id):

    result = df.copy()

    for column, value in [
        ("brand_id", brand_id),
        ("ProvinceId", province_id),
        ("SKUID", sku_id),
    ]:

        result = result.loc[
            result[column].astype(str) == str(value)
        ]

    return result.copy()


def save_report(report):

    st.session_state.reports.append(report)

    st.session_state.model_result = report["model_result"]
    st.session_state.model_version = report["version"]
    st.session_state.model_metrics = report["metrics"]
    st.session_state.prediction_df = report["predictions"]
    st.session_state.run_config = report["config"]
    st.session_state.is_saved = True


# ==========================================================
# HEADER
# ==========================================================

st.title("📊 Monthly Sales Forecast")
st.caption(
    "Monthly sales forecasting with Random Forest, "
    "XGBoost and Support Vector Regression."
)

st.divider()


# ==========================================================
# TABS
# ==========================================================

tab1, tab2 = st.tabs([
    "Forecast",
    "Model Reports",
])


# ==========================================================
# LOAD DATA
# ==========================================================

try:

    province_df, brand_df, main_df, future_df = get_data()

except Exception as e:

    st.error(f"Failed to load data: {e}")
    st.stop()


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("Forecast Settings")

available_models = [
    name
    for name in config["available_models"]
    if name in config["models"]
    and config["models"][name].get("enabled", False)
]

if not available_models:
    st.sidebar.error("No enabled models found.")
    st.stop()

default_model = config.get("default_model")

default_index = (
    available_models.index(default_model)
    if default_model in available_models
    else 0
)

model_name = st.sidebar.selectbox(
    "Select Model",
    options=available_models,
    index=default_index,
)

st.sidebar.subheader("Model Parameters")

user_params = get_model_parameters(
    config,
    model_name,
)

st.sidebar.divider()

st.sidebar.subheader("Data Filters")

brand_column = get_column_name(
    brand_df,
    ["brandname", "brand_name"],
)

brand_id_column = get_column_name(
    brand_df,
    ["brand_id", "BrandId"],
)

province_name_column = get_column_name(
    province_df,
    ["ProvinceName", "Province_name"],
)

province_id_column = get_column_name(
    province_df,
    ["ProvinceId", "ProvinceID"],
)

brand_options = sorted(
    brand_df[brand_column].dropna().unique().tolist(),
    key=str,
)

province_options = sorted(
    province_df[province_name_column].dropna().unique().tolist(),
    key=str,
)

if not brand_options or not province_options:
    st.warning("No brands or provinces available.")
    st.stop()

brand_name = st.sidebar.selectbox(
    "Brand",
    brand_options,
)

province_name = st.sidebar.selectbox(
    "Province",
    province_options,
)

brand_id = brand_df.loc[
    brand_df[brand_column] == brand_name,
    brand_id_column,
].iloc[0]

province_id = province_df.loc[
    province_df[province_name_column] == province_name,
    province_id_column,
].iloc[0]

# Filter data by brand and province

historical_filtered = filter_series(
    main_df,
    brand_id,
    province_id,
    main_df["SKUID"].iloc[0],
) if not main_df.empty else main_df.copy()

future_filtered = future_df.loc[
    (future_df["brand_id"].astype(str) == str(brand_id))
    & (future_df["ProvinceId"].astype(str) == str(province_id))
].copy()

# Find available SKUs

historical_filtered = main_df.loc[
    (main_df["brand_id"].astype(str) == str(brand_id))
    & (main_df["ProvinceId"].astype(str) == str(province_id))
].copy()

sku_options = sorted(
    historical_filtered["SKUID"].dropna().unique().tolist(),
    key=str,
)

if not sku_options:
    st.warning("No SKUs found for the selected brand and province.")
    st.stop()

sku_id = st.sidebar.selectbox(
    "SKU",
    options=sku_options,
)

# Select forecast horizon

forecast_horizon = st.sidebar.selectbox(
    "Forecast Horizon (Months)",
    options=[1, 2, 3, 6],
    index=2,
)

# Select SKU in both datasets

historical_filtered = filter_series(
    historical_filtered,
    brand_id,
    province_id,
    sku_id,
)

future_filtered = filter_series(
    future_filtered,
    brand_id,
    province_id,
    sku_id,
)


# ==========================================================
# FORECAST TAB
# ==========================================================

with tab1:

    st.header("Forecast")

    col1, col2, col3 = st.columns(3)

    col1.metric("Selected Model", model_name.upper())
    col2.metric("Forecast Horizon", f"{forecast_horizon} Months")
    col3.metric("Selected SKU", str(sku_id))

    st.divider()

    if historical_filtered.empty:

        st.warning("No historical data available.")

    elif future_filtered.empty:

        st.warning("No future data available.")

    else:

        st.subheader("Selected Data")

        with st.expander("View historical data"):
            st.dataframe(
                historical_filtered,
                use_container_width=True,
            )

        with st.expander("View future data"):
            st.dataframe(
                future_filtered,
                use_container_width=True,
            )

        run_forecast = st.button(
            "🚀 Run Forecast",
            type="primary",
            use_container_width=True,
        )

        if run_forecast:

            try:

                with st.spinner(
                    "Preparing data, training model and generating forecasts..."
                ):

                    # --------------------------------------
                    # 1. Prepare historical data
                    # --------------------------------------

                    historical_filtered = (
                        historical_filtered
                        .sort_values("MiladiDate")
                        .reset_index(drop=True)
                    )

                    historical_prepared = prepare_data(
                        historical_filtered
                    )

                    target = config["data"]["target"]

                    if target not in historical_prepared.columns:
                        raise ValueError(
                            f"Target column '{target}' not found."
                        )

                    if len(historical_prepared) < 3:
                        raise ValueError(
                            "At least 3 historical observations are required."
                        )

                    # --------------------------------------
                    # 2. Temporal holdout evaluation
                    # --------------------------------------

                    test_size = min(
                        forecast_horizon,
                        len(historical_prepared) - 2,
                    )

                    train_data = historical_prepared.iloc[
                        :-test_size
                    ].copy()

                    test_data = historical_prepared.iloc[
                        -test_size:
                    ].copy()

                    # Train evaluation model

                    evaluation_model = train(
                        df=train_data,
                        cfg=config,
                        model_name=model_name,
                        user_params=user_params,
                    )

                    # Predict holdout observations

                    X_test = test_data.drop(
                        columns=[target]
                    )

                    evaluation_predictions = predict(
                        future_df=X_test,
                        trained_model=evaluation_model,
                    )

                    y_true = test_data[target].values

                    y_pred = evaluation_predictions[
                        "prediction"
                    ].values

                    metrics = calculate_metrics(
                        y_true,
                        y_pred,
                    )

                    # --------------------------------------
                    # 3. Train final model on all history
                    # --------------------------------------

                    final_model = train(
                        df=historical_prepared,
                        cfg=config,
                        model_name=model_name,
                        user_params=user_params,
                    )

                    # --------------------------------------
                    # 4. Prepare future data
                    # --------------------------------------

                    future_filtered = (
                        future_filtered
                        .sort_values("MiladiDate")
                        .reset_index(drop=True)
                    )

                    # Keep requested forecast horizon

                    future_dates = pd.to_datetime(
                        future_filtered["MiladiDate"]
                    )

                    selected_dates = sorted(
                        future_dates.dropna().unique()
                    )[:forecast_horizon]

                    future_selected = future_filtered.loc[
                        future_dates.isin(selected_dates)
                    ].copy()

                    if future_selected.empty:
                        raise ValueError(
                            "No future observations available for the selected horizon."
                        )

                    future_prepared = prepare_data(
                        future_selected
                    )

                    # --------------------------------------
                    # 5. Generate future predictions
                    # --------------------------------------

                    forecast_result = predict(
                        future_df=future_prepared,
                        trained_model=final_model,
                    )

                    forecast_result.insert(
                        0,
                        "MiladiDate",
                        future_selected["MiladiDate"].values,
                    )

                    forecast_result = forecast_result.sort_values(
                        "MiladiDate"
                    ).reset_index(drop=True)

                    # --------------------------------------
                    # 6. Save report in session state
                    # --------------------------------------

                    version = datetime.now().strftime(
                        "%Y%m%d_%H%M%S"
                    )

                    run_config = {
                        "model": model_name,
                        "parameters": user_params,
                        "brand": brand_name,
                        "province": province_name,
                        "sku": str(sku_id),
                        "forecast_horizon": forecast_horizon,
                    }

                    report = {
                        "version": version,
                        "model_result": final_model,
                        "metrics": metrics,
                        "predictions": forecast_result,
                        "config": run_config,
                        "evaluation_predictions": pd.DataFrame({
                            "actual": y_true,
                            "predicted": y_pred,
                        }),
                    }

                    save_report(report)

                st.success("Forecast generated successfully!")

            except Exception as e:

                st.error(f"Forecast failed: {e}")

    # ======================================================
    # RESULTS
    # ======================================================

    if st.session_state.model_result is not None:

        st.divider()

        st.subheader("Model Evaluation")

        metrics = st.session_state.model_metrics

        metric_columns = st.columns(5)

        for column, (name, value) in zip(
            metric_columns,
            metrics.items(),
        ):

            formatted_value = (
                f"{value:.4f}"
                if pd.notna(value)
                else "N/A"
            )

            column.metric(name, formatted_value)

        st.caption(
            "Evaluation metrics are calculated on the chronological "
            "holdout period, not on the training data."
        )

        # ----------------------------------------------
        # Forecast results
        # ----------------------------------------------

        st.divider()

        st.subheader("Future Forecast")

        prediction_df = st.session_state.prediction_df

        display_columns = [
            column
            for column in [
                "MiladiDate",
                "year",
                "month",
                "prediction",
            ]
            if column in prediction_df.columns
        ]

        st.dataframe(
            prediction_df[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------
        # Download forecast
        # ----------------------------------------------

        csv_data = prediction_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download Forecast CSV",
            data=csv_data,
            file_name="monthly_sales_forecast.csv",
            mime="text/csv",
        )

        # ----------------------------------------------
        # Download model
        # ----------------------------------------------

        model_buffer = io.BytesIO()

        joblib.dump(
            st.session_state.model_result,
            model_buffer,
        )

        st.download_button(
            "⬇️ Download Trained Model",
            data=model_buffer.getvalue(),
            file_name="monthly_forecast_model.joblib",
            mime="application/octet-stream",
        )

        st.caption(
            f"Model version: {st.session_state.model_version}"
        )


# ==========================================================
# MODEL REPORTS TAB
# ==========================================================

with tab2:

    st.header("Model Reports")

    reports = st.session_state.reports

    if not reports:

        st.info(
            "No model reports available. Run a forecast first."
        )

    else:

        st.subheader("Experiment History")

        report_rows = []

        for report in reports:

            row = {
                "Version": report["version"],
                "Model": report["config"]["model"],
                "Brand": report["config"]["brand"],
                "Province": report["config"]["province"],
                "SKU": report["config"]["sku"],
                "Horizon": report["config"]["forecast_horizon"],
            }

            row.update(report["metrics"])

            report_rows.append(row)

        reports_df = pd.DataFrame(report_rows)

        st.dataframe(
            reports_df,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        st.subheader("Compare Models")

        if len(reports) > 1:

            comparison_df = reports_df[
                ["Version", "Model", "RMSE", "MAE", "WMAPE", "R2"]
            ].copy()

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True,
            )

            # RMSE comparison

            chart_df = comparison_df.set_index("Version")[
                ["RMSE", "MAE"]
            ]

            st.bar_chart(chart_df)

        else:

            st.info(
                "Run additional experiments to compare models."
            )

        st.divider()

        st.subheader("Experiment Details")

        selected_version = st.selectbox(
            "Select Experiment",
            options=[
                report["version"]
                for report in reports
            ],
        )

        selected_report = next(
            report
            for report in reports
            if report["version"] == selected_version
        )

        st.json(selected_report["config"])

        st.write("Evaluation Metrics")

        st.json(selected_report["metrics"])

        st.write("Forecast Results")

        st.dataframe(
            selected_report["predictions"],
            use_container_width=True,
            hide_index=True,
        )

        # Download selected experiment

        buffer = io.BytesIO()

        joblib.dump(
            selected_report["model_result"],
            buffer,
        )

        st.download_button(
            "Download Selected Model",
            data=buffer.getvalue(),
            file_name=f"model_{selected_version}.joblib",
            mime="application/octet-stream",
            key=f"download_{selected_version}",
        )
