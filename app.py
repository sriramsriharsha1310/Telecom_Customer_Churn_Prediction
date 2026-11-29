"""Streamlit serving application for the Telecom Churn MLOps Pipeline.

Features:
- Live model inference with churn probability visualization.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata and lineage inspector.
- Real-time data drift monitoring dashboard.
"""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    ALL_FEATURE_COLUMNS,
    INFERENCE_LOG_PATH,
    RAW_DATA_FALLBACK_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)

MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"
SELECTION_PATH = Path(__file__).parent / "reports" / "model_selection.json"
METRICS_PATH = Path(__file__).parent / "reports" / "metrics.json"
COMPARISON_CSV_PATH = Path(__file__).parent / "reports" / "model_comparison.csv"

FEATURES = ALL_FEATURE_COLUMNS

st.set_page_config(
    page_title="Telecom Churn MLOps Production Portal",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_champion_model():
    if not MODEL_PATH.exists():
        # Cloud deployment fallback: auto-train champion if raw dataset exists
        raw_path = Path(__file__).parent / RAW_DATA_FALLBACK_PATH
        if raw_path.exists():
            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
            from sklearn.tree import DecisionTreeClassifier

            raw_data = pd.read_csv(raw_path).drop_duplicates()
            X = raw_data[FEATURES]
            y = pd.to_numeric(raw_data["Churn"]).astype(int)

            numerical_cols = [
                "Age",
                "Tenure",
                "Usage Frequency",
                "Support Calls",
                "Payment Delay",
                "Total Spend",
                "Last Interaction",
            ]
            nominal_cols = ["Gender", "Subscription Type"]
            ordinal_cols = ["Contract Length"]

            preprocessor = ColumnTransformer([
                ("numerical", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", MinMaxScaler()),
                ]), numerical_cols),
                ("nominal", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]), nominal_cols),
                ("ordinal", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OrdinalEncoder(
                        categories=[["Monthly", "Quarterly", "Annual"]],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    )),
                ]), ordinal_cols),
            ])

            fallback_pipeline = Pipeline([
                ("Preprocessor", preprocessor),
                ("Model", DecisionTreeClassifier(
                    criterion="entropy",
                    max_depth=16,
                    min_samples_split=13,
                    min_samples_leaf=1,
                    random_state=42,
                )),
            ])
            fallback_pipeline.fit(X, y)
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(fallback_pipeline, MODEL_PATH)
            return fallback_pipeline
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


def pretty_label(label) -> str:
    """0 -> 'Not Churn', 1 -> 'Churn'"""
    return "Churn" if int(label) == 1 else "Not Churn"


# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
model = load_champion_model()
selection, metrics = load_reports()

with st.sidebar:
    st.title("📊 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Val Acc", f"{crit.get('validation_accuracy_pct', 0.0):.1f}%")
            st.metric("Latency", f"{crit.get('prediction_time_ms', 0.0):.2f} ms")
        with col_b:
            if metrics:
                st.metric("Test Acc", f"{metrics.get('accuracy', 0.0) * 100:.1f}%")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.3f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Inferences", len(log_df))

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "📊 Live Inference",
    "📈 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("Telecom Customer Churn Prediction")
    st.write(
        "Enter the customer details below to receive real-time churn predictions "
        "from the production champion model:"
    )

    if model is None:
        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and select the champion model."
        )
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
        usage_frequency = st.number_input("Usage Frequency", min_value=0, max_value=100, value=15)
        support_calls = st.number_input("Support Calls", min_value=0, max_value=50, value=2)
        payment_delay = st.number_input("Payment Delay (days)", min_value=0, max_value=90, value=5)

    with col2:
        total_spend = st.number_input("Total Spend ($)", min_value=0.0, value=500.0)
        last_interaction = st.number_input("Last Interaction (days)", min_value=0, max_value=90, value=10)
        gender = st.selectbox("Gender", ["Male", "Female"])
        subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
        contract_length = st.selectbox("Contract Length", ["Monthly", "Quarterly", "Annual"])

    input_data = pd.DataFrame([{
        "Age": age,
        "Tenure": tenure,
        "Usage Frequency": usage_frequency,
        "Support Calls": support_calls,
        "Payment Delay": payment_delay,
        "Total Spend": total_spend,
        "Last Interaction": last_interaction,
        "Gender": gender,
        "Subscription Type": subscription_type,
        "Contract Length": contract_length,
    }])[FEATURES]

    if st.button("Predict Churn", type="primary"):
        try:
            prediction = model.predict(input_data)[0]
            pretty_pred = pretty_label(prediction)

            proba_dict = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_data)[0]
                classes = [pretty_label(c) for c in model.classes_]
                proba_dict = {classes[i]: float(proba[i]) for i in range(len(classes))}

            # Log inference to monitoring CSV
            log_inference(input_data, pretty_pred, proba_dict)

            if int(prediction) == 1:
                st.error(f"### Prediction: **Customer is likely to {pretty_pred}**")
            else:
                st.success(f"### Prediction: **Customer is {pretty_pred} (Likely to Stay)**")

            if proba_dict:
                churn_probability = proba_dict.get("Churn", 0.0)
                st.metric("Churn Probability", f"{churn_probability * 100:.2f}%")
                st.write("##### Prediction Probabilities")
                proba_df = pd.DataFrame(
                    list(proba_dict.items()),
                    columns=["Outcome", "Probability"],
                ).set_index("Outcome")
                st.bar_chart(proba_df)

            with st.expander("View Customer Details"):
                st.dataframe(input_data, use_container_width=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")
    st.write("All 6 candidate models were evaluated across 6 criteria to pick the optimal production champion:")

    if COMPARISON_CSV_PATH.exists():
        comp_df = pd.read_csv(COMPARISON_CSV_PATH)
        st.dataframe(comp_df, use_container_width=True)
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference training dataset using the "
        "**Kolmogorov-Smirnov (KS) two-sample test** across numerical customer features."
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else RAW_DATA_FALLBACK_PATH
            if ref_path.exists():
                ref_df = pd.read_csv(ref_path).drop_duplicates()
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Reference Mean": round(d["reference_mean"], 2),
                        "Production Mean": round(d["current_mean"], 2),
                        "Mean Shift": round(d["mean_shift"], 2),
                    })
                st.dataframe(pd.DataFrame(drift_rows), use_container_width=True)

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10), use_container_width=True)
    else:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")
