
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"


st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📊",
    layout="centered"
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()


st.title("Telecom Customer Churn Prediction")

st.write(
    "Enter the customer details below to predict "
    "whether the customer is likely to churn."
)


col1, col2 = st.columns(2)


with col1:
    age = st.number_input(
        "Age", min_value=18, max_value=100, value=35
    )

    tenure = st.number_input(
        "Tenure", min_value=0, value=12
    )

    usage_frequency = st.number_input(
        "Usage Frequency", min_value=0, value=15
    )

    support_calls = st.number_input(
        "Support Calls", min_value=0, value=2
    )

    payment_delay = st.number_input(
        "Payment Delay", min_value=0, value=5
    )


with col2:
    total_spend = st.number_input(
        "Total Spend", min_value=0.0, value=500.0
    )

    last_interaction = st.number_input(
        "Last Interaction", min_value=0, value=10
    )

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    subscription_type = st.selectbox(
        "Subscription Type", ["Basic", "Standard", "Premium"]
    )

    contract_length = st.selectbox(
        "Contract Length", ["Monthly", "Quarterly", "Annual"]
    )


if st.button("Predict"):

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
        "Contract Length": contract_length
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if int(prediction) == 1:
            st.error("Customer is likely to Churn")
        else:
            st.success("Customer is Not likely to Churn")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = list(model.classes_)

            churn_index = classes.index(1)
            churn_probability = probabilities[churn_index]

            st.subheader("Prediction Probability")

            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

            probability_df = pd.DataFrame(
                {"Probability": probabilities},
                index=[
                    "Not Churn" if label == 0 else "Churn"
                    for label in classes
                ]
            )

            st.bar_chart(probability_df)

        with st.expander("View Customer Details"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
