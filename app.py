"""Local Streamlit prediction interface for Experiment 10: Telco Customer Churn."""

import json
import os

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(__file__), "churn_model.pkl")
INFO_PATH = os.path.join(os.path.dirname(__file__), "model_info.json")

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="centered",
)

st.title("📊 Telco Customer Churn Predictor")
st.caption("Experiment 10 — Industry Algorithm Selection & Local Deployment (Streamlit)")

if not os.path.exists(MODEL_PATH):
    st.error(
        "Trained model file `churn_model.pkl` not found in this folder.\n\n"
        "Run the Jupyter notebook (`Experiment_10_Industry_Algorithm_Selection_and_Deployment.ipynb`) "
        "and place `churn_model.pkl` here, or run `python train.py` first."
    )
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

# Sidebar: display saved model evaluation metadata if available
with st.sidebar:
    st.header("Model Details")
    if os.path.exists(INFO_PATH):
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
        st.write(f"**Model:** {info.get('model_name', 'N/A')}")
        st.write(f"**Dataset:** `{info.get('dataset', 'telco_churn.csv')}`")
        st.write(f"**Rows Used:** {info.get('rows_used', 'N/A')}")
        st.metric("Test ROC-AUC", f"{info.get('test_roc_auc', 0):.4f}")
        st.metric("Test Accuracy", f"{info.get('test_accuracy', 0):.4f}")
        st.metric("Test F1-Score", f"{info.get('test_f1', 0):.4f}")
    else:
        st.info("`model_info.json` not found. Predictions will still work using `churn_model.pkl`.")

st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=18.25, max_value=118.75, value=70.0, step=0.5
    )
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=8684.8,
        value=round(float(tenure * monthly_charges), 2),
        step=10.0,
    )
    senior_citizen = st.selectbox(
        "Senior Citizen", options=[0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
    )
    paperless_billing = st.selectbox("Paperless Billing", options=["Yes", "No"])

with col2:
    contract = st.selectbox("Contract Type", options=["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", options=["Fiber optic", "DSL", "No"])
    online_security = st.selectbox("Online Security", options=["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", options=["No", "Yes", "No internet service"])
    payment_method = st.selectbox(
        "Payment Method",
        options=[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

if st.button("Predict Churn Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [
            {
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "SeniorCitizen": senior_citizen,
                "Contract": contract,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "TechSupport": tech_support,
                "PaymentMethod": payment_method,
                "PaperlessBilling": paperless_billing,
            }
        ]
    )

    prediction = int(model.predict(input_df)[0])
    churn_prob = float(model.predict_proba(input_df)[0, 1])

    st.divider()
    st.subheader("Prediction Result")
    st.progress(min(max(churn_prob, 0.0), 1.0))

    if prediction == 1:
        st.error(f"**High Churn Risk (Likely to Churn)** — Estimated Probability: **{churn_prob:.1%}**")
        st.write(
            "💡 *Retention Suggestion:* Consider offering a discounted 1-year contract, "
            "free Tech Support trial, or automatic payment incentive."
        )
    else:
        st.success(f"**Low Churn Risk (Likely to Stay)** — Estimated Churn Probability: **{churn_prob:.1%}**")
        st.write(
            "💡 *Retention Suggestion:* Customer appears stable. Continue standard engagement "
            "and periodic loyalty rewards."
        )

    with st.expander("View Input Feature Record"):
        st.dataframe(input_df, use_container_width=True)
