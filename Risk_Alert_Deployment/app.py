import streamlit as st
import pandas as pd
import joblib
import os

path = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(path, "risk_model.pkl"))
scaler = joblib.load(os.path.join(path, "scaler.pkl"))
imputer = joblib.load(os.path.join(path, "imputer.pkl"))
columns = joblib.load(os.path.join(path, "feature_columns.pkl"))
model_name = joblib.load(os.path.join(path, "model_name.pkl"))

st.title("Risk Alert Classifier")
st.write("Predict whether a customer is Low Risk or High Risk")
st.write("Model:", model_name)

age = st.number_input("Age", 18, 100, 30)

gender = st.selectbox("Gender", ["Male", "Female", "Other"])

region = st.selectbox("Region", ["North", "South", "East", "West", "Central"])

employment = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Unemployed", "Student", "Retired"])

income = st.number_input("Annual Income", min_value=0)

credit = st.number_input("Credit Score", 300, 900, 650)

utilization = st.slider("Credit Utilization Ratio", 0.0, 1.0, 0.3)

missed = st.number_input("Missed Payments in 12 Months", min_value=0)

late = st.number_input("Average Late Payment Days", min_value=0.0)

transactions = st.number_input("Monthly Transaction Count", min_value=0)

spend = st.number_input("Monthly Spend", min_value=0)

cash = st.number_input("Cash Advance Count", min_value=0)

complaints = st.number_input("Complaints", min_value=0)

failed = st.number_input("Failed Login Attempts", min_value=0)

tenure = st.number_input("Account Tenure in Months", min_value=0)

debt = st.number_input("Debt Balance", min_value=0)

if st.button("Predict Risk"):

    data = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "region": [region],
        "employment_type": [employment],
        "annual_income_inr": [income],
        "credit_score": [credit],
        "credit_utilization_ratio": [utilization],
        "missed_payments_12m": [missed],
        "avg_late_payment_days": [late],
        "monthly_transaction_count": [transactions],
        "monthly_spend_inr": [spend],
        "cash_advance_count_6m": [cash],
        "complaints_last_6m": [complaints],
        "failed_login_attempts_3m": [failed],
        "account_tenure_months": [tenure],
        "debt_balance_inr": [debt]
    })

    data = pd.get_dummies(data, dtype=int)
    data = data.reindex(columns=columns, fill_value=0)

    data = scaler.transform(data)
    data = imputer.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("High Risk Customer")
    else:
        st.success("Low Risk Customer")
