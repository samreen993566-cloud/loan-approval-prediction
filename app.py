import streamlit as st
import joblib
import numpy as np
import pandas as pd
import json

# Load model, scaler, feature columns
model = joblib.load('best_model.pkl')
scaler = joblib.load('scaler.pkl')
with open('feature_columns.json', 'r') as f:
    feature_columns = json.load(f)

# Page config
st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")

st.title("🏦 Loan Approval Prediction System")
st.markdown("Fill in the applicant details below to predict loan approval.")
st.divider()

# --- Input Form ---
col1, col2 = st.columns(2)

with col1:
    person_age = st.number_input("Age", min_value=18, max_value=100, value=25)
    person_gender = st.selectbox("Gender", ["Male", "Female"])
    person_education = st.selectbox("Education Level", 
                                     ["High School", "Associate", "Bachelor", "Master", "Doctorate"])
    person_income = st.number_input("Annual Income (₹)", min_value=0, value=50000)
    person_emp_exp = st.number_input("Employment Experience (years)", min_value=0, max_value=50, value=2)

with col2:
    person_home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    loan_amnt = st.number_input("Loan Amount (₹)", min_value=0, value=10000)
    loan_intent = st.selectbox("Loan Intent", 
                                ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=50.0, value=10.0)
    loan_percent_income = st.number_input("Loan as % of Income (0 to 1)", min_value=0.0, max_value=1.0, value=0.2)

st.divider()
col3, col4 = st.columns(2)

with col3:
    cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0, max_value=50, value=3)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)

with col4:
    previous_loan_defaults_on_file = st.selectbox("Previous Loan Default?", ["No", "Yes"])

st.divider()

# --- Encode categorical inputs ---
gender_map = {"Male": 1, "Female": 0}
education_map = {"High School": 0, "Associate": 1, "Bachelor": 2, "Master": 3, "Doctorate": 4}
ownership_map = {"MORTGAGE": 0, "OTHER": 1, "OWN": 2, "RENT": 3}
intent_map = {"DEBTCONSOLIDATION": 0, "EDUCATION": 1, "HOMEIMPROVEMENT": 2, 
              "MEDICAL": 3, "PERSONAL": 4, "VENTURE": 5}
default_map = {"No": 0, "Yes": 1}

# --- Compute engineered features ---
loan_amnt_log = np.log1p(loan_amnt)
person_income_log = np.log1p(person_income)
EMI_estimate = loan_amnt / 12
Income_EMI_Ratio = person_income / (EMI_estimate + 1)
loan_to_income = loan_amnt / (person_income + 1)
credit_risk_score = credit_score / (loan_int_rate + 1)

# --- Build input dataframe ---
input_data = {
    'person_age': person_age,
    'person_gender': gender_map[person_gender],
    'person_education': education_map[person_education],
    'person_income': person_income,
    'person_emp_exp': person_emp_exp,
    'person_home_ownership': ownership_map[person_home_ownership],
    'loan_amnt': loan_amnt,
    'loan_intent': intent_map[loan_intent],
    'loan_int_rate': loan_int_rate,
    'loan_percent_income': loan_percent_income,
    'cb_person_cred_hist_length': cb_person_cred_hist_length,
    'credit_score': credit_score,
    'previous_loan_defaults_on_file': default_map[previous_loan_defaults_on_file],
    'loan_amnt_log': loan_amnt_log,
    'person_income_log': person_income_log,
    'EMI_estimate': EMI_estimate,
    'Income_EMI_Ratio': Income_EMI_Ratio,
    'loan_to_income': loan_to_income,
    'credit_risk_score': credit_risk_score
}

input_df = pd.DataFrame([input_data])[feature_columns]

# --- Predict ---
if st.button("🔍 Predict Loan Approval", use_container_width=True):
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.divider()
    if prediction == 1:
        st.success("✅ Loan APPROVED")
        st.metric("Approval Probability", f"{probability[1]*100:.1f}%")
    else:
        st.error("❌ Loan REJECTED")
        st.metric("Rejection Probability", f"{probability[0]*100:.1f}%")

    st.divider()
    st.subheader("📊 Input Summary")
    st.dataframe(input_df)
