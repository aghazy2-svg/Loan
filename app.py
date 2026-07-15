import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(__file__), "loan_model.joblib")
NN_MODEL_PATH = os.path.join(os.path.dirname(__file__), "nn_model.h5")

st.set_page_config(page_title="Loan Approval Predictor", page_icon="💳", layout="centered")


@st.cache_resource
def load_models():
    from tensorflow import keras
    artifact = joblib.load(MODEL_PATH)
    nn_model = keras.models.load_model(NN_MODEL_PATH)
    return artifact, nn_model


artifact, model = load_models()
preprocessor = artifact["preprocessor"]
meta_model = artifact.get("meta_model")
feature_columns = artifact["feature_columns"]

st.title("Loan Approval Prediction")
st.write("Enter the applicant information below to estimate whether the loan will be approved.")

with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        married = st.selectbox("Married", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])
        home_ownership = st.selectbox("Home Ownership", ["Own", "Mortgage", "Rent"])
        loan_purpose = st.selectbox("Loan Purpose", ["Home", "Education", "Car", "Personal", "Business", "Debt Consolidation"])

    with col2:
        age = st.number_input("Age", min_value=18, max_value=90, value=35)
        applicant_income = st.number_input("Applicant Income ($)", min_value=0, max_value=100000, value=5000)
        coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0, max_value=50000, value=1000)
        loan_amount = st.number_input("Loan Amount ($000)", min_value=1, max_value=1000, value=120)
        loan_term = st.number_input("Loan Term (months)", min_value=12, max_value=600, value=360)
        credit_history = st.number_input("Credit History", min_value=0, max_value=1, value=1)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=700)
        employment_years = st.number_input("Employment Years", min_value=0, max_value=50, value=5)
        existing_loans = st.number_input("Existing Loans", min_value=0, max_value=10, value=1)

    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self Employed": self_employed,
        "Property Area": property_area,
        "Home Ownership": home_ownership,
        "Loan Purpose": loan_purpose,
        "Age": age,
        "Applicant Income($)": applicant_income,
        "Coapplicant Income($)": coapplicant_income,
        "Loan Amount($000)": loan_amount,
        "Loan Term(months)": loan_term,
        "Credit History": credit_history,
        "Credit Score": credit_score,
        "Employment Years": employment_years,
        "Existing Loans": existing_loans,
    }

    input_frame = pd.DataFrame([input_data])
    
    # Add derived features (same as in training)
    input_frame["Total Income"] = input_frame["Applicant Income($)"] + input_frame["Coapplicant Income($)"]
    input_frame["Income_to_Loan"] = input_frame["Applicant Income($)"] / (input_frame["Loan Amount($000)"] + 1e-6)
    input_frame["Credit_Score_Weighted"] = input_frame["Credit Score"] * input_frame["Credit History"]
    input_frame["Property_Score"] = input_frame["Credit Score"] + (input_frame["Credit History"] * 100)
    input_frame["Loan_Stress"] = input_frame["Loan Amount($000)"] / (input_frame["Applicant Income($)"] + 1e-6)
    input_frame["Income_Quality"] = input_frame["Applicant Income($)"] / (input_frame["Credit Score"] + 1e-6)
    
    input_frame = input_frame.reindex(columns=feature_columns)

    transformed = preprocessor.transform(input_frame)
    nn_prob = float(model.predict(transformed, verbose=0)[0][0])
    if meta_model is not None:
        gb_prob = float(meta_model.predict_proba(transformed)[0][1])
        probability = 0.6 * nn_prob + 0.4 * gb_prob
    else:
        probability = nn_prob
    prediction = int(probability >= 0.5)

    if prediction == 1:
        st.success("Prediction: Loan Approved")
    else:
        st.error("Prediction: Loan Not Approved")

    st.metric("Approval Probability", f"{probability * 100:.1f}%")
