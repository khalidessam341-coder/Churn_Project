import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")

st.title("Customer Churn Prediction")
st.markdown("Predict whether a customer is likely to churn based on their demographic and service profile.")

st.header("Customer Profile")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0, step=1.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=500.0, step=10.0)

with col2:
    contract = st.selectbox("Contract Type", options=["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", options=["DSL", "Fiber optic", "No"])

if st.button("Predict Churn"):
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    if not os.path.exists(model_path):
        st.error("Model file not found. Ensure 'model.pkl' is in the project directory.")
    else:
        try:
            model = joblib.load(model_path)
            
            # Populate defaults for features not explicitly requested in UI
            # to satisfy the pipeline's ColumnTransformer
            data = {
                "Tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "Contract": contract,
                "InternetService": internet_service,
                # Defaults for other 14 features
                "SeniorCitizen": 0,
                "gender": "Male",
                "Partner": "No",
                "Dependents": "No",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "OnlineSecurity": "No" if internet_service != "No" else "No internet service",
                "OnlineBackup": "No" if internet_service != "No" else "No internet service",
                "DeviceProtection": "No" if internet_service != "No" else "No internet service",
                "TechSupport": "No" if internet_service != "No" else "No internet service",
                "StreamingTV": "No" if internet_service != "No" else "No internet service",
                "StreamingMovies": "No" if internet_service != "No" else "No internet service",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check"
            }
            
            df = pd.DataFrame([data])
            prediction = model.predict(df)[0]
            probability = model.predict_proba(df)[0][1] if hasattr(model, "predict_proba") else None
            
            st.divider()
            if prediction == 1:
                st.error("⚠️ **Prediction:** High Risk of Churn")
                if probability is not None:
                    st.write(f"Probability: {probability:.1%}")
            else:
                st.success("✅ **Prediction:** Likely to Stay (Retain)")
                if probability is not None:
                    st.write(f"Probability of Churn: {probability:.1%}")
                
        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")
