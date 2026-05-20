import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/logreg.joblib")

st.title("📉 Customer Churn Prediction")
st.write("Fill in the customer details below and click **Predict Churn**.")

st.subheader("💰 Account Info")
col1, col2, col3 = st.columns(3)
with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
with col2:
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
with col3:
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)

st.subheader("👤 Demographics")
col4, col5, col6, col7 = st.columns(4)
with col4:
    gender = st.selectbox("Gender", ["Male", "Female"])
with col5:
    senior_citizen = st.selectbox("Senior Citizen", ["0", "1"])
with col6:
    partner = st.selectbox("Partner", ["Yes", "No"])
with col7:
    dependents = st.selectbox("Dependents", ["Yes", "No"])

st.subheader("📞 Phone Services")
col8, col9 = st.columns(2)
with col8:
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
with col9:
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

st.subheader("🌐 Internet Services")
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
col10, col11, col12, col13 = st.columns(4)
with col10:
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
with col11:
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
with col12:
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
with col13:
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
col14, col15 = st.columns(2)
with col14:
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
with col15:
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

st.subheader("🧾 Billing")
col16, col17, col18 = st.columns(3)
with col16:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
with col17:
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
with col18:
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])

input_data = pd.DataFrame({
    "tenure":           [tenure],
    "MonthlyCharges":   [monthly_charges],
    "TotalCharges":     [str(total_charges)],
    "gender":           [gender],
    "SeniorCitizen":    [int(senior_citizen)],
    "Partner":          [partner],
    "Dependents":       [dependents],
    "PhoneService":     [phone_service],
    "MultipleLines":    [multiple_lines],
    "InternetService":  [internet_service],
    "OnlineSecurity":   [online_security],
    "OnlineBackup":     [online_backup],
    "DeviceProtection": [device_protection],
    "TechSupport":      [tech_support],
    "StreamingTV":      [streaming_tv],
    "StreamingMovies":  [streaming_movies],
    "Contract":         [contract],
    "PaperlessBilling": [paperless_billing],
    "PaymentMethod":    [payment_method],
})

if st.button("🔍 Predict Churn"):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0]
    churn_prob = round(probability[1] * 100, 1)
    stay_prob  = round(probability[0] * 100, 1)
    st.divider()
    if prediction[0] == 1:
        st.error(f"⚠️ This customer is **likely to churn** ({churn_prob}% probability)")
    else:
        st.success(f"✅ This customer is **likely to stay** ({stay_prob}% probability)")
    st.subheader("Confidence")
    st.progress(int(churn_prob), text=f"Churn risk: {churn_prob}%")