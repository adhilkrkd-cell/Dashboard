import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Productivity Predictor",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Load saved objects
# -----------------------------
model = joblib.load("productivity_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")

# -----------------------------
# Title
# -----------------------------
st.title("📱 Screen Time Productivity Predictor")
st.write(
"Predict whether a person's productivity is **Low, Medium, or High** based on their screen usage habits."
)

st.markdown("---")

# -----------------------------
# Input layout
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 15, 80)

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    occupation = st.selectbox(
        "Occupation",
        ["Student", "Business Owner","Freelancer","Employee"]
    )

    device_type = st.selectbox(
        "Device Type",
        ["Android", "iOS", "Laptop", "Tablet"]
    )

    daily_phone_hours = st.number_input("Daily Phone Hours", 0.0, 24.0)

with col2:
    social_media_hours = st.number_input("Social Media Hours", 0.0, 24.0)

    sleep_hours = st.number_input("Sleep Hours", 0.0, 12.0)

    stress_level = st.slider("Stress Level", 0, 10)

    app_usage_count = st.number_input("App Usage Count", 0)

    caffeine = st.slider("Caffeine Intake (cups)", 0,10)

    weekend_screen = st.number_input("Weekend Screen Time Hours", 0.0, 24.0)

# -----------------------------
# Encode categorical variables
# -----------------------------
gender_encoded = label_encoders["Gender"].transform([gender])[0]
occupation_encoded = label_encoders["Occupation"].transform([occupation])[0]
device_encoded = label_encoders["Device_Type"].transform([device_type])[0]

# -----------------------------
# Create dataframe
# -----------------------------
input_data = pd.DataFrame([[

age,
gender_encoded,
occupation_encoded,
device_encoded,
daily_phone_hours,
social_media_hours,
sleep_hours,
stress_level,
app_usage_count,
caffeine,
weekend_screen

]],columns=[

"Age",
"Gender",
"Occupation",
"Device_Type",
"Daily_Phone_Hours",
"Social_Media_Hours",
"Sleep_Hours",
"Stress_Level",
"App_Usage_Count",
"Caffeine_Intake_Cups",
"Weekend_Screen_Time_Hours"

])

st.markdown("---")

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Productivity"):

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)

    result = target_encoder.inverse_transform(prediction)[0]

    st.success(f"🎯 Predicted Productivity Level: **{result}**")

    if result == "Low":
        st.error("⚠ High screen usage may be reducing productivity.")

    elif result == "Medium":
        st.warning("⚡ Productivity is moderate. Try improving sleep and reducing screen time.")

    else:
        st.balloons()
        st.success("🚀 Excellent productivity habits!")

    st.subheader("📊 Input Data Used for Prediction")
    st.dataframe(input_data)