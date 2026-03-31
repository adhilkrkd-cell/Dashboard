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
# Load model and scaler
# -----------------------------

model = joblib.load("productivity_model.pkl")
scaler = joblib.load("scaler.pkl")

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

gender_map = {"Male":1,"Female":0}
occupation_map = {"Business Owner":0,"Employee":1,"Freelancer":2,"Student":3}
device_map = {"Android":0,"iOS":1,"Laptop":2,"Tablet":3}

gender = gender_map[gender]
occupation = occupation_map[occupation]
device_type = device_map[device_type]

# -----------------------------
# Create dataframe
# -----------------------------

input_data = pd.DataFrame([[

age,
gender,
occupation,
device_type,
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

    prediction = model.predict(scaled_data)[0]

    # Map prediction
    productivity_map = {
        0:"High Productivity",
        1:"Low Productivity",
        2:"Medium Productivity"
    }

    result = productivity_map.get(prediction,prediction)

    st.success(f"🎯 Predicted Productivity Level: **{result}**")

    if result == "Low Productivity":
        st.error("⚠ High screen usage may be reducing productivity.")

    elif result == "Medium Productivity":
        st.warning("⚡ Productivity is moderate. Try improving sleep and reducing screen time.")

    else:
        st.balloons()
        st.success("🚀 Excellent productivity habits!")