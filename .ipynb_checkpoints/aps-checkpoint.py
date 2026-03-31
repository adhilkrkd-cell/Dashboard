import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib
import os

# ------------------------------------------------------------
# 1. Load and preprocess data (cached)
# ------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_excel("Productivity_Class.xlsx")
    return df

@st.cache_resource
def train_model():
    df = load_data()

    # Separate features and target
    X = df.drop("Productivity_Level", axis=1)
    y = df["Productivity_Level"]

    # Identify categorical and numerical columns
    categorical_cols = ["Gender", "Occupation", "Device_Type"]
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    # Encode categorical features
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    # Scale numerical features
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    # Apply SMOTE to balance classes
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)

    # Train a Random Forest classifier (you can change this to any model from your notebook)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_resampled, y_resampled)

    return model, scaler, label_encoders, numerical_cols, categorical_cols

# ------------------------------------------------------------
# 2. Streamlit UI
# ------------------------------------------------------------
st.set_page_config(page_title="Productivity Level Predictor", layout="centered")
st.title("📊 Productivity Level Predictor")
st.markdown("Enter your details below to predict your productivity level (Low / Medium / High).")

# Load model and preprocessors
model, scaler, label_encoders, numerical_cols, categorical_cols = train_model()

# Create input fields
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=60, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    occupation = st.selectbox("Occupation", ["Student", "Business Owner", "Freelancer", "Employee"])
    device_type = st.selectbox("Device Type", ["iOS", "Android"])
    daily_phone_hours = st.number_input("Daily Phone Hours", min_value=0.0, max_value=24.0, value=6.0, step=0.1)
    social_media_hours = st.number_input("Social Media Hours", min_value=0.0, max_value=24.0, value=4.0, step=0.1)

with col2:
    sleep_hours = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.1)
    stress_level = st.slider("Stress Level", min_value=1, max_value=10, value=5)
    app_usage_count = st.number_input("App Usage Count", min_value=0, max_value=100, value=30)
    caffeine_intake_cups = st.number_input("Caffeine Intake (cups)", min_value=0, max_value=10, value=2)
    weekend_screen_time = st.number_input("Weekend Screen Time (hours)", min_value=0.0, max_value=24.0, value=8.0, step=0.1)

# Collect raw inputs into a DataFrame for display later
raw_input_data = pd.DataFrame({
    "Age": [age],
    "Gender": [gender],
    "Occupation": [occupation],
    "Device_Type": [device_type],
    "Daily_Phone_Hours": [daily_phone_hours],
    "Social_Media_Hours": [social_media_hours],
    "Sleep_Hours": [sleep_hours],
    "Stress_Level": [stress_level],
    "App_Usage_Count": [app_usage_count],
    "Caffeine_Intake_Cups": [caffeine_intake_cups],
    "Weekend_Screen_Time_Hours": [weekend_screen_time]
})

# Preprocess input for prediction
processed_input = raw_input_data.copy()
for col in categorical_cols:
    le = label_encoders[col]
    # Handle unseen labels by mapping to -1? For simplicity, we'll use transform.
    # If a new category appears, this will raise an error. In practice, you might handle it.
    processed_input[col] = le.transform(processed_input[col])

processed_input[numerical_cols] = scaler.transform(processed_input[numerical_cols])

# Predict when button is clicked
if st.button("Predict Productivity Level"):
    prediction = model.predict(processed_input)[0]

    # Display result with appropriate message
    st.subheader("🎯 Prediction Result")
    if prediction == "Low":
        st.error("⚠ High screen usage may be reducing productivity.")
    elif prediction == "Medium":
        st.warning("⚡ Productivity is moderate. Try improving sleep and reducing screen time.")
    else:  # "High"
        st.balloons()
        st.success("🚀 Excellent productivity habits!")

    # Show the input data used
    st.subheader("📊 Input Data Used for Prediction")
    st.dataframe(raw_input_data)