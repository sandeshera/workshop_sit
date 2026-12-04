
# ============================================
# HOUSE PRICE PREDICTION - STREAMLIT APP
# ============================================

# Import required libraries
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# --------------------------------------------
# 1. Load the saved Machine Learning model  
# --------------------------------------------

# Get the folder where this app.py file is located
#model_path = r"C:\Aiml_workshop_sit\Class_execution\day2_machinelearning\hours_regression\models\house_price_model.joblib"
# Get the folder where this app.py file is located
BASE_DIR = Path(__file__).resolve().parent

# Create the complete path to the trained model
model_path = BASE_DIR / "models" / "house_price_model.joblib"
# Load the trained model
model = joblib.load(model_path)

# --------------------------------------------
# 2. Configure the Streamlit page
# --------------------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Display application title and description
st.title("🏠 House Price Prediction")

st.write(
    "Enter the house details below to predict "
    "its approximate price."
)

st.divider()

# --------------------------------------------
# 3. Collect user inputs
# --------------------------------------------

st.subheader("Enter House Details")

# Input: House area
area_sqft = st.number_input(
    "Area (Square Feet)",
    min_value=600,
    max_value=3000,
    value=1500,
    step=50
)

# Input: Number of bedrooms
bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=5,
    value=3,
    step=1
)

# Input: House age
house_age_years = st.number_input(
    "House Age (Years)",
    min_value=0,
    max_value=30,
    value=5,
    step=1
)

# Input: Distance from city
distance_to_city_km = st.number_input(
    "Distance to City (KM)",
    min_value=1.0,
    max_value=25.0,
    value=8.0,
    step=0.5
)

# --------------------------------------------
# 4. Predict house price
# --------------------------------------------

if st.button("Predict House Price", type="primary"):

    # Prepare user inputs in the same column format
    # used during model training
    input_data = pd.DataFrame({
        "area_sqft": [area_sqft],
        "bedrooms": [bedrooms],
        "house_age_years": [house_age_years],
        "distance_to_city_km": [distance_to_city_km]
    })

    # Generate prediction using the loaded model
    prediction = model.predict(input_data)

    # Display predicted house price
    st.success(
        f"Estimated House Price: ₹{prediction[0]:.2f} Lakhs"
    )

    # Display the entered house details
    st.subheader("House Details")
    st.dataframe(input_data, use_container_width=True)

# --------------------------------------------
# 5. Application information
# --------------------------------------------

st.divider()

st.caption(
    "This application uses a trained Machine Learning model. "
    "Predictions are illustrative and not actual market valuations."
)
