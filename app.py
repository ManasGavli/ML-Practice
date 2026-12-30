
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load trained model
MODEL_PATH = Path(__file__).with_name(
    "linear_regression_model.pkl"
)

model = joblib.load(MODEL_PATH)

# Page configuration
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Application title
st.title("🏠 California House Price Prediction")

st.write(
    "Enter the house details below to predict "
    "its estimated median value."
)

st.divider()

# User input form
with st.form("prediction_form"):

    st.subheader("House Details")

    longitude = st.number_input(
        "Longitude",
        value=-119.5,
        min_value=-125.0,
        max_value=-114.0
    )

    latitude = st.number_input(
        "Latitude",
        value=35.5,
        min_value=32.0,
        max_value=42.0
    )

    housing_median_age = st.number_input(
        "Housing Median Age",
        min_value=1.0,
        max_value=52.0,
        value=20.0
    )

    total_rooms = st.number_input(
        "Total Rooms",
        min_value=1.0,
        value=2000.0
    )

    total_bedrooms = st.number_input(
        "Total Bedrooms",
        min_value=0.0,
        value=400.0
    )

    population = st.number_input(
        "Population",
        min_value=1.0,
        value=1000.0
    )

    households = st.number_input(
        "Households",
        min_value=1.0,
        value=350.0
    )

    median_income = st.number_input(
        "Median Income",
        min_value=0.0,
        max_value=20.0,
        value=4.0
    )

    ocean_proximity = st.selectbox(
        "Ocean Proximity",
        [
            "<1H OCEAN",
            "INLAND",
            "ISLAND",
            "NEAR BAY",
            "NEAR OCEAN"
        ]
    )

    submit = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )

# Prediction
if submit:

    input_data = pd.DataFrame({
        "longitude": [longitude],
        "latitude": [latitude],
        "housing_median_age": [housing_median_age],
        "total_rooms": [total_rooms],
        "total_bedrooms": [total_bedrooms],
        "population": [population],
        "households": [households],
        "median_income": [median_income],
        "ocean_proximity": [ocean_proximity]
    })

    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("Prediction Result")

    st.success(
        f"Estimated House Value: ${prediction:,.2f}"
    )

    st.caption(
        "This is a machine learning estimate, "
        "not an actual property valuation."
    )
