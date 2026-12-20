
import streamlit as st
import pandas as pd
import numpy as np
import json
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AutoValue | Car Price Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD MODEL ----------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "car_price_model.json"

with open(MODEL_PATH, "r") as file:
    model_data = json.load(file)

intercept = model_data["intercept"]
coefficients = np.array(model_data["coefficients"])
feature_names = model_data["feature_names"]

CURRENT_YEAR = 2026

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f4f7fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

[data-testid="stSidebar"] {
    background: #101b35;
}

[data-testid="stSidebar"] * {
    color: #edf3ff !important;
}

.hero {
    background: linear-gradient(120deg, #101b35, #174b91, #087eae);
    padding: 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: white;
    margin-bottom: 10px;
}

.hero p {
    font-size: 16px;
    color: #dceaff;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    padding: 7px 14px;
    border-radius: 20px;
    font-size: 12px;
    margin-bottom: 15px;
}

.section-heading {
    color: #14213d;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #68758c;
    font-size: 14px;
    margin-bottom: 20px;
}

.input-card {
    background: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #e5eaf3;
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(120deg, #102d52, #1765a5);
    padding: 30px;
    border-radius: 20px;
    color: white;
    margin-top: 22px;
    text-align: center;
}

.result-label {
    color: #d6e9ff;
    font-size: 15px;
}

.result-price {
    font-size: 42px;
    font-weight: 800;
    color: white;
    margin: 10px 0;
}

.result-note {
    color: #d6e9ff;
    font-size: 12px;
}

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #1765a5, #0788b8);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: 700;
    min-height: 48px;
    width: 100%;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #102d52;
    color: white;
    border: none;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] > div {
    border-radius: 10px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5eaf3;
    padding: 18px;
    border-radius: 15px;
}

.footer {
    text-align: center;
    color: #8995a9;
    font-size: 12px;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("# 🚘 AutoValue")
    st.markdown("### CAR PRICE INTELLIGENCE")
    st.markdown("---")

    st.markdown("**About this project**")
    st.write(
        "An interactive machine learning application "
        "that estimates used-car selling prices."
    )

    st.markdown("---")
    st.markdown("**Machine Learning Model**")
    st.markdown(
    """
    <div style="
        background:#173d68;
        color:white;
        padding:12px;
        border-radius:10px;
        font-weight:600;
        text-align:center;">
        ✓ Linear Regression
    </div>
    """,
    unsafe_allow_html=True
)

    st.markdown("**Technology Stack**")
    st.write("Python • Pandas • NumPy • Scikit-learn • Streamlit")

    st.markdown("---")
    st.caption("Developed by Vanshika Prajapati")
    st.caption("CodeAlpha Data Science Internship")

# ---------------- HERO SECTION ----------------
st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ MACHINE LEARNING POWERED</div>
    <h1>Find Your Car's True Value.</h1>
    <p>
        Smart used-car price estimation powered by Machine Learning.
        Enter your vehicle details and discover its estimated market value.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- INPUT SECTION ----------------
st.markdown('<div class="section-heading">🚗 Vehicle Information</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subtitle">Enter the details of your car below.</div>',
    unsafe_allow_html=True
)

with st.form("car_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### 📅 Manufacturing Details")

        year = st.number_input(
            "Manufacturing Year",
            min_value=2000,
            max_value=CURRENT_YEAR,
            value=2018,
            step=1
        )

        present_price = st.number_input(
            "Present Price (₹ Lakhs)",
            min_value=0.1,
            max_value=1000.0,
            value=8.0,
            step=0.5
        )

        driven_kms = st.number_input(
            "Kilometers Driven",
            min_value=0,
            max_value=1000000,
            value=30000,
            step=1000
        )

    with col2:
        st.markdown("##### ⚙️ Vehicle Specifications")

        owner = st.selectbox(
            "Number of Previous Owners",
            [0, 1, 2, 3]
        )

        fuel_type = st.selectbox(
            "Fuel Type",
            ["Petrol", "Diesel", "CNG"]
        )

        selling_type = st.selectbox(
            "Seller Type",
            ["Dealer", "Individual"]
        )

        transmission = st.selectbox(
            "Transmission",
            ["Manual", "Automatic"]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "✦  PREDICT CAR SELLING PRICE",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------
if submitted:

    car_age = CURRENT_YEAR - year

    input_data = {
        "Year": year,
        "Present_Price": present_price,
        "Driven_kms": driven_kms,
        "Owner": owner,
        "Car_Age": car_age
    }

    for feature in feature_names:

        if feature.startswith("Fuel_Type_"):
            category = feature.replace("Fuel_Type_", "")
            input_data[feature] = int(fuel_type == category)

        elif feature.startswith("Selling_type_"):
            category = feature.replace("Selling_type_", "")
            input_data[feature] = int(selling_type == category)

        elif feature.startswith("Transmission_"):
            category = feature.replace("Transmission_", "")
            input_data[feature] = int(transmission == category)

    input_df = pd.DataFrame(
        [[input_data.get(name, 0) for name in feature_names]],
        columns=feature_names
    )

    prediction = float(
        np.dot(input_df.iloc[0].values, coefficients) + intercept
    )

    prediction = max(0, prediction)

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">YOUR ESTIMATED CAR SELLING PRICE</div>
        <div class="result-price">₹ {prediction:.2f} Lakhs</div>
        <div class="result-note">
            ✦ Prediction generated using Linear Regression
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Prediction Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric("Car Age", f"{car_age} Years")
    c2.metric("Present Price", f"₹{present_price:.2f} L")
    c3.metric("Distance Driven", f"{driven_kms:,} KM")

    st.info(
        "This prediction is an estimate based on the trained dataset. "
        "Actual resale prices may vary depending on market conditions "
        "and vehicle condition."
    )

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    AUTO VALUE • CAR PRICE PREDICTION • MACHINE LEARNING PROJECT
    <br>
    Built with Python and Streamlit | CodeAlpha Internship
</div>
""", unsafe_allow_html=True)
