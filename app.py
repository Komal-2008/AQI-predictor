"""
AQI (Air Quality Index) Predictor - Streamlit App
---------------------------------------------------
Run with:  streamlit run app.py
Make sure you've run train_model.py first so aqi_model.pkl exists.
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="AQI Predictor", page_icon="🌫️", layout="centered")

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_model():
    with open("aqi_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# -----------------------------
# Category info: color + health tip (this is the "unique" bit)
# -----------------------------
CATEGORY_INFO = {
    "Good": {
        "color": "#4CAF50",
        "emoji": "😊",
        "tip": "Air quality is safe. Enjoy outdoor activities freely."
    },
    "Satisfactory": {
        "color": "#8BC34A",
        "emoji": "🙂",
        "tip": "Minor breathing discomfort to sensitive people. Generally safe."
    },
    "Moderate": {
        "color": "#FFEB3B",
        "emoji": "😐",
        "tip": "Breathing discomfort to people with lung/heart disease. Limit prolonged outdoor exertion."
    },
    "Poor": {
        "color": "#FF9800",
        "emoji": "😷",
        "tip": "Breathing discomfort on prolonged exposure. Wear a mask outdoors."
    },
    "Very Poor": {
        "color": "#F44336",
        "emoji": "🤢",
        "tip": "Respiratory illness on prolonged exposure. Avoid outdoor activity, use air purifiers indoors."
    },
    "Severe": {
        "color": "#9C27B0",
        "emoji": "☠️",
        "tip": "Serious health impact even for healthy people. Stay indoors, use N95 mask if going out."
    },
}

# -----------------------------
# Header
# -----------------------------
st.title("🌫️ AQI Predictor")
st.write("Enter pollutant levels to predict the **Air Quality Category** and get health recommendations.")

st.divider()

# -----------------------------
# Inputs
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    pm25 = st.slider("PM2.5 (µg/m³)", 0.0, 400.0, 50.0)
    pm10 = st.slider("PM10 (µg/m³)", 0.0, 500.0, 80.0)
    no2 = st.slider("NO2 (µg/m³)", 0.0, 200.0, 40.0)

with col2:
    so2 = st.slider("SO2 (µg/m³)", 0.0, 100.0, 20.0)
    co = st.slider("CO (mg/m³)", 0.0, 10.0, 1.0)
    o3 = st.slider("O3 (µg/m³)", 0.0, 150.0, 30.0)

st.divider()

# -----------------------------
# Predict
# -----------------------------
if st.button("🔍 Predict Air Quality", use_container_width=True):
    input_data = np.array([[pm25, pm10, no2, so2, co, o3]])
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    confidence = max(probabilities) * 100

    info = CATEGORY_INFO[prediction]

    st.markdown(
        f"""
        <div style="background-color:{info['color']}22; padding:20px; border-radius:12px;
                    border-left: 6px solid {info['color']};">
            <h2 style="margin:0;">{info['emoji']} {prediction}</h2>
            <p style="margin:5px 0 0 0;">Confidence: <b>{confidence:.1f}%</b></p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(f"💡 **Health Tip:** {info['tip']}")

    # Confidence bar for all categories
    st.subheader("Prediction Breakdown")
    prob_df = pd.DataFrame({
        "Category": model.classes_,
        "Probability (%)": probabilities * 100
    }).sort_values("Probability (%)", ascending=False)

    st.bar_chart(prob_df.set_index("Category"))

    # Simple "what-if" suggestion (unique touch)
    st.subheader("♻️ What-if Suggestion")
    if pm25 > 60:
        reduced_pm25 = pm25 * 0.7
        new_pred = model.predict(np.array([[reduced_pm25, pm10, no2, so2, co, o3]]))[0]
        st.write(
            f"If PM2.5 is reduced by 30% (to **{reduced_pm25:.1f} µg/m³**), "
            f"predicted category improves to **{new_pred}**."
        )
    else:
        st.write("PM2.5 levels are already in a good range. Keep it up!")

st.divider()
st.caption("Built with Streamlit + Random Forest • Demo project for hackathon submission")
