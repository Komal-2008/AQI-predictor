# 🌫️ AQI Predictor

An ML-powered web app that predicts Air Quality Category (Good / Satisfactory /
Moderate / Poor / Very Poor / Severe) from pollutant levels, and gives health
recommendations + a "what-if" improvement suggestion.

## Problem
People don't easily understand what raw pollutant numbers (PM2.5, NO2, etc.)
mean for their health. This app converts numbers into a clear category + advice.

## Tech Stack
- Python, scikit-learn (Random Forest Classifier)
- Streamlit (web app / UI)
- Pandas, NumPy

## How to Run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Train the model (already included as `aqi_model.pkl`, but you can retrain):
   ```
   python train_model.py
   ```

3. Run the app:
   ```
   streamlit run app.py
   ```

4. Open the local URL shown in terminal (usually http://localhost:8501)

## Features
- Predicts AQI category from 6 pollutant inputs (PM2.5, PM10, NO2, SO2, CO, O3)
- Shows prediction confidence
- Health tip based on category
- Probability breakdown chart across all categories
- "What-if" suggestion: shows how much the category improves if PM2.5 is reduced by 30%

## Files
- `train_model.py` — generates data and trains the model
- `app.py` — Streamlit web app
- `aqi_model.pkl` — trained model (ready to use)
- `requirements.txt` — dependencies
