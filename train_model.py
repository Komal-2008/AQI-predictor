"""
AQI (Air Quality Index) Predictor - Model Training Script
-----------------------------------------------------------
Trains a simple ML model to classify Air Quality category
based on pollutant levels. Uses a synthetic but realistic
dataset (based on standard Indian AQI breakpoints) so you
don't need to download anything separately.

Run this first:  python train_model.py
It will create 'aqi_model.pkl' which the Streamlit app uses.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

np.random.seed(42)

# ---------------------------------------------------------
# 1. Generate a realistic synthetic dataset
#    (In a real project you'd load a Kaggle CSV instead,
#     but this keeps things fast & dependency-free)
# ---------------------------------------------------------
n_samples = 2000

pm25 = np.random.uniform(0, 400, n_samples)
pm10 = pm25 * np.random.uniform(1.0, 1.8, n_samples)
no2 = np.random.uniform(0, 200, n_samples)
so2 = np.random.uniform(0, 100, n_samples)
co = np.random.uniform(0, 10, n_samples)
o3 = np.random.uniform(0, 150, n_samples)

def get_category(pm25_val):
    if pm25_val <= 30:
        return "Good"
    elif pm25_val <= 60:
        return "Satisfactory"
    elif pm25_val <= 90:
        return "Moderate"
    elif pm25_val <= 120:
        return "Poor"
    elif pm25_val <= 250:
        return "Very Poor"
    else:
        return "Severe"

labels = [get_category(v) for v in pm25]

df = pd.DataFrame({
    "PM2.5": pm25,
    "PM10": pm10,
    "NO2": no2,
    "SO2": so2,
    "CO": co,
    "O3": o3,
    "Category": labels
})

print("Sample data:")
print(df.head())
print("\nCategory distribution:")
print(df["Category"].value_counts())

# ---------------------------------------------------------
# 2. Train / test split
# ---------------------------------------------------------
X = df[["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------
# 3. Train model
# ---------------------------------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nModel trained. Test Accuracy: {acc*100:.2f}%")

# ---------------------------------------------------------
# 4. Save model
# ---------------------------------------------------------
with open("aqi_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as aqi_model.pkl")
