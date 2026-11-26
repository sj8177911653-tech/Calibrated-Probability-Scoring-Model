

import pandas as pd
import joblib
import os

from sklearn.calibration import CalibratedClassifierCV

print("Loading Trained Models...")

# Load calibration dataset
cal_data = pd.read_csv("data/calibration.csv")

X_cal = cal_data.drop("target", axis=1)
y_cal = cal_data["target"]

# Load trained models
logistic_model = joblib.load("models/logistic_model.pkl")
random_forest_model = joblib.load("models/random_forest_model.pkl")

os.makedirs("models", exist_ok=True)

# Platt Scaling - Logistic Regression
print("\nApplying Platt Scaling...")

logistic_calibrated = CalibratedClassifierCV(
    estimator=logistic_model,
    method="sigmoid",
    cv=3
)

logistic_calibrated.fit(X_cal, y_cal)

joblib.dump(
    logistic_calibrated,
    "models/logistic_calibrated.pkl"
)

# Isotonic Regression - Random Forest
print("\nApplying Isotonic Regression...")

rf_calibrated = CalibratedClassifierCV(
    estimator=random_forest_model,
    method="isotonic",
    cv=3
)

rf_calibrated.fit(X_cal, y_cal)

joblib.dump(
    rf_calibrated,
    "models/random_forest_calibrated.pkl"
)

print("\nCalibration Completed Successfully!")
print("Both calibrated models saved!")
