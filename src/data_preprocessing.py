
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import os

# Load dataset
print("Loading Breast Cancer Dataset...")

dataset = load_breast_cancer()

X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = pd.Series(dataset.target, name="target")

# Combine features and target
df = X.copy()
df["target"] = y

print("Dataset Loaded Successfully!")
print("Total Records:", len(df))
print("Total Features:", X.shape[1])

# Split into training and temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Split temporary data into calibration and testing
X_cal, X_test, y_cal, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Create data folder if not present
os.makedirs("data", exist_ok=True)

# Save datasets
train_df = X_train.copy()
train_df["target"] = y_train
train_df.to_csv("data/train.csv", index=False)

cal_df = X_cal.copy()
cal_df["target"] = y_cal
cal_df.to_csv("data/calibration.csv", index=False)

test_df = X_test.copy()
test_df["target"] = y_test
test_df.to_csv("data/test.csv", index=False)

print("\nDataset Split Completed!")
print("Training Records:", len(X_train))
print("Calibration Records:", len(X_cal))
print("Testing Records:", len(X_test))

print("\nAll datasets saved successfully!")
