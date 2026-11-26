
import pandas as pd
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading Training Dataset...")

# Load training data
train_data = pd.read_csv("data/train.csv")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# Create models folder
os.makedirs("models", exist_ok=True)

# Model 1: Logistic Regression
print("\nTraining Logistic Regression...")

logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_train)

print("Logistic Regression Accuracy:",
      accuracy_score(y_train, logistic_predictions))

# Save Logistic Regression
joblib.dump(logistic_model, "models/logistic_model.pkl")

# Model 2: Random Forest
print("\nTraining Random Forest...")

random_forest_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_train)

print("Random Forest Accuracy:",
      accuracy_score(y_train, rf_predictions))

# Save Random Forest
joblib.dump(random_forest_model, "models/random_forest_model.pkl")

print("\nBoth Models Trained Successfully!")
print("Models saved in models folder.")
