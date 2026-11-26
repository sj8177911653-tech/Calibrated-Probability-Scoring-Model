
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve

print("Loading Test Dataset...")

test_data = pd.read_csv("data/test.csv")

X_test = test_data.drop("target", axis=1)
y_test = test_data["target"]

# Load models
models = {
    "Logistic Regression": joblib.load("models/logistic_model.pkl"),
    "Random Forest": joblib.load("models/random_forest_model.pkl"),
    "Logistic Calibrated": joblib.load("models/logistic_calibrated.pkl"),
    "Random Forest Calibrated": joblib.load("models/random_forest_calibrated.pkl")
}

# Graph 1: Reliability Diagram
print("Creating Reliability Diagram...")

plt.figure(figsize=(9, 7))

for name, model in models.items():

    probabilities = model.predict_proba(X_test)[:, 1]

    fraction_positive, mean_predicted = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="uniform"
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=name
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect Calibration")

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positive Samples")
plt.title("Reliability Diagram")
plt.legend()
plt.grid(True)

plt.savefig("outputs/reliability_diagram.png")
plt.close()

# Graph 2: Probability Comparison
print("Creating Probability Comparison...")

plt.figure(figsize=(10, 6))

for name in ["Logistic Regression", "Logistic Calibrated"]:

    probabilities = models[name].predict_proba(X_test)[:, 1]

    plt.hist(
        probabilities,
        bins=15,
        alpha=0.5,
        label=name
    )

plt.xlabel("Predicted Probability")
plt.ylabel("Number of Samples")
plt.title("Uncalibrated vs Calibrated Probabilities")
plt.legend()
plt.grid(True)

plt.savefig("outputs/probability_comparison.png")
plt.close()

# Graph 3: Performance Comparison
print("Creating Performance Comparison...")

results = pd.read_csv("outputs/evaluation_results.csv")

plt.figure(figsize=(10, 6))

plt.bar(
    results["Model"],
    results["ECE"]
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Expected Calibration Error")
plt.title("Model Calibration Performance")
plt.xticks(rotation=20)
plt.grid(axis="y")

plt.tight_layout()
plt.savefig("outputs/calibration_results.png")
plt.close()

print("\nAll Graphs Created Successfully!")
print("Graphs saved inside outputs folder.")
