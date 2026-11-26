
import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss
)

print("Loading Test Dataset...")

test_data = pd.read_csv("data/test.csv")

X_test = test_data.drop("target", axis=1)
y_test = test_data["target"]

# Load all models
models = {
    "Logistic Regression": joblib.load("models/logistic_model.pkl"),
    "Random Forest": joblib.load("models/random_forest_model.pkl"),
    "Logistic Calibrated": joblib.load("models/logistic_calibrated.pkl"),
    "Random Forest Calibrated": joblib.load("models/random_forest_calibrated.pkl")
}

# Expected Calibration Error
def calculate_ece(y_true, probabilities, bins=10):

    y_true = np.array(y_true)
    probabilities = np.array(probabilities)

    bin_edges = np.linspace(0, 1, bins + 1)
    ece = 0

    for i in range(bins):
        mask = (
            (probabilities >= bin_edges[i]) &
            (probabilities < bin_edges[i + 1])
        )

        if i == bins - 1:
            mask = (
                (probabilities >= bin_edges[i]) &
                (probabilities <= bin_edges[i + 1])
            )

        if np.sum(mask) > 0:
            accuracy = np.mean(y_true[mask])
            confidence = np.mean(probabilities[mask])

            ece += (
                np.sum(mask) / len(y_true)
            ) * abs(accuracy - confidence)

    return ece


results = []

print("\nEvaluating Models...\n")

for name, model in models.items():

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    brier = brier_score_loss(y_test, probabilities)
    ece = calculate_ece(y_test, probabilities)
    loss = log_loss(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Brier Score": brier,
        "ECE": ece,
        "Log Loss": loss
    })

    print("Model:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Brier Score:", round(brier, 4))
    print("ECE:", round(ece, 4))
    print("Log Loss:", round(loss, 4))
    print("-" * 40)

# Save evaluation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/evaluation_results.csv",
    index=False
)

print("\nEvaluation Completed Successfully!")
print(results_df.to_string(index=False))
