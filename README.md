# Calibrated Probability Scoring Model

## Project Overview
This project develops a Machine Learning system that predicts calibrated probability scores instead of only hard classification labels.

It demonstrates how probability calibration improves the reliability of machine learning predictions.

## Objectives
- Train two classification models.
- Generate probability predictions.
- Apply Platt Scaling and Isotonic Regression.
- Evaluate calibration using ECE and Brier Score.
- Visualize calibration performance.
- Build an interactive Streamlit application.

## Dataset
Breast Cancer Wisconsin Dataset from Scikit-learn.

- Total Records: 569
- Features: 30
- Classes: Benign and Malignant

## Machine Learning Models
1. Logistic Regression
2. Random Forest Classifier

## Calibration Techniques
- Platt Scaling (Sigmoid)
- Isotonic Regression

## Evaluation Metrics
- Accuracy
- Brier Score
- Expected Calibration Error (ECE)
- Log Loss

## Technologies Used
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit and Joblib.

## Application Features
- Machine learning model selection.
- Patient feature input.
- Probability prediction.
- Calibrated and uncalibrated model comparison.
- Reliability diagrams.
- Model evaluation metrics.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Conclusion
The project demonstrates probability calibration using two machine learning models and two calibration techniques. It evaluates probability reliability using calibration metrics and visualizations.

**Note:** This project is for educational purposes and is not intended for medical diagnosis.
