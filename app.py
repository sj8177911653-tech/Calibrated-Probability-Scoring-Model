
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Calibrated Probability Model",
    page_icon="📊",
    layout="wide"
)

st.title("Calibrated Probability Scoring Model")

st.write(
    "Predict disease probability using Machine Learning "
    "and Probability Calibration."
)

# Load models
@st.cache_resource
def load_models():

    return {
        "Logistic Regression": joblib.load("models/logistic_model.pkl"),
        "Random Forest": joblib.load("models/random_forest_model.pkl"),
        "Logistic Regression (Calibrated)": joblib.load(
            "models/logistic_calibrated.pkl"
        ),
        "Random Forest (Calibrated)": joblib.load(
            "models/random_forest_calibrated.pkl"
        )
    }

models = load_models()

# Load dataset for input ranges
data = pd.read_csv("data/train.csv")
features = data.drop("target", axis=1)

st.sidebar.header("Model Selection")

selected_model = st.sidebar.selectbox(
    "Choose Machine Learning Model",
    list(models.keys())
)

st.subheader("Enter Patient Data")

st.info(
    "Enter feature values to calculate the predicted probability. "
    "This is an educational demonstration, not a medical diagnosis."
)

# Input form
with st.form("prediction_form"):

    input_values = {}

    columns = st.columns(3)

    for i, feature in enumerate(features.columns):

        with columns[i % 3]:

            input_values[feature] = st.number_input(
                feature,
                min_value=float(features[feature].min()),
                max_value=float(features[feature].max()),
                value=float(features[feature].median()),
                format="%.4f"
            )

    submit = st.form_submit_button("Predict Probability")

if submit:

    input_df = pd.DataFrame([input_values])

    model = models[selected_model]

    probabilities = model.predict_proba(input_df)[0]

    malignant_probability = probabilities[0]
    benign_probability = probabilities[1]

    st.divider()

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Malignant Probability",
            f"{malignant_probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Benign Probability",
            f"{benign_probability * 100:.2f}%"
        )

    prediction = model.classes_[probabilities.argmax()]

    if prediction == 0:
        st.error("Predicted Class: Malignant")
    else:
        st.success("Predicted Class: Benign")

    st.write("### Probability Distribution")

    probability_df = pd.DataFrame({
        "Class": ["Malignant", "Benign"],
        "Probability": [
            malignant_probability,
            benign_probability
        ]
    })

    st.bar_chart(
        probability_df.set_index("Class")
    )

    st.caption(
        "Educational model output only. "
        "Not intended for clinical diagnosis."
    )

# Model comparison
st.divider()

st.subheader("Model Evaluation Comparison")

if os.path.exists("outputs/evaluation_results.csv"):

    results = pd.read_csv("outputs/evaluation_results.csv")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Calibration Graphs")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            "outputs/reliability_diagram.png",
            caption="Reliability Diagram",
            use_container_width=True
        )

    with col2:
        st.image(
            "outputs/probability_comparison.png",
            caption="Probability Comparison",
            use_container_width=True
        )

    st.image(
        "outputs/calibration_results.png",
        caption="Calibration Performance Comparison",
        use_container_width=True
    )
