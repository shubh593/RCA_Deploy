from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Prediction App",
    page_icon="📊",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
FEATURE_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def main():
    st.title("📊 Customer Churn Prediction App")
    st.write(
        "Predict whether a telecom customer is likely to churn using a tuned "
        "**Random Forest Classifier** trained on tenure, monthly charges, and total charges."
    )

    model = load_model(MODEL_PATH)
    if model is None:
        st.error(
            "`model.pkl` was not found in the project directory.\n\n"
            "Please add `Customer-Churn.csv` and run `python train_model.py` "
            "(or copy your trained `model.pkl` into the repository root) before making predictions."
        )
        st.stop()

    st.subheader("Enter Customer Details")

    col1, col2, col3 = st.columns(3)
    with col1:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12,
            step=1,
            help="Number of months the customer has stayed with the company.",
        )
    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0,
            help="The amount charged to the customer monthly.",
        )
    with col3:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=10.0,
            help="The total amount charged to the customer.",
        )

    if st.button("Predict Churn", type="primary", use_container_width=True):
        input_df = pd.DataFrame(
            [[tenure, monthly_charges, total_charges]],
            columns=FEATURE_COLUMNS,
        )
        prediction = model.predict(input_df)[0]

        st.divider()
        if str(prediction).strip().lower() == "yes":
            st.error(f"### Prediction: **Churn ({prediction})**")
            st.write("This customer is at **high risk of leaving**. Consider proactive retention offers.")
        else:
            st.success(f"### Prediction: **No Churn ({prediction})**")
            st.write("This customer is **likely to stay**.")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)[0]
            classes = [str(c) for c in model.classes_]
            st.subheader("Prediction Probability")
            for cls, p in zip(classes, proba):
                st.write(f"**{cls}**: {p * 100:.1f}%")
                st.progress(float(p))

    with st.sidebar:
        st.header("About")
        st.write(
            "This app deploys the model developed in "
            "`Industry Algorithm Selection & Local Deployment.ipynb`."
        )
        st.markdown(
            "**Model:** `RandomForestClassifier`  \n"
            "**Parameters:** `n_estimators=100, max_depth=5, random_state=42`  \n"
            "**Features:** `tenure`, `MonthlyCharges`, `TotalCharges`"
        )
        st.markdown(
            "---\n"
            "[GitHub Repository](https://github.com/shubh593/RCA_Deploy)"
        )


if __name__ == "__main__":
    main()
