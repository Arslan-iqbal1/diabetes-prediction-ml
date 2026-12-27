"""Diabetes Prediction - deployment app (Streamlit).

Run locally:   streamlit run app.py
Deploy free:   push this project to GitHub, then connect the repo at
               share.streamlit.io (Streamlit Community Cloud, free for
               public apps) - the same route used for the FasalGuard app.
Educational demo only - not a medical diagnosis tool.
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")
st.title("🩺 Diabetes Prediction")
st.write("Enter the patient's measurements. The model is Logistic Regression, "
         "trained on the Kaggle Pima Indians Diabetes dataset "
         "(test accuracy 74.5%, ROC-AUC 0.84).")

model = joblib.load("output/best_model.joblib")
prep = joblib.load("output/preprocess.joblib")
FEATURES = prep["features"]
MEDIANS = prep["medians"]
BOUNDS = prep["clip_bounds"]
ZERO_AS_MISSING = prep["zero_as_missing"]

LABELS = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose (mg/dL)",
    "BloodPressure": "Blood Pressure (mm Hg)",
    "SkinThickness": "Skin Thickness (mm)",
    "Insulin": "Insulin (mu U/ml)",
    "BMI": "BMI",
    "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
    "Age": "Age (years)",
}

values = {}
for f in FEATURES:
    values[f] = st.number_input(LABELS[f], min_value=0.0, value=0.0, step=1.0)

if st.button("Predict"):
    row = []
    for f in FEATURES:
        v = float(values[f])
        if f in ZERO_AS_MISSING and v == 0:
            v = MEDIANS[f]
        lo, hi = BOUNDS[f]
        row.append(min(max(v, lo), hi))
    frame = pd.DataFrame([row], columns=FEATURES)
    pred = int(model.predict(frame)[0])
    risk = float(model.predict_proba(frame)[0][1])
    st.progress(risk)
    if pred == 1:
        st.error(f"Result: DIABETES RISK - probability {risk:.1%}")
    else:
        st.success(f"Result: NO DIABETES - diabetes probability {risk:.1%}")
    st.caption("Educational demo only. This is not a medical diagnosis - "
               "always consult a doctor for real health decisions.")
