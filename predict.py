"""Predict diabetes risk for one patient with the trained model.

Usage:  python predict.py
Applies the exact same preprocessing as training: impossible zeros are
replaced with the training medians, then IQR clipping, then the saved
pipeline (scaler + Logistic Regression) predicts.

Demo patients are real rows from the Pima dataset (their true labels are
shown only to check the prediction, the model never sees the label).
"""
import joblib
import pandas as pd

model = joblib.load("output/best_model.joblib")
prep = joblib.load("output/preprocess.joblib")
FEATURES = prep["features"]
MEDIANS = prep["medians"]
BOUNDS = prep["clip_bounds"]
ZERO_AS_MISSING = prep["zero_as_missing"]


def predict(patient):
    row = []
    for f in FEATURES:
        v = float(patient[f])
        if f in ZERO_AS_MISSING and v == 0:
            v = MEDIANS[f]
        lo, hi = BOUNDS[f]
        v = min(max(v, lo), hi)
        row.append(v)
    frame = pd.DataFrame([row], columns=FEATURES)
    proba = model.predict_proba(frame)[0]
    pred = int(model.predict(frame)[0])
    return pred, float(proba[1])


if __name__ == "__main__":
    demos = [
        ("Patient A (dataset row 1, true label: diabetes)",
         {"Pregnancies": 6, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 35,
          "Insulin": 0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50}),
        ("Patient B (dataset row 2, true label: no diabetes)",
         {"Pregnancies": 1, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 29,
          "Insulin": 0, "BMI": 26.6, "DiabetesPedigreeFunction": 0.351, "Age": 31}),
    ]
    for name, patient in demos:
        pred, risk = predict(patient)
        print(f"{name}\n  -> Prediction: {'DIABETES' if pred == 1 else 'NO DIABETES'}"
              f"  (diabetes probability: {risk:.1%})\n")
