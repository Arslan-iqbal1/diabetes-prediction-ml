"""Diabetes Prediction - deployment app (Streamlit).

Live: https://diabetes-prediction-iub.streamlit.app/
Educational demo only - not a medical diagnosis tool.
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.main .block-container {padding-top: 1.6rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#0b3b5e,#0e7c86); color:white;
       padding:26px 30px; border-radius:16px; margin-bottom:18px;}
.hero h1 {color:white; margin:0 0 6px 0; font-size:2rem;}
.hero p {margin:0; opacity:.92;}
.result-high {background:#fdecec; border:1px solid #f5b5b5; color:#7a1010;
       padding:18px 22px; border-radius:14px; font-size:1.15rem;}
.result-low {background:#e7f6ec; border:1px solid #a9dcbb; color:#0d5c2e;
       padding:18px 22px; border-radius:14px; font-size:1.15rem;}
div[data-testid="stMetric"] {background:#f4f8fb; border:1px solid #dbe7ef;
       padding:12px 16px; border-radius:12px;}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] div {color:#12384f !important;}
.stButton>button {width:100%; height:3rem; font-size:1.05rem; font-weight:600;
       border-radius:10px;}
</style>
<div class="hero">
  <h1>🩺 Diabetes Prediction</h1>
  <p>Machine Learning based diabetes risk prediction using the Kaggle Pima
     Indians Diabetes dataset. Enter the patient's measurements and press Predict.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("About this project")
    st.write("**Model:** Logistic Regression (best of 5 models compared)")
    st.write("**Dataset:** Pima Indians Diabetes (768 patients)")
    st.write("**Test accuracy:** 74.5%")
    st.write("**ROC-AUC:** 0.84")
    st.divider()
    st.subheader("Team Members")
    st.write("- M. Arslan (S24BSEEN1M01102)")
    st.write("- Muhammad Abubakar Irshad (S24BSEEN1M01099)")
    st.write("- Muhammad Faheem (S24BSEEN1M01063)")
    st.write("The Islamia University of Bahawalpur")
    st.divider()
    st.caption("Educational demo only. This is not a medical diagnosis - "
               "always consult a doctor for real health decisions.")

model = joblib.load("output/best_model.joblib")
prep = joblib.load("output/preprocess.joblib")
FEATURES = prep["features"]
MEDIANS = prep["medians"]
BOUNDS = prep["clip_bounds"]
ZERO_AS_MISSING = prep["zero_as_missing"]

FIELDS = {
    "Pregnancies": ("Pregnancies", 1.0, 0.0, 20.0, 1.0, "Number of pregnancies"),
    "Glucose": ("Glucose (mg/dL)", 110.0, 0.0, 300.0, 1.0, "Plasma glucose concentration, 2-hour OGTT"),
    "BloodPressure": ("Blood Pressure (mm Hg)", 70.0, 0.0, 140.0, 1.0, "Diastolic blood pressure"),
    "SkinThickness": ("Skin Thickness (mm)", 25.0, 0.0, 100.0, 1.0, "Triceps skin fold thickness"),
    "Insulin": ("Insulin (mu U/ml)", 80.0, 0.0, 900.0, 1.0, "2-hour serum insulin"),
    "BMI": ("BMI", 28.0, 0.0, 70.0, 0.1, "Body mass index"),
    "DiabetesPedigreeFunction": ("Diabetes Pedigree Function", 0.4, 0.0, 3.0, 0.01,
                                  "Family history score of diabetes"),
    "Age": ("Age (years)", 35.0, 1.0, 120.0, 1.0, "Age in years"),
}

c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients in dataset", "768")
c2.metric("Models compared", "5")
c3.metric("Test accuracy", "74.5%")
c4.metric("ROC-AUC", "0.84")
st.write("")

tab_predict, tab_results, tab_about = st.tabs(
    ["🔍 Predict", "📊 Model Results", "ℹ️ How it works"])

with tab_predict:
    st.subheader("Patient measurements")
    values = {}
    left, right = st.columns(2)
    for i, f in enumerate(FEATURES):
        label, default, lo, hi, step, help_text = FIELDS[f]
        with (left if i % 2 == 0 else right):
            values[f] = st.number_input(label, min_value=lo, max_value=hi,
                                        value=default, step=step, help=help_text)
    st.write("")
    if st.button("Predict Diabetes Risk", type="primary"):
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
        st.write("")
        if pred == 1:
            st.markdown(f'<div class="result-high">⚠️ <b>Result: DIABETES RISK</b>'
                        f' — probability <b>{risk:.1%}</b></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-low">✅ <b>Result: NO DIABETES</b>'
                        f' — diabetes probability <b>{risk:.1%}</b></div>',
                        unsafe_allow_html=True)
        st.write("")
        st.progress(risk, text=f"Diabetes probability: {risk:.1%}")
        st.caption("Educational demo only. This is not a medical diagnosis - "
                   "always consult a doctor for real health decisions.")

with tab_results:
    st.subheader("Model performance (test set: 231 patients)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", "74.5%")
    m2.metric("ROC-AUC", "0.835")
    m3.metric("Cross-validation", "78.0%")
    st.write("")
    a, b = st.columns(2)
    with a:
        st.image("output/confusion_matrix.png", caption="Confusion matrix")
    with b:
        st.image("output/feature_importance.png", caption="Feature importance")
    st.write("Five models were compared (Logistic Regression, Decision Tree, "
             "Random Forest, SVM and KNN). Logistic Regression was selected "
             "by 5-fold cross-validation. Glucose is the most important "
             "feature, followed by BMI and Age.")

with tab_about:
    st.subheader("How this project works")
    st.markdown("""
1. **Data:** Kaggle Pima Indians Diabetes dataset - 768 patients, 8 medical features.
2. **Preprocessing:** Impossible zero values (652 hidden missing values) were
   replaced with training medians, and 479 outlier values were clipped using IQR.
3. **Split:** 70/30 stratified train/test split (537 train, 231 test).
4. **Models:** Logistic Regression, Decision Tree, Random Forest, SVM and KNN
   were trained and compared with 5-fold cross-validation.
5. **Best model:** Logistic Regression - test accuracy 74.5%, ROC-AUC 0.84.
6. **Deployment:** This Streamlit app, deployed from GitHub.

The same workflow was also verified in Orange Data Mining.
""")

st.divider()
st.caption("Diabetes Prediction Using Machine Learning · Artificial Intelligence "
           "project · The Islamia University of Bahawalpur")
