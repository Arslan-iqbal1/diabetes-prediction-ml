"""Diabetes Prediction (Pima Indians, Kaggle) - full ML lifecycle.

Steps (teacher's checklist):
  1. Gather data   : Kaggle Pima Indians Diabetes dataset (768 rows, 9 columns)
  2. Prepare data  : explicit nulls check, duplicate removal, impossible
                     zeros treated as missing values, median imputation,
                     IQR noise/outlier clipping, standard scaling.
                     Imputation / clipping / scaling statistics are fitted
                     on the TRAINING split only, so no information leaks
                     from the test set into training.
  3. Train         : 70/30 stratified split; 5 models compared
  4. Test          : 30% hold-out test set (accuracy, precision, recall,
                     F1, ROC-AUC, confusion matrix)
  5. Validate      : 5-fold cross-validation on the training set
  6. Deploy        : best model saved to output/best_model.joblib and
                     used by app.py (local Streamlit predictor; cloud deploy pending)

Run:  python train_model.py
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"


def main():
    warnings.filterwarnings("ignore")
    raw = pd.read_csv("data/pima-indians-diabetes.csv")
    report = {"dataset": {"rows": int(raw.shape[0]), "columns": int(raw.shape[1])}}

    # ---- 2a. Explicit nulls -------------------------------------------------
    report["explicit_nulls_total"] = int(raw.isna().sum().sum())

    # ---- 2b. Duplicates ------------------------------------------------------
    n_dup = int(raw.duplicated().sum())
    df = raw.drop_duplicates().reset_index(drop=True)
    report["duplicate_rows_removed"] = n_dup

    # ---- 2c. Impossible zeros = hidden missing values -----------------------
    zero_counts = {c: int((df[c] == 0).sum()) for c in ZERO_AS_MISSING}
    report["impossible_zero_counts"] = zero_counts
    report["hidden_missing_cells"] = int(sum(zero_counts.values()))
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)

    # ---- 70/30 stratified split (before any statistic is computed) -----------
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    report["split"] = {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                       "train_positive": int(y_train.sum()),
                       "test_positive": int(y_test.sum())}

    # ---- 2d. Median imputation (medians fitted on TRAIN only) ----------------
    medians = X_train.median(numeric_only=True)
    report["imputation_medians"] = {c: round(float(medians[c]), 2) for c in ZERO_AS_MISSING}
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    # ---- 2e. Noise / outlier clipping, IQR fences fitted on TRAIN only -------
    clipped = {}
    clip_bounds = {}
    for c in FEATURES:
        q1, q3 = X_train[c].quantile(0.25), X_train[c].quantile(0.75)
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        clip_bounds[c] = (float(lo), float(hi))
        n_clip_train = int(((X_train[c] < lo) | (X_train[c] > hi)).sum())
        n_clip_test = int(((X_test[c] < lo) | (X_test[c] > hi)).sum())
        X_train[c] = X_train[c].clip(lo, hi)
        X_test[c] = X_test[c].clip(lo, hi)
        clipped[c] = {"train_values_clipped": n_clip_train,
                      "test_values_clipped": n_clip_test}
    report["iqr_clipped_values"] = clipped

    # ---- Cleaned full frame (for Orange / Azure import) ----------------------
    clean_full = df.copy()
    clean_full[ZERO_AS_MISSING] = clean_full[ZERO_AS_MISSING].replace(0, np.nan)
    full_medians = clean_full.median(numeric_only=True)
    clean_full = clean_full.fillna(full_medians)
    for c in FEATURES:
        q1, q3 = clean_full[c].quantile(0.25), clean_full[c].quantile(0.75)
        clean_full[c] = clean_full[c].clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    clean_full.to_csv("data/pima-clean.csv", index=False)
    report["clean_rows"] = int(clean_full.shape[0])

    # ---- 3. Train + 5. Validate + 4. Test -------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(probability=True, random_state=RANDOM_STATE),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        results[name] = {
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        }
        fitted[name] = pipe
        print(f"{name}: CV={results[name]['cv_accuracy_mean']} "
              f"test_acc={results[name]['test_accuracy']} "
              f"F1={results[name]['test_f1']} AUC={results[name]['test_roc_auc']}")

    # Model selection uses VALIDATION (5-fold CV on the training set) only.
    # The test set is touched exactly once, for the final evaluation below.
    best_name = max(results, key=lambda n: results[n]["cv_accuracy_mean"])
    report["models"] = results
    report["best_model"] = best_name
    report["selection_criterion"] = "highest 5-fold CV accuracy on training set"
    print("\nBest model (by 5-fold CV accuracy):", best_name)

    # Feature importance from the Random Forest pipeline
    rf = fitted["Random Forest"].named_steps["model"]
    report["feature_importance_random_forest"] = {
        f: round(float(v), 4) for f, v in
        sorted(zip(FEATURES, rf.feature_importances_), key=lambda t: -t[1])}

    joblib.dump(fitted[best_name], "output/best_model.joblib")
    joblib.dump({"medians": medians.to_dict(), "clip_bounds": clip_bounds,
                 "features": FEATURES, "zero_as_missing": ZERO_AS_MISSING},
                "output/preprocess.joblib")
    with open("output/metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Saved output/best_model.joblib and output/metrics.json")
    print(classification_report(y_test, fitted[best_name].predict(X_test),
                                target_names=["No diabetes", "Diabetes"]))


if __name__ == "__main__":
    main()
