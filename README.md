# Diabetes Prediction with Machine Learning

Team Members: M. Arslan (S24BSEEN1M01102), Muhammad Abubakar Irshad (S24BSEEN1M01099), Muhammad Faheem (S24BSEEN1M01063)
Subject: Artificial Intelligence — The Islamia University of Bahawalpur

Predict whether a patient has diabetes from 8 medical measurements.
Built for the AI subject project, following the teacher's required
ML lifecycle and toolset.

## Teacher's checklist — where each item lives
| Requirement | Where it is |
|---|---|
| Real-world data (standard dataset) | `data/pima-indians-diabetes.csv` — Pima Indians Diabetes, Kaggle, 768 patients, 9 columns |
| Preprocessing (clean, nulls, duplicates, noise) | `train_model.py` + notebook: 0 explicit nulls, 0 duplicates, 652 hidden missing values (impossible zeros) replaced by medians, 479 values clipped as noise/outliers (IQR rule) |
| Relevant, up-to-date features | 8 medical features; Glucose, BMI and Age are the strongest (see feature importance) |
| Analysis / drag-and-drop tools | `guides/orange-guide.md` (Orange Data Mining widgets), `guides/azure-ml-designer-guide.md` (Azure ML Designer pipeline) |
| ML lifecycle: gather, prepare, train 70/30, test, validate, deploy | Notebook + `train_model.py`: 537 train / 231 test (stratified), 5 models, 5-fold CV validation, local `app.py` prepared/tested (cloud deploy pending) |
| Kaggle | Dataset source |
| Orange Data Mining | `guides/orange-guide.md` |
| Jupyter Notebook | `notebook/diabetes-prediction.ipynb` (executed — outputs included) |
| Azure ML Designer | `guides/azure-ml-designer-guide.md` |
| Google Colab | The notebook runs in Colab as-is (Colab already has pandas + scikit-learn); upload the notebook and the CSV |

## Results (real, from the 30% test set of 231 patients)
| Model | CV accuracy | Test accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (best) | 0.7804 | 0.7446 | 0.6040 | 0.8353 |
| Random Forest | 0.7599 | 0.7489 | 0.6081 | 0.8293 |
| SVM (RBF) | 0.7711 | 0.7489 | 0.6027 | 0.8171 |
| KNN (k=5) | 0.7357 | 0.7576 | 0.6267 | 0.7789 |
| Decision Tree | 0.6910 | 0.6926 | 0.5359 | 0.6498 |

Best model picked on 5-fold CV accuracy (validation), then evaluated
once on the test set. Confusion matrix (Logistic Regression):
TN 127, FP 23, FN 36, TP 45.

## Run it
```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train_model.py     # retrain + compare all models
.venv/bin/python predict.py         # demo: 2 real patients
streamlit run app.py                # deployment app (local)
```

## Demo predictions (real model outputs)
- Patient A (true label: diabetes) -> DIABETES, 65.7% probability
- Patient B (true label: no diabetes) -> NO DIABETES, 3.5% probability

## Deployment status
The Streamlit app (`app.py`) is prepared and tested locally. A public
Streamlit Community Cloud link and the Azure ML Designer run/endpoint
are still pending manual steps — not completed yet. If a public link
is required, push this project to GitHub and connect the repo at
share.streamlit.io. Azure steps are in
`guides/azure-ml-designer-guide.md` (do not pay if Azure asks).

Educational demo only — not a medical diagnosis tool.
