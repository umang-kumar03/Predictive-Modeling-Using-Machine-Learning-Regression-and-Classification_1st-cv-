# Saved trained models

| Folder | Files | Input expected |
|---|---|---|
| `mnist/`, `fashion_mnist/` | `<model>.joblib` — tuned scikit-learn/XGBoost **Pipelines** (PCA → classifier) for Logistic Regression, KNN, Decision Tree, Random Forest, SVM, XGBoost, Bagging, AdaBoost, Gradient Boosting | array `(n, 784)`, float32, pixel/255 |
| | `ann.keras`, `cnn.keras` — Keras models | ANN `(n, 784)`; CNN `(n, 28, 28, 1)`, pixel/255 |
| `superconductivity/` | `<model>.joblib` — tuned Pipelines (scaler / correlation filter → regressor) for 11 models | array `(n, 81)` in the column order of `train.csv` |
| | `ann_regressor.keras` + `ann_regressor_scaler.joblib` | same, loaded by `src.deep_learning.KerasRegressorPipeline.load` |

Load them through `src/prediction.py` (`load_classifier`, `load_regressor`).

**Versions matter.** Pickled pipelines are loaded reliably only with the library versions in `requirements.txt`
(scikit-learn 1.9.1, XGBoost 3.4.1, Keras 3.16).

**GitHub file-size limit.** The largest file is `superconductivity/random_forest.joblib` at 50,584,757 bytes. The model files total about 231 MiB and fit within GitHub's per-file hard limit. Use only the original trusted model artifacts. Keep an independent archive when updating a pipeline or replacing weights.
