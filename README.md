# Predictive Modeling Using Machine Learning: Regression and Classification

**MSc Mathematics thesis project · Indian Institute of Technology Delhi**
**Authors:** Mamta Kumari and Umang Kumar
**Supervisor:** Dr. Bhawani Sankar Panda

A supervised machine-learning study: **11 classifiers** on MNIST and Fashion-MNIST and
**12 regressors** on the UCI Superconductivity data, with EDA, PCA and feature engineering, hyper-parameter
optimisation, cross-validation, statistical comparison, explainability (SHAP), executed notebooks, a LaTeX thesis
and an 8-page Streamlit application.

Experiment logs and saved predictions are in `results/raw/` and `results/predictions/`. See [verification notes](VERIFICATION.md) for the independent check and its scope.

## Results (executed, official test sets)

### Classification — tuned PCA pipelines and neural networks (test accuracy)

| Model | MNIST | Fashion-MNIST |
|---|---|---|
| CNN | 0.9917 | 0.9244 |
| SVM | 0.9866 | 0.8898 |
| ANN | 0.9795 | 0.8872 |
| XGBoost | 0.9709 | 0.8753 |
| Random Forest | 0.9548 | 0.8664 |
| Gradient Boosting | 0.9460 | 0.8600 |
| KNN | 0.9750 | 0.8545 |
| Bagging | 0.9444 | 0.8503 |
| Logistic Regression | 0.9182 | 0.8379 |
| AdaBoost | 0.9202 | 0.8174 |
| Decision Tree | 0.8492 | 0.7803 |

* **CNN best on both** (99.17% / 92.44%); its margin over the CV-selected classical model (RBF-SVM on PCA) is 0.51 vs 3.46 points, both significant (McNemar).
* PCA(50) helps KNN/SVM on MNIST, hurts every tree model on both datasets; tuning turns AdaBoost from 57.6% (stumps) into 92.0%.
* All stages (raw / PCA / tuned), CIs, F1, ROC-AUC, CV and timings: `results/classification_results.csv`.

### Regression — Superconductivity (test set = 4,177 rows of formulas unseen in training)

| Model | GroupKFold CV RMSE (K) | Test RMSE (K) | Test R² |
|---|---|---|---|
| XGBoost | 9.79 ± 0.52 | 9.95 | 0.914 |
| Random Forest | 9.90 ± 0.50 | 9.84 | 0.916 |
| Bagging | 9.93 ± 0.50 | 9.87 | 0.915 |
| Gradient Boosting | 10.01 ± 0.48 | 9.95 | 0.914 |
| KNN | 10.63 ± 0.42 | 10.47 | 0.904 |
| Decision Tree | 12.75 ± 0.56 | 12.74 | 0.859 |
| ANN | 13.10 ± 1.07 | 13.49 | 0.841 |
| SVR | 13.88 ± 0.38 | 13.49 | 0.841 |
| Ridge | 17.79 ± 0.17 | 17.59 | 0.730 |
| Linear Regression | 17.79 ± 0.18 | 17.58 | 0.730 |
| Lasso | 17.79 ± 0.18 | 17.60 | 0.730 |
| Elastic Net | 17.87 ± 0.18 | 17.61 | 0.730 |

* Selected by grouped CV: **XGBoost** (test RMSE 9.95 K, R² 0.914). Random K-fold CV is 0.4–0.5 K too optimistic because formulas repeat (up to 110×).
* `range_ThermalConductivity` dominates SHAP and permutation importance; errors are largest above 77 K (cuprates).

---

## Repository structure
```text
Predictive-Modeling-ML-Thesis/
├── datasets/                 # raw data are downloaded here by src/download_data.py (not committed)
├── notebooks/                # 01..06 executed Jupyter notebooks (Colab-ready)
├── src/
│   ├── config.py             # seed, folds, subsets  (single source of truth)
│   ├── download_data.py      # download + MD5 / content-hash verification
│   ├── preprocessing.py      # loading, scaling, group split, correlation filter
│   ├── eda.py                # EDA figures
│   ├── classification.py     # 9 classical classifiers: raw / PCA / tuned
│   ├── regression.py         # 11 regressors + feature-selection and leakage studies
│   ├── deep_learning.py      # Keras ANN, CNN, ANN regressor
│   ├── evaluation.py         # metrics, bootstrap CI, McNemar, corrected t-test
│   ├── analysis.py           # result tables, comparison figures, learning curves
│   ├── explainability.py     # importance, permutation importance, SHAP, occlusion
│   └── prediction.py         # model loading + inference for the app and tests
├── scripts/                  # run_*.py entry points, table / notebook builders
├── configs/experiment_config.json
├── models/                   # saved trained pipelines (.joblib) and networks (.keras)
├── results/
│   ├── classification_results.csv
│   ├── regression_results.csv
│   ├── cross_validation_results.csv
│   ├── statistical_tests.csv, *_feature_importance.csv, ...
│   ├── raw/                  # JSON-lines experiment logs + training histories
│   ├── predictions/          # test-set predictions of every model
│   └── visualizations/       # all figures (PNG)
├── streamlit_app/
│   ├── Home.py               # Home dashboard (entry point)
│   ├── pages/                # 7 more pages
│   └── assets/               # small data files so the app runs without the raw datasets
├── reports/
│   ├── thesis/               # LaTeX source (main.tex, chapters/, tables/, references.bib) + main.pdf
│   └── Placement_Interview_Preparation.md
├── tests/                    # pytest unit tests + Streamlit smoke tests
├── requirements.txt  LICENSE  .gitignore
```

## Installation
```bash
git clone https://github.com/<your-username>/Predictive-Modeling-ML-Thesis.git
cd Predictive-Modeling-ML-Thesis
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.download_data                              # downloads and verifies all three datasets
```
Use Python 3.13 for the tested environment. Keep the pinned model-library versions when loading saved pipelines. Load only trusted model artifacts because joblib deserialization can execute code. For inference-only use, the raw dataset download is optional.

## Reproducing the experiments
```bash
python scripts/run_eda.py                     # EDA figures + results/eda_summary.json            (~3 min)
python scripts/run_classification.py          # 9 classical models x {raw, PCA, tuned} x 2 datasets (~2 h, 2 cores)
python scripts/run_regression.py              # 12 regressors + feature & leakage studies          (~1 h)
python scripts/run_deep_learning.py           # ANN (+5-fold CV) and CNN on both datasets          (~1.5 h CPU; minutes on GPU)
python scripts/build_app_assets.py            # small files for the app
python scripts/run_analysis.py                # tables, statistical tests, figures, SHAP
python scripts/make_thesis_tables.py          # LaTeX tables from the results
python scripts/fill_interview_numbers.py      # interview document numbers from the results
python scripts/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
cd reports/thesis && latexmk -pdf main.tex    # thesis PDF
```
All scripts are resumable: finished (stage, model) pairs in `results/raw/*.jsonl` are skipped.

### Google Colab
1. Upload `Predictive-Modeling-ML-Thesis.zip` to the Colab file panel (or push the repo to GitHub and clone it).
2. *Runtime → Change runtime type → GPU* (for the ANN/CNN).
3. Open any notebook from `notebooks/`; its first cell unzips/clones the project, installs the requirements, selects the
   TensorFlow backend (GPU) and downloads the data. Set `RETRAIN_ALL = True` to retrain inside the notebook.
   Or run the scripts directly: `!python scripts/run_deep_learning.py`.

## Running the web application
```bash
streamlit run streamlit_app/Home.py
```
Pages: Home · Handwritten Digit Recognition (draw / upload / test image, compare models) · Fashion Image
Classification · Superconductivity Prediction (existing material, manual input, batch CSV with download) ·
Exploratory Data Analysis · Model Performance Comparison · Explainable AI · About the Thesis.

![Home dashboard](docs/screenshots/home.png)

![Handwritten digit prediction from the drawing canvas](docs/screenshots/digit.png)

### Deployment (Streamlit Community Cloud)
Use Python 3.13 and set the entry point to `streamlit_app/Home.py`. The entry-point directory has a Linux CPU-only dependency list. Its XGBoost wheel provides the same version as the research environment without GPU runtime packages. The app uses the saved models, result tables, charts and bundled test samples. Raw datasets and thesis files are unnecessary for serving the app.

The largest model is 50,584,757 bytes and the saved models total about 231 MiB on disk. All are below the GitHub hard file limit. Models load on demand and the app keeps a bounded cache. For a self-managed Linux host, install with `python -m pip install -r streamlit_app/requirements.txt` and run the same Streamlit entry point.

## Tests
```bash
python -m pytest -q
python -m scripts.verify_results   # after downloading all three raw datasets
```

## Methodology in brief
* Official 60k/10k image splits; test sets used once, for final reporting only.
* Classical pipelines refit learned preprocessing inside each CV fold. The ANN regressor used row-based early stopping within each outer training partition.
* Image models: baseline on raw pixels → baseline with PCA(50) → `RandomizedSearchCV` (6 configs, 5-fold stratified CV)
  on a **disclosed** stratified 10k subset of the training set, then refit on all 60k images.
* Superconductivity: 66 exact duplicates removed; test set (20% of formulas) and all CV folds **grouped by chemical formula**.
* Uncertainty: 95% bootstrap CIs, McNemar tests, Nadeau–Bengio corrected resampled t-tests.
* Explainability: impurity and permutation importance, SHAP (Tree-SHAP for XGBoost), occlusion maps, misclassification analysis.

## Data sources and licences
| Dataset | Reference | Licence |
|---|---|---|
| MNIST | LeCun, Bottou, Bengio & Haffner (1998), *Proc. IEEE* 86(11) | CC BY-SA 3.0 |
| Fashion-MNIST | Xiao, Rasul & Vollgraf (2017), arXiv:1708.07747 | MIT |
| Superconductivity | Hamidieh (2018), *Comput. Mater. Sci.* 154:346–354; UCI doi:10.24432/C53P47 | CC BY 4.0 |

Raw datasets are not committed; `streamlit_app/assets/` contains the 10k test images of both image datasets and the
superconductivity test rows (redistribution permitted by the licences above, with attribution).

## Disclaimer
Academic project. Superconductor predictions are statistical estimates from composition features, not experimental
results. Supervisor approval of the thesis draft remains pending.

## Licence
Code: MIT (see `LICENSE`). Datasets: see the table above.
