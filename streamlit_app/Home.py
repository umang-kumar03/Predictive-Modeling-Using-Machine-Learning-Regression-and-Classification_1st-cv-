"""Home dashboard.  Run from the repository root:   streamlit run streamlit_app/Home.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app_utils as U
import streamlit as st

U.setup("Home", "🏠")

st.title("Predictive Modeling Using Machine Learning: Regression and Classification")
st.caption("Mamta Kumari and Umang Kumar · MSc Mathematics thesis · Indian Institute of Technology Delhi · Supervisor: Dr. Bhawani Sankar Panda")

st.markdown(
    "A supervised-learning study on three public datasets: "
    "**11 classifiers** on MNIST and Fashion-MNIST (70,000 images each) and **12 regressors** on the "
    "UCI Superconductivity data (21,263 observations). Benchmark results come from "
    "the archived experiments. The prediction pages run the saved models."
)

cdf, rdf = U.classification_results(), U.regression_results()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Datasets", "3", "2 image + 1 tabular")
c2.metric("Models implemented", "23", "11 classifiers + 12 regressors")
if not cdf.empty:
    best_m = cdf[cdf.dataset == "mnist"].sort_values("test_accuracy").iloc[-1]
    best_f = cdf[cdf.dataset == "fashion_mnist"].sort_values("test_accuracy").iloc[-1]
    c3.metric("Best MNIST test accuracy", f"{best_m.test_accuracy:.2%}", best_m.model, delta_color="off")
    c4.metric("Best Fashion-MNIST test accuracy", f"{best_f.test_accuracy:.2%}", best_f.model, delta_color="off")
if not rdf.empty:
    t = rdf[rdf.stage == "tuned"].sort_values("cv_rmse_mean").iloc[0]   # selected by grouped CV, not by test
    st.metric("Superconductivity model selected by grouped CV · test set of unseen formulas",
              f"RMSE {t.test_RMSE:.2f} K · R² {t.test_R2:.3f}", t.model, delta_color="off")

st.subheader("Try a model")
for column, name, label in zip(st.columns(3), (
    "1_Handwritten_Digit_Recognition", "2_Fashion_Image_Classification",
    "3_Superconductivity_Prediction",
), ("Recognize a digit", "Classify clothing", "Estimate critical temperature")):
    column.page_link(f"pages/{name}.py", label=label, width="stretch")

st.subheader("Datasets")
st.dataframe(
    {"Dataset": ["MNIST", "Fashion-MNIST", "UCI Superconductivity"],
     "Task": ["10-class digit classification", "10-class clothing classification", "Regression of critical temperature Tc (K)"],
     "Size": ["60,000 train / 10,000 test", "60,000 train / 10,000 test", "21,263 rows (21,197 after removing 66 exact duplicates)"],
     "Inputs": ["28×28 = 784 pixels", "28×28 = 784 pixels", "81 composition-derived features"],
     "Source": ["LeCun, Cortes & Burges", "Xiao, Rasul & Vollgraf (2017)", "Hamidieh (2018), UCI id 464"]},
    hide_index=True)

st.subheader("Project architecture")
st.graphviz_chart("""
digraph G { rankdir=TB; size="10,7"; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontsize=11];
  dl [label="download_data.py\\nMD5 / content-hash verification"]; pre [label="preprocessing.py\\nscaling, PCA, correlation filter,\\ngroup-aware split"];
  eda [label="eda.py\\nEDA figures"]; cls [label="classification.py\\n9 classical models\\nraw / PCA / tuned"];
  reg [label="regression.py\\n11 models + feature studies"]; deep [label="deep_learning.py\\nANN, CNN, ANN regressor"];
  ev [label="evaluation.py\\nmetrics, bootstrap CI,\\nMcNemar, corrected t-test"]; an [label="analysis.py / explainability.py\\ntables, figures, SHAP"];
  m [label="models/\\nsaved pipelines", shape=cylinder, fillcolor="#fff7e6"]; r [label="results/\\nCSV + figures", shape=cylinder, fillcolor="#fff7e6"];
  app [label="Streamlit app", fillcolor="#e8f7ee"];
  dl -> pre -> {eda cls reg deep}; {cls reg deep} -> ev -> r; {cls reg deep} -> m; r -> an -> r; {m r} -> app; }
""", width="stretch")

st.subheader("Protocol in one paragraph")
st.markdown(
    "- Official 60k/10k splits for the image data; the test sets are used **only** for final reporting.\n"
    "- Every learned transformation (scaler, PCA, feature filter) sits inside a scikit-learn `Pipeline`, so it is "
    "re-fitted inside each cross-validation fold.\n"
    "- Hyper-parameters: `RandomizedSearchCV` with 5-fold stratified CV (images: on a disclosed 10k stratified subset of "
    "the training set; the selected model is then refitted on all 60k images).\n"
    "- Superconductivity: the same chemical formula can occur many times, so the test set and the outer CV folds are "
    "split **by formula** (`GroupShuffleSplit`, `GroupKFold`).\n"
    "- Uncertainty: 95% bootstrap confidence intervals, McNemar tests and the Nadeau-Bengio corrected t-test."
)
st.info("Use the sidebar to open the prediction pages, EDA, model comparison and explainability dashboards.")
