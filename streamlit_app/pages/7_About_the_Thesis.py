import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st

import app_utils as U

U.setup("About", "📘")
st.title("📘 About the Thesis")
st.markdown("""
**Title:** Predictive Modeling Using Machine Learning: Regression and Classification
**Authors:** Mamta Kumari and Umang Kumar
**Programme:** MSc Mathematics, Indian Institute of Technology Delhi
**Supervisor:** Dr. Bhawani Sankar Panda

### Research objectives
1. Build a reproducible supervised-learning pipeline (preprocessing → EDA → feature engineering → tuning → evaluation).
2. Compare linear, distance-based, tree-based, kernel, ensemble and neural models on image classification and tabular regression.
3. Quantify uncertainty (bootstrap CIs, McNemar test, corrected resampled t-test) instead of ranking by a single number.
4. Study the effect of PCA, feature selection, hyper-parameter tuning and group-aware validation.
5. Explain model behaviour (importance measures, SHAP, misclassification and occlusion analysis).

### Methodology
- Classification: 9 classical models (raw pixels, PCA, tuned PCA) + ANN + CNN on the official 60k/10k splits.
- Regression: 11 classical models + ANN on UCI Superconductivity, with a test set and CV folds split by chemical formula.
- Hyper-parameter search: `RandomizedSearchCV`, 5-fold (stratified / grouped) CV. Final test sets untouched until the end.

### Technologies
Python 3, NumPy, pandas, scikit-learn, XGBoost, Keras 3 (JAX backend locally, TensorFlow/GPU in Colab), SHAP,
Matplotlib, Seaborn, Plotly, Streamlit, pytest.

### Dataset references and licences
- Y. LeCun, C. Cortes, C. J. C. Burges, *The MNIST database of handwritten digits* (CC BY-SA 3.0); LeCun et al., *Proc. IEEE* 86(11), 1998.
- H. Xiao, K. Rasul, R. Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, arXiv:1708.07747, 2017 (MIT licence, Zalando SE).
- K. Hamidieh, *A data-driven statistical model for predicting the critical temperature of a superconductor*, Computational Materials Science 154 (2018) 346-354; UCI ML Repository, doi:10.24432/C53P47 (CC BY 4.0).

### Limitations
- Experiments ran on a 2-core CPU: hyper-parameter search for image models used a 10k stratified subset, and the search budget was small (6 random configurations per model).
- The ANN regressor used row-based early stopping within the training partition of each outer fold.
- The CNN is a small LeNet-style network without data augmentation; state-of-the-art accuracy is higher.
- Superconductivity features are composition-only; crystal structure, pressure and doping details are not represented, and the data contain repeated, sometimes conflicting, Tc reports.
- Uploaded photographs differ from the training distributions; predictions on them are not reliable indicators of model accuracy.

### Future scope
Data augmentation and deeper CNNs; Bayesian optimisation for tuning; calibrated probabilities; structure-aware
materials descriptors and graph neural networks; conformal prediction intervals for Tc.
""")
st.caption("This application is an academic demonstration. No result here constitutes experimental or professional advice.")
