"""Generate the six thesis notebooks (then execute them with nbconvert, see README).
Usage: python scripts/build_notebooks.py"""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "notebooks")


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


SETUP = code(r'''
# ---------------------------------------------------------------- setup (works locally and in Google Colab)
import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    os.environ["KERAS_BACKEND"] = "tensorflow"      # Colab: TensorFlow backend -> uses the GPU if one is attached
    if not os.path.exists("/content/Predictive-Modeling-ML-Thesis"):
        # Option A (after you push the repo to GitHub):
        # !git clone https://github.com/<your-username>/Predictive-Modeling-ML-Thesis.git /content/Predictive-Modeling-ML-Thesis
        # Option B: upload Predictive-Modeling-ML-Thesis.zip in the Colab file panel, then:
        !unzip -q -o /content/Predictive-Modeling-ML-Thesis.zip -d /content/
    os.chdir("/content/Predictive-Modeling-ML-Thesis")
    !pip install -q -r requirements.txt
else:
    os.environ.setdefault("KERAS_BACKEND", "jax")
    if os.path.basename(os.getcwd()) == "notebooks":
        os.chdir("..")
sys.path.insert(0, os.getcwd())

import warnings; warnings.filterwarnings("ignore")
import json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import Image, display
%matplotlib inline
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
from src.config import *
from src.download_data import main as download_all
download_all()                      # downloads (if needed) and verifies MD5 / content hashes
np.random.seed(SEED)
print("working directory:", os.getcwd())
''')


def fig(name):
    return code(f'display(Image("results/visualizations/{name}"))')

# =========================================================================== 01 / 02


def image_notebook(ds, title, nb_name, classes_var):
    other = "Fashion-MNIST" if ds == "mnist" else "MNIST"
    cells = [md(f"""
# {title}
**Thesis:** *Predictive Modeling Using Machine Learning: Regression and Classification* — MSc Mathematics, IIT Delhi
**Supervisor:** Dr. Bhawani Sankar Panda

This notebook covers the complete pipeline for **{'MNIST handwritten digits' if ds == 'mnist' else 'Fashion-MNIST clothing images'}**:
data loading and verification → EDA → preprocessing → 11 models (9 classical + ANN + CNN) → hyper-parameter
optimisation → evaluation → conclusions.

**How results were produced.** The long training runs (≈1–2 h on a 2-core CPU) were executed with
`python scripts/run_classification.py {ds}` and `python scripts/run_deep_learning.py {ds}`; they use exactly the code in
`src/`. This notebook (i) re-runs the fast parts live to show they are reproducible, (ii) loads the saved trained
pipelines and evaluates them live on the official test set, and (iii) reads the experiment logs for the expensive
parts. Set `RETRAIN_ALL = True` below to retrain everything inside the notebook (use a Colab GPU runtime for ANN/CNN).
"""), SETUP, code(f'''
RETRAIN_ALL = False      # True = rerun all experiments here (slow on CPU)
DATASET = "{ds}"
CLASS_NAMES = {classes_var}
from src.preprocessing import load_image_dataset, flatten_and_scale, to_cnn_input, stratified_subset
Xtr_img, ytr, Xte_img, yte = load_image_dataset(DATASET)   # official 60k / 10k split, integrity asserts inside
print("train:", Xtr_img.shape, Xtr_img.dtype, " test:", Xte_img.shape)
print("labels:", np.unique(ytr), " pixel range:", Xtr_img.min(), "-", Xtr_img.max())
'''), md("""
## 1. Exploratory data analysis (training set only)
The test set is not looked at during EDA, so no modelling decision can be influenced by it.
"""), code('''
from src import eda
f = eda.sample_grid(Xtr_img, ytr, CLASS_NAMES); display(f)
f, counts = eda.class_distribution(ytr, yte, CLASS_NAMES); display(f)
print(counts.pivot(index="class", columns="split", values="count"))
'''), md("""
**Observation.** The classes are close to balanced (each class is roughly 10% of both splits), so accuracy is a
meaningful headline metric and stratified splitting keeps this balance in every fold. Macro-F1 is still reported
because it weights every class equally.
"""), code('''
f, s = eda.pixel_intensity(Xtr_img); display(f); print(s)
f, s2 = eda.mean_and_std_images(Xtr_img, ytr, CLASS_NAMES); display(f); print(s2)
f, med = eda.per_image_boxplot(Xtr_img, ytr, CLASS_NAMES); display(f); print(med.round(3))
f, corr = eda.class_similarity(Xtr_img, ytr, CLASS_NAMES); display(f)
'''), md(f"""
**Observations.**
* Most pixels are exactly zero (background) — the intensity histogram is extremely skewed; the data are sparse.
* Border pixels have (almost) zero variance across the whole training set; they carry no information, which is one
  reason a low-dimensional PCA representation works well.
* The box plots show that the amount of "ink" differs strongly between classes
  ({'e.g. digit 1 uses far fewer pixels than 0 or 8' if ds == 'mnist' else 'e.g. sandals use few pixels, while pullovers, coats and bags fill most of the frame'}),
  so even simple global features carry class information.
* The correlation heatmap of the class-mean images shows which classes look alike on average; highly correlated
  pairs are where we expect confusions later.
"""), md(r"""
## 2. Preprocessing
* **Normalisation:** $x \mapsto x/255 \in [0,1]$. A fixed constant learns nothing from data, so it is leakage-free.
* **Flattening** for classical models: $28\times 28 \to \mathbb{R}^{784}$; the CNN keeps the $28\times28\times1$ grid.
* **PCA** (inside the `Pipeline`, fitted on training folds only): project centred data on the top-$k$ eigenvectors
  of the sample covariance $S=\frac1n X_c^\top X_c$: $z = W_k^\top (x-\bar x)$.
* **Train/validation/test:** official test set untouched; hyper-parameters chosen by 5-fold stratified CV.
"""), code('''
Xtr, Xte = flatten_and_scale(Xtr_img), flatten_and_scale(Xte_img)
X_cnn = to_cnn_input(Xtr_img)
print("classical input:", Xtr.shape, Xtr.dtype, "range", Xtr.min(), Xtr.max())
print("CNN input      :", X_cnn.shape)
figs, pca_stats = eda.pca_analysis(Xtr, ytr, CLASS_NAMES)
for f in figs: display(f)
print(pca_stats)
'''), md(r"""
## 3. Models and their mathematics (summary — full derivations in the thesis, Chapter 6)
| Model | Decision rule / objective |
|---|---|
| Logistic (softmax) regression | $P(y=k\mid x)=\dfrac{e^{w_k^\top x+b_k}}{\sum_j e^{w_j^\top x+b_j}}$, minimise cross-entropy $-\sum_i\log P(y_i\mid x_i)+\frac{1}{2C}\lVert W\rVert^2$ |
| KNN | $\hat y(x)=\text{majority}\{y_i : x_i\in N_k(x)\}$, $d(x,x')=\lVert x-x'\rVert_2$ (or $\ell_1$) |
| Decision tree (CART) | greedy split maximising impurity decrease, Gini $G=1-\sum_k p_k^2$ or entropy $H=-\sum_k p_k\log p_k$ |
| Random forest | average of $B$ de-correlated trees grown on bootstrap samples with random feature subsets |
| SVM (RBF) | $\min \frac12\lVert w\rVert^2+C\sum\xi_i$ s.t. $y_i(w^\top\phi(x_i)+b)\ge1-\xi_i$; kernel $K(x,x')=e^{-\gamma\lVert x-x'\rVert^2}$; one-vs-one for 10 classes |
| Bagging | $\hat f(x)=\frac1B\sum_b \hat f^{*b}(x)$ on bootstrap samples (variance reduction) |
| AdaBoost (SAMME) | re-weight misclassified points; $\alpha_m=\eta[\log\frac{1-err_m}{err_m}+\log(K-1)]$ |
| Gradient boosting / XGBoost | additive trees fitted to the negative gradient of the loss; XGBoost adds $\Omega(f)=\gamma T+\frac{\lambda}{2}\lVert w\rVert^2$ and a 2nd-order Taylor step |
| ANN (MLP) | $784\to256\to128\to10$, ReLU, dropout, softmax, Adam on cross-entropy, back-propagation |
| CNN | 2×(conv 3×3 + ReLU + max-pool 2×2) → dense 128 → softmax |
"""), md("""
## 4. Live reproducibility check
The fast models are retrained here from scratch with the same seed and compared with the logged result of the
full experiment. Identical numbers confirm that the logged results come from this code.
"""), code('''
from sklearn.base import clone
from src.classification import baseline_models, make_pipeline
from src.evaluation import classification_metrics, class_scores, timed
log = pd.read_json(f"results/raw/{DATASET}_classical.jsonl", lines=True)
for name in ["Logistic Regression", "Decision Tree", "KNN"]:
    pipe = make_pipeline(baseline_models()[name], use_pca=True)
    _, t = timed(pipe.fit, Xtr, ytr)
    acc = (pipe.predict(Xte) == yte).mean()
    logged = log[(log.stage == "baseline_pca") & (log.model == name)].accuracy.iloc[0]
    print(f"{name:20s} live test acc = {acc:.4f} | logged = {logged:.4f} | fit {t:.1f}s")
'''), md("""
## 5. Hyper-parameter optimisation
`RandomizedSearchCV` samples configurations from the search spaces below and scores each by **5-fold stratified
cross-validation** on a stratified 10,000-image subset of the *training* set (disclosed compute-saving measure:
the search is ≈6× cheaper; the chosen configuration is then refitted on all 60,000 training images).
The PCA dimension is tuned jointly with the model. A small search is reproduced live:
"""), code('''
from src.classification import SEARCH_SPACES
for k, v in SEARCH_SPACES.items():
    print(f"{k:20s}", {p: (getattr(d, "__class__").__name__ if hasattr(d, "rvs") else d) for p, d in v.items()})
'''), code('''
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
X_tune, y_tune = stratified_subset(Xtr, ytr, TUNE_SUBSET, seed=SEED)
cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
search = RandomizedSearchCV(make_pipeline(baseline_models()["Decision Tree"], True), SEARCH_SPACES["Decision Tree"],
                            n_iter=SEARCH_ITER, cv=cv, scoring="accuracy", n_jobs=-1, random_state=SEED, refit=False)
search.fit(X_tune, y_tune)
res = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
display(res.sort_values("rank_test_score"))
print("live best params :", search.best_params_)
print("logged best params:", log[(log.stage == "tuned_pca") & (log.model == "Decision Tree")].params.iloc[0])
'''), code('''
if RETRAIN_ALL:
    from src.classification import run_classical_experiments
    from src.deep_learning import run_deep_classification
    run_classical_experiments(DATASET); run_deep_classification(DATASET)
'''), md("""
## 6. Evaluate every saved, tuned model live on the official test set
"""), code('''
import joblib
from src.prediction import available_classifiers, load_classifier, predict_proba
from src.evaluation import bootstrap_ci
X_eval, y_eval = stratified_subset(Xtr, ytr, TRAIN_EVAL_SUBSET, seed=SEED + 1)
rows, preds = [], {}
for name in available_classifiers(DATASET):
    model = load_classifier(DATASET, name)
    imgs_te = Xte_img.astype(np.float32) / 255
    (p, t) = timed(predict_proba, model, name, imgs_te)
    y_pred = p.argmax(1); preds[name] = y_pred
    tr_acc = (predict_proba(model, name, X_eval.reshape(-1, 28, 28)).argmax(1) == y_eval).mean()
    m = classification_metrics(yte, y_pred, p)
    lo, hi = bootstrap_ci(yte, y_pred)
    rows.append({"model": name, "train_acc": tr_acc, "test_acc": m["accuracy"], "95% CI": f"[{lo:.4f}, {hi:.4f}]",
                 "precision_macro": m["precision_macro"], "recall_macro": m["recall_macro"],
                 "f1_macro": m["f1_macro"], "f1_weighted": m["f1_weighted"], "roc_auc_ovr": m["roc_auc_ovr_macro"],
                 "predict_s": t})
live = pd.DataFrame(rows).sort_values("test_acc", ascending=False)
live.style.format({c: "{:.4f}" for c in ["train_acc", "test_acc", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_ovr"]} | {"predict_s": "{:.2f}"})
'''), md("""
*Note:* for the SVM the ROC-AUC is computed from a softmax of the decision scores; per-class AUC depends only on
the ranking within each column, so this is a valid AUC (the logged value uses the raw decision scores).
"""), md("## 7. Full experiment log: baseline (raw pixels) → baseline (PCA) → tuned (PCA) → deep learning"), code('''
cdf = pd.read_csv("results/classification_results.csv").query("dataset == @DATASET")
cols = ["stage", "model", "train_accuracy", "test_accuracy", "test_acc_ci95_low", "test_acc_ci95_high", "f1_macro",
        "roc_auc_ovr_macro", "cv_mean", "cv_std", "fit_time_s", "predict_time_s"]
cdf[cols].round(4)
'''), fig(f"cmp_{ds}_accuracy_by_stage.png"), fig(f"cmp_{ds}_cv_before_after_tuning.png"),
        fig(f"cmp_{ds}_train_vs_test.png"), fig(f"cmp_{ds}_accuracy_vs_time.png"), md("""
## 8. Deep learning: architectures and training curves
Early stopping monitors the loss on a stratified 10% validation split of the training data (patience 4, best
weights restored), which regularises training and prevents over-fitting to the training set.
"""), code('''
for kind in ("ann", "cnn"):
    m = load_classifier(DATASET, kind.upper()); m.summary()
    h = json.load(open(f"results/raw/{DATASET}_{kind}_history.json"))
    print(kind.upper(), "epochs run:", len(h["loss"]), "| best val acc:", round(max(h["val_accuracy"]), 4))
'''), fig("dl_training_curves.png"), md("## 9. Confusion matrices and the most confused pairs"), fig(f"cm_{ds}.png"),
        code('''pd.read_csv("results/most_confused_pairs.csv").query("dataset == @DATASET")'''),
        md("## 10. Statistical comparison"), code('''
pd.read_csv("results/statistical_tests.csv").query("dataset == @DATASET").round(5)
'''), md("""
* **Corrected paired t-test** (Nadeau & Bengio, 2003) on the five CV folds compares tuned vs baseline for each
  model; the correction inflates the variance by $(1/k + n_{test}/n_{train})$ because CV training sets overlap.
* **McNemar's test** compares two classifiers on the same 10,000 test images using only the discordant pairs
  $b$ (A right, B wrong) and $c$ (A wrong, B right): $\\chi^2=(|b-c|-1)^2/(b+c)$.
"""), code('''
best = cdf.loc[cdf.test_accuracy.idxmax()]
tuned = cdf[cdf.stage == "tuned_pca"].sort_values("cv_mean", ascending=False)
print(f"Highest test accuracy: {best.model} [{best.stage}] = {best.test_accuracy:.4f} "
      f"(95% CI {best.test_acc_ci95_low:.4f}-{best.test_acc_ci95_high:.4f})")
print(f"Best classical model selected by CV (not by test!): {tuned.iloc[0].model} "
      f"(CV {tuned.iloc[0].cv_mean:.4f} ± {tuned.iloc[0].cv_std:.4f}, test {tuned.iloc[0].test_accuracy:.4f})")
gap = cdf[cdf.stage.isin(["tuned_pca", "deep"])][["model", "train_accuracy", "test_accuracy"]]
gap["gap"] = gap.train_accuracy - gap.test_accuracy
print(gap.sort_values("gap", ascending=False).round(4).to_string(index=False))
'''), md("## 11. Conclusions"), md("CONCLUSIONS_PLACEHOLDER")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    return nb

# =========================================================================== 03


def regression_notebook():
    cells = [md("""
# 03 · Superconductivity: predicting the critical temperature $T_c$
**Data:** UCI Superconductivity (Hamidieh, 2018) — 21,263 superconductors, 81 features computed from the
chemical formula (statistics of 8 elemental properties), target `critical_temp` in kelvin.

Twelve regressors are compared: Linear, Ridge, Lasso, Elastic Net, KNN, Decision Tree, Random Forest, SVR, XGBoost,
Bagging, Gradient Boosting and an ANN. Full runs: `python scripts/run_regression.py`.
"""), SETUP, code('''
from src.preprocessing import load_superconductivity
from src.regression import load_regression_data, make_pipeline, baseline_models, SEARCH_SPACES
X0, y0, g0, mats0, feats = load_superconductivity()
print("raw shape:", X0.shape, "| target:", y0.shape, "| missing values:", int(X0.isna().sum().sum()))
full = X0.copy(); full["critical_temp"] = y0
print("exact duplicate rows (features + Tc):", int(full.duplicated().sum()))
print("distinct chemical formulas:", len(np.unique(mats0)), "of", len(mats0), "rows")
X0.describe().T.head(12)
'''), md("""
## 1. Exploratory data analysis (training part of the group split)
"""), code('''
from src import eda
d = load_regression_data()
X, y, groups, mats = d["X"], d["y"], d["groups"], d["materials"]
tr, te = d["train_idx"], d["test_idx"]
Xtr_df, ytr = X.iloc[tr], y[tr]
print(f"after de-duplication: {len(y)} rows; train {len(tr)}, test {len(te)}")
print("formulas shared by train and test:", len(set(mats[tr]) & set(mats[te])))
f, s = eda.sc_target(ytr); display(f); print(s)
f, n = eda.sc_missing(Xtr_df); display(f)
'''), md("""
**Observations.** $T_c$ is right-skewed (median 20 K, mean ≈ 35 K) and bimodal: a large low-$T_c$ group of
conventional superconductors and a second bump of high-$T_c$ cuprates (≈ 15% above 77 K, the boiling point of
liquid nitrogen). There are no missing values. Only one point is an IQR outlier in $T_c$; extreme values are
genuine physics (cuprates), so they are **kept** rather than removed.
"""), code('''
(f1, f2), tcorr, n_high = eda.sc_correlation(Xtr_df, ytr); display(f1); display(f2)
print("feature pairs with |r| > 0.95:", n_high)
vif = eda.vif(Xtr_df); print("VIF > 10 for", (vif > 10).sum(), "of 81 features"); display(vif.head(10).round(1))
out = eda.iqr_outliers(Xtr_df); print("rows flagged by the 1.5·IQR rule, top features:"); display(out.head(8))
display(eda.sc_feature_distributions(Xtr_df, ["number_of_elements", "wtd_std_ThermalConductivity", "range_ThermalConductivity", "wtd_mean_Valence", "wtd_gmean_Valence"]))
display(eda.sc_scatter(Xtr_df, ytr, ["wtd_std_ThermalConductivity", "range_atomic_radius", "wtd_mean_Valence", "number_of_elements"]))
f, gs = eda.sc_groups(mats); display(f); print(gs)
f, ps = eda.sc_pca(Xtr_df, ytr); display(f); print(ps)
'''), md(r"""
**Observations.**
* Strongest linear associations: thermal-conductivity spread (+0.72) and valence (−0.63). No single feature is
  sufficient — the relationship is non-linear (see scatter plots).
* **Severe multicollinearity:** the 81 features are 10 statistics of the same 8 properties, so many are almost
  linear combinations of each other (all VIFs > 10, dozens of pairs with |r| > 0.95). OLS coefficients are then
  unstable ($\operatorname{Var}(\hat\beta)=\sigma^2(X^\top X)^{-1}$ explodes), which motivates Ridge/Lasso and a
  correlation filter.
* **Repeated formulas:** thousands of formulas occur several times (Y₁Ba₂Cu₃O₇ appears 110 times with different
  reported $T_c$). A random split would put copies of the same material in train and test → optimistic scores.
  Therefore the test set and all CV folds are split **by formula** (`GroupShuffleSplit`, `GroupKFold`).
"""), md(r"""
## 2. Mathematical summary of the regressors
* **OLS:** $\hat\beta=\arg\min\lVert y-X\beta\rVert^2=(X^\top X)^{-1}X^\top y$ (normal equations).
* **Ridge:** $\min\lVert y-X\beta\rVert^2+\alpha\lVert\beta\rVert_2^2 \Rightarrow \hat\beta=(X^\top X+\alpha I)^{-1}X^\top y$ — always invertible, shrinks along low-variance directions.
* **Lasso:** $\min\frac1{2n}\lVert y-X\beta\rVert^2+\alpha\lVert\beta\rVert_1$ — soft-thresholding, exact zeros (feature selection); solved by coordinate descent.
* **Elastic Net:** $\alpha\rho\lVert\beta\rVert_1+\frac{\alpha(1-\rho)}2\lVert\beta\rVert_2^2$ — grouped selection of correlated features.
* **KNN:** $\hat y(x)=\frac1k\sum_{i\in N_k(x)}y_i$ (or distance-weighted). Needs standardised features.
* **Regression tree:** splits minimising the within-node squared error; leaf value = mean.
* **Random forest / Bagging:** averaging $B$ bootstrapped trees: variance $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$.
* **SVR:** $\varepsilon$-insensitive loss $\max(0,|y-f(x)|-\varepsilon)$ with RBF kernel.
* **Gradient boosting / XGBoost:** $F_m=F_{m-1}+\nu h_m$, $h_m$ fitted to the residuals $y-F_{m-1}$ (negative gradient of squared loss).
* **ANN:** 81 → 128 → 64 → 1, ReLU, MSE loss, Adam, early stopping.
"""), md("## 3. Live reproducibility check (fast models)"), code('''
from src.evaluation import regression_metrics, timed
log = pd.read_json("results/raw/superconductivity_regression.jsonl", lines=True)
Xv = X.values
for name in ["Linear Regression", "Ridge", "Decision Tree"]:
    pipe = make_pipeline(name, baseline_models()[name])
    pipe.fit(Xv[tr], y[tr]); m = regression_metrics(y[te], pipe.predict(Xv[te]))
    lg = log[(log.stage == "baseline") & (log.model == name)].iloc[0]
    print(f"{name:18s} live RMSE {m['RMSE']:.3f}  R2 {m['R2']:.4f} | logged RMSE {lg.test_RMSE:.3f}  R2 {lg.test_R2:.4f}")
print("pipeline example:", make_pipeline("Linear Regression", baseline_models()["Linear Regression"]))
'''), md("""
## 4. Hyper-parameter optimisation with group-aware CV
`RandomizedSearchCV(n_iter=10)` with `GroupKFold(5)` on the training part, scoring = −RMSE. A live search for Ridge:
"""), code('''
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
gkf = GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
s = RandomizedSearchCV(make_pipeline("Ridge", baseline_models()["Ridge"]), SEARCH_SPACES["Ridge"], n_iter=REG_SEARCH_ITER,
                       cv=gkf, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1, refit=False)
s.fit(Xv[tr], y[tr], groups=groups[tr])
print("live best:", s.best_params_, "CV RMSE", -s.best_score_)
print("logged   :", log[(log.stage == "tuned") & (log.model == "Ridge")].params.iloc[0])
if False:   # set True to rerun every regression experiment (≈1 h on 2 CPU cores)
    from src.regression import run_regression_experiments; run_regression_experiments()
'''), md("## 5. Evaluate every saved tuned model live on the group-held-out test set"), code('''
from src.prediction import available_regressors, load_regressor
from src.evaluation import bootstrap_ci
rows = []
for name in available_regressors():
    m = load_regressor(name)
    p, t = timed(m.predict, Xv[te]); ptr = m.predict(Xv[tr])
    mt, mtr = regression_metrics(y[te], p), regression_metrics(y[tr], ptr)
    lo, hi = bootstrap_ci(y[te], p, metric=lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))))
    rows.append({"model": name, "train_RMSE": mtr["RMSE"], "test_MAE": mt["MAE"], "test_MSE": mt["MSE"],
                 "test_RMSE": mt["RMSE"], "RMSE 95% CI": f"[{lo:.2f}, {hi:.2f}]", "train_R2": mtr["R2"],
                 "test_R2": mt["R2"], "predict_s": t})
pd.DataFrame(rows).sort_values("test_RMSE").round(4)
'''), md("## 6. Experiment log: baseline vs tuned, cross-validation and timing"), code('''
rdf = pd.read_csv("results/regression_results.csv")
rdf[rdf.stage.isin(["baseline", "tuned"])][["stage", "model", "train_RMSE", "test_RMSE", "test_MAE", "test_R2",
    "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std", "fit_time_s", "predict_time_s"]].round(3)
'''), fig("reg_model_comparison.png"), fig("learning_curves_regression.png"), md("""
## 7. Residual analysis of the best model
"""), fig("reg_residuals_best.png"), fig("reg_error_by_group.png"), code('''
display(pd.read_csv("results/regression_error_by_tc_range.csv").round(2))
display(pd.read_csv("results/regression_error_by_family.csv").round(2))
pd.read_csv("results/statistical_tests.csv").query("dataset == 'superconductivity'").round(4)
'''), md("## 8. Conclusions"), md("CONCLUSIONS_PLACEHOLDER")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb

# =========================================================================== 04


def pca_notebook():
    cells = [md(r"""
# 04 · PCA and Feature Engineering
## 1. Principal Component Analysis — derivation
Let $X\in\mathbb{R}^{n\times p}$ be centred ($\bar x=0$) with sample covariance $S=\frac1n X^\top X$.
The first principal direction maximises the projected variance:
$$w_1=\arg\max_{\lVert w\rVert=1} w^\top S w .$$
With a Lagrange multiplier, $\nabla_w\,[w^\top Sw-\lambda(w^\top w-1)]=0\Rightarrow Sw=\lambda w$:
$w_1$ is the eigenvector of $S$ with the largest eigenvalue $\lambda_1$, and the variance captured is $\lambda_1$.
Successive components are the next eigenvectors (orthogonal by the spectral theorem, since $S$ is symmetric PSD).
Equivalently, with the SVD $X=U\Sigma V^\top$, $S=V\frac{\Sigma^2}{n}V^\top$, so the principal directions are the
columns of $V$ and $\lambda_j=\sigma_j^2/n$. Keeping $k$ components gives the best rank-$k$ approximation of $X$
in Frobenius norm (Eckart–Young), with reconstruction error $\sum_{j>k}\sigma_j^2$.
Explained-variance ratio: $\mathrm{EVR}(k)=\sum_{j\le k}\lambda_j/\sum_j\lambda_j$.
"""), SETUP, code('''
from sklearn.decomposition import PCA
from src.preprocessing import load_image_dataset, flatten_and_scale, stratified_subset
data = {}
for ds in ("mnist", "fashion_mnist"):
    Xtr_img, ytr, Xte_img, yte = load_image_dataset(ds)
    data[ds] = (flatten_and_scale(Xtr_img), ytr, flatten_and_scale(Xte_img), yte)
fig, ax = plt.subplots(figsize=(8, 4))
for ds, (Xtr, ytr, _, _) in data.items():
    p = PCA(random_state=SEED).fit(Xtr)
    cum = np.cumsum(p.explained_variance_ratio_)
    ax.plot(cum[:300], label=ds)
    print(ds, {q: int(np.searchsorted(cum, q) + 1) for q in (0.8, 0.9, 0.95, 0.99)}, "| 50 comps:", round(cum[49], 4))
ax.set_xlabel("components"); ax.set_ylabel("cumulative explained variance"); ax.legend(); plt.show()
'''), md("""
**Observation.** Fashion-MNIST is *more* compressible than MNIST at low $k$ (its first components capture global
shape/brightness), but both need >150 components for 95% of the variance. Variance is not the same as
discriminative information, which is why the PCA dimension is tuned by cross-validation rather than fixed by a
variance threshold.
"""), md("## 2. Reconstruction with k components"), code('''
for ds, (Xtr, ytr, Xte, yte) in data.items():
    p = PCA(200, random_state=SEED).fit(Xtr)
    ks = [5, 15, 35, 50, 80, 200]
    fig, axes = plt.subplots(3, len(ks) + 1, figsize=(13, 6))
    for r, i in enumerate([0, 1, 2]):
        axes[r, 0].imshow(Xte[i].reshape(28, 28), cmap="gray_r"); axes[r, 0].set_title("original" if r == 0 else "")
        for c, k in enumerate(ks):
            z = (Xte[i] - p.mean_) @ p.components_[:k].T
            rec = p.mean_ + z @ p.components_[:k]
            axes[r, c + 1].imshow(rec.reshape(28, 28), cmap="gray_r")
            if r == 0: axes[r, c + 1].set_title(f"k={k}")
    for a in axes.flat: a.axis("off")
    fig.suptitle(f"{ds}: PCA reconstructions of test images"); plt.show()
'''), md("""
## 3. Accuracy as a function of the PCA dimension (live experiment, 5-fold CV on the 10k tuning subset)
"""), code('''
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
rows = []
for ds, (Xtr, ytr, _, _) in data.items():
    Xs, ys = stratified_subset(Xtr, ytr, TUNE_SUBSET, seed=SEED)
    for k in (10, 20, 35, 50, 80, 150):
        for name, clf in (("Logistic Regression", LogisticRegression(max_iter=1000)), ("KNN", KNeighborsClassifier(5))):
            sc = cross_val_score(Pipeline([("pca", PCA(k, random_state=SEED)), ("clf", clf)]), Xs, ys, cv=cv, n_jobs=-1)
            rows.append({"dataset": ds, "k": k, "model": name, "cv_mean": sc.mean(), "cv_std": sc.std(ddof=1)})
pk = pd.DataFrame(rows)
g = sns.relplot(pk, x="k", y="cv_mean", hue="model", col="dataset", kind="line", marker="o", facet_kws={"sharey": False})
plt.show(); pk.pivot_table(index="k", columns=["dataset", "model"], values="cv_mean").round(4)
'''), md("""
**Observation.** KNN *improves* when the dimension is reduced from 784 to a few dozen components: PCA removes
low-variance noise directions that otherwise dominate Euclidean distances (the curse of dimensionality): on MNIST
its CV accuracy peaks at about 35 components and falls again at 150. Logistic regression, a linear model, keeps
improving up to 80 (MNIST) or 150 (Fashion-MNIST) components because it can down-weight noisy directions itself;
for it PCA mainly saves computation.
"""), md("## 4. Raw pixels vs PCA(50) for every classical model (full 60k training set, default hyper-parameters)"), code('''
cdf = pd.read_csv("results/classification_results.csv")
cmp = cdf[cdf.stage.isin(["baseline_raw", "baseline_pca"])].pivot_table(index=["dataset", "model"], columns="stage",
          values=["test_accuracy", "fit_time_s"])
cmp[("delta", "acc_pca_minus_raw")] = cmp[("test_accuracy", "baseline_pca")] - cmp[("test_accuracy", "baseline_raw")]
cmp[("delta", "speedup")] = cmp[("fit_time_s", "baseline_raw")] / cmp[("fit_time_s", "baseline_pca")]
cmp.round(4)
'''), code('''
st = pd.read_csv("results/statistical_tests.csv")
st[st.comparison.str.contains("baseline_raw")].round(5)
'''), md("""
## 5. Feature engineering for the superconductivity data
Three representations are compared with identical (baseline) hyper-parameters and GroupKFold CV:
all 81 features; a **correlation filter** (drop one feature of every pair with |r| > 0.95, fitted on training folds
only); **PCA** on standardised features keeping 95% of the variance.
"""), code('''
from src.preprocessing import CorrelationFilter
from src.regression import load_regression_data
d = load_regression_data()
cf = CorrelationFilter(0.95).fit(d["X"].values[d["train_idx"]])
print("correlation filter keeps", len(cf.keep_), "of 81 features")
print("dropped:", sorted(set(d["features"]) - {d["features"][i] for i in cf.keep_})[:15], "...")
rdf = pd.read_csv("results/regression_results.csv")
fs = rdf[rdf.stage.isin(["baseline", "features_corr", "features_pca"]) & rdf.model.isin(["Linear Regression", "Ridge", "KNN", "Random Forest", "XGBoost"])]
fs.pivot_table(index="model", columns="stage", values=["cv_rmse_mean", "test_RMSE", "n_features_used"]).round(3)
'''), fig("reg_feature_selection.png"), md("""
## 6. Data leakage through grouping: random K-fold vs GroupKFold
"""), code('''
lk = rdf[rdf.stage.isin(["leakage_random_kfold", "baseline"]) & rdf.model.isin(["Random Forest", "XGBoost", "KNN"])]
lk.pivot_table(index="model", columns="stage", values=["cv_rmse_mean", "cv_r2_mean"]).round(3)
'''), fig("reg_leakage_study.png"), md("## 7. Conclusions"), md("CONCLUSIONS_PLACEHOLDER")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb

# =========================================================================== 05


def comparative_notebook():
    cells = [md("""
# 05 · Comparative Model Analysis
This notebook answers the research questions of the thesis using **only** the logged experimental results
(`results/*.csv`). No number is typed by hand.
"""), SETUP, code('''
cdf = pd.read_csv("results/classification_results.csv")
rdf = pd.read_csv("results/regression_results.csv")
cvr = pd.read_csv("results/cross_validation_results.csv")
stt = pd.read_csv("results/statistical_tests.csv")
FAMILY = {"Logistic Regression": "linear", "KNN": "instance-based", "Decision Tree": "single tree", "SVM": "kernel",
          "Random Forest": "ensemble (bagging)", "Bagging": "ensemble (bagging)", "AdaBoost": "ensemble (boosting)",
          "XGBoost": "ensemble (boosting)", "Gradient Boosting": "ensemble (boosting)", "ANN": "neural (MLP)", "CNN": "neural (CNN)"}
best = cdf[cdf.stage.isin(["tuned_pca", "deep"])].copy(); best["family"] = best.model.map(FAMILY)
best.pivot_table(index=["model", "family"], columns="dataset", values="test_accuracy").sort_values("fashion_mnist", ascending=False).round(4)
'''), md("## 1. Traditional machine learning vs deep learning"), code('''
for ds in ("mnist", "fashion_mnist"):
    s = best[best.dataset == ds].set_index("model")
    top_classical = s[s.stage == "tuned_pca"].sort_values("cv_mean").index[-1]
    print(f"{ds}: CNN {s.loc['CNN','test_accuracy']:.4f} | ANN {s.loc['ANN','test_accuracy']:.4f} | "
          f"best classical by CV = {top_classical} {s.loc[top_classical,'test_accuracy']:.4f}")
stt[stt.comparison.str.contains("CNN|ANN")].round(5)
'''), md("""
**Discussion.** The CNN exploits two priors that no classical model here has: *locality* (3×3 filters look at
neighbouring pixels) and *translation equivariance* (weight sharing). Classical models see a flat 784-vector, so a
1-pixel shift changes many coordinates at once. The advantage is statistically significant (McNemar), and it is
larger on Fashion-MNIST, where texture and local shape (collars, sleeves, straps) matter. The price is training time
and the need for more data/hyper-parameters; the RBF-SVM on 35–80 PCA components remains a strong, simpler baseline.
"""), md("## 2. MNIST vs Fashion-MNIST"), code('''
mf = best.pivot_table(index="model", columns="dataset", values="test_accuracy")
mf["drop"] = mf["mnist"] - mf["fashion_mnist"]
display(mf.sort_values("drop").round(4))
'''), fig("cmp_mnist_vs_fashion.png"), md("""
**Discussion.** Every model loses accuracy on Fashion-MNIST. Digits are thin strokes whose class is largely
determined by global shape; clothing classes such as *shirt / T-shirt / pullover / coat* share the same silhouette
and differ in fine details. The class-mean correlation heatmaps from EDA already showed much higher similarity
between Fashion-MNIST classes, and the confusion matrices confirm that most errors fall inside that upper-body group.
"""), md("## 3. With PCA vs without PCA"), code('''
p = cdf[cdf.stage.isin(["baseline_raw", "baseline_pca"])].pivot_table(index=["dataset", "model"], columns="stage", values=["test_accuracy", "fit_time_s"])
p["acc_change"] = p[("test_accuracy", "baseline_pca")] - p[("test_accuracy", "baseline_raw")]
p["speed_up"] = p[("fit_time_s", "baseline_raw")] / p[("fit_time_s", "baseline_pca")]
p.round(4)
'''), md("""
**Discussion.** Three patterns appear. (1) PCA(50) *hurts every axis-aligned tree model* (decision tree, random
forest, bagging, XGBoost, gradient boosting) on both datasets: PCA rotates the feature space, so a pattern that one
pixel threshold could capture now needs many oblique splits. AdaBoost with stumps is the exception — it is so weak
that any representation change helps it a little. (2) For the distance/kernel methods the effect depends on the data:
on MNIST PCA *improves* KNN and SVM (noise directions are removed before computing distances), while on Fashion-MNIST
it is neutral for KNN and costs the SVM almost one point — the discarded low-variance directions contain fine
texture details that matter for telling shirts from T-shirts. (3) PCA always reduces training time, often by an
order of magnitude. A transformation is therefore not "good" or "bad" in itself; it interacts with both the inductive
bias of the model and the structure of the data.
"""), md("## 4. Baseline vs optimised models"), code('''
t = cdf[cdf.stage.isin(["baseline_pca", "tuned_pca"])].pivot_table(index=["dataset", "model"], columns="stage", values=["cv_mean", "test_accuracy"])
t["cv_gain"] = t[("cv_mean", "tuned_pca")] - t[("cv_mean", "baseline_pca")]
t["test_gain"] = t[("test_accuracy", "tuned_pca")] - t[("test_accuracy", "baseline_pca")]
display(t.round(4))
stt[stt.test.str.startswith("corrected")].round(4)
'''), fig("cmp_fashion_mnist_cv_before_after_tuning.png"), md("""
**Discussion.** Tuning matters most where the defaults are poorly matched to the problem: AdaBoost with decision
stumps gains about 30 points once deeper base trees are allowed. For most other models the CV gain is within one or
two fold standard deviations, and with only six random configurations the search sometimes returned a setting no
better than the default (e.g. KNN on Fashion-MNIST). Gains on the 10k tuning subset also need not transfer to the 60k
refit: the tuned gradient-boosting configuration had a (slightly) higher CV score than its baseline but a *lower*
test accuracy on both datasets (see the thesis for the numerical-stability explanation). A larger search budget,
including the default configuration as a candidate, would be the obvious improvement.
"""), md("## 5. Linear vs non-linear, and individual vs ensemble models"), code('''
best["linear"] = best.model.eq("Logistic Regression").map({True: "linear", False: "non-linear"})
display(best.groupby(["dataset", "family"]).test_accuracy.max().unstack(0).round(4))
ens = best[best.model.isin(["Decision Tree", "Random Forest", "Bagging", "AdaBoost", "XGBoost", "Gradient Boosting"])]
ens.pivot_table(index="model", columns="dataset", values=["train_accuracy", "test_accuracy"]).round(4)
'''), md(r"""
**Discussion.** The linear softmax model is clearly below the kernel SVM, KNN and the tree ensembles: the classes are
not linearly separable in pixel (or PCA) space, and its small train-test gap shows that its errors come from bias.
Only the single decision tree (and, on Fashion-MNIST, AdaBoost) is worse — for the opposite reason: a single tree
fits the training data almost perfectly but generalises worst (high variance). Averaging trees (bagging, random forest) reduces variance: for $B$ trees with
pairwise correlation $\rho$ the variance of the average is $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$, and random
feature sub-sampling lowers $\rho$. Boosting reduces bias by fitting the remaining errors sequentially.
"""), md("## 6. Training vs testing accuracy, model complexity and the bias–variance trade-off"), code('''
g = best[["dataset", "model", "train_accuracy", "test_accuracy"]].copy()
g["gap"] = g.train_accuracy - g.test_accuracy
g.sort_values(["dataset", "gap"], ascending=[True, False]).round(4)
'''), fig("learning_curves_images.png"), code('''
lc = pd.read_csv("results/learning_curves_images.csv")
lc.assign(gap=lc.train_acc - lc.val_acc).pivot_table(index=["dataset", "model"], columns="train_size", values="gap").round(3)
'''), md(r"""
**Discussion.** For squared loss, $\mathbb{E}[(y-\hat f(x))^2]=\sigma^2+\text{Bias}^2+\text{Var}$.
* *High variance* (decision tree, 1-NN, random forest with full-depth trees): training accuracy ≈ 1, a large
  train–validation gap that shrinks only slowly with more data.
* *High bias* (logistic regression): training and validation curves are close but both are low; more data does not help much.
* The SVM and the CNN combine a small gap with high accuracy — the regularisation ($C$, $\gamma$; dropout, early
  stopping, weight sharing) controls variance without introducing much bias.
"""), md("## 7. Predictive performance vs computational cost"), fig("cmp_mnist_accuracy_vs_time.png"),
        fig("cmp_fashion_mnist_accuracy_vs_time.png"), code('''
best[["dataset", "model", "test_accuracy", "fit_time_s", "predict_time_s"]].sort_values(["dataset", "fit_time_s"]).round(3)
'''), md("""
**Discussion.** Training time differs by more than two orders of magnitude between models of similar accuracy.
KNN trains instantly but is slow at prediction time (it compares each query with all 60,000 training points);
SVM prediction cost grows with the number of support vectors; the CNN is the most expensive to train on a CPU
but cheap at inference. The "best" model depends on the deployment constraint, not only on accuracy.
"""), md("## 8. Regression: model families, feature selection and leakage"), code('''
rt = rdf[rdf.stage == "tuned"][["model", "train_RMSE", "test_RMSE", "test_RMSE_ci95_low", "test_RMSE_ci95_high", "test_R2", "cv_rmse_mean", "cv_rmse_std", "fit_time_s"]]
display(rt.sort_values("cv_rmse_mean").round(3))
display(stt[stt.dataset == "superconductivity"].round(4))
'''), fig("reg_model_comparison.png"), fig("reg_leakage_study.png"), md("""
**Discussion.** Linear models (OLS, Ridge, Lasso, Elastic Net) plateau at a much higher RMSE than tree ensembles:
the dependence of $T_c$ on the composition statistics is strongly non-linear and interaction-driven (e.g. cuprates
form a separate regime). Regularisation stabilises the linear coefficients under multicollinearity but cannot remove
this bias. Tree ensembles (random forest, XGBoost, gradient boosting, bagging) dominate; their differences are small
relative to the fold-to-fold standard deviation, so several of them are statistically indistinguishable. Ignoring
the repeated formulas (random K-fold) makes the CV error look clearly smaller than it is — evidence of leakage.
"""), md("## 9. Overall conclusions"), md("CONCLUSIONS_PLACEHOLDER")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb

# =========================================================================== 06


def xai_notebook():
    cells = [md("""
# 06 · Explainable Machine Learning
Which inputs drive the predictions, where do the models fail, and how far can we trust them?
* Images: pixel importance (random forest), permutation importance of PCA components, confusion analysis,
  most-confident CNN mistakes, confidence distributions, occlusion sensitivity maps.
* Superconductivity: impurity importance, permutation importance, **SHAP** (exact Tree-SHAP for XGBoost),
  residual analysis and error by material family.
"""), SETUP, md(r"""
## 1. Methods
* **Impurity (Gini) importance:** total decrease of node impurity produced by splits on feature $j$, averaged over trees.
  Fast but biased towards high-cardinality / continuous features and computed on training data.
* **Permutation importance:** $I_j = s(f, X) - \frac1R\sum_r s(f, X^{(\pi_r, j)})$ — drop in test score when
  column $j$ is shuffled (breaking its link with $y$). Model-agnostic; underestimates importance of correlated features.
* **SHAP:** the Shapley value of feature $j$ for one prediction,
  $\phi_j=\sum_{S\subseteq F\setminus\{j\}}\frac{|S|!(|F|-|S|-1)!}{|F|!}\,[v(S\cup\{j\})-v(S)]$, the unique attribution
  satisfying efficiency ($\sum_j\phi_j=f(x)-\mathbb{E}f$), symmetry, dummy and additivity. Tree-SHAP computes it exactly
  for tree ensembles in polynomial time.
* **Occlusion sensitivity:** slide a black patch over the image and record the drop in $P(\text{true class})$.
"""), md("## 2. Image models: which pixels / components matter?"), code('''
for ds in ("mnist", "fashion_mnist"):
    display(Image(f"results/visualizations/xai_{ds}_importance.png"))
    imp = pd.read_csv(f"results/{ds}_pca_permutation_importance.csv")
    print(ds, "top PCA components by permutation importance:"); display(imp.sort_values("importance_mean", ascending=False).head(5).round(4))
'''), md("""
**Observation.** For MNIST the random forest relies on the central pixels where strokes differ and practically
ignores the always-black border (the outer two-pixel frame receives about 0.2% of the total importance). For
Fashion-MNIST the garments fill the frame, so the border matters (about 13% of the importance), e.g. to separate
trousers and bags from tops. Only a handful of PCA components carry most of the predictive power, and the most
important ones are not always the highest-variance ones (for MNIST, PC2 matters more than PC1).
"""), md("## 3. Live occlusion sensitivity of the CNN"), code('''
import keras
from src.explainability import occlusion_map
from src.preprocessing import load_image_dataset
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for r, ds in enumerate(("mnist", "fashion_mnist")):
    _, _, Xte_img, yte = load_image_dataset(ds)
    model = keras.models.load_model(f"models/{ds}/cnn.keras")
    for c, i in enumerate([0, 1, 2]):
        img = Xte_img[i].astype("float32") / 255
        heat = occlusion_map(model, img, int(yte[i]))
        axes[r, 2 * c].imshow(img, cmap="gray_r"); axes[r, 2 * c].set_title(f"{ds}: label {yte[i]}", fontsize=8)
        axes[r, 2 * c + 1].imshow(img, cmap="gray"); axes[r, 2 * c + 1].imshow(heat, cmap="jet", alpha=0.55)
for a in axes.flat: a.axis("off")
plt.tight_layout(); plt.show()
'''), fig("xai_mnist_cnn_occlusion.png"), fig("xai_fashion_mnist_cnn_occlusion.png"),
        md("## 4. Misclassification analysis"), fig("cm_mnist.png"), fig("cm_fashion_mnist.png"),
        fig("xai_mnist_cnn_misclassified.png"), fig("xai_fashion_mnist_cnn_misclassified.png"), code('''
display(pd.read_csv("results/most_confused_pairs.csv"))
print(json.load(open("results/analysis_summary.json")))
'''), fig("xai_mnist_cnn_confidence.png"), fig("xai_fashion_mnist_cnn_confidence.png"), md("""
**Observation.** Several of the CNN's most confident MNIST mistakes are genuinely ambiguous even for a human
(a "6" that looks like a 1, a "9" that looks like a 4); the Fashion-MNIST mistakes concentrate on shirt / T-shirt / pullover / coat, whose 28×28 silhouettes overlap.
Wrong predictions have clearly lower confidence on average, so the softmax probability is informative — but not
calibrated: some errors are made with >0.95 confidence.
"""), md("## 5. Superconductivity: importance measures and SHAP (live)"), code('''
import shap, joblib
from src.regression import load_regression_data
d = load_regression_data()
Xte = d["X"].iloc[d["test_idx"]]
pipe = joblib.load("models/superconductivity/xgboost.joblib")
expl = shap.TreeExplainer(pipe.named_steps["model"])
sv = expl(Xte.iloc[:500])
print("efficiency check: base + sum(phi) == prediction ->",
      np.allclose(sv.base_values + sv.values.sum(1), pipe.predict(Xte.iloc[:500].values), atol=1e-2))
shap.plots.bar(sv, max_display=12)
'''), code('''
imp = pd.read_csv("results/superconductivity_feature_importance.csv")
display(imp.head(15).round(4))
from scipy.stats import spearmanr
print("Spearman rank agreement, SHAP vs permutation:", round(spearmanr(imp.mean_abs_shap, imp.perm_rmse_increase)[0], 3))
print("Spearman rank agreement, SHAP vs RF impurity:", round(spearmanr(imp.mean_abs_shap, imp.rf_impurity)[0], 3))
'''), fig("xai_sc_shap_beeswarm.png"), fig("xai_sc_shap_dependence.png"), fig("xai_sc_importances.png"), md("""
**Interpretation.** One feature dominates every measure: `range_ThermalConductivity` (its SHAP values are bimodal,
splitting materials into a low- and a high-Tc regime). It is followed by thermal-conductivity, density, atomic-radius,
valence and electron-affinity statistics. These are summary statistics of *elemental* properties, so they act partly as fingerprints of material
families (e.g. copper-oxide compositions) rather than as causal physical mechanisms. Because many features are
nearly collinear, credit can be split between correlated features or moved from one to another between models;
interpret groups of related features, not single coefficients.
"""), md("## 6. Reliability of the regression predictions"), fig("reg_residuals_best.png"), fig("reg_error_by_group.png"), code('''
display(pd.read_csv("results/regression_error_by_tc_range.csv").round(2))
display(pd.read_csv("results/regression_error_by_family.csv").round(2))
'''), md("""
**Limitations.** Errors grow with $T_c$ (heteroscedastic residuals) and are largest for high-$T_c$ materials, the
cases of greatest practical interest. Formulas in the test set are unseen, but their chemical families are not,
so performance on genuinely new families of superconductors is likely worse. The data contain repeated and
sometimes conflicting $T_c$ reports for the same formula, which sets a floor on achievable error.
"""), md("## 7. Conclusions"), md("CONCLUSIONS_PLACEHOLDER")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main(conclusions=None):
    conclusions = conclusions or {}
    os.makedirs(NB_DIR, exist_ok=True)
    nbs = {
        "01_MNIST_Classification.ipynb": image_notebook("mnist", "01 · MNIST Handwritten Digit Classification",
                                                        "01", "MNIST_CLASSES"),
        "02_Fashion_MNIST_Classification.ipynb": image_notebook("fashion_mnist", "02 · Fashion-MNIST Image Classification",
                                                                "02", "FASHION_CLASSES"),
        "03_Superconductivity_Regression.ipynb": regression_notebook(),
        "04_PCA_and_Feature_Engineering.ipynb": pca_notebook(),
        "05_Comparative_Model_Analysis.ipynb": comparative_notebook(),
        "06_Explainable_AI.ipynb": xai_notebook(),
    }
    for name, nb in nbs.items():
        for c in nb.cells:
            if c.cell_type == "markdown" and c.source == "CONCLUSIONS_PLACEHOLDER":
                c.source = conclusions.get(name, "_Conclusions are written after the experiments are run._")
        nbf.write(nb, os.path.join(NB_DIR, name))
        print("wrote", name)


if __name__ == "__main__":
    import json
    p = os.path.join(ROOT, "notebooks", "conclusions.json")
    main(json.load(open(p)) if os.path.exists(p) else None)
