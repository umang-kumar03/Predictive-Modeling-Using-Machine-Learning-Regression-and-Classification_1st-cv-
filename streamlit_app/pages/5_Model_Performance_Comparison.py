import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

import app_utils as U

U.setup("Model Comparison", "🏁")
st.title("🏁 Model Performance Comparison")
st.caption("All values are read from results/*.csv, produced by the training scripts. Test sets were used only for these final numbers.")

task = st.radio("Task", ["Classification (MNIST / Fashion-MNIST)", "Regression (Superconductivity)"], horizontal=True)

if task.startswith("Classification"):
    cdf = U.classification_results()
    if cdf.empty:
        st.warning("No classification results yet."); st.stop()
    c1, c2, c3 = st.columns(3)
    ds = c1.selectbox("Dataset", ["mnist", "fashion_mnist"], format_func=U.PRETTY.get)
    stages = c2.multiselect("Stages", ["baseline_raw", "baseline_pca", "tuned_pca", "deep"],
                            default=["tuned_pca", "deep"])
    models = c3.multiselect("Models", sorted(cdf.model.unique()), default=sorted(cdf.model.unique()))
    sub = cdf[(cdf.dataset == ds) & cdf.stage.isin(stages) & cdf.model.isin(models)].copy()
    metric = st.selectbox("Metric", ["test_accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro",
                                     "roc_auc_ovr_macro", "train_accuracy", "cv_mean", "fit_time_s", "predict_time_s"])
    fig = px.bar(sub.sort_values(metric), x="model", y=metric, color="stage", barmode="group",
                 log_y=metric.endswith("_s"), title=f"{U.PRETTY[ds]} · {metric}")
    if metric == "test_accuracy":
        fig.update_yaxes(range=[max(0, sub[metric].min() - 0.03), 1])
    st.plotly_chart(fig)
    cols = ["stage", "model", "train_accuracy", "test_accuracy", "test_acc_ci95_low", "test_acc_ci95_high",
            "f1_macro", "f1_weighted", "precision_macro", "recall_macro", "roc_auc_ovr_macro", "cv_mean", "cv_std",
            "fit_time_s", "predict_time_s"]
    st.dataframe(sub[cols].style.format({c: "{:.4f}" for c in cols[2:13]} | {"fit_time_s": "{:.1f}", "predict_time_s": "{:.2f}"}),
                 hide_index=True)
    st.plotly_chart(px.scatter(sub, x="fit_time_s", y="test_accuracy", color="stage", text="model", log_x=True,
                               title="Accuracy vs training time (2-core CPU)").update_traces(textposition="top center"))
    st.subheader("Confusion matrix")
    pick = st.selectbox("Model", [f"{r.model} [{r.stage}]" for r in sub.itertuples()])
    if pick:
        m, s = pick.rsplit(" [", 1); s = s[:-1]
        p = os.path.join(U.RESULTS, "predictions", ds,
                         f"deep__{m.lower()}.npy" if s == "deep" else f"{s}__{m.lower().replace(' ', '_')}.npy")
        if os.path.exists(p):
            _, y = U.test_images(ds)
            cm = confusion_matrix(y, np.load(p))
            norm = st.toggle("Row-normalise (recall per class)")
            z = cm / cm.sum(1, keepdims=True) if norm else cm
            st.plotly_chart(px.imshow(z, x=U.CLASSES[ds], y=U.CLASSES[ds], text_auto=".2f" if norm else True,
                                      color_continuous_scale="Blues", labels=dict(x="predicted", y="true"), height=600))
    st.subheader("Cross-validation folds")
    cv = U.csv("cross_validation_results.csv")
    cvs = cv[(cv.dataset == ds) & cv.model.isin(models)]
    if not cvs.empty:
        st.plotly_chart(px.box(cvs, x="model", y="score", color="stage", points="all",
                               title="5-fold CV accuracy (baseline_pca vs tuned_pca on the 10k tuning subset; ANN on 60k)"))
    st.subheader("Statistical tests")
    st.dataframe(U.where(U.csv("statistical_tests.csv"), dataset=ds), hide_index=True)
else:
    rdf = U.regression_results()
    if rdf.empty:
        st.warning("No regression results yet."); st.stop()
    stages = st.multiselect("Stages", rdf.stage.unique().tolist(), default=["baseline", "tuned"])
    sub = rdf[rdf.stage.isin(stages)]
    metric = st.selectbox("Metric", ["test_RMSE", "test_MAE", "test_MSE", "test_R2", "train_RMSE", "train_R2",
                                     "cv_rmse_mean", "cv_r2_mean", "fit_time_s", "predict_time_s"])
    st.plotly_chart(px.bar(sub.sort_values(metric), x="model", y=metric, color="stage", barmode="group",
                           log_y=metric.endswith("_s"), title=metric))
    cols = ["stage", "model", "train_RMSE", "test_MAE", "test_MSE", "test_RMSE", "test_RMSE_ci95_low",
            "test_RMSE_ci95_high", "train_R2", "test_R2", "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std",
            "fit_time_s", "predict_time_s"]
    st.dataframe(sub[[c for c in cols if c in sub.columns]].round(4), hide_index=True)
    cv = U.csv("cross_validation_results.csv")
    cvs = cv[(cv.dataset == "superconductivity") & cv.stage.isin(stages) & (cv.metric == "RMSE")]
    st.plotly_chart(px.box(cvs, x="model", y="score", color="stage", points="all", title="GroupKFold CV RMSE per fold (K)"))
    for f in ("reg_feature_selection.png", "reg_leakage_study.png", "learning_curves_regression.png"):
        U.figure(f)
    st.dataframe(U.where(U.csv("statistical_tests.csv"), dataset="superconductivity"), hide_index=True)
