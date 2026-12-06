import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import app_utils as U

U.setup("Explainable AI", "🧠")
st.title("🧠 Explainable Machine Learning")

t1, t2, t3 = st.tabs(["Image models", "Misclassification explorer", "Superconductivity (SHAP)"])

with t1:
    ds = st.radio("Dataset", ["mnist", "fashion_mnist"], format_func=U.PRETTY.get, horizontal=True)
    p = os.path.join(U.RESULTS, f"{ds}_pixel_importance.npy")
    if os.path.exists(p):
        st.plotly_chart(px.imshow(np.load(p), color_continuous_scale="hot",
                                  title="Random-forest Gini importance of each pixel (raw-pixel forest)"))
    U.figure(f"xai_{ds}_importance.png")
    U.figure(f"xai_{ds}_cnn_occlusion.png", "Occlusion sensitivity: drop in P(true class) when a 4×4 patch is blacked out")
    U.figure(f"xai_{ds}_cnn_confidence.png")
    st.dataframe(U.where(U.csv("most_confused_pairs.csv"), dataset=ds), hide_index=True)

with t2:
    ds2 = st.radio("Dataset ", ["mnist", "fashion_mnist"], format_func=U.PRETTY.get, horizontal=True)
    files = {"CNN": "deep__cnn.npy", "ANN": "deep__ann.npy"}
    cdf = U.classification_results()
    for m in U.where(cdf, dataset=ds2, stage="tuned_pca").get("model", []):
        files[m] = f"tuned_pca__{m.lower().replace(' ', '_')}.npy"
    m = st.selectbox("Model", list(files))
    p = os.path.join(U.RESULTS, "predictions", ds2, files[m])
    if os.path.exists(p):
        X, y = U.test_images(ds2)
        pred = np.load(p)
        names = U.CLASSES[ds2]
        wrong = np.where(pred != y)[0]
        st.write(f"**{len(wrong)}** of 10,000 test images misclassified ({len(wrong)/100:.2f}% error).")
        c1, c2 = st.columns(2)
        tc = c1.selectbox("True class", ["any"] + names)
        pc = c2.selectbox("Predicted class", ["any"] + names)
        sel = wrong
        if tc != "any":
            sel = sel[y[sel] == names.index(tc)]
        if pc != "any":
            sel = sel[pred[sel] == names.index(pc)]
        st.caption(f"{len(sel)} matching errors (showing up to 40)")
        sel = sel[:40]
        st.image([X[i] for i in sel], caption=[f"{names[y[i]]}→{names[pred[i]]}" for i in sel], width=80)
    U.figure(f"xai_{ds2}_cnn_misclassified.png")

with t3:
    imp = U.csv("superconductivity_feature_importance.csv")
    if imp.empty:
        st.info("Run scripts/run_analysis.py to compute importances.")
    else:
        k = st.slider("Top features", 5, 30, 15)
        col = st.selectbox("Importance measure", ["mean_abs_shap", "perm_rmse_increase", "rf_impurity", "xgb_gain"])
        top = imp.sort_values(col, ascending=False).head(k)
        st.plotly_chart(px.bar(top[::-1], x=col, y="feature", orientation="h", height=30 * k + 120,
                               title=f"Top {k} features by {col}"))
        st.caption("mean_abs_shap: average |SHAP value| (K) of the tuned XGBoost on 2,000 test materials; "
                   "perm_rmse_increase: increase in test RMSE (K) when the feature is shuffled.")
    for f in ("xai_sc_shap_beeswarm.png", "xai_sc_shap_dependence.png", "xai_sc_importances.png",
              "reg_residuals_best.png", "reg_error_by_group.png"):
        U.figure(f)
    for name in ("regression_error_by_tc_range.csv", "regression_error_by_family.csv"):
        d = U.csv(name)
        if not d.empty:
            st.markdown(f"**{name.replace('.csv', '').replace('_', ' ')}**")
            st.dataframe(d.round(2), hide_index=True)
