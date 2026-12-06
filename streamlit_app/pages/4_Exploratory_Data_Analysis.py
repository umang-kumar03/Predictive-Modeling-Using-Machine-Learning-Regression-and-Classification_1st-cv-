import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import app_utils as U

U.setup("EDA", "🔎")
st.title("🔎 Exploratory Data Analysis")
summary_path = os.path.join(U.RESULTS, "eda_summary.json")
summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

ds = st.radio("Dataset", ["MNIST", "Fashion-MNIST", "Superconductivity"], horizontal=True)

if ds != "Superconductivity":
    key = "mnist" if ds == "MNIST" else "fashion_mnist"
    names = U.CLASSES[key]
    stats = U.dataset_stats(key)
    s = summary.get(key, {})
    c = st.columns(4)
    c[0].metric("Training images", "60,000"); c[1].metric("Test images", "10,000")
    c[2].metric("Zero-valued pixels", f"{s.get('fraction_zero_pixels', np.nan):.1%}")
    c[3].metric("PCs for 95% variance", s.get("components_for_variance", {}).get("0.95", "-"))
    t1, t2, t3, t4 = st.tabs(["Classes & samples", "Pixel statistics", "PCA", "Static figures"])
    with t1:
        df = pd.DataFrame({"class": names * 2, "count": stats["train_counts"] + stats["test_counts"],
                           "split": ["train"] * 10 + ["test"] * 10})
        st.plotly_chart(px.bar(df, x="class", y="count", color="split", barmode="group",
                               title="Class distribution (official split)"))
        X, y = U.test_images(key)
        cls = st.selectbox("Show test images of class", names)
        idx = np.where(y == names.index(cls))[0][:16]
        st.image([X[i] for i in idx], width=70)
    with t2:
        edges = np.linspace(0, 256, 33)
        hist = pd.DataFrame({"intensity": edges[:-1], "count": stats["pixel_hist"]})
        st.plotly_chart(px.bar(hist, x="intensity", y="count", log_y=True, title="Pixel intensity histogram (train, log scale)"))
        cls = st.selectbox("Mean image of class", names, key="mean")
        st.plotly_chart(px.imshow(np.array(stats["mean_images"][names.index(cls)]), color_continuous_scale="viridis",
                                  title=f"Average training image: {cls}"))
    with t3:
        pca = U.asset_csv(f"{key}_pca3d.csv")
        pca["class"] = [names[i] for i in pca.label]
        dim = st.radio("View", ["2-D", "3-D"], horizontal=True)
        if dim == "2-D":
            fig = px.scatter(pca, x="PC1", y="PC2", color="class", opacity=0.6, title="3,000 training images on PC1-PC2")
        else:
            fig = px.scatter_3d(pca, x="PC1", y="PC2", z="PC3", color="class", opacity=0.6)
            fig.update_traces(marker_size=2)
        st.plotly_chart(fig)
        U.figure(f"eda_{key}_pca_variance.png")
    with t4:
        for f in ("samples", "mean_images", "boxplots", "class_similarity", "pca_components", "pixel_intensity"):
            U.figure(f"eda_{key}_{f}.png")
else:
    s = summary.get("superconductivity", {})
    data = U.asset_csv("superconductivity_train_sample.csv")
    info = U.asset_csv("superconductivity_feature_info.csv")
    c = st.columns(4)
    c[0].metric("Rows (after de-duplication)", f"{s.get('rows_after_dedup', 21197):,}")
    c[1].metric("Features", 81); c[2].metric("Missing values", s.get("missing_values", 0))
    c[3].metric("Distinct formulas", f"{s.get('groups', {}).get('n_unique_formulas', '-'):,}")
    t1, t2, t3, t4 = st.tabs(["Target", "Features", "Correlation", "Static figures"])
    with t1:
        st.plotly_chart(px.histogram(data, x="critical_temp", nbins=60, title="Tc distribution (3,000 training rows)"))
        st.json(s.get("target", {}))
    with t2:
        f = st.selectbox("Feature", info.feature, index=int(np.where(info.feature == "wtd_std_ThermalConductivity")[0][0]))
        st.caption(info.set_index("feature").loc[f, "description"])
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(data, x=f, nbins=50, marginal="box"))
        b.plotly_chart(px.scatter(data, x=f, y="critical_temp", opacity=0.3, title=f"{f} vs Tc"))
    with t3:
        sel = st.multiselect("Features for the heatmap", info.feature.tolist(),
                             default=[x for x in info.feature if "ThermalConductivity" in x or "Valence" in x][:12])
        if sel:
            corr = data[sel + ["critical_temp"]].corr()
            st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f",
                                      height=650))
        vif = U.csv("superconductivity_vif.csv")
        if not vif.empty:
            st.markdown("**Variance inflation factors** (VIF > 10 indicates strong multicollinearity)")
            st.dataframe(vif.rename(columns={vif.columns[0]: "feature"}).head(20), hide_index=True)
    with t4:
        for f in ("target", "missing", "corr_heatmap", "target_corr", "feature_distributions", "scatter",
                  "groups", "pca"):
            U.figure(f"eda_sc_{f}.png")
