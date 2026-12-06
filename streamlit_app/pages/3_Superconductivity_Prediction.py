import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import app_utils as U
from src import prediction as P

U.setup("Superconductivity", "🧲")
st.title("🧲 Superconductor Critical Temperature (Tc) Prediction")
U.note("Predictions are <b>statistical estimates</b> from models trained on the SuperCon-derived UCI data. They are "
       "not experimental measurements and do not establish that a material is a superconductor. All 81 inputs are "
       "summary statistics of elemental properties of the formula (Hamidieh, 2018), not measured properties of the compound.")

info = U.asset_csv("superconductivity_feature_info.csv")
feats = info.feature.tolist()
test_rows = U.asset_csv("superconductivity_test_rows.csv")
available = P.available_regressors()
if not available:
    st.error("No trained regressors in models/superconductivity. Run scripts/run_regression.py first.")
    st.stop()
rdf = U.regression_results()
ranked = [] if rdf.empty else rdf[rdf.stage == "tuned"].sort_values("cv_rmse_mean").model.tolist()
order = [m for m in ranked if m in available] + [m for m in available if m not in ranked]
models = st.multiselect("Models", order, default=order[:1])
if not models:
    st.info("Select one or more models to make predictions.")

tab1, tab2, tab3 = st.tabs(["Existing material", "Manual feature input", "Batch CSV prediction"])


def predict_frame(df):
    out = {}
    for m in models:
        out[m] = P.predict_regression(U.regressor(m), m, df[feats].to_numpy(dtype=float))
    return pd.DataFrame(out, index=df.index)


with tab1:
    st.markdown("Pick a material from the **held-out test set** (formulas never seen during training).")
    mat = st.selectbox("Material (chemical formula)", sorted(test_rows.material.unique()))
    row = test_rows[test_rows.material == mat]
    if models:
        preds = predict_frame(row)
        st.metric("Recorded Tc in the dataset (K)", ", ".join(f"{t:.2f}" for t in row.critical_temp.values))
        show = preds.T.reset_index()
        show.columns = ["model"] + [f"predicted Tc (K) #{k+1}" for k in range(len(row))]
        st.dataframe(show, hide_index=True)
        st.plotly_chart(px.bar(show, x="model", y=show.columns[1], title=f"Predicted Tc for {mat}")
                        .add_hline(y=float(row.critical_temp.iloc[0]), line_dash="dash",
                                   annotation_text="recorded Tc"))
    with st.expander("Show the 81 input features of this material"):
        details = row[feats].T
        details.columns = [f"measurement {i + 1}" for i in range(len(row))]
        st.dataframe(details.join(info.set_index("feature")["description"]))

with tab2:
    st.markdown("Start from an existing material and edit any feature. Values outside the training range are "
                "flagged, because tree models cannot extrapolate and other models may extrapolate unreliably.")
    base_mat = st.selectbox("Start from", sorted(test_rows.material.unique()), key="base")
    base = test_rows[test_rows.material == base_mat].iloc[0][feats].astype(float)
    editable = pd.DataFrame({"feature": feats, "value": base.values,
                             "description [unit]": info.description.values,
                             "train min": info.train_min.values, "train max": info.train_max.values})
    edited = st.data_editor(editable, disabled=["feature", "description [unit]", "train min", "train max"],
                            hide_index=True, height=360, key=f"editor_{base_mat}")
    x = pd.DataFrame([edited.value.values], columns=feats)
    out_of_range = edited[(edited.value < edited["train min"]) | (edited.value > edited["train max"])]
    if len(out_of_range):
        st.warning(f"{len(out_of_range)} feature(s) outside the training range: "
                   + ", ".join(out_of_range.feature.head(8)))
    if models and st.button("Predict Tc", type="primary"):
        if not np.isfinite(x.to_numpy(dtype=float)).all():
            st.error("Enter a finite number for every feature.")
        else:
            p = predict_frame(x).T.reset_index()
            p.columns = ["model", "predicted Tc (K)"]
            st.dataframe(p, hide_index=True)
            st.caption(f"Spread between models: {p['predicted Tc (K)'].max() - p['predicted Tc (K)'].min():.1f} K "
                   "(spread describes agreement across the selected models).")

with tab3:
    st.markdown("Upload a CSV containing the **81 feature columns** with the original UCI names "
                "(extra columns such as `material` are kept). Download a template below.")
    tmpl = test_rows.head(5)[["material"] + feats]
    st.download_button("⬇️ Download template (5 test materials)", tmpl.to_csv(index=False), "template.csv", "text/csv")
    f = st.file_uploader("CSV file", type="csv")
    if f is not None:
        try:
            df = pd.read_csv(f, nrows=5001)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
            st.error("Upload a nonempty, well-formed CSV encoded as UTF-8.")
            df = None

        if df is not None:
            missing = [c for c in feats if c not in df.columns]
            output_columns = [f"pred_Tc_{model}" for model in models]
            if not 1 <= len(df) <= 5000:
                st.error("Upload a CSV with 1 to 5,000 data rows.")
            elif missing:
                st.error(f"{len(missing)} required columns missing, e.g. {missing[:5]}")
            elif not models:
                st.warning("Select at least one model.")
            elif any(c in df for c in output_columns):
                st.error("Remove existing prediction columns before uploading.")
            else:
                numeric = df[feats].apply(pd.to_numeric, errors="coerce")
                if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                    st.error("Every feature must contain a finite number.")
                else:
                    preds = predict_frame(numeric).add_prefix("pred_Tc_")
                    res = pd.concat([df, preds], axis=1)
                    st.success(f"Predicted {len(res)} rows with {len(models)} model(s).")
                    preview = [c for c in ("material", "critical_temp") if c in df]
                    st.dataframe(res[preview + output_columns].head(200))
                    st.download_button("Download predictions", res.to_csv(index=False),
                                       "tc_predictions.csv", "text/csv")
