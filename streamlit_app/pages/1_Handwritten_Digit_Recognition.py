import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import plotly.express as px
import streamlit as st

import app_utils as U
from canvas import draw_canvas
from src import prediction as P

U.setup("Digit Recognition", "✍️")
st.title("✍️ Handwritten Digit Recognition (MNIST)")
st.markdown("Draw a digit or upload a photo of one. The image is converted exactly like the MNIST "
            "pre-processing (size-normalised to 20×20, centred by centre of mass in a 28×28 frame) and passed "
            "to the selected **trained** models.")

available = P.available_classifiers("mnist")
if not available:
    st.error("No trained MNIST models found in models/mnist. Run the training scripts first.")
    st.stop()
default = [m for m in ("CNN", "SVM") if m in available]
models = st.multiselect("Models to compare", available, default=default)

left, right = st.columns([1, 1.25])
with left:
    source = st.radio("Input", ["Draw", "Upload image", "MNIST test image"], horizontal=True)
    raw = None
    if source == "Draw":
        raw = draw_canvas()
    elif source == "Upload image":
        f = st.file_uploader("PNG / JPG of a single digit", type=["png", "jpg", "jpeg", "bmp"])
        if f is not None:
            raw = U.uploaded_image(f)
            st.image(raw, caption="uploaded", width=180)
    else:
        X, y = U.test_images("mnist")
        i = st.number_input("Test image index (0-9999)", 0, 9999, 0)
        raw = X[i]
        st.caption(f"True label: **{y[i]}**")

if raw is None:
    right.info("Waiting for an input image ...")
    st.stop()

img = raw.astype(np.float32) / 255.0 if source == "MNIST test image" else P.preprocess_digit(raw)
with left:
    st.image(np.kron(img, np.ones((6, 6))), caption="processed 28×28 input (enlarged)", clamp=True, width=170)
    if img.max() == 0:
        st.warning("The image is empty.")
        st.stop()

if not models:
    right.warning("Select at least one model.")
    st.stop()

table = U.classifier_outputs("mnist", models, img)
with right:
    st.subheader(f"Prediction: {table.iloc[0]['prediction']}  ·  ({table.iloc[0]['model']})")
    long = table.melt(id_vars=["model", "prediction", "confidence"], var_name="class", value_name="probability")
    fig = px.bar(long, x="class", y="probability", color="model", barmode="group",
                 title="Class scores", range_y=[0, 1])
    st.plotly_chart(fig)
    st.dataframe(table[["model", "prediction", "confidence"]].style.format({"confidence": "{:.3f}"}), hide_index=True)
    agree = table["prediction"].nunique() == 1
    (st.success if agree else st.warning)("All selected models agree." if agree else
                                          "The selected models disagree on this input.")
    if "SVM" in models:
        st.caption("SVM has no probability model; its bars are a softmax of one-vs-rest decision scores (a confidence score, not a calibrated probability).")
