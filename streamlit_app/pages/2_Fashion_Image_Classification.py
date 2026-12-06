import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import plotly.express as px
import streamlit as st

import app_utils as U
from src import prediction as P

U.setup("Fashion Classification", "👕")
st.title("👕 Fashion Image Classification (Fashion-MNIST)")
U.note("<b>Distribution shift warning.</b> Fashion-MNIST images are centred, grey-scale product photos on a black "
       "background. An arbitrary photograph (cluttered background, other viewpoint, lighting, colour) is a different "
       "distribution, so its prediction can be confidently wrong even though test-set accuracy is high.")

available = P.available_classifiers("fashion_mnist")
if not available:
    st.error("No trained Fashion-MNIST models found. Run the training scripts first.")
    st.stop()
models = st.multiselect("Models to compare", available,
                        default=[m for m in ("CNN", "SVM") if m in available])
names = U.CLASSES["fashion_mnist"]
X, y = U.test_images("fashion_mnist")

left, right = st.columns([1, 1.25])
with left:
    source = st.radio("Input", ["Fashion-MNIST test image", "Upload image"], horizontal=True)
    if source == "Upload image":
        f = st.file_uploader("PNG / JPG of one clothing item (plain background works best)", type=["png", "jpg", "jpeg"])
        if f is None:
            st.stop()
        raw = U.uploaded_image(f)
        st.image(raw, caption="uploaded", width=200)
        img, true = P.preprocess_fashion(raw), None
    else:
        cls = st.selectbox("Pick a class", ["any"] + names)
        pool = np.arange(len(y)) if cls == "any" else np.where(y == names.index(cls))[0]
        random_requested = st.button("🎲 Random image")
        if "fm_idx" not in st.session_state or random_requested:
            st.session_state.fm_idx = int(np.random.default_rng().choice(pool))
        i = st.session_state.fm_idx if st.session_state.fm_idx in pool else int(pool[0])
        img, true = X[i].astype(np.float32) / 255.0, names[y[i]]
        st.caption(f"Test index {i} · true label: **{true}**")
    st.image(np.kron(img, np.ones((6, 6))), caption="28×28 model input (enlarged)", clamp=True, width=170)

if not models:
    st.stop()
table = U.classifier_outputs("fashion_mnist", models, img)
with right:
    long = table.melt(id_vars=["model", "prediction", "confidence"], var_name="class", value_name="probability")
    st.plotly_chart(px.bar(long, x="class", y="probability", color="model", barmode="group", range_y=[0, 1],
                           title="Confidence scores per class"))
    show = table[["model", "prediction", "confidence"]].copy()
    if true is not None:
        show["correct"] = show["prediction"] == true
    st.dataframe(show.style.format({"confidence": "{:.3f}"}), hide_index=True)
    st.caption("SVM bars (if selected) are a softmax of decision scores, not calibrated probabilities.")
