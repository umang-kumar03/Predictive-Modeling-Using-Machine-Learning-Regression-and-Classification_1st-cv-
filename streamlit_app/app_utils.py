"""Shared helpers for the Streamlit pages: paths, cached loaders, styling."""
import json
import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("KERAS_BACKEND", "jax")

from PIL import Image, ImageOps, UnidentifiedImageError

import numpy as np
import pandas as pd
import streamlit as st

from src import prediction as P
from src.config import FASHION_CLASSES, MNIST_CLASSES

ASSETS = os.path.join(APP_DIR, "assets")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "visualizations")
CLASSES = {"mnist": MNIST_CLASSES, "fashion_mnist": FASHION_CLASSES}
PRETTY = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "superconductivity": "Superconductivity"}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
div[data-testid="stMetric"] {background: rgba(120,120,160,0.08); border-radius: 10px; padding: 10px 14px;}
.note {background: rgba(255,193,7,0.12); border-left: 4px solid #f0ad00; padding: 0.6rem 0.9rem;
       border-radius: 4px; font-size: 0.92rem;}
</style>
"""


def setup(title, icon="📊"):
    st.set_page_config(page_title=f"{title} · ML Thesis", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


@st.cache_data
def classification_results():
    p = os.path.join(RESULTS, "classification_results.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


@st.cache_data
def regression_results():
    p = os.path.join(RESULTS, "regression_results.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


@st.cache_data
def csv(name):
    p = os.path.join(RESULTS, name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


@st.cache_data
def asset_csv(name):
    return pd.read_csv(os.path.join(ASSETS, name))


@st.cache_data
def test_images(ds):
    d = np.load(os.path.join(ASSETS, f"{ds}_test.npz"))
    return d["X"], d["y"]


@st.cache_data
def dataset_stats(ds):
    return json.load(open(os.path.join(ASSETS, f"{ds}_stats.json")))


@st.cache_resource(show_spinner="Loading trained model ...", max_entries=4)
def classifier(ds, name):
    return P.load_classifier(ds, name)


@st.cache_resource(show_spinner="Loading trained model ...", max_entries=4)
def regressor(name):
    return P.load_regressor(name)


def figure(name, caption=None):
    p = os.path.join(FIGS, name)
    if os.path.exists(p):
        st.image(p, caption=caption, width="stretch")
    else:
        st.info(f"Figure {name} not generated yet - run `python scripts/run_analysis.py`.")


def classifier_outputs(ds, selected, image):
    scores, labels = {}, {}
    for name in selected:
        model = classifier(ds, name)
        values = P.predict_proba(model, name, image[None])
        scores[name] = values[0]
        labels[name] = int(P.predict_labels(model, name, image[None], values)[0])
    return proba_table(ds, scores, labels)


def proba_table(ds, probs_by_model, labels):
    names = CLASSES[ds]
    rows = []
    for m, p in probs_by_model.items():
        k = labels[m]
        rows.append({"model": m, "prediction": names[k], "confidence": float(p[k]),
                     **{names[i]: float(p[i]) for i in range(10)}})
    return pd.DataFrame(rows)


def where(df, **conditions):
    """Filter rows by column == value; safe on empty / not-yet-generated tables."""
    if df.empty:
        return df
    for col, val in conditions.items():
        if col in df.columns:
            df = df[df[col] == val]
    return df


def uploaded_image(file):
    """Decode a bounded image and report invalid uploads beside the widget."""
    try:
        with Image.open(file) as image:
            if image.width * image.height > 16_000_000:
                st.error("Choose an image with at most 16 megapixels.")
                st.stop()
            image = ImageOps.exif_transpose(image)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error("This file could not be read as an image.")
        st.stop()
