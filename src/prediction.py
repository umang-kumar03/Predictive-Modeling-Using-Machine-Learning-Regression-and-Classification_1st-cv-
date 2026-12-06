"""
Inference utilities shared by the Streamlit app and the tests.

* load_classifiers / load_regressors : load every SAVED, TRAINED model from models/
* preprocess_digit                    : turn a drawn/uploaded digit into an MNIST-style 28x28 image
* preprocess_fashion                  : turn an uploaded photo into a Fashion-MNIST-style 28x28 image
* predict_proba_all                   : class probabilities from each selected model
"""
import os
from threading import Lock

os.environ.setdefault("KERAS_BACKEND", "jax")

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .config import MODEL_DIR

CLASSICAL_FILES = {
    "Logistic Regression": "logistic_regression.joblib", "KNN": "knn.joblib",
    "Decision Tree": "decision_tree.joblib", "Random Forest": "random_forest.joblib",
    "SVM": "svm.joblib", "XGBoost": "xgboost.joblib", "Bagging": "bagging.joblib",
    "AdaBoost": "adaboost.joblib", "Gradient Boosting": "gradient_boosting.joblib",
}
_KERAS_LOCK = Lock()

DEEP_FILES = {"ANN": "ann.keras", "CNN": "cnn.keras"}
REGRESSOR_FILES = {
    "Linear Regression": "linear_regression.joblib", "Ridge": "ridge.joblib", "Lasso": "lasso.joblib",
    "Elastic Net": "elastic_net.joblib", "KNN": "knn.joblib", "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib", "SVR": "svr.joblib", "XGBoost": "xgboost.joblib",
    "Bagging": "bagging.joblib", "Gradient Boosting": "gradient_boosting.joblib",
}

# ------------------------------------------------------------------ loading


def available_classifiers(dataset, model_dir=MODEL_DIR):
    folder = os.path.join(model_dir, dataset)
    files = {**CLASSICAL_FILES, **DEEP_FILES}
    return [n for n, f in files.items() if os.path.exists(os.path.join(folder, f))]


def load_classifier(dataset, name, model_dir=MODEL_DIR):
    folder = os.path.join(model_dir, dataset)
    if name in DEEP_FILES:
        import keras
        with _KERAS_LOCK:
            return keras.models.load_model(os.path.join(folder, DEEP_FILES[name]), compile=False)
    return joblib.load(os.path.join(folder, CLASSICAL_FILES[name]))


def available_regressors(model_dir=MODEL_DIR):
    folder = os.path.join(model_dir, "superconductivity")
    names = [n for n, f in REGRESSOR_FILES.items() if os.path.exists(os.path.join(folder, f))]
    if os.path.exists(os.path.join(folder, "ann_regressor.keras")):
        names.append("ANN")
    return names


def load_regressor(name, model_dir=MODEL_DIR):
    folder = os.path.join(model_dir, "superconductivity")
    if name == "ANN":
        from .deep_learning import KerasRegressorPipeline
        with _KERAS_LOCK:
            return KerasRegressorPipeline.load(folder)
    return joblib.load(os.path.join(folder, REGRESSOR_FILES[name]))

# ------------------------------------------------------------------ prediction


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_proba(model, name, images):
    """images: (n, 28, 28) float32 in [0,1]  ->  (n, 10) probabilities.
    For the SVM (no predict_proba) a softmax of the one-vs-rest decision scores is
    shown and labelled as a *confidence score*, not a calibrated probability."""
    images = np.asarray(images, dtype=np.float32)
    flat = images.reshape(len(images), -1)
    if name in DEEP_FILES:
        inputs = images[..., None] if name == "CNN" else flat
        with _KERAS_LOCK:
            if len(inputs) == 1:
                return np.asarray(model(inputs, training=False))
            return np.asarray(model.predict(inputs, verbose=0))
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(flat)
        except AttributeError:
            pass
    return _softmax(model.decision_function(flat))


def predict_labels(model, name, images, scores=None):
    """Use the same label decision rule as the corresponding experiment."""
    if name in DEEP_FILES:
        scores = predict_proba(model, name, images) if scores is None else scores
        return scores.argmax(axis=1)
    flat = np.asarray(images, dtype=np.float32).reshape(len(images), -1)
    return model.predict(flat)


def predict_regression(model, name, inputs):
    if name == "ANN":
        with _KERAS_LOCK:
            return model.predict(inputs)
    return model.predict(inputs)


def predict_proba_all(dataset, names, images, cache=None):
    out = {}
    for n in names:
        m = cache[n] if cache and n in cache else load_classifier(dataset, n)
        out[n] = predict_proba(m, n, images)
    return out

# ------------------------------------------------------------------ image preprocessing


def _to_gray_array(img):
    if isinstance(img, np.ndarray):
        arr = img.astype(np.float32)
        if arr.ndim == 3 and arr.shape[2] == 4:          # RGBA canvas: use alpha as ink if RGB is flat
            rgb, alpha = arr[..., :3].mean(2), arr[..., 3]
            arr = alpha if rgb.std() < 1 else rgb
        elif arr.ndim == 3:
            arr = arr[..., :3].mean(2)
        return arr
    return np.asarray(ImageOps.exif_transpose(img).convert("L"), dtype=np.float32)


def preprocess_digit(img):
    """MNIST preprocessing (LeCun et al.): the digit is size-normalised to fit a 20x20 box,
    preserving aspect ratio, then placed in a 28x28 frame so that its centre of mass is at
    the centre. White ink on black background, values in [0, 1]."""
    a = _to_gray_array(img)
    if a.max() > 1.5:
        a = a / 255.0
    if np.median(a) > 0.5:                 # dark ink on light paper -> invert
        a = 1.0 - a
    a = np.clip((a - 0.15) / 0.85, 0, 1)   # suppress paper texture / faint noise
    rows, cols = np.where(a > 0.05)
    if not rows.size:
        return np.zeros((28, 28), np.float32)
    a = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = a.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS),
                       dtype=np.float32) / 255.0
    canvas = np.zeros((28, 28), np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    cy, cx = ndimage.center_of_mass(canvas)
    if np.isfinite(cy):
        canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), order=1, mode="constant")
    return np.clip(canvas, 0, 1).astype(np.float32)


def preprocess_fashion(img):
    """Fashion-MNIST style: grayscale, object bright on a black background, the object's
    bounding box resized (aspect preserved) to fit 28x28 and centred.
    Real photographs differ from the studio product images of Fashion-MNIST, so
    predictions on arbitrary photos are much less reliable than test-set accuracy suggests."""
    a = _to_gray_array(img)
    if a.max() > 1.5:
        a = a / 255.0
    border = np.r_[a[0], a[-1], a[:, 0], a[:, -1]]
    if np.median(border) > 0.5:            # light background -> invert (FMNIST has black background)
        a = 1.0 - a
    bg = np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]])
    mask = a > bg + 0.08
    if mask.any():
        rows, cols = np.where(mask)
        a = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = a.shape
    s = 28.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS),
                       dtype=np.float32) / 255.0
    canvas = np.zeros((28, 28), np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    return canvas
