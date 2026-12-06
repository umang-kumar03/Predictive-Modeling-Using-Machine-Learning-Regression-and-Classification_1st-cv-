"""
Data loading, verification and preprocessing for the three datasets.

Leakage rule used everywhere in this project:
    every transformation that LEARNS something from data (scaler means, PCA axes,
    correlation filter, ...) is placed INSIDE an sklearn Pipeline, so it is fitted
    on the training part only - including inside each cross-validation fold.
Pixel scaling by 255 is a fixed constant (it learns nothing), so it is safe to
apply before splitting.
"""
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import DATA_DIR, SEED, REG_TEST_SIZE
from .download_data import load_idx

# ---------------------------------------------------------------- images


def load_image_dataset(name):
    """Return (X_train, y_train, X_test, y_test) with the OFFICIAL 60k/10k split.

    X arrays are uint8 with shape (n, 28, 28); y arrays are uint8 labels 0..9.
    name: "mnist" or "fashion_mnist".
    """
    folder = os.path.join(DATA_DIR, name)
    X_train = load_idx(os.path.join(folder, "train-images-idx3-ubyte.gz"))
    y_train = load_idx(os.path.join(folder, "train-labels-idx1-ubyte.gz"))
    X_test = load_idx(os.path.join(folder, "t10k-images-idx3-ubyte.gz"))
    y_test = load_idx(os.path.join(folder, "t10k-labels-idx1-ubyte.gz"))
    verify_image_dataset(X_train, y_train, X_test, y_test)
    return X_train, y_train, X_test, y_test


def verify_image_dataset(X_train, y_train, X_test, y_test):
    """Integrity checks required before any training."""
    assert X_train.shape == (60000, 28, 28), X_train.shape
    assert X_test.shape == (10000, 28, 28), X_test.shape
    assert y_train.shape == (60000,) and y_test.shape == (10000,)
    assert set(np.unique(y_train)) == set(range(10)) == set(np.unique(y_test))
    assert X_train.dtype == np.uint8 and X_train.min() >= 0 and X_train.max() <= 255
    return True


def flatten_and_scale(X):
    """(n, 28, 28) uint8 -> (n, 784) float32 in [0, 1]. Used by classical ML models."""
    return (X.reshape(len(X), -1) / 255.0).astype(np.float32)


def to_cnn_input(X):
    """(n, 28, 28) uint8 -> (n, 28, 28, 1) float32 in [0, 1]. Keeps the image geometry."""
    return (X[..., None] / 255.0).astype(np.float32)


def stratified_subset(X, y, n, seed=SEED):
    """Class-balanced random subset of size n (used for tuning / train-accuracy only)."""
    if n >= len(y):
        return X, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return X[idx], y[idx]

# ---------------------------------------------------------------- superconductivity


def load_superconductivity():
    """Return (X, y, groups, materials, feature_names).

    groups: integer id of the chemical formula. The same formula can appear
    several times (different measurements/reports). Rows sharing a formula must
    never be split between training and test, otherwise the test score is
    optimistic (near-duplicate leakage).
    """
    folder = os.path.join(DATA_DIR, "superconductivity")
    train = pd.read_csv(os.path.join(folder, "train.csv"))
    unique = pd.read_csv(os.path.join(folder, "unique_m.csv"))
    assert train.shape == (21263, 82) and unique.shape == (21263, 88)
    assert np.allclose(train["critical_temp"].values, unique["critical_temp"].values), \
        "row order of train.csv and unique_m.csv must match"
    X = train.drop(columns="critical_temp")
    y = train["critical_temp"].values
    materials = unique["material"].values
    groups = pd.factorize(materials)[0]
    return X, y, groups, materials, list(X.columns)


def superconductivity_split(X, y, groups, test_size=REG_TEST_SIZE, seed=SEED):
    """Group-aware hold-out split: whole chemical formulas go to either train or test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(X, y, groups))
    return tr, te


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Feature selection: drop one feature from every pair with |Pearson r| > threshold.

    Fitted on training data only (inside a Pipeline), so it cannot leak test information.
    Greedy rule: scan columns left to right, keep a column only if it is not highly
    correlated with any column already kept.
    """

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        corr = np.abs(np.corrcoef(X, rowvar=False))
        corr = np.nan_to_num(corr)
        keep = []
        for j in range(X.shape[1]):
            if all(corr[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.array(keep)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]
