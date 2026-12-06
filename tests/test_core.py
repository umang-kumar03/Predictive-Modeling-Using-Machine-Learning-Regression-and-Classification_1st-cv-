"""Unit tests for data integrity, preprocessing, leakage protection, metrics and inference.
Run from the repository root:  pytest -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("KERAS_BACKEND", "jax")

from src import evaluation as E
from src import prediction as P
from src.preprocessing import (CorrelationFilter, flatten_and_scale, load_image_dataset,
                               load_superconductivity, stratified_subset, to_cnn_input)

HAVE_DATA = os.path.exists(os.path.join(ROOT, "datasets", "mnist", "t10k-labels-idx1-ubyte.gz"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run python -m src.download_data first")


# ------------------------------------------------------------------ data integrity
@needs_data
@pytest.mark.parametrize("ds", ["mnist", "fashion_mnist"])
def test_image_dataset_shapes(ds):
    Xtr, ytr, Xte, yte = load_image_dataset(ds)
    assert Xtr.shape == (60000, 28, 28) and Xte.shape == (10000, 28, 28)
    assert set(np.unique(ytr)) == set(range(10))
    assert np.bincount(yte).min() >= 800          # every class well represented in the test set


@needs_data
def test_superconductivity_integrity():
    X, y, groups, mats, feats = load_superconductivity()
    assert X.shape == (21263, 81) and len(feats) == 81
    assert X.isna().sum().sum() == 0
    assert y.min() >= 0 and y.max() < 200
    assert len(np.unique(groups)) == len(np.unique(mats))


@needs_data
def test_group_split_has_no_shared_formula():
    from src.regression import load_regression_data
    d = load_regression_data()
    tr_m, te_m = set(d["materials"][d["train_idx"]]), set(d["materials"][d["test_idx"]])
    assert tr_m.isdisjoint(te_m)
    assert d["n_duplicates_removed"] == 66


# ------------------------------------------------------------------ preprocessing
def test_scaling_and_shapes():
    X = np.random.default_rng(0).integers(0, 256, (5, 28, 28), dtype=np.uint8)
    f = flatten_and_scale(X)
    assert f.shape == (5, 784) and f.dtype == np.float32 and f.min() >= 0 and f.max() <= 1
    assert to_cnn_input(X).shape == (5, 28, 28, 1)


def test_stratified_subset_keeps_class_balance():
    y = np.repeat(np.arange(10), 100)
    X = np.zeros((1000, 3))
    _, ys = stratified_subset(X, y, 200)
    assert np.all(np.bincount(ys) == 20)


def test_correlation_filter_drops_duplicates_and_is_fit_only_on_train():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    X = np.c_[a, a * 2 + 1e-9, rng.normal(size=200)]
    cf = CorrelationFilter(0.95).fit(X)
    assert list(cf.keep_) == [0, 2]
    assert cf.transform(rng.normal(size=(7, 3))).shape == (7, 2)   # transform never refits


def test_pca_is_inside_pipeline_no_leakage():
    from src.classification import make_pipeline
    from sklearn.linear_model import LogisticRegression
    pipe = make_pipeline(LogisticRegression(), use_pca=True)
    assert list(pipe.named_steps) == ["pca", "clf"]


# ------------------------------------------------------------------ metrics and statistics
def test_classification_metrics_perfect():
    y = np.array([0, 1, 2, 2, 1, 0])
    scores = np.eye(3)[y]
    m = E.classification_metrics(y, y, scores)
    assert m["accuracy"] == 1 and m["f1_macro"] == 1 and m["roc_auc_ovr_macro"] == 1


def test_regression_metrics_known_values():
    m = E.regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
    assert m["MAE"] == pytest.approx(2 / 3) and m["MSE"] == pytest.approx(4 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(4 / 3))


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 10, 2000)
    pred = np.where(rng.random(2000) < 0.9, y, (y + 1) % 10)
    lo, hi = E.bootstrap_ci(y, pred, n_boot=300)
    assert lo < (pred == y).mean() < hi


def test_mcnemar_identical_models():
    y = np.array([0, 1, 1, 0])
    assert E.mcnemar_test(y, y, y)[3] == 1.0


def test_corrected_ttest_is_more_conservative():
    from scipy import stats
    a, b = np.array([0.91, 0.92, 0.90, 0.93, 0.92]), np.array([0.90, 0.905, 0.895, 0.92, 0.91])
    _, p_corr = E.corrected_paired_ttest(a, b, 8000, 2000)
    assert p_corr > stats.ttest_rel(a, b).pvalue


# ------------------------------------------------------------------ inference
def test_preprocess_digit_centres_and_normalises():
    canvas = np.zeros((280, 280), np.uint8)
    canvas[40:120, 200:230] = 255          # a bar drawn far off-centre
    img = P.preprocess_digit(canvas)
    assert img.shape == (28, 28) and 0 <= img.min() and img.max() <= 1
    cy, cx = np.argwhere(img > 0.2).mean(0)
    assert abs(cy - 14) < 2 and abs(cx - 14) < 2


def test_preprocess_digit_inverts_dark_on_light():
    paper = np.full((100, 100), 250, np.uint8)
    paper[30:70, 45:55] = 10
    img = P.preprocess_digit(paper)
    assert img[14, 14] > 0.5 and img[0, 0] == 0


def test_preprocess_fashion_output():
    photo = np.full((90, 60), 255, np.uint8)
    photo[20:70, 10:50] = 40
    img = P.preprocess_fashion(photo)
    assert img.shape == (28, 28) and img[14, 14] > 0.5 and img[0, 0] < 0.1


@pytest.mark.skipif(not P.available_classifiers("mnist"), reason="models not trained")
@pytest.mark.parametrize("ds", ["mnist", "fashion_mnist"])
def test_saved_classifiers_predict_test_images(ds):
    _, _, Xte, yte = load_image_dataset(ds)
    imgs = Xte[:200].astype(np.float32) / 255
    for name in P.available_classifiers(ds):
        p = P.predict_proba(P.load_classifier(ds, name), name, imgs)
        assert p.shape == (200, 10) and np.allclose(p.sum(1), 1, atol=1e-3)
        assert (p.argmax(1) == yte[:200]).mean() > 0.5, name


@pytest.mark.skipif(not P.available_regressors(), reason="models not trained")
def test_saved_regressors_predict():
    from src.regression import load_regression_data
    d = load_regression_data()
    X = d["X"].values[d["test_idx"][:100]]
    for name in P.available_regressors():
        pred = P.load_regressor(name).predict(X)
        assert pred.shape == (100,) and np.isfinite(pred).all(), name


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "results", "classification_results.csv")),
                    reason="results not generated")
def test_results_files_are_consistent():
    c = pd.read_csv(os.path.join(ROOT, "results", "classification_results.csv"))
    assert set(c.dataset) == {"mnist", "fashion_mnist"}
    assert c.test_accuracy.between(0, 1).all()
    assert (c.test_acc_ci95_low <= c.test_accuracy).all() and (c.test_accuracy <= c.test_acc_ci95_high).all()
    assert c[c.stage == "tuned_pca"].groupby("dataset").model.nunique().eq(9).all()
    r = pd.read_csv(os.path.join(ROOT, "results", "regression_results.csv"))
    assert r[r.stage == "tuned"].model.nunique() == 12


def test_preprocess_digit_ignores_faint_uniform_input():
    assert not P.preprocess_digit(np.full((40, 40), 45, dtype=np.uint8)).any()


def test_classical_labels_follow_model_decision():
    class Classifier:
        def predict(self, flat):
            assert flat.shape == (1, 784)
            return np.array([3])

    display_scores = np.eye(10)[[8]]
    labels = P.predict_labels(Classifier(), "SVM", np.zeros((1, 28, 28)), display_scores)
    np.testing.assert_array_equal(labels, [3])
