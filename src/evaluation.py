"""
Evaluation utilities: metrics, uncertainty estimates and statistical tests.
All numbers reported in the thesis are produced by these functions.
"""
import time

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)

from .config import SEED

# ---------------------------------------------------------------- scores


def class_scores(model, X):
    """Return an (n, n_classes) score matrix used for ROC-AUC.
    Uses predict_proba if the model has it, otherwise decision_function (e.g. SVC)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    return model.decision_function(X)


def macro_ovr_auc(y_true, scores):
    """Macro one-vs-rest ROC-AUC: average over classes k of AUC(1[y=k], score_k).
    Only the ranking inside each column matters, so decision-function scores
    (which do not sum to 1) can be used directly."""
    classes = np.arange(scores.shape[1])
    return float(np.mean([roc_auc_score(y_true == k, scores[:, k]) for k in classes]))


def classification_metrics(y_true, y_pred, scores=None):
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }
    m["roc_auc_ovr_macro"] = macro_ovr_auc(y_true, scores) if scores is not None else np.nan
    return m


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def timed(fn, *args, **kwargs):
    """Run fn and return (result, seconds)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0

# ---------------------------------------------------------------- uncertainty


def bootstrap_ci(y_true, y_pred, metric=accuracy_score, n_boot=1000, alpha=0.05, seed=SEED):
    """Percentile bootstrap confidence interval for a test-set metric.
    Resample the n test points with replacement B times, recompute the metric,
    take the alpha/2 and 1-alpha/2 quantiles."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = metric(y_true[idx], y_pred[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar's test (with continuity correction) for two classifiers on the same test set.
    b = #(A right, B wrong), c = #(A wrong, B right);  chi2 = (|b-c|-1)^2/(b+c), df = 1."""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return b, c, 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(chi2), float(stats.chi2.sf(chi2, df=1))


def corrected_paired_ttest(scores_a, scores_b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for k-fold CV scores.
    The variance is inflated by (1/k + n_test/n_train) because CV folds overlap."""
    d = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


__all__ = ["class_scores", "macro_ovr_auc", "classification_metrics", "regression_metrics",
           "timed", "bootstrap_ci", "mcnemar_test", "corrected_paired_ttest", "confusion_matrix"]
