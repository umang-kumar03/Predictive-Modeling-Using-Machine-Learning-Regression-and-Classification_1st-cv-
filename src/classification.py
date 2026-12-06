"""
Classical machine-learning classifiers for MNIST and Fashion-MNIST.

Experimental protocol (identical for both datasets)
---------------------------------------------------
Stage 1  baseline_raw : default hyper-parameters, 784 raw pixels, FULL 60k training set.
Stage 2  baseline_pca : default hyper-parameters, Pipeline(PCA(50) -> model), FULL 60k.
Stage 3  tuned_pca    : RandomizedSearchCV (5-fold stratified CV) on a stratified 10k
                        subset of the TRAINING set, then the best pipeline is refitted on
                        the FULL 60k training set.
The official 10k test set is used exactly once per fitted model, for final reporting;
it is never used for choosing hyper-parameters or models.

Note on "Gradient Boosting": sklearn's HistGradientBoostingClassifier is used (early stopping on in
every stage, so search folds and the 60k refit behave identically). It is
Friedman's gradient boosting with features binned into <=255 histogram bins, which makes
split finding O(bins) instead of O(n log n). The classic GradientBoostingClassifier
would need 10 classes x 100 trees with exact splits on 60k x 784 data, which takes
hours on a laptop/Colab CPU.
"""
import json
import os

import joblib
import numpy as np
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import (CV_FOLDS, MODEL_DIR, N_JOBS, PCA_COMPONENTS, RESULTS_DIR,
                     SEARCH_ITER, SEED, TRAIN_EVAL_SUBSET, TUNE_SUBSET)
from .evaluation import class_scores, classification_metrics, timed
from .preprocessing import flatten_and_scale, load_image_dataset, stratified_subset

# ------------------------------------------------------------------ models


def baseline_models():
    """Default (untuned) estimators. Only max_iter / seeds are set."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
        "SVM": SVC(kernel="rbf", random_state=SEED),
        "XGBoost": XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=1),
        "Bagging": BaggingClassifier(DecisionTreeClassifier(), random_state=SEED, n_jobs=1),
        "AdaBoost": AdaBoostClassifier(random_state=SEED),
        # early_stopping=True explicitly: sklearn's default ("auto") switches it on only when n > 10,000,
        # so the 8k-row CV folds and the 60k refit would behave differently. Early stopping uses a 10%
        # validation split of the TRAINING data (never the test set) and also guards against the numerical
        # divergence seen without it (see thesis, Section "Gradient boosting stability").
        "Gradient Boosting": HistGradientBoostingClassifier(early_stopping=True, random_state=SEED),
    }


# Hyper-parameter search spaces (keys use Pipeline step names: pca__, clf__)
SEARCH_SPACES = {
    "Logistic Regression": {"clf__C": loguniform(1e-3, 10)},
    "KNN": {"clf__n_neighbors": [1, 3, 5, 7, 9], "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2]},
    "Decision Tree": {"clf__max_depth": [10, 15, 20, 30, None],
                      "clf__min_samples_leaf": [1, 2, 5, 10],
                      "clf__criterion": ["gini", "entropy"]},
    "Random Forest": {"clf__n_estimators": [100, 200, 300], "clf__max_features": ["sqrt", 0.2, 0.3],
                      "clf__max_depth": [None, 20, 30], "clf__min_samples_leaf": [1, 2]},
    "SVM": {"clf__C": loguniform(0.5, 50), "clf__gamma": ["scale", 0.01, 0.02, 0.04]},
    "XGBoost": {"clf__n_estimators": [200, 300, 400], "clf__max_depth": [4, 6, 8],
                "clf__learning_rate": [0.05, 0.1, 0.2], "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.6, 0.8, 1.0]},
    "Bagging": {"clf__n_estimators": [10, 30, 50], "clf__max_samples": [0.5, 0.8, 1.0],
                "clf__max_features": [0.5, 0.8, 1.0]},
    "AdaBoost": {"clf__n_estimators": [100, 200, 300], "clf__learning_rate": [0.1, 0.5, 1.0],
                 "clf__estimator": [DecisionTreeClassifier(max_depth=d) for d in (3, 5, 8)]},
    "Gradient Boosting": {"clf__max_iter": [200, 300], "clf__learning_rate": [0.05, 0.1, 0.2],
                          "clf__max_leaf_nodes": [15, 31, 63], "clf__l2_regularization": [0.0, 0.1, 1.0]},
}
# the PCA dimension is also tuned for every model
for space in SEARCH_SPACES.values():
    space["pca__n_components"] = [35, 50, 80]


def make_pipeline(model, use_pca):
    steps = [("pca", PCA(n_components=PCA_COMPONENTS, random_state=SEED))] if use_pca else []
    return Pipeline(steps + [("clf", model)])


def use_all_cores(pipe):
    """For the final refit let multi-threaded models use every core."""
    clf = pipe.named_steps["clf"]
    if "n_jobs" in clf.get_params() and not isinstance(clf, LogisticRegression):
        clf.set_params(n_jobs=N_JOBS)
    return pipe

# ------------------------------------------------------------------ helpers


def slug(name):
    return name.lower().replace(" ", "_")


def _jsonable(params):
    return {k: (repr(v) if not isinstance(v, (int, float, str, type(None), bool)) else v)
            for k, v in params.items()}


class ResultLog:
    """Append-only JSON-lines log so that long experiments can be resumed."""

    def __init__(self, path):
        self.path = path
        self.rows = []
        if os.path.exists(path):
            self.rows = [json.loads(l) for l in open(path) if l.strip()]

    def done(self, stage, model):
        return any(r["stage"] == stage and r["model"] == model for r in self.rows)

    def add(self, row):
        self.rows.append(row)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def evaluate_fitted(pipe, X_tr_eval, y_tr_eval, X_test, y_test):
    """Test metrics + training accuracy + prediction time for a fitted pipeline."""
    y_pred, pred_time = timed(pipe.predict, X_test)
    scores = class_scores(pipe, X_test)
    m = classification_metrics(y_test, y_pred, scores)
    m["train_accuracy"] = float(np.mean(pipe.predict(X_tr_eval) == y_tr_eval))
    m["predict_time_s"] = pred_time
    return m, y_pred, scores

# ------------------------------------------------------------------ main experiment


def run_classical_experiments(dataset, models=None, stages=("baseline_raw", "baseline_pca", "tuned_pca")):
    """Run all stages for one dataset; results go to results/raw/<dataset>_classical.jsonl,
    test predictions to results/predictions/, tuned pipelines to models/<dataset>/."""
    raw_dir = os.path.join(RESULTS_DIR, "raw")
    pred_dir = os.path.join(RESULTS_DIR, "predictions", dataset)
    mdl_dir = os.path.join(MODEL_DIR, dataset)
    for d in (raw_dir, pred_dir, mdl_dir):
        os.makedirs(d, exist_ok=True)
    log = ResultLog(os.path.join(raw_dir, f"{dataset}_classical.jsonl"))

    Xtr, ytr, Xte, yte = load_image_dataset(dataset)
    Xtr, Xte = flatten_and_scale(Xtr), flatten_and_scale(Xte)
    X_eval, y_eval = stratified_subset(Xtr, ytr, TRAIN_EVAL_SUBSET, seed=SEED + 1)  # train-accuracy subset
    X_tune, y_tune = stratified_subset(Xtr, ytr, TUNE_SUBSET, seed=SEED)            # tuning subset
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    names = models or list(baseline_models())
    for stage in stages:
        for name in names:
            if log.done(stage, name):
                print(f"[{dataset}] {stage:13s} {name}: already done")
                continue
            base = baseline_models()[name]
            row = {"dataset": dataset, "stage": stage, "model": name}
            if stage in ("baseline_raw", "baseline_pca"):
                pipe = make_pipeline(base, use_pca=(stage == "baseline_pca"))
                if stage == "baseline_pca":   # baseline CV on the tuning subset (same folds as the search)
                    cv_scores = cross_val_score(clone(pipe), X_tune, y_tune, cv=cv,
                                                scoring="accuracy", n_jobs=N_JOBS)
                    row.update(cv_scores=cv_scores.tolist(), cv_mean=float(cv_scores.mean()),
                               cv_std=float(cv_scores.std(ddof=1)))
                use_all_cores(pipe)
                _, fit_time = timed(pipe.fit, Xtr, ytr)
                row["params"] = {}
            else:  # tuned_pca
                search = RandomizedSearchCV(make_pipeline(base, True), SEARCH_SPACES[name],
                                            n_iter=SEARCH_ITER, cv=cv, scoring="accuracy",
                                            n_jobs=N_JOBS, random_state=SEED, refit=False)
                _, search_time = timed(search.fit, X_tune, y_tune)
                b = search.best_index_
                cv_scores = [search.cv_results_[f"split{k}_test_score"][b] for k in range(CV_FOLDS)]
                row.update(cv_scores=cv_scores, cv_mean=float(np.mean(cv_scores)),
                           cv_std=float(np.std(cv_scores, ddof=1)), search_time_s=search_time,
                           params=_jsonable(search.best_params_))
                pipe = use_all_cores(make_pipeline(clone(base), True).set_params(**search.best_params_))
                _, fit_time = timed(pipe.fit, Xtr, ytr)
                joblib.dump(pipe, os.path.join(mdl_dir, f"{slug(name)}.joblib"), compress=3)
            m, y_pred, scores = evaluate_fitted(pipe, X_eval, y_eval, Xte, yte)
            row.update(m)
            row["fit_time_s"] = fit_time
            row["train_size"] = int(len(ytr))
            np.save(os.path.join(pred_dir, f"{stage}__{slug(name)}.npy"), y_pred.astype(np.int8))
            log.add(row)
            print(f"[{dataset}] {stage:13s} {name:20s} test_acc={m['accuracy']:.4f} "
                  f"train_acc={m['train_accuracy']:.4f} fit={fit_time:.0f}s", flush=True)
    return log.rows
