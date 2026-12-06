"""
Regression models for the UCI Superconductivity data (target: critical temperature Tc, Kelvin).

Protocol
--------
* Exact duplicate rows (same 81 features AND same Tc) are removed first (row-level
  operation, learns nothing from the data -> no leakage).
* Group-aware hold-out: 20% of the distinct chemical FORMULAS form the test set
  (GroupShuffleSplit). A formula never appears in both train and test.
* Model selection uses 5-fold GroupKFold on the training part only.
* Every scaler / feature selector / PCA lives inside a Pipeline.
"""
import json
import os

import joblib
import numpy as np
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (BaggingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .config import CV_FOLDS, MODEL_DIR, N_JOBS, REG_SEARCH_ITER, RESULTS_DIR, SEED
from .evaluation import regression_metrics, timed
from .preprocessing import CorrelationFilter, load_superconductivity, superconductivity_split

SCALED = {"Linear Regression", "Ridge", "Lasso", "Elastic Net", "KNN", "SVR"}


def baseline_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1.0, max_iter=20000),
        "Elastic Net": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=20000),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1),
        "SVR": SVR(kernel="rbf"),
        "XGBoost": XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=1),
        "Bagging": BaggingRegressor(DecisionTreeRegressor(), random_state=SEED, n_jobs=1),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=SEED),
    }


SEARCH_SPACES = {
    "Linear Regression": {"select__threshold": [0.90, 0.95, 0.99, 1.0]},
    "Ridge": {"model__alpha": loguniform(1e-3, 1e3)},
    "Lasso": {"model__alpha": loguniform(1e-3, 10)},
    "Elastic Net": {"model__alpha": loguniform(1e-3, 10), "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
    "KNN": {"model__n_neighbors": [2, 3, 5, 7, 10, 15], "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]},
    "Decision Tree": {"model__max_depth": [8, 12, 16, 20, None], "model__min_samples_leaf": [1, 2, 5, 10, 20]},
    "Random Forest": {"model__n_estimators": [200, 300], "model__max_features": [0.33, 0.5, 1.0],
                      "model__min_samples_leaf": [1, 2, 4], "model__max_depth": [None, 25]},
    "SVR": {"model__C": loguniform(1, 300), "model__epsilon": [0.5, 1, 2, 5],
            "model__gamma": ["scale", 0.005, 0.01, 0.03]},
    "XGBoost": {"model__n_estimators": [300, 500, 800], "model__max_depth": [4, 6, 8],
                "model__learning_rate": [0.02, 0.05, 0.1], "model__subsample": [0.7, 0.9, 1.0],
                "model__colsample_bytree": [0.5, 0.7, 1.0], "model__min_child_weight": [1, 3, 5],
                "model__reg_lambda": [0.1, 1, 10]},
    "Bagging": {"model__n_estimators": [30, 60, 100], "model__max_samples": [0.5, 0.8, 1.0],
                "model__max_features": [0.5, 0.8, 1.0]},
    "Gradient Boosting": {"model__max_iter": [300, 600, 1000], "model__learning_rate": [0.03, 0.05, 0.1],
                          "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [5, 20, 50],
                          "model__l2_regularization": [0.0, 0.1, 1.0]},
}


def make_pipeline(name, model, selector="none"):
    """selector: 'none' (all 81 features), 'corr' (correlation filter) or 'pca' (95% variance)."""
    steps = []
    if selector == "corr" or name == "Linear Regression":
        # OLS always gets the correlation filter: it is unstable under near-perfect collinearity
        steps.append(("select", CorrelationFilter(threshold=0.95)))
    if name in SCALED or selector == "pca":
        steps.append(("scale", StandardScaler()))
    if selector == "pca":
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def load_regression_data():
    """Return dict with deduplicated data and the group-aware split."""
    X, y, groups, materials, feats = load_superconductivity()
    full = X.copy()
    full["critical_temp"] = y
    keep = ~full.duplicated().values
    X, y, groups, materials = X[keep].reset_index(drop=True), y[keep], groups[keep], materials[keep]
    tr, te = superconductivity_split(X, y, groups)
    return dict(X=X, y=y, groups=groups, materials=materials, features=feats,
                train_idx=tr, test_idx=te, n_duplicates_removed=int((~keep).sum()))


def _cv(pipe, X, y, groups, cv):
    res = cross_validate(clone(pipe), X, y, groups=groups, cv=cv, n_jobs=N_JOBS,
                         scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"})
    rmse, r2 = -res["test_rmse"], res["test_r2"]
    return {"cv_rmse_scores": rmse.tolist(), "cv_rmse_mean": float(rmse.mean()),
            "cv_rmse_std": float(rmse.std(ddof=1)), "cv_r2_scores": r2.tolist(),
            "cv_r2_mean": float(r2.mean()), "cv_r2_std": float(r2.std(ddof=1))}


def _set_cores(pipe):
    m = pipe.named_steps["model"]
    if "n_jobs" in m.get_params():
        m.set_params(n_jobs=N_JOBS)
    return pipe


def fit_and_score(pipe, Xtr, ytr, Xte, yte):
    _, fit_time = timed(pipe.fit, Xtr, ytr)
    pred, pred_time = timed(pipe.predict, Xte)
    row = {f"test_{k}": v for k, v in regression_metrics(yte, pred).items()}
    row.update({f"train_{k}": v for k, v in regression_metrics(ytr, pipe.predict(Xtr)).items()})
    row.update(fit_time_s=fit_time, predict_time_s=pred_time)
    return row, pred


def run_regression_experiments():
    out_dir = os.path.join(RESULTS_DIR, "raw")
    mdl_dir = os.path.join(MODEL_DIR, "superconductivity")
    pred_dir = os.path.join(RESULTS_DIR, "predictions", "superconductivity")
    for d in (out_dir, mdl_dir, pred_dir):
        os.makedirs(d, exist_ok=True)
    log_path = os.path.join(out_dir, "superconductivity_regression.jsonl")
    rows = [json.loads(l) for l in open(log_path)] if os.path.exists(log_path) else []
    done = {(r["stage"], r["model"]) for r in rows}

    def add(row):
        rows.append(row)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    d = load_regression_data()
    X, y, g = d["X"].values, d["y"], d["groups"]
    tr, te = d["train_idx"], d["test_idx"]
    Xtr, ytr, gtr, Xte, yte = X[tr], y[tr], g[tr], X[te], y[te]
    np.save(os.path.join(pred_dir, "y_test.npy"), yte)
    gkf = GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    print(f"train rows={len(tr)}, test rows={len(te)}, duplicates removed={d['n_duplicates_removed']}")

    # ---- Stage 1/2: baseline and tuned models (all 81 features)
    for stage in ("baseline", "tuned"):
        for name, base in baseline_models().items():
            if (stage, name) in done:
                continue
            row = {"dataset": "superconductivity", "stage": stage, "model": name}
            if stage == "baseline":
                pipe = make_pipeline(name, base)
                row["params"] = {}
            else:
                search = RandomizedSearchCV(make_pipeline(name, base), SEARCH_SPACES[name],
                                            n_iter=REG_SEARCH_ITER, cv=gkf,
                                            scoring="neg_root_mean_squared_error",
                                            n_jobs=N_JOBS, random_state=SEED, refit=False)
                _, row["search_time_s"] = timed(search.fit, Xtr, ytr, groups=gtr)
                row["params"] = {k: (v if isinstance(v, (int, float, str, type(None))) else repr(v))
                                 for k, v in search.best_params_.items()}
                pipe = make_pipeline(name, clone(base)).set_params(**search.best_params_)
            row.update(_cv(pipe, Xtr, ytr, gtr, gkf))
            res, pred = fit_and_score(_set_cores(pipe), Xtr, ytr, Xte, yte)
            row.update(res)
            np.save(os.path.join(pred_dir, f"{stage}__{name.lower().replace(' ', '_')}.npy"), pred)
            if stage == "tuned":
                joblib.dump(pipe, os.path.join(mdl_dir, f"{name.lower().replace(' ', '_')}.joblib"),
                            compress=3)
            add(row)
            print(f"{stage:9s} {name:18s} test RMSE={res['test_RMSE']:.2f} R2={res['test_R2']:.4f} "
                  f"CV RMSE={row['cv_rmse_mean']:.2f}±{row['cv_rmse_std']:.2f}", flush=True)

    # ---- Stage 3: feature selection / PCA experiments (baseline hyper-parameters)
    for selector in ("corr", "pca"):
        for name in ("Linear Regression", "Ridge", "KNN", "Random Forest", "XGBoost"):
            stage = f"features_{selector}"
            if (stage, name) in done:
                continue
            pipe = make_pipeline(name, baseline_models()[name], selector=selector)
            row = {"dataset": "superconductivity", "stage": stage, "model": name, "params": {}}
            row.update(_cv(pipe, Xtr, ytr, gtr, gkf))
            res, _ = fit_and_score(_set_cores(pipe), Xtr, ytr, Xte, yte)
            row.update(res)
            p = pipe
            row["n_features_used"] = int(p.named_steps["pca"].n_components_ if selector == "pca"
                                         else len(p.named_steps["select"].keep_))
            add(row)
            print(f"{stage:13s} {name:18s} k={row['n_features_used']} test RMSE={res['test_RMSE']:.2f}",
                  flush=True)

    # ---- Stage 4: does ignoring the groups inflate the CV score? (leakage study)
    for name in ("Random Forest", "XGBoost", "KNN"):
        stage = "leakage_random_kfold"
        if (stage, name) in done:
            continue
        pipe = make_pipeline(name, baseline_models()[name])
        row = {"dataset": "superconductivity", "stage": stage, "model": name, "params": {}}
        row.update(_cv(pipe, Xtr, ytr, None, KFold(CV_FOLDS, shuffle=True, random_state=SEED)))
        add(row)
        print(f"{stage} {name}: random-KFold CV RMSE={row['cv_rmse_mean']:.2f}", flush=True)
    return rows
