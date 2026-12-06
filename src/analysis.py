"""
Result aggregation, statistical comparison, learning curves and explainability.
Everything here reads the saved experiment logs / predictions / models; no metric is typed by hand.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedKFold, learning_curve

from .config import (CV_FOLDS, FASHION_CLASSES, FIG_DIR, MNIST_CLASSES, MODEL_DIR,
                     RESULTS_DIR, SEED)
from .evaluation import bootstrap_ci, corrected_paired_ttest, mcnemar_test, regression_metrics

RAW = os.path.join(RESULTS_DIR, "raw")
PRED = os.path.join(RESULTS_DIR, "predictions")
CLASSES = {"mnist": MNIST_CLASSES, "fashion_mnist": FASHION_CLASSES}
PRETTY = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
STAGE_ORDER = ["baseline_raw", "baseline_pca", "tuned_pca", "deep"]


def slug(n):
    return n.lower().replace(" ", "_")


def _read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name), dpi=110, bbox_inches="tight")
    plt.close(fig)

# ====================================================================== tables


def pred_path(ds, stage, model):
    if stage == "deep":
        return os.path.join(PRED, ds, f"deep__{model.lower()}.npy")
    return os.path.join(PRED, ds, f"{stage}__{slug(model)}.npy")


def classification_table():
    from .preprocessing import load_image_dataset
    rows = []
    for ds in ("mnist", "fashion_mnist"):
        yte = load_image_dataset(ds)[3]
        for r in _read_jsonl(os.path.join(RAW, f"{ds}_classical.jsonl")) + \
                _read_jsonl(os.path.join(RAW, f"{ds}_deep.jsonl")):
            p = pred_path(ds, r["stage"], r["model"])
            if os.path.exists(p):
                lo, hi = bootstrap_ci(yte, np.load(p))
                r["test_acc_ci95_low"], r["test_acc_ci95_high"] = lo, hi
            rows.append(r)
    df = pd.DataFrame(rows)
    df["generalization_gap"] = df["train_accuracy"] - df["accuracy"]
    cols = ["dataset", "stage", "model", "train_size", "train_accuracy", "accuracy", "test_acc_ci95_low",
            "test_acc_ci95_high", "generalization_gap", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc_ovr_macro", "cv_mean", "cv_std",
            "fit_time_s", "predict_time_s", "search_time_s", "epochs_run", "params"]
    df = df[[c for c in cols if c in df.columns]].rename(columns={"accuracy": "test_accuracy"})
    df["stage"] = pd.Categorical(df["stage"], STAGE_ORDER, ordered=True)
    df = df.sort_values(["dataset", "stage", "model"]).reset_index(drop=True)
    df["params"] = df["params"].apply(json.dumps)
    df.to_csv(os.path.join(RESULTS_DIR, "classification_results.csv"), index=False)
    return df


def regression_table():
    rows = _read_jsonl(os.path.join(RAW, "superconductivity_regression.jsonl"))
    df = pd.DataFrame(rows)
    yte = np.load(os.path.join(PRED, "superconductivity", "y_test.npy"))
    lo, hi = [], []
    for _, r in df.iterrows():
        p = os.path.join(PRED, "superconductivity", f"{r['stage']}__{slug(r['model'])}.npy")
        if os.path.exists(p):
            pred = np.load(p)
            ci = bootstrap_ci(yte, pred, metric=lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))))
        else:
            ci = (np.nan, np.nan)
        lo.append(ci[0]); hi.append(ci[1])
    df["test_RMSE_ci95_low"], df["test_RMSE_ci95_high"] = lo, hi
    df["params"] = df["params"].apply(json.dumps)
    order = ["baseline", "tuned", "features_corr", "features_pca", "leakage_random_kfold"]
    df["stage"] = pd.Categorical(df["stage"], order, ordered=True)
    df = df.sort_values(["stage", "model"]).reset_index(drop=True)
    df.to_csv(os.path.join(RESULTS_DIR, "regression_results.csv"), index=False)
    return df


def cv_table(cdf, rdf):
    long = []
    for _, r in cdf.iterrows():
        rr = _row_lookup(r)
        if rr and "cv_scores" in rr:
            for k, s in enumerate(rr["cv_scores"]):
                long.append({"dataset": r["dataset"], "stage": r["stage"], "model": r["model"],
                             "fold": k + 1, "metric": "accuracy", "score": s})
    for r in _read_jsonl(os.path.join(RAW, "superconductivity_regression.jsonl")):
        for metric in ("rmse", "r2"):
            for k, s in enumerate(r.get(f"cv_{metric}_scores", [])):
                long.append({"dataset": "superconductivity", "stage": r["stage"], "model": r["model"],
                             "fold": k + 1, "metric": metric.upper(), "score": s})
    out = pd.DataFrame(long)
    out.to_csv(os.path.join(RESULTS_DIR, "cross_validation_results.csv"), index=False)
    return out


_CACHE = {}


def _row_lookup(r):
    key = r["dataset"]
    if key not in _CACHE:
        _CACHE[key] = _read_jsonl(os.path.join(RAW, f"{key}_classical.jsonl")) + \
            _read_jsonl(os.path.join(RAW, f"{key}_deep.jsonl"))
    for x in _CACHE[key]:
        if x["stage"] == r["stage"] and x["model"] == r["model"]:
            return x
    return None

# ====================================================================== statistics


def statistical_tests(cdf):
    from .preprocessing import load_image_dataset
    out = []
    for ds in ("mnist", "fashion_mnist"):
        yte = load_image_dataset(ds)[3]
        sub = cdf[cdf.dataset == ds]
        # (a) tuned vs baseline (same PCA representation): corrected paired t-test on CV folds
        for m in sub.model.unique():
            a, b = _row_lookup({"dataset": ds, "stage": "tuned_pca", "model": m}), \
                _row_lookup({"dataset": ds, "stage": "baseline_pca", "model": m})
            if a and b and "cv_scores" in a and "cv_scores" in b:
                t, p = corrected_paired_ttest(a["cv_scores"], b["cv_scores"], n_train=8000, n_test=2000)
                out.append({"dataset": ds, "test": "corrected paired t-test (CV folds)",
                            "comparison": f"{m}: tuned_pca vs baseline_pca",
                            "statistic": t, "p_value": p,
                            "mean_difference": float(np.mean(a["cv_scores"]) - np.mean(b["cv_scores"]))})
        # (b) McNemar tests on the test set
        best_classical = sub[sub.stage == "tuned_pca"].sort_values("cv_mean", ascending=False).iloc[0]["model"]
        pairs = [(("deep", "CNN"), ("tuned_pca", best_classical)), (("deep", "CNN"), ("deep", "ANN")),
                 (("deep", "ANN"), ("tuned_pca", best_classical)),
                 (("baseline_raw", best_classical), ("baseline_pca", best_classical)),
                 (("tuned_pca", "Random Forest"), ("tuned_pca", "Decision Tree")),
                 (("tuned_pca", "Logistic Regression"), ("tuned_pca", "SVM"))]
        for (s1, m1), (s2, m2) in pairs:
            p1, p2 = pred_path(ds, s1, m1), pred_path(ds, s2, m2)
            if os.path.exists(p1) and os.path.exists(p2):
                b, c, chi2, p = mcnemar_test(yte, np.load(p1), np.load(p2))
                out.append({"dataset": ds, "test": "McNemar (test set)",
                            "comparison": f"{m1} [{s1}] vs {m2} [{s2}]", "statistic": chi2, "p_value": p,
                            "mean_difference": (b - c) / len(yte),   # = acc(A) - acc(B)
                            "b_A_right_B_wrong": b, "c_A_wrong_B_right": c})
    # regression: tuned models vs best tuned, corrected t-test on GroupKFold RMSE
    reg = [r for r in _read_jsonl(os.path.join(RAW, "superconductivity_regression.jsonl")) if r["stage"] == "tuned"]
    if reg:
        best = min(reg, key=lambda r: r["cv_rmse_mean"])
        for r in reg:
            if r["model"] == best["model"]:
                continue
            t, p = corrected_paired_ttest(r["cv_rmse_scores"], best["cv_rmse_scores"], n_train=13600, n_test=3400)
            out.append({"dataset": "superconductivity", "test": "corrected paired t-test (GroupKFold RMSE)",
                        "comparison": f"{r['model']} vs {best['model']} (best)", "statistic": t, "p_value": p,
                        "mean_difference": r["cv_rmse_mean"] - best["cv_rmse_mean"]})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS_DIR, "statistical_tests.csv"), index=False)
    return df

# ====================================================================== comparison figures


def classification_figures(cdf):
    for ds in ("mnist", "fashion_mnist"):
        sub = cdf[cdf.dataset == ds].copy()
        sub["label"] = sub["stage"].astype(str)
        # 1. accuracy by model and stage with bootstrap CI
        fig, ax = plt.subplots(figsize=(13, 5))
        models = list(sub[sub.stage == "tuned_pca"].sort_values("test_accuracy").model) + ["ANN", "CNN"]
        stages = ["baseline_raw", "baseline_pca", "tuned_pca", "deep"]
        w = 0.25
        for i, st in enumerate(stages[:3]):
            s = sub[sub.stage == st].set_index("model").reindex(models)
            x = np.arange(len(models)) + (i - 1) * w
            err = np.vstack([s.test_accuracy - s.test_acc_ci95_low, s.test_acc_ci95_high - s.test_accuracy])
            ax.bar(x, s.test_accuracy, w, label=st, yerr=err, capsize=2)
        s = sub[sub.stage == "deep"].set_index("model").reindex(models)
        ax.bar(np.arange(len(models)), s.test_accuracy, 0.5, color="black", alpha=0.8, label="deep learning",
               yerr=np.vstack([s.test_accuracy - s.test_acc_ci95_low, s.test_acc_ci95_high - s.test_accuracy]),
               capsize=2)
        lo = np.nanmin(sub.test_accuracy) - 0.03
        ax.set_ylim(max(0, lo), 1.0)
        ax.set_xticks(np.arange(len(models)), models, rotation=30, ha="right")
        ax.set_ylabel("test accuracy (95% bootstrap CI)")
        ax.set_title(f"{PRETTY[ds]}: test accuracy by model and experimental stage")
        ax.legend(ncol=4, fontsize=9)
        save(fig, f"cmp_{ds}_accuracy_by_stage.png")
        # 2. train vs test (best configuration per model)
        best = pd.concat([sub[sub.stage == "tuned_pca"], sub[sub.stage == "deep"]])
        fig, ax = plt.subplots(figsize=(11, 4.5))
        best = best.sort_values("test_accuracy")
        x = np.arange(len(best))
        ax.bar(x - 0.2, best.train_accuracy, 0.4, label="train accuracy (10k subset)")
        ax.bar(x + 0.2, best.test_accuracy, 0.4, label="test accuracy")
        ax.set_xticks(x, best.model, rotation=30, ha="right"); ax.set_ylim(max(0, best.test_accuracy.min() - 0.05), 1.005)
        ax.set_title(f"{PRETTY[ds]}: training vs test accuracy (tuned / deep models)"); ax.legend()
        save(fig, f"cmp_{ds}_train_vs_test.png")
        # 3. accuracy vs cost
        fig, ax = plt.subplots(figsize=(9, 6))
        for st, mk in zip(stages, "osD^"):
            s = sub[sub.stage == st]
            ax.scatter(s.fit_time_s, s.test_accuracy, marker=mk, s=60, label=st)
            for _, r in s.iterrows():
                ax.annotate(r.model, (r.fit_time_s, r.test_accuracy), fontsize=7, xytext=(3, 3),
                            textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("training time on 60k images (s, log scale, 2 CPU cores)")
        ax.set_ylabel("test accuracy"); ax.legend(); ax.set_title(f"{PRETTY[ds]}: accuracy vs computational cost")
        save(fig, f"cmp_{ds}_accuracy_vs_time.png")
        # 4. CV baseline vs tuned
        cvs = sub[sub.stage.isin(["baseline_pca", "tuned_pca"])].dropna(subset=["cv_mean"])
        fig, ax = plt.subplots(figsize=(11, 4.5))
        piv = cvs.pivot(index="model", columns="stage", values="cv_mean").sort_values("tuned_pca")
        err = cvs.pivot(index="model", columns="stage", values="cv_std").reindex(piv.index)
        piv[["baseline_pca", "tuned_pca"]].plot.bar(yerr=err[["baseline_pca", "tuned_pca"]], ax=ax, capsize=2, rot=30)
        ax.set_ylim(max(0, piv.values.min() - 0.05), 1); ax.set_ylabel("5-fold CV accuracy (mean ± sd)")
        ax.set_title(f"{PRETTY[ds]}: cross-validated accuracy before and after tuning (10k tuning subset)")
        save(fig, f"cmp_{ds}_cv_before_after_tuning.png")
    # 5. MNIST vs Fashion-MNIST
    both = cdf[cdf.stage.isin(["tuned_pca", "deep"])].pivot(index="model", columns="dataset", values="test_accuracy")
    both = both.sort_values("fashion_mnist")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    both.plot.bar(ax=ax, rot=30); ax.set_ylim(0.75, 1.0); ax.set_ylabel("test accuracy")
    ax.set_title("MNIST vs Fashion-MNIST (tuned classical models and deep models)")
    save(fig, "cmp_mnist_vs_fashion.png")
    return both


def confusion_figures(cdf):
    from .preprocessing import load_image_dataset
    pairs = []
    for ds in ("mnist", "fashion_mnist"):
        yte = load_image_dataset(ds)[3]
        sub = cdf[(cdf.dataset == ds) & (cdf.stage == "tuned_pca")]
        best = sub.sort_values("cv_mean", ascending=False).iloc[0]["model"]
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
        for ax, (st, m) in zip(axes, [("tuned_pca", best), ("deep", "CNN")]):
            p = pred_path(ds, st, m)
            if not os.path.exists(p):
                continue
            cm = confusion_matrix(yte, np.load(p))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                        xticklabels=CLASSES[ds], yticklabels=CLASSES[ds], annot_kws={"size": 7})
            ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{m} ({st})")
            ax.tick_params(axis="x", rotation=45)
            off = cm.copy(); np.fill_diagonal(off, 0)
            for _ in range(5):
                i, j = np.unravel_index(off.argmax(), off.shape)
                pairs.append({"dataset": ds, "model": m, "true": CLASSES[ds][i], "predicted": CLASSES[ds][j],
                              "count": int(off[i, j])})
                off[i, j] = 0
        fig.suptitle(f"{PRETTY[ds]}: confusion matrices on the official test set")
        save(fig, f"cm_{ds}.png")
    df = pd.DataFrame(pairs)
    df.to_csv(os.path.join(RESULTS_DIR, "most_confused_pairs.csv"), index=False)
    return df


def deep_history_figures():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, ds in enumerate(("mnist", "fashion_mnist")):
        for j, kind in enumerate(("ann", "cnn")):
            p = os.path.join(RAW, f"{ds}_{kind}_history.json")
            if not os.path.exists(p):
                continue
            h = json.load(open(p))
            ax = axes[i, j]
            ax.plot(h["accuracy"], label="train"); ax.plot(h["val_accuracy"], label="validation")
            best = int(np.argmin(h["val_loss"]))
            ax.axvline(best, ls=":", c="gray", label=f"best epoch ({best + 1})")
            ax.set_title(f"{PRETTY[ds]} - {kind.upper()}"); ax.set_xlabel("epoch"); ax.set_ylabel("accuracy")
            ax.legend()
    fig.suptitle("Deep-learning training curves (early stopping on validation loss)")
    fig.tight_layout()
    save(fig, "dl_training_curves.png")


def learning_curves_images():
    """Learning curves of tuned pipelines on the 10k tuning subset (5-fold stratified CV)."""
    from .config import TUNE_SUBSET
    from .preprocessing import flatten_and_scale, load_image_dataset, stratified_subset
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, ds in enumerate(("mnist", "fashion_mnist")):
        Xtr, ytr, _, _ = load_image_dataset(ds)
        X, y = stratified_subset(flatten_and_scale(Xtr), ytr, TUNE_SUBSET)
        for j, m in enumerate(("Logistic Regression", "Decision Tree", "Random Forest", "SVM")):
            pipe = clone(joblib.load(os.path.join(MODEL_DIR, ds, f"{slug(m)}.joblib")))
            if "n_jobs" in pipe.named_steps["clf"].get_params():
                pipe.named_steps["clf"].set_params(n_jobs=1)
            sizes, tr, va = learning_curve(pipe, X, y, cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED),
                                           train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=-1,
                                           shuffle=True, random_state=SEED)
            ax = axes[i, j]
            for sc, lab in ((tr, "training"), (va, "validation")):
                ax.plot(sizes, sc.mean(1), marker="o", label=lab)
                ax.fill_between(sizes, sc.mean(1) - sc.std(1), sc.mean(1) + sc.std(1), alpha=0.2)
            ax.set_title(f"{PRETTY[ds]} - {m}", fontsize=10); ax.set_xlabel("training examples")
            ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
            for s, a, b in zip(sizes, tr.mean(1), va.mean(1)):
                rows.append({"dataset": ds, "model": m, "train_size": int(s), "train_acc": a, "val_acc": b})
    fig.suptitle("Learning curves (tuned PCA pipelines, 5-fold CV on the 10k tuning subset)")
    fig.tight_layout()
    save(fig, "learning_curves_images.png")
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "learning_curves_images.csv"), index=False)

# ====================================================================== regression figures


def regression_figures(rdf):
    from .regression import load_regression_data
    tuned = rdf[rdf.stage == "tuned"].sort_values("test_RMSE")
    base = rdf[rdf.stage == "baseline"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(tuned))
    b = base.reindex(tuned.model)
    axes[0].bar(x - 0.2, b.test_RMSE, 0.4, label="baseline")
    axes[0].bar(x + 0.2, tuned.test_RMSE, 0.4, label="tuned",
                yerr=np.vstack([tuned.test_RMSE - tuned.test_RMSE_ci95_low, tuned.test_RMSE_ci95_high - tuned.test_RMSE]),
                capsize=2)
    axes[0].set_xticks(x, tuned.model, rotation=35, ha="right"); axes[0].set_ylabel("test RMSE (K)")
    axes[0].set_title("Test RMSE, baseline vs tuned (95% bootstrap CI)"); axes[0].legend()
    axes[1].bar(x - 0.2, tuned.train_R2, 0.4, label="train R²")
    axes[1].bar(x + 0.2, tuned.test_R2, 0.4, label="test R²")
    axes[1].errorbar(x + 0.2, tuned.cv_r2_mean, yerr=tuned.cv_r2_std, fmt="k.", label="GroupKFold CV R² (mean ± sd)")
    axes[1].set_xticks(x, tuned.model, rotation=35, ha="right"); axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Train / CV / test R² of tuned models"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "reg_model_comparison.png")
    # feature selection & PCA
    fs = rdf[rdf.stage.isin(["baseline", "features_corr", "features_pca"]) &
             rdf.model.isin(["Linear Regression", "Ridge", "KNN", "Random Forest", "XGBoost"])]
    piv = fs.pivot(index="model", columns="stage", values="cv_rmse_mean")[["baseline", "features_corr", "features_pca"]]
    err = fs.pivot(index="model", columns="stage", values="cv_rmse_std")[["baseline", "features_corr", "features_pca"]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    piv.rename(columns={"baseline": "all 81 features", "features_corr": "correlation filter",
                        "features_pca": "PCA (95% variance)"}).plot.bar(yerr=err.values.T, ax=ax, capsize=2, rot=20)
    ax.set_ylabel("GroupKFold CV RMSE (K)"); ax.set_title("Full feature set vs feature selection vs PCA")
    save(fig, "reg_feature_selection.png")
    # leakage study
    lk = rdf[rdf.stage == "leakage_random_kfold"].set_index("model")
    bs = base.reindex(lk.index)
    fig, ax = plt.subplots(figsize=(8, 4))
    xx = np.arange(len(lk))
    ax.bar(xx - 0.2, lk.cv_rmse_mean, 0.4, yerr=lk.cv_rmse_std, label="random KFold (ignores formulas)", capsize=3)
    ax.bar(xx + 0.2, bs.cv_rmse_mean, 0.4, yerr=bs.cv_rmse_std, label="GroupKFold (by formula)", capsize=3)
    ax.set_xticks(xx, lk.index); ax.set_ylabel("CV RMSE (K)"); ax.legend()
    ax.set_title("Optimism of random CV when the same formula repeats")
    save(fig, "reg_leakage_study.png")
    # residual analysis for the best model, SELECTED BY CV (never by the test score)
    best = tuned.sort_values("cv_rmse_mean").iloc[0]["model"]
    d = load_regression_data()
    yte = d["y"][d["test_idx"]]
    pred = np.load(os.path.join(PRED, "superconductivity", f"tuned__{slug(best)}.npy"))
    res = yte - pred
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].scatter(yte, pred, s=4, alpha=0.4); m = max(yte.max(), pred.max())
    axes[0].plot([0, m], [0, m], "r--"); axes[0].set_xlabel("actual Tc (K)"); axes[0].set_ylabel("predicted Tc (K)")
    axes[0].set_title(f"Actual vs predicted ({best}, test set)")
    axes[1].scatter(pred, res, s=4, alpha=0.4); axes[1].axhline(0, c="r", ls="--")
    axes[1].set_xlabel("predicted Tc (K)"); axes[1].set_ylabel("residual (K)"); axes[1].set_title("Residuals vs fitted")
    sns.histplot(res, bins=60, ax=axes[2], kde=True); axes[2].set_title("Residual distribution")
    fig.tight_layout()
    save(fig, "reg_residuals_best.png")
    # error by Tc range and by material family
    mats = d["materials"][d["test_idx"]]
    fam = np.where([("Cu" in s and "O" in s) for s in mats], "cuprate (Cu+O)",
                   np.where([("Fe" in s and ("As" in s or "Se" in s)) for s in mats], "iron-based (Fe+As/Se)", "other"))
    bins = pd.cut(yte, [0, 10, 30, 77, 200], labels=["<10 K", "10-30 K", "30-77 K", ">77 K"], include_lowest=True)
    err_df = pd.DataFrame({"abs_error": np.abs(res), "Tc range": bins, "family": fam, "err": res})
    by_range = err_df.groupby("Tc range", observed=True).agg(n=("abs_error", "size"), MAE=("abs_error", "mean"),
                                                             bias=("err", "mean"))
    by_fam = err_df.groupby("family").agg(n=("abs_error", "size"), MAE=("abs_error", "mean"), bias=("err", "mean"))
    by_range.to_csv(os.path.join(RESULTS_DIR, "regression_error_by_tc_range.csv"))
    by_fam.to_csv(os.path.join(RESULTS_DIR, "regression_error_by_family.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.boxplot(err_df, x="Tc range", y="abs_error", ax=axes[0], fliersize=1)
    sns.boxplot(err_df, x="family", y="abs_error", ax=axes[1], fliersize=1)
    axes[0].set_ylabel("|error| (K)"); axes[1].set_ylabel("|error| (K)")
    fig.suptitle(f"Absolute test error of {best} by Tc range and by material family")
    fig.tight_layout()
    save(fig, "reg_error_by_group.png")
    pd.DataFrame({"material": mats, "actual_Tc": yte, "predicted_Tc": pred, "residual": res,
                  "family": fam}).to_csv(os.path.join(RESULTS_DIR, "superconductivity_test_predictions.csv"), index=False)
    return best, by_range, by_fam


def learning_curves_regression():
    from .regression import load_regression_data
    d = load_regression_data()
    X, y, g = d["X"].values, d["y"], d["groups"]
    tr = d["train_idx"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    rows = []
    for ax, m in zip(axes, ("Ridge", "Random Forest", "XGBoost")):
        pipe = clone(joblib.load(os.path.join(MODEL_DIR, "superconductivity", f"{slug(m)}.joblib")))
        sizes, a, b = learning_curve(pipe, X[tr], y[tr], groups=g[tr], cv=GroupKFold(CV_FOLDS),
                                     train_sizes=np.linspace(0.1, 1, 5), scoring="neg_root_mean_squared_error",
                                     n_jobs=1, shuffle=True, random_state=SEED)   # rows of train.csv are ordered
        for sc, lab in ((-a, "training"), (-b, "validation")):
            ax.plot(sizes, sc.mean(1), marker="o", label=lab)
            ax.fill_between(sizes, sc.mean(1) - sc.std(1), sc.mean(1) + sc.std(1), alpha=0.2)
        ax.set_title(m); ax.set_xlabel("training rows"); ax.set_ylabel("RMSE (K)"); ax.legend()
        for s, p, q in zip(sizes, -a.mean(1), -b.mean(1)):
            rows.append({"model": m, "train_size": int(s), "train_rmse": p, "val_rmse": q})
    fig.suptitle("Learning curves, Superconductivity (GroupKFold, tuned hyper-parameters)")
    fig.tight_layout()
    save(fig, "learning_curves_regression.png")
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "learning_curves_regression.csv"), index=False)
