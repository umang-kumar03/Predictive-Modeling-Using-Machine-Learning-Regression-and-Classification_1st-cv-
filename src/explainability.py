"""
Explainable ML: feature importance, permutation importance, SHAP, misclassification analysis
and CNN occlusion-sensitivity maps.

Why no pixel-level SHAP for the image models?  Exact Tree-SHAP applies to tree models, and the
tuned tree models work on PCA components, not pixels. For images we therefore use
(i) impurity importance of a random forest trained on raw pixels, (ii) permutation importance of
PCA components, (iii) occlusion sensitivity for the CNN (model-agnostic, backend-independent),
and SHAP is used where it is exact and interpretable: XGBoost on the 81 physical features.
"""
import os

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from .config import FASHION_CLASSES, FIG_DIR, MNIST_CLASSES, MODEL_DIR, RESULTS_DIR, SEED

CLASSES = {"mnist": MNIST_CLASSES, "fashion_mnist": FASHION_CLASSES}
PRETTY = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name), dpi=110, bbox_inches="tight")
    plt.close(fig)

# ================================================================ images


def pixel_importance(ds):
    """Gini importance of each of the 784 pixels from a 100-tree random forest on raw pixels."""
    from .preprocessing import flatten_and_scale, load_image_dataset
    Xtr, ytr, _, _ = load_image_dataset(ds)
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1).fit(flatten_and_scale(Xtr), ytr)
    imp = rf.feature_importances_.reshape(28, 28)
    np.save(os.path.join(RESULTS_DIR, f"{ds}_pixel_importance.npy"), imp)
    return imp


def pca_permutation_importance(ds, model_name="XGBoost", n=3000, repeats=5):
    """Permutation importance of PCA components for a tuned pipeline:
    importance_k = drop in accuracy when component k is randomly shuffled."""
    from .preprocessing import flatten_and_scale, load_image_dataset, stratified_subset
    _, _, Xte, yte = load_image_dataset(ds)
    X, y = stratified_subset(flatten_and_scale(Xte), yte, n, seed=SEED)
    pipe = joblib.load(os.path.join(MODEL_DIR, ds, f"{model_name.lower().replace(' ', '_')}.joblib"))
    Z = pipe.named_steps["pca"].transform(X)
    r = permutation_importance(pipe.named_steps["clf"], Z, y, n_repeats=repeats, random_state=SEED,
                               scoring="accuracy", n_jobs=1)
    df = pd.DataFrame({"component": [f"PC{i+1}" for i in range(Z.shape[1])],
                       "importance_mean": r.importances_mean, "importance_std": r.importances_std})
    df.to_csv(os.path.join(RESULTS_DIR, f"{ds}_pca_permutation_importance.csv"), index=False)
    return df, pipe.named_steps["pca"]


def image_importance_figure(ds):
    imp = pixel_importance(ds)
    df, pca = pca_permutation_importance(ds)
    top = df.sort_values("importance_mean", ascending=False).head(6)
    fig = plt.figure(figsize=(16, 4.2))
    ax = fig.add_subplot(1, 8, (1, 2))
    im = ax.imshow(imp, cmap="hot"); ax.axis("off"); fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("RF pixel importance (raw pixels)", fontsize=9)
    ax = fig.add_subplot(1, 8, (3, 5))
    d15 = df.head(20)
    ax.bar(d15.component, d15.importance_mean, yerr=d15.importance_std, capsize=2)
    ax.tick_params(axis="x", rotation=90, labelsize=7); ax.set_ylabel("accuracy drop")
    ax.set_title("Permutation importance of PCA components (tuned XGBoost)", fontsize=9)
    for k, (_, r) in enumerate(top.head(3).iterrows()):
        ax2 = fig.add_subplot(1, 8, 6 + k)
        i = int(r.component[2:]) - 1
        ax2.imshow(pca.components_[i].reshape(28, 28), cmap="RdBu_r"); ax2.axis("off")
        ax2.set_title(f"{r.component} (Δacc={r.importance_mean:.3f})", fontsize=8)
    fig.suptitle(f"{PRETTY[ds]}: which inputs matter?")
    fig.tight_layout()
    save(fig, f"xai_{ds}_importance.png")
    return df


def misclassified_grid(ds, n=24):
    from .preprocessing import load_image_dataset
    _, _, Xte, yte = load_image_dataset(ds)
    pred = np.load(os.path.join(RESULTS_DIR, "predictions", ds, "deep__cnn.npy"))
    proba = np.load(os.path.join(RESULTS_DIR, "predictions", ds, "deep__cnn_proba.npy"))
    wrong = np.where(pred != yte)[0]
    conf = proba[wrong, pred[wrong]]
    pick = wrong[np.argsort(-conf)[:n]]          # most confident mistakes
    names = CLASSES[ds]
    fig, axes = plt.subplots(3, n // 3, figsize=(n // 3 * 1.7, 6.3))
    for ax, i in zip(axes.flat, pick):
        ax.imshow(Xte[i], cmap="gray_r"); ax.axis("off")
        ax.set_title(f"true: {names[yte[i]]}\npred: {names[pred[i]]} ({proba[i, pred[i]]:.2f})", fontsize=7)
    fig.suptitle(f"{PRETTY[ds]}: the CNN's most confident mistakes ({len(wrong)} errors out of {len(yte)})")
    fig.tight_layout()
    save(fig, f"xai_{ds}_cnn_misclassified.png")
    # confidence of right vs wrong predictions (reliability)
    maxp = proba.max(1)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(maxp[pred == yte], bins=40, alpha=0.6, density=True, label="correct")
    ax.hist(maxp[pred != yte], bins=40, alpha=0.6, density=True, label="wrong")
    ax.set_xlabel("CNN max softmax probability"); ax.legend(); ax.set_title(f"{PRETTY[ds]}: confidence of CNN predictions")
    save(fig, f"xai_{ds}_cnn_confidence.png")
    return {"n_errors": int(len(wrong)), "median_conf_correct": float(np.median(maxp[pred == yte])),
            "median_conf_wrong": float(np.median(maxp[pred != yte]))}


def occlusion_map(model, img, label, patch=4, stride=2):
    """Slide a black patch over the image; heat = drop in P(true class). Model-agnostic."""
    base = float(model.predict(img[None, ..., None], verbose=0)[0, label])
    batch, coords = [], []
    for r in range(0, 28 - patch + 1, stride):
        for c in range(0, 28 - patch + 1, stride):
            x = img.copy(); x[r:r + patch, c:c + patch] = 0
            batch.append(x); coords.append((r, c))
    p = model.predict(np.array(batch)[..., None], verbose=0)[:, label]
    heat = np.zeros((28, 28)); cnt = np.zeros((28, 28))
    for (r, c), v in zip(coords, p):
        heat[r:r + patch, c:c + patch] += base - v; cnt[r:r + patch, c:c + patch] += 1
    return heat / np.maximum(cnt, 1)


def occlusion_figure(ds, n=6):
    import keras
    from .preprocessing import load_image_dataset
    _, _, Xte, yte = load_image_dataset(ds)
    model = keras.models.load_model(os.path.join(MODEL_DIR, ds, "cnn.keras"))
    rng = np.random.default_rng(SEED)
    idx = [rng.choice(np.where(yte == c)[0]) for c in rng.choice(10, n, replace=False)]
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8))
    for k, i in enumerate(idx):
        img = Xte[i].astype(np.float32) / 255
        heat = occlusion_map(model, img, int(yte[i]))
        axes[0, k].imshow(img, cmap="gray_r"); axes[0, k].axis("off")
        axes[0, k].set_title(CLASSES[ds][yte[i]], fontsize=9)
        axes[1, k].imshow(img, cmap="gray"); axes[1, k].imshow(heat, cmap="jet", alpha=0.55); axes[1, k].axis("off")
    fig.suptitle(f"{PRETTY[ds]}: CNN occlusion sensitivity (red = region the prediction depends on)")
    fig.tight_layout()
    save(fig, f"xai_{ds}_cnn_occlusion.png")

# ================================================================ regression


def regression_explainability():
    import shap
    from .regression import load_regression_data
    d = load_regression_data()
    X, y, feats = d["X"], d["y"], d["features"]
    Xtr, Xte, yte = X.iloc[d["train_idx"]], X.iloc[d["test_idx"]], y[d["test_idx"]]
    out = {}
    # impurity importance (RF) and gain importance (XGB)
    rf = joblib.load(os.path.join(MODEL_DIR, "superconductivity", "random_forest.joblib"))
    xgbp = joblib.load(os.path.join(MODEL_DIR, "superconductivity", "xgboost.joblib"))
    imp = pd.DataFrame({"feature": feats,
                        "rf_impurity": rf.named_steps["model"].feature_importances_,
                        "xgb_gain": xgbp.named_steps["model"].feature_importances_})
    # permutation importance of the tuned XGBoost on the TEST set (RMSE increase)
    pi = permutation_importance(xgbp, Xte.values, yte, n_repeats=5, random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
    imp["perm_rmse_increase"] = pi.importances_mean
    imp["perm_std"] = pi.importances_std
    # SHAP (exact Tree-SHAP) on 2000 test rows
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xte), 2000, replace=False)
    explainer = shap.TreeExplainer(xgbp.named_steps["model"])
    sv = explainer(Xte.iloc[idx])
    imp["mean_abs_shap"] = np.abs(sv.values).mean(0)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(os.path.join(RESULTS_DIR, "superconductivity_feature_importance.csv"), index=False)
    np.save(os.path.join(RESULTS_DIR, "superconductivity_shap_values.npy"), sv.values.astype(np.float32))
    pd.DataFrame({"row": idx}).to_csv(os.path.join(RESULTS_DIR, "superconductivity_shap_rows.csv"), index=False)
    # figures
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, col, title in zip(axes, ["rf_impurity", "perm_rmse_increase", "mean_abs_shap"],
                              ["Random forest impurity importance", "Permutation importance (XGBoost, test set)",
                               "Mean |SHAP| (XGBoost)"]):
        t = imp.sort_values(col, ascending=False).head(15)[::-1]
        ax.barh(t.feature, t[col], xerr=t["perm_std"] if col == "perm_rmse_increase" else None)
        ax.set_title(title, fontsize=10); ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    save(fig, "xai_sc_importances.png")
    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    fig = plt.gcf(); fig.set_size_inches(9, 7); fig.suptitle("SHAP summary: tuned XGBoost (2000 test materials)")
    save(fig, "xai_sc_shap_beeswarm.png")
    top = imp.feature.iloc[0]
    plt.figure()
    shap.plots.scatter(sv[:, top], color=sv, show=False)
    fig = plt.gcf(); fig.set_size_inches(7, 4.5)
    save(fig, "xai_sc_shap_dependence.png")
    out["top_features_shap"] = imp.feature.head(10).tolist()
    out["base_value"] = float(np.ravel(explainer.expected_value)[0])
    return imp, out
