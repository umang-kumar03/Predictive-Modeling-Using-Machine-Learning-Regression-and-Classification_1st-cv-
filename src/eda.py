"""
Exploratory data analysis. Each function returns a matplotlib Figure (so the notebooks can
display it) and, where useful, the numbers behind it (so observations are data-driven).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from .config import SEED

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = "tab10"

# ================================================================ images


def sample_grid(X, y, class_names, per_class=6, seed=SEED):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(class_names), per_class, figsize=(per_class * 1.1, len(class_names) * 1.15))
    for c in range(len(class_names)):
        idx = rng.choice(np.where(y == c)[0], per_class, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(X[i], cmap="gray_r")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(class_names[c], rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle("Random training samples per class", y=1.0)
    fig.tight_layout()
    return fig


def class_distribution(y_train, y_test, class_names):
    df = pd.DataFrame({"class": [class_names[i] for i in range(10)] * 2,
                       "count": np.r_[np.bincount(y_train, minlength=10), np.bincount(y_test, minlength=10)],
                       "split": ["train"] * 10 + ["test"] * 10})
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(df, x="class", y="count", hue="split", ax=ax)
    ax.set_title("Class distribution (official train / test split)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig, df


def pixel_intensity(X):
    flat = X.reshape(-1)
    frac_zero = float(np.mean(flat == 0))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(flat, bins=64, color="steelblue")
    axes[0].set_yscale("log"); axes[0].set_title("All pixel intensities (log count)")
    axes[0].set_xlabel("intensity (0-255)")
    axes[1].hist(flat[flat > 0], bins=64, color="darkorange")
    axes[1].set_title("Non-zero pixel intensities"); axes[1].set_xlabel("intensity (0-255)")
    fig.tight_layout()
    return fig, {"fraction_zero_pixels": frac_zero, "mean_intensity": float(flat.mean()),
                 "std_intensity": float(flat.std())}


def mean_and_std_images(X, y, class_names):
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
    for c in range(10):
        ax = axes.flat[c]
        ax.imshow(X[y == c].mean(0), cmap="viridis")
        ax.set_title(class_names[c], fontsize=9); ax.axis("off")
    im = axes.flat[10].imshow(X.std(0), cmap="magma"); axes.flat[10].set_title("pixel std (all)", fontsize=9)
    axes.flat[10].axis("off"); fig.colorbar(im, ax=axes.flat[10], fraction=0.046)
    axes.flat[11].imshow((X.std(0) < 1), cmap="gray"); axes.flat[11].set_title("near-constant pixels", fontsize=9)
    axes.flat[11].axis("off")
    fig.suptitle("Mean image per class, pixel standard deviation and near-constant pixels")
    fig.tight_layout()
    return fig, {"near_constant_pixels(std<1)": int((X.std(0) < 1).sum())}


def per_image_boxplot(X, y, class_names):
    df = pd.DataFrame({"class": [class_names[i] for i in y],
                       "mean intensity": X.reshape(len(X), -1).mean(1),
                       "ink fraction": (X.reshape(len(X), -1) > 0).mean(1)})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.boxplot(df, x="class", y="mean intensity", ax=axes[0], fliersize=1)
    sns.boxplot(df, x="class", y="ink fraction", ax=axes[1], fliersize=1)
    for ax in axes:
        ax.tick_params(axis="x", rotation=40)
    fig.suptitle("Per-image brightness and fraction of non-zero pixels by class")
    fig.tight_layout()
    return fig, df.groupby("class")[["mean intensity", "ink fraction"]].median()


def class_similarity(X, y, class_names):
    """Correlation between the class-mean images: which classes look alike on average."""
    means = np.stack([X[y == c].reshape(-1, 784).mean(0) for c in range(10)])
    corr = np.corrcoef(means)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(pd.DataFrame(corr, index=class_names, columns=class_names), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation heatmap of class-mean images")
    fig.tight_layout()
    return fig, corr


def pca_analysis(X_flat, y, class_names, n_plot=6000, seed=SEED):
    pca = PCA(random_state=seed).fit(X_flat)
    cum = np.cumsum(pca.explained_variance_ratio_)
    k = {p: int(np.searchsorted(cum, p) + 1) for p in (0.80, 0.90, 0.95, 0.99)}
    fig1, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(cum) + 1), cum)
    for p, n in k.items():
        ax.axhline(p, ls=":", c="gray"); ax.axvline(n, ls=":", c="gray")
        ax.text(n + 5, p - 0.04, f"{int(p*100)}% → {n}", fontsize=8)
    ax.set_xlim(0, 300); ax.set_xlabel("number of components"); ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA cumulative explained variance")
    fig1.tight_layout()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), min(n_plot, len(y)), replace=False)
    Z = pca.transform(X_flat[idx])[:, :2]
    fig2, ax = plt.subplots(figsize=(8, 6.5))
    for c in range(10):
        m = y[idx] == c
        ax.scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.6, label=class_names[c])
    ax.legend(markerscale=4, fontsize=8, ncol=2)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Training images projected on the first two PCs")
    fig2.tight_layout()
    fig3, axes = plt.subplots(2, 5, figsize=(11, 4.6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(pca.components_[i].reshape(28, 28), cmap="RdBu_r"); ax.axis("off")
        ax.set_title(f"PC{i+1} ({pca.explained_variance_ratio_[i]*100:.1f}%)", fontsize=9)
    fig3.suptitle("First 10 principal components (eigen-images)")
    fig3.tight_layout()
    return (fig1, fig2, fig3), {"components_for_variance": k,
                                "var_explained_by_50": float(cum[49]), "pc1_pc2": float(cum[1])}

# ================================================================ superconductivity


def sc_target(y):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(y, bins=60, ax=axes[0], color="teal"); axes[0].set_title("Critical temperature Tc (K)")
    sns.histplot(np.log1p(y), bins=60, ax=axes[1], color="purple"); axes[1].set_title("log(1 + Tc)")
    sns.boxplot(x=y, ax=axes[2], color="khaki"); axes[2].set_title("Box plot of Tc")
    fig.tight_layout()
    q1, q3 = np.percentile(y, [25, 75])
    return fig, {"mean": float(np.mean(y)), "median": float(np.median(y)), "std": float(np.std(y)),
                 "skewness": float(pd.Series(y).skew()), "min": float(np.min(y)), "max": float(np.max(y)),
                 "n_above_77K": int(np.sum(y > 77)), "iqr_outliers": int(np.sum(y > q3 + 1.5 * (q3 - q1)))}


def sc_missing(X):
    miss = X.isna().sum()
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.bar(range(len(miss)), miss.values, color="crimson")
    ax.set_title(f"Missing values per feature (total = {int(miss.sum())})")
    ax.set_xlabel("feature index"); ax.set_ylim(0, max(1, miss.max() * 1.2))
    fig.tight_layout()
    return fig, int(miss.sum())


def sc_correlation(X, y):
    df = X.copy(); df["critical_temp"] = y
    corr = df.corr()
    fig1 = sns.clustermap(corr, cmap="coolwarm", vmin=-1, vmax=1, figsize=(13, 13),
                          xticklabels=False, yticklabels=False).figure
    fig1.suptitle("Clustered correlation heatmap (81 features + Tc)", y=1.01)
    tgt = corr["critical_temp"].drop("critical_temp").sort_values()
    top = pd.concat([tgt.head(8), tgt.tail(12)])
    fig2, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index, top.values, color=["tab:blue" if v < 0 else "tab:red" for v in top.values])
    ax.set_title("Pearson correlation of features with Tc (most negative / positive)")
    fig2.tight_layout()
    upper = corr.drop(index="critical_temp", columns="critical_temp").where(
        np.triu(np.ones((81, 81), bool), 1))
    n_high = int((upper.abs() > 0.95).sum().sum())
    return (fig1, fig2), tgt, n_high


def vif(X):
    """Variance inflation factors: VIF_j = 1/(1-R_j^2) = [R^{-1}]_{jj}, R = correlation matrix."""
    R = np.corrcoef(np.asarray(X, float), rowvar=False)
    inv = np.linalg.pinv(R)
    return pd.Series(np.diag(inv), index=X.columns).sort_values(ascending=False)


def sc_feature_distributions(X, features):
    n = len(features)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6))
    for j, f in enumerate(features):
        sns.histplot(X[f], bins=40, ax=axes[0, j], color="slateblue"); axes[0, j].set_title(f, fontsize=9)
        axes[0, j].set_xlabel("")
        sns.boxplot(y=X[f], ax=axes[1, j], color="lightgreen", fliersize=1); axes[1, j].set_ylabel("")
    fig.suptitle("Histograms (top) and box plots (bottom) of selected features")
    fig.tight_layout()
    return fig


def sc_scatter(X, y, features, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), 5000, replace=False)
    fig, axes = plt.subplots(1, len(features), figsize=(4.2 * len(features), 3.8))
    for ax, f in zip(axes, features):
        ax.scatter(X[f].values[idx], y[idx], s=3, alpha=0.3)
        ax.set_xlabel(f, fontsize=9); ax.set_ylabel("Tc (K)")
    fig.suptitle("Feature vs critical temperature (5,000 random rows)")
    fig.tight_layout()
    return fig


def iqr_outliers(X):
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    return ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum().sort_values(ascending=False)


def sc_groups(materials):
    counts = pd.Series(materials).value_counts()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    vc = counts.value_counts().sort_index()
    ax.bar(vc.index.astype(str)[:15], vc.values[:15], color="gray")
    ax.set_yscale("log"); ax.set_xlabel("rows per chemical formula"); ax.set_ylabel("number of formulas")
    ax.set_title("How often the same chemical formula is repeated")
    fig.tight_layout()
    return fig, {"n_rows": int(len(materials)), "n_unique_formulas": int(counts.size),
                 "formulas_repeated": int((counts > 1).sum()),
                 "rows_in_repeated_formulas": int(counts[counts > 1].sum()),
                 "max_repeats": int(counts.max()), "most_repeated": str(counts.index[0])}


def sc_pca(X, y, seed=SEED):
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(random_state=seed).fit(Xs)
    cum = np.cumsum(pca.explained_variance_ratio_)
    Z = pca.transform(Xs)[:, :2]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(np.arange(1, 82), cum, marker=".")
    axes[0].axhline(0.95, ls=":", c="gray"); axes[0].set_xlabel("components")
    axes[0].set_ylabel("cumulative explained variance"); axes[0].set_title("PCA on standardised features")
    sc = axes[1].scatter(Z[:, 0], Z[:, 1], c=y, s=3, cmap="plasma", alpha=0.5)
    fig.colorbar(sc, ax=axes[1], label="Tc (K)"); axes[1].set_title("First two PCs coloured by Tc")
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    fig.tight_layout()
    return fig, {"components_for_95pct": int(np.searchsorted(cum, 0.95) + 1),
                 "pc1": float(pca.explained_variance_ratio_[0]), "pc1_pc2": float(cum[1])}
