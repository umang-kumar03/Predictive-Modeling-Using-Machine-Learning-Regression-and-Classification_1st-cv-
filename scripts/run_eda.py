"""Generate all EDA figures and the numeric EDA summary (results/eda_summary.json).
EDA uses TRAINING data only, so no decision is influenced by the test set.
Usage: python scripts/run_eda.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt

from src import eda
from src.config import FASHION_CLASSES, FIG_DIR, MNIST_CLASSES, RESULTS_DIR
from src.preprocessing import flatten_and_scale, load_image_dataset
from src.regression import load_regression_data


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name), dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    summary = {}
    for ds, names in (("mnist", MNIST_CLASSES), ("fashion_mnist", FASHION_CLASSES)):
        Xtr, ytr, Xte, yte = load_image_dataset(ds)
        s = {"train_shape": list(Xtr.shape), "test_shape": list(Xte.shape)}
        save(eda.sample_grid(Xtr, ytr, names), f"eda_{ds}_samples.png")
        fig, df = eda.class_distribution(ytr, yte, names); save(fig, f"eda_{ds}_class_distribution.png")
        s["train_class_counts"] = df[df.split == "train"]["count"].tolist()
        s["test_class_counts"] = df[df.split == "test"]["count"].tolist()
        fig, st = eda.pixel_intensity(Xtr); save(fig, f"eda_{ds}_pixel_intensity.png"); s.update(st)
        fig, st = eda.mean_and_std_images(Xtr, ytr, names); save(fig, f"eda_{ds}_mean_images.png"); s.update(st)
        fig, med = eda.per_image_boxplot(Xtr, ytr, names); save(fig, f"eda_{ds}_boxplots.png")
        s["median_ink_fraction_by_class"] = med["ink fraction"].round(4).to_dict()
        fig, corr = eda.class_similarity(Xtr, ytr, names); save(fig, f"eda_{ds}_class_similarity.png")
        import numpy as np
        c = corr.copy(); np.fill_diagonal(c, -2); i, j = np.unravel_index(c.argmax(), c.shape)
        s["most_similar_class_pair"] = [names[i], names[j], float(corr[i, j])]
        figs, st = eda.pca_analysis(flatten_and_scale(Xtr), ytr, names)
        for f, n in zip(figs, ("pca_variance", "pca_2d", "pca_components")):
            save(f, f"eda_{ds}_{n}.png")
        s.update(st)
        summary[ds] = s
        print(ds, "done", flush=True)

    d = load_regression_data()
    X, y = d["X"].iloc[d["train_idx"]], d["y"][d["train_idx"]]
    s = {"rows_after_dedup": int(len(d["y"])), "duplicates_removed": d["n_duplicates_removed"],
         "train_rows": int(len(d["train_idx"])), "test_rows": int(len(d["test_idx"])), "n_features": X.shape[1]}
    fig, st = eda.sc_target(y); save(fig, "eda_sc_target.png"); s["target"] = st
    fig, nmiss = eda.sc_missing(X); save(fig, "eda_sc_missing.png"); s["missing_values"] = nmiss
    (f1, f2), tcorr, nhigh = eda.sc_correlation(X, y)
    save(f1, "eda_sc_corr_heatmap.png"); save(f2, "eda_sc_target_corr.png")
    s["top_positive_corr"] = tcorr.tail(5).round(3).to_dict()
    s["top_negative_corr"] = tcorr.head(5).round(3).to_dict()
    s["feature_pairs_abs_corr_gt_0.95"] = nhigh
    v = eda.vif(X)
    s["vif_top10"] = v.head(10).round(1).to_dict(); s["n_vif_gt_10"] = int((v > 10).sum())
    v.to_csv(os.path.join(RESULTS_DIR, "superconductivity_vif.csv"), header=["VIF"])
    feats = ["number_of_elements", "wtd_std_ThermalConductivity", "range_ThermalConductivity",
             "wtd_mean_Valence", "wtd_gmean_Valence"]
    save(eda.sc_feature_distributions(X, feats), "eda_sc_feature_distributions.png")
    save(eda.sc_scatter(X, y, feats[:4]), "eda_sc_scatter.png")
    out = eda.iqr_outliers(X)
    s["iqr_outlier_rows_top5_features"] = out.head(5).to_dict()
    fig, st = eda.sc_groups(d["materials"]); save(fig, "eda_sc_groups.png"); s["groups"] = st
    fig, st = eda.sc_pca(X, y); save(fig, "eda_sc_pca.png"); s["pca"] = st
    summary["superconductivity"] = s
    json.dump(summary, open(os.path.join(RESULTS_DIR, "eda_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1)[:4000])


if __name__ == "__main__":
    main()
