"""Build the small data files the Streamlit app needs, so that the app runs without the raw
datasets (e.g. on Streamlit Community Cloud).  Usage: python scripts/build_app_assets.py

Licences: MNIST test images (CC BY-SA 3.0, LeCun/Cortes/Burges), Fashion-MNIST (MIT, Zalando SE),
Superconductivity data (CC BY 4.0, K. Hamidieh / UCI). Attribution is shown on the About page."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import ROOT, SEED
from src.preprocessing import flatten_and_scale, load_image_dataset, stratified_subset
from src.regression import load_regression_data

ASSETS = os.path.join(ROOT, "streamlit_app", "assets")
os.makedirs(ASSETS, exist_ok=True)

PROPERTIES = {  # Hamidieh (2018), Table 1
    "atomic_mass": "Atomic mass (atomic mass units, amu)",
    "fie": "First ionisation energy (kJ/mol)",
    "atomic_radius": "Atomic radius (pm)",
    "Density": "Density (kg/m³)",
    "ElectronAffinity": "Electron affinity (kJ/mol)",
    "FusionHeat": "Fusion heat (kJ/mol)",
    "ThermalConductivity": "Thermal conductivity (W/(m·K))",
    "Valence": "Valence (no units)",
}
STATS = {
    "mean": "mean over the elements of the formula",
    "wtd_mean": "mean weighted by the elements' proportions in the formula",
    "gmean": "geometric mean", "wtd_gmean": "weighted geometric mean",
    "entropy": "Shannon entropy of the property fractions (dimensionless)",
    "wtd_entropy": "weighted entropy (dimensionless)",
    "range": "max - min", "wtd_range": "weighted range",
    "std": "standard deviation", "wtd_std": "weighted standard deviation",
}


def describe(feature):
    if feature == "number_of_elements":
        return "Number of distinct chemical elements in the formula (count)"
    for s in sorted(STATS, key=len, reverse=True):
        if feature.startswith(s + "_"):
            prop = feature[len(s) + 1:]
            unit = "dimensionless" if "entropy" in s else PROPERTIES[prop].split("(")[-1].rstrip(")")
            return f"{STATS[s].capitalize()} of {PROPERTIES[prop].split(' (')[0].lower()} [{unit}]"
    return feature


def main():
    for ds in ("mnist", "fashion_mnist"):
        Xtr, ytr, Xte, yte = load_image_dataset(ds)
        np.savez_compressed(os.path.join(ASSETS, f"{ds}_test.npz"), X=Xte, y=yte)
        Xs, ys = stratified_subset(flatten_and_scale(Xtr), ytr, 3000, seed=SEED)
        Z = PCA(3, random_state=SEED).fit(flatten_and_scale(Xtr)).transform(Xs)
        pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "PC3": Z[:, 2], "label": ys}).to_csv(
            os.path.join(ASSETS, f"{ds}_pca3d.csv"), index=False)
        stats = {"train_counts": np.bincount(ytr).tolist(), "test_counts": np.bincount(yte).tolist(),
                 "pixel_hist": np.histogram(Xtr, bins=32, range=(0, 256))[0].tolist(),
                 "mean_images": [Xtr[ytr == c].mean(0).round(1).tolist() for c in range(10)]}
        json.dump(stats, open(os.path.join(ASSETS, f"{ds}_stats.json"), "w"))
    d = load_regression_data()
    X, y, mats = d["X"], d["y"], d["materials"]
    test = X.iloc[d["test_idx"]].copy()
    test.insert(0, "material", mats[d["test_idx"]]); test["critical_temp"] = y[d["test_idx"]]
    test.to_csv(os.path.join(ASSETS, "superconductivity_test_rows.csv"), index=False)
    tr = X.iloc[d["train_idx"]]
    tr_s = tr.sample(3000, random_state=SEED).copy(); tr_s["critical_temp"] = y[d["train_idx"]][
        tr.index.get_indexer(tr_s.index)]
    tr_s.to_csv(os.path.join(ASSETS, "superconductivity_train_sample.csv"), index=False)
    info = pd.DataFrame({"feature": X.columns, "description": [describe(f) for f in X.columns],
                         "train_min": tr.min().values, "train_median": tr.median().values,
                         "train_max": tr.max().values})
    info.to_csv(os.path.join(ASSETS, "superconductivity_feature_info.csv"), index=False)
    print("assets written to", ASSETS)


if __name__ == "__main__":
    main()
