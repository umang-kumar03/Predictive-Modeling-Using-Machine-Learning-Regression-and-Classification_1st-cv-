"""Recompute reported holdout metrics and compare saved models with archived predictions.

Run from the repository root with `python -m scripts.verify_results`.
Download the raw datasets first with `python -m src.download_data`.
"""
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

from src import prediction as models
from src.preprocessing import load_image_dataset
from src.regression import load_regression_data

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "streamlit_app" / "assets"


def read_logs():
    logs = {}
    for path in sorted((RESULTS / "raw").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["dataset"], row["stage"], row["model"]
            if key in logs:
                raise ValueError(f"Duplicate experiment in the supplied logs: {key}")
            logs[key] = row
    return logs


def verify():
    logs = read_logs()
    classification = pd.read_csv(RESULTS / "classification_results.csv")
    regression = pd.read_csv(RESULTS / "regression_results.csv")
    summary = {"classification_rows": 0, "regression_rows": 0, "models": 0,
               "regression_rows_without_predictions": [], "classification_differences": [],
               "regression_max_differences_kelvin": {}}

    for ds in ("mnist", "fashion_mnist"):
        with np.load(ASSETS / f"{ds}_test.npz") as data:
            official_images, official_labels = load_image_dataset(ds)[2:]
            np.testing.assert_array_equal(data["X"], official_images)
            np.testing.assert_array_equal(data["y"], official_labels)
            images, labels = data["X"].astype(np.float32) / 255, data["y"]
        for row in classification[classification.dataset == ds].itertuples():
            slug = row.model.lower().replace(" ", "_")
            archived = np.load(RESULTS / "predictions" / ds / f"{row.stage}__{slug}.npy")
            log = logs[ds, row.stage, row.model]
            np.testing.assert_allclose([accuracy_score(labels, archived), f1_score(labels, archived, average="macro")],
                                       [row.test_accuracy, row.f1_macro], atol=1e-10)
            np.testing.assert_allclose(row.test_accuracy, log["accuracy"], atol=1e-10)
            summary["classification_rows"] += 1
            if row.stage in ("tuned_pca", "deep"):
                model = models.load_classifier(ds, row.model)
                predicted = np.concatenate([
                    models.predict_labels(model, row.model, images[i:i + 500])
                    for i in range(0, len(images), 500)
                ])
                differences = int(np.count_nonzero(predicted != archived))
                if differences:
                    summary["classification_differences"].append(
                        {"dataset": ds, "model": row.model, "different_labels": differences,
                         "actual_accuracy": accuracy_score(labels, predicted),
                         "archived_accuracy": row.test_accuracy})
                del model
                gc.collect()
                summary["models"] += 1
                print(f"{ds} {row.model}: {accuracy_score(labels, predicted):.4f}, {differences} differing labels", flush=True)

    ds = "superconductivity"
    features = pd.read_csv(ASSETS / f"{ds}_feature_info.csv").feature.tolist()
    rows = pd.read_csv(ASSETS / f"{ds}_test_rows.csv")
    labels = np.load(RESULTS / "predictions" / ds / "y_test.npy")
    np.testing.assert_allclose(rows.critical_temp, labels, atol=1e-10)
    split = load_regression_data()
    train, test = split["train_idx"], split["test_idx"]
    assert set(split["groups"][train]).isdisjoint(split["groups"][test])
    np.testing.assert_array_equal(rows.material, split["materials"][test])
    np.testing.assert_allclose(rows[features], split["X"].iloc[test], atol=1e-10)
    np.testing.assert_allclose(labels, split["y"][test], atol=1e-10)
    for row in regression.itertuples():
        slug = row.model.lower().replace(" ", "_")
        log = logs[ds, row.stage, row.model]
        archive = RESULTS / "predictions" / ds / f"{row.stage}__{slug}.npy"
        if "test_RMSE" in log:
            np.testing.assert_allclose(row.test_RMSE, log["test_RMSE"], atol=1e-10)
        np.testing.assert_allclose(row.cv_rmse_mean, np.mean(log["cv_rmse_scores"]), atol=1e-10)
        if not archive.exists():
            if "test_RMSE" in log:
                summary["regression_rows_without_predictions"].append(f"{row.stage}: {row.model}")
            continue
        archived = np.load(archive)
        mse = mean_squared_error(labels, archived)
        np.testing.assert_allclose(
            [mean_absolute_error(labels, archived), mse, np.sqrt(mse), r2_score(labels, archived)],
            [row.test_MAE, row.test_MSE, row.test_RMSE, row.test_R2], atol=1e-9, rtol=1e-6)
        summary["regression_rows"] += 1
        if row.stage == "tuned":
            model = models.load_regressor(row.model)
            predicted = model.predict(rows[features].to_numpy())
            difference = float(np.max(np.abs(predicted - archived)))
            summary["regression_max_differences_kelvin"][row.model] = difference
            del model
            gc.collect()
            summary["models"] += 1
            print(f"{ds} {row.model}: RMSE {mean_squared_error(labels, predicted)**.5:.6f} K, max difference {difference:.6g} K", flush=True)
    return summary


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
