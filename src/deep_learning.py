"""
Artificial Neural Networks (ANN / MLP) and Convolutional Neural Networks (CNN) with Keras 3.

Keras 3 runs on TensorFlow, JAX or PyTorch. The same code was executed for the thesis on a
CPU with the JAX backend; in Google Colab it runs on the TensorFlow backend and uses the GPU
automatically (Runtime -> Change runtime type -> GPU).

Validation: 10% of the TRAINING set (stratified) is held out for early stopping.
The official test set is never seen during training.
"""
import json
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import joblib
import keras
import numpy as np
from keras import layers
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .config import CV_FOLDS, MODEL_DIR, RESULTS_DIR, SEED
from .evaluation import classification_metrics, regression_metrics, timed
from .preprocessing import (flatten_and_scale, load_image_dataset, stratified_subset,
                            to_cnn_input)

EPOCHS = 30
BATCH = 128
PATIENCE = 4


def build_ann_classifier(n_inputs=784, n_classes=10):
    """MLP: 784 -> 256 -> 128 -> 10, ReLU hidden units, softmax output, dropout regularisation."""
    model = keras.Sequential([
        keras.Input(shape=(n_inputs,)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn_classifier(n_classes=10):
    """Small LeNet-style CNN: two conv+pool blocks, then a dense head."""
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),                       # 28x28 -> 14x14
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),                       # 14x14 -> 7x7
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_ann_regressor(n_inputs):
    model = keras.Sequential([
        keras.Input(shape=(n_inputs,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(64, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def _early_stop():
    return keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                         restore_best_weights=True)


def train_classifier(kind, X_train, y_train, seed=SEED, verbose=0):
    """Train ANN ('ann', flat input) or CNN ('cnn', image input) with early stopping
    on a stratified 10% validation split of the training data."""
    keras.utils.set_random_seed(seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.1,
                                                  stratify=y_train, random_state=seed)
    model = build_ann_classifier() if kind == "ann" else build_cnn_classifier()
    hist, fit_time = timed(model.fit, X_fit, y_fit, validation_data=(X_val, y_val),
                           epochs=EPOCHS, batch_size=BATCH, callbacks=[_early_stop()],
                           verbose=verbose)
    return model, hist.history, fit_time


def run_deep_classification(dataset, ann_cv=True):
    """Train ANN + CNN on the full 60k training set, evaluate on the official test set."""
    out = os.path.join(RESULTS_DIR, "raw", f"{dataset}_deep.jsonl")
    mdl_dir = os.path.join(MODEL_DIR, dataset)
    pred_dir = os.path.join(RESULTS_DIR, "predictions", dataset)
    for d in (mdl_dir, pred_dir, os.path.dirname(out)):
        os.makedirs(d, exist_ok=True)
    done = {json.loads(l)["model"] for l in open(out)} if os.path.exists(out) else set()
    Xtr_img, ytr, Xte_img, yte = load_image_dataset(dataset)
    data = {"ann": (flatten_and_scale(Xtr_img), flatten_and_scale(Xte_img)),
            "cnn": (to_cnn_input(Xtr_img), to_cnn_input(Xte_img))}
    for kind, name in (("ann", "ANN"), ("cnn", "CNN")):
        if name in done:
            continue
        Xtr, Xte = data[kind]
        row = {"dataset": dataset, "stage": "deep", "model": name}
        if kind == "ann" and ann_cv:
            # 5-fold stratified CV of the ANN on the full training set
            skf = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
            scores = []
            for k, (a, b) in enumerate(skf.split(Xtr, ytr)):
                m, _, _ = train_classifier(kind, Xtr[a], ytr[a], seed=SEED + k)
                scores.append(float(np.mean(np.argmax(m.predict(Xtr[b], verbose=0), 1) == ytr[b])))
            row.update(cv_scores=scores, cv_mean=float(np.mean(scores)), cv_std=float(np.std(scores, ddof=1)))
        model, history, fit_time = train_classifier(kind, Xtr, ytr)
        proba, pred_time = timed(model.predict, Xte, verbose=0)
        y_pred = proba.argmax(1)
        row.update(classification_metrics(yte, y_pred, proba))
        X_ev, y_ev = stratified_subset(Xtr, ytr, 10_000, seed=SEED + 1)
        row["train_accuracy"] = float(np.mean(model.predict(X_ev, verbose=0).argmax(1) == y_ev))
        row.update(fit_time_s=fit_time, predict_time_s=pred_time, train_size=60000,
                   epochs_run=len(history["loss"]), params={"epochs_max": EPOCHS, "batch": BATCH,
                                                             "early_stopping_patience": PATIENCE})
        model.save(os.path.join(mdl_dir, f"{kind}.keras"))
        json.dump(history, open(os.path.join(RESULTS_DIR, "raw", f"{dataset}_{kind}_history.json"), "w"))
        np.save(os.path.join(pred_dir, f"deep__{kind}.npy"), y_pred.astype(np.int8))
        np.save(os.path.join(pred_dir, f"deep__{kind}_proba.npy"), proba.astype(np.float32))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{dataset}] {name}: test_acc={row['accuracy']:.4f} train_acc={row['train_accuracy']:.4f} "
              f"epochs={row['epochs_run']} fit={fit_time:.0f}s", flush=True)


# ------------------------------------------------------------------ ANN regressor


class KerasRegressorPipeline:
    """StandardScaler (fitted on training data) + Keras MLP. Target is divided by its
    training std for stable optimisation, and multiplied back at prediction time."""

    def __init__(self, seed=SEED):
        self.seed = seed

    def fit(self, X, y, verbose=0):
        keras.utils.set_random_seed(self.seed)
        self.scaler_ = StandardScaler().fit(X)
        self.y_mean_, self.y_std_ = float(np.mean(y)), float(np.std(y))
        Xs = self.scaler_.transform(X)
        ys = (y - self.y_mean_) / self.y_std_
        self.model_ = build_ann_regressor(X.shape[1])
        h = self.model_.fit(Xs, ys, validation_split=0.1, epochs=200, batch_size=64,
                            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                                     restore_best_weights=True)],
                            verbose=verbose)
        self.history_ = h.history
        return self

    def predict(self, X):
        z = self.model_.predict(self.scaler_.transform(X), verbose=0).ravel()
        return z * self.y_std_ + self.y_mean_

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.model_.save(os.path.join(folder, "ann_regressor.keras"))
        joblib.dump({"scaler": self.scaler_, "y_mean": self.y_mean_, "y_std": self.y_std_},
                    os.path.join(folder, "ann_regressor_scaler.joblib"))

    @classmethod
    def load(cls, folder):
        obj = cls()
        obj.model_ = keras.models.load_model(os.path.join(folder, "ann_regressor.keras"))
        d = joblib.load(os.path.join(folder, "ann_regressor_scaler.joblib"))
        obj.scaler_, obj.y_mean_, obj.y_std_ = d["scaler"], d["y_mean"], d["y_std"]
        return obj


def run_ann_regression():
    from .regression import load_regression_data
    out = os.path.join(RESULTS_DIR, "raw", "superconductivity_regression.jsonl")
    if os.path.exists(out) and any(json.loads(l)["model"] == "ANN" for l in open(out)):
        print("ANN regressor already done")
        return
    d = load_regression_data()
    X, y, g = d["X"].values, d["y"], d["groups"]
    tr, te = d["train_idx"], d["test_idx"]
    gkf = GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rmse, r2 = [], []
    for k, (a, b) in enumerate(gkf.split(X[tr], y[tr], g[tr])):
        m = KerasRegressorPipeline(seed=SEED + k).fit(X[tr][a], y[tr][a])
        met = regression_metrics(y[tr][b], m.predict(X[tr][b]))
        rmse.append(met["RMSE"]); r2.append(met["R2"])
    model = KerasRegressorPipeline()
    _, fit_time = timed(model.fit, X[tr], y[tr])
    pred, pred_time = timed(model.predict, X[te])
    row = {"dataset": "superconductivity", "stage": "tuned", "model": "ANN",
           "params": {"hidden": [128, 64], "dropout": 0.1, "early_stopping_patience": 10},
           "cv_rmse_scores": rmse, "cv_rmse_mean": float(np.mean(rmse)), "cv_rmse_std": float(np.std(rmse, ddof=1)),
           "cv_r2_scores": r2, "cv_r2_mean": float(np.mean(r2)), "cv_r2_std": float(np.std(r2, ddof=1)),
           "fit_time_s": fit_time, "predict_time_s": pred_time, "epochs_run": len(model.history_["loss"])}
    row.update({f"test_{k}": v for k, v in regression_metrics(y[te], pred).items()})
    row.update({f"train_{k}": v for k, v in regression_metrics(y[tr], model.predict(X[tr])).items()})
    model.save(os.path.join(MODEL_DIR, "superconductivity"))
    np.save(os.path.join(RESULTS_DIR, "predictions", "superconductivity", "tuned__ann.npy"), pred)
    json.dump(model.history_, open(os.path.join(RESULTS_DIR, "raw", "superconductivity_ann_history.json"), "w"))
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"ANN regressor: test RMSE={row['test_RMSE']:.2f} R2={row['test_R2']:.4f}", flush=True)
