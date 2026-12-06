"""Fill {{TOKENS}} in reports/interview_template.md with numbers from results/ and write
reports/Placement_Interview_Preparation.md.  Usage: python scripts/fill_interview_numbers.py"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from src.config import RESULTS_DIR, ROOT

c = pd.read_csv(os.path.join(RESULTS_DIR, "classification_results.csv"))
r = pd.read_csv(os.path.join(RESULTS_DIR, "regression_results.csv"))
eda = json.load(open(os.path.join(RESULTS_DIR, "eda_summary.json")))


def acc(ds, stage, model):
    return c[(c.dataset == ds) & (c.stage == stage) & (c.model == model)].iloc[0]


pct = lambda v: f"{v * 100:.2f}%"
tuned = r[r.stage == "tuned"].sort_values("cv_rmse_mean")
best = tuned.iloc[0]
lk = r[r.stage == "leakage_random_kfold"].set_index("model")
gb = r[r.stage == "baseline"].set_index("model")
leak_model = (lk.cv_rmse_mean - gb.cv_rmse_mean.reindex(lk.index)).idxmin()   # largest optimism
T = {
    "MNIST_CNN_ACC": pct(acc("mnist", "deep", "CNN").test_accuracy),
    "FASHION_CNN_ACC": pct(acc("fashion_mnist", "deep", "CNN").test_accuracy),
    "MNIST_SVM_ACC": pct(acc("mnist", "tuned_pca", "SVM").test_accuracy),
    "FASHION_SVM_ACC": pct(acc("fashion_mnist", "tuned_pca", "SVM").test_accuracy),
    "MNIST_DT_TEST": f"{acc('mnist', 'tuned_pca', 'Decision Tree').test_accuracy:.4f}",
    "MNIST_ADA_BASE": pct(acc("mnist", "baseline_raw", "AdaBoost").test_accuracy),
    "MNIST_ADA_TUNED": pct(acc("mnist", "tuned_pca", "AdaBoost").test_accuracy),
    "MNIST_CNN_EPOCHS": str(int(acc("mnist", "deep", "CNN").epochs_run)),
    "FASHION_CNN_EPOCHS": str(int(acc("fashion_mnist", "deep", "CNN").epochs_run)),
    "BEST_REG": best.model, "BEST_REG_RMSE": f"{best.test_RMSE:.2f}", "BEST_REG_R2": f"{best.test_R2:.3f}",
    "MNIST_ZERO": f"{eda['mnist']['fraction_zero_pixels'] * 100:.0f}%",
    "MNIST_PCA50": f"{eda['mnist']['var_explained_by_50'] * 100:.1f}%",
    "SC_UNIQUE": f"{eda['superconductivity']['groups']['n_unique_formulas']:,}",
    "SC_REPEATED": f"{eda['superconductivity']['groups']['formulas_repeated']:,}",
    "LEAK_MODEL": leak_model, "LEAK_RANDOM": f"{lk.loc[leak_model, 'cv_rmse_mean']:.2f}",
    "LEAK_GROUP": f"{gb.loc[leak_model, 'cv_rmse_mean']:.2f}",
}
text = open(os.path.join(ROOT, "reports", "interview_template.md")).read()
for k, v in T.items():
    text = text.replace("{{" + k + "}}", v)
left = re.findall(r"\{\{[A-Z0-9_]+\}\}", text)
assert not left, left
text = text.replace("All numbers in this document are filled in automatically from `results/*.csv` by "
                    "`scripts/fill_interview_numbers.py`.",
                    "All numbers in this document were filled in automatically from `results/*.csv` "
                    "(script: `scripts/fill_interview_numbers.py`).")
open(os.path.join(ROOT, "reports", "Placement_Interview_Preparation.md"), "w").write(text)
print(json.dumps(T, indent=1))
