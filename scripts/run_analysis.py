"""Aggregate results, run statistical tests, draw comparison / learning-curve / explainability figures.
Run after the training scripts:  python scripts/run_analysis.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import analysis as A
from src import explainability as E
from src.config import RESULTS_DIR

if __name__ == "__main__":
    summary = {}
    cdf = A.classification_table(); print("classification table", cdf.shape, flush=True)
    rdf = A.regression_table(); print("regression table", rdf.shape, flush=True)
    A.cv_table(cdf, rdf)
    st = A.statistical_tests(cdf); print(st.to_string(), flush=True)
    A.classification_figures(cdf)
    A.confusion_figures(cdf)
    A.deep_history_figures()
    best, by_range, by_fam = A.regression_figures(rdf)
    summary["best_regressor"] = best
    print(by_range, by_fam, sep="\n", flush=True)
    for ds in ("mnist", "fashion_mnist"):
        E.image_importance_figure(ds)
        summary[f"{ds}_cnn_errors"] = E.misclassified_grid(ds)
        E.occlusion_figure(ds)
        print(ds, "explainability done", flush=True)
    imp, info = E.regression_explainability()
    summary["superconductivity_shap"] = info
    print(imp.head(10).to_string(), flush=True)
    A.learning_curves_images(); print("image learning curves done", flush=True)
    A.learning_curves_regression(); print("regression learning curves done", flush=True)
    json.dump(summary, open(os.path.join(RESULTS_DIR, "analysis_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
