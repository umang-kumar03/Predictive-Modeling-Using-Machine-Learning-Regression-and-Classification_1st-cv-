"""Generate LaTeX tables for the thesis directly from results/ (no hand-typed numbers).
Usage: python scripts/make_thesis_tables.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from src.classification import SEARCH_SPACES
from src.config import RESULTS_DIR, ROOT

OUT = os.path.join(ROOT, "reports", "thesis", "tables")
os.makedirs(OUT, exist_ok=True)
PRETTY = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write(name, s):
    # shrink wide tables to the text width (longtables are left as they are)
    s = s.replace(r"\begin{tabular}", r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}")
    s = s.replace(r"\end{tabular}", r"\end{tabular}\end{adjustbox}")
    open(os.path.join(OUT, name), "w").write(s)


def f4(x):
    return "--" if pd.isna(x) else f"{x:.4f}"


def eda_tables():
    s = json.load(open(os.path.join(RESULTS_DIR, "eda_summary.json")))
    rows = []
    for ds in ("mnist", "fashion_mnist"):
        x = s[ds]
        lo, hi = min(x['train_class_counts']), max(x['train_class_counts'])
        rows.append(f"{PRETTY[ds]} & {lo:,}" + (f"--{hi:,}" if hi != lo else " (all)") + " & "
                    f"{x['fraction_zero_pixels']*100:.1f}\\% & {x['mean_intensity']:.1f} & "
                    f"{x['near_constant_pixels(std<1)']} & {x['var_explained_by_50']*100:.1f}\\% & "
                    f"{x['components_for_variance']['0.95']} & {esc(x['most_similar_class_pair'][0])}/"
                    f"{esc(x['most_similar_class_pair'][1])} ({x['most_similar_class_pair'][2]:.2f})\\\\")
    write("eda_images.tex", r"""\begin{table}[H]\centering\small
\caption{EDA summary of the image training sets (computed by \texttt{scripts/run\_eda.py}).}\label{tab:eda_img}
\begin{tabular}{lccccccc}\toprule
Dataset & imgs/class & zero pixels & mean int. & const. pixels & var.\ by 50 PCs & PCs for 95\% & most similar classes (r)\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    x = s["superconductivity"]
    t = x["target"]; g = x["groups"]
    write("eda_sc.tex", rf"""\begin{{table}}[H]\centering\small
\caption{{EDA summary of the superconductivity data (training part unless stated).}}\label{{tab:eda_sc}}
\begin{{tabular}}{{ll}}\toprule
Rows after removing {x['duplicates_removed']} exact duplicates (all data) & {x['rows_after_dedup']:,}\\
Training / test rows (group split by formula) & {x['train_rows']:,} / {x['test_rows']:,}\\
Distinct formulas / formulas repeated / rows in repeated formulas (all data) & {g['n_unique_formulas']:,} / {g['formulas_repeated']:,} / {g['rows_in_repeated_formulas']:,}\\
Missing values & {x['missing_values']}\\
$T_c$: mean / median / sd / skewness & {t['mean']:.2f} / {t['median']:.2f} / {t['std']:.2f} / {t['skewness']:.2f} K\\
$T_c$: min / max / rows above 77\,K & {t['min']:.4f} / {t['max']:.0f} K / {t['n_above_77K']:,}\\
Feature pairs with $|r|>0.95$ / features with VIF$>10$ & {x['feature_pairs_abs_corr_gt_0.95']} / {x['n_vif_gt_10']}\\
PCA: components for 95\% variance / variance of PC1 & {x['pca']['components_for_95pct']} / {x['pca']['pc1']*100:.1f}\%\\
\bottomrule\end{{tabular}}\end{{table}}
""")


def search_space_table():
    rows = []
    for m, sp in SEARCH_SPACES.items():
        parts = []
        for k, v in sp.items():
            k = k.replace("clf__", "").replace("pca__", "PCA ")
            if hasattr(v, "rvs"):
                a, b = v.support() if hasattr(v, "support") else (None, None)
                v = f"log-uniform[{a:g}, {b:g}]"
            elif isinstance(v, list) and v and hasattr(v[0], "max_depth"):
                v = "trees of depth {" + ", ".join(str(t.max_depth) for t in v) + "}"
            parts.append(f"{esc(k)}: {esc(v)}")
        rows.append(f"{m} & " + "; ".join(parts) + r"\\")
    write("search_spaces.tex", r"""\begin{table}[H]\centering\scriptsize
\caption{Random-search spaces for the classical image classifiers (6 samples per model, 5-fold stratified CV).}\label{tab:search}
\begin{tabular}{p{2.6cm}p{12.2cm}}\toprule Model & Search space\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def classification_tables():
    c = pd.read_csv(os.path.join(RESULTS_DIR, "classification_results.csv"))
    for ds in ("mnist", "fashion_mnist"):
        sub = c[c.dataset == ds]
        # stage comparison
        piv = sub.pivot_table(index="model", columns="stage", values="test_accuracy")
        rows = []
        order = sub[sub.stage.isin(["tuned_pca", "deep"])].sort_values("test_accuracy", ascending=False).model
        for m in order:
            r = piv.loc[m]
            rows.append(f"{m} & " + " & ".join(f4(r.get(s)) for s in ("baseline_raw", "baseline_pca", "tuned_pca", "deep")) + r"\\")
        write(f"cls_stages_{ds}.tex", rf"""\begin{{table}}[H]\centering\small
\caption{{{PRETTY[ds]}: test accuracy of every model in every stage (official 10k test set).}}\label{{tab:stages_{ds}}}
\begin{{tabular}}{{lcccc}}\toprule Model & baseline (raw) & baseline (PCA 50) & tuned (PCA) & deep\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
        # final models: detailed metrics
        fin = sub[sub.stage.isin(["tuned_pca", "deep"])].sort_values("test_accuracy", ascending=False)
        rows = []
        for _, r in fin.iterrows():
            cv = "--" if pd.isna(r.cv_mean) else f"{r.cv_mean:.4f}$\\pm${r.cv_std:.4f}"
            rows.append(f"{r.model} & {r.train_accuracy:.4f} & {r.test_accuracy:.4f} & [{r.test_acc_ci95_low:.4f}, {r.test_acc_ci95_high:.4f}] & "
                        f"{r.precision_macro:.4f} & {r.recall_macro:.4f} & {r.f1_macro:.4f} & {r.f1_weighted:.4f} & {r.roc_auc_ovr_macro:.4f} & "
                        f"{cv} & {r.fit_time_s:.0f} & {r.predict_time_s:.2f}\\\\")
        write(f"cls_final_{ds}.tex", rf"""\begin{{table}}[H]\centering\scriptsize\setlength{{\tabcolsep}}{{3pt}}
\caption{{{PRETTY[ds]}: final models (tuned classical pipelines and neural networks). Train acc.\ on a 10k training subset;
CV = 5-fold stratified CV accuracy (classical: on the 10k tuning subset; ANN: on 60k); times in seconds on 2 CPU cores.}}\label{{tab:final_{ds}}}
\begin{{tabular}}{{lccccccccccc}}\toprule
Model & train acc & test acc & 95\% CI & prec$_M$ & rec$_M$ & F1$_M$ & F1$_W$ & AUC & CV mean$\pm$sd & fit (s) & pred (s)\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
        # tuned params
        rows = []
        for _, r in sub[sub.stage == "tuned_pca"].iterrows():
            p = json.loads(r.params)
            p = {k.replace("clf__", "").replace("pca__", "PCA_"): v for k, v in p.items()}
            ps = ", ".join(f"{k}={(f'{v:.3g}' if isinstance(v, float) else v)}" for k, v in p.items())
            rows.append(f"{r.model} & {esc(ps)}\\\\")
        write(f"cls_params_{ds}.tex", rf"""\begin{{table}}[H]\centering\scriptsize
\caption{{{PRETTY[ds]}: hyper-parameters selected by random search.}}\label{{tab:params_{ds}}}
\begin{{tabular}}{{lp{{12cm}}}}\toprule Model & Selected configuration\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def regression_tables():
    r = pd.read_csv(os.path.join(RESULTS_DIR, "regression_results.csv"))
    t = r[r.stage == "tuned"].sort_values("cv_rmse_mean")
    b = r[r.stage == "baseline"].set_index("model")
    rows = []
    for _, x in t.iterrows():
        base = b.test_RMSE.get(x.model, float("nan"))
        rows.append(f"{x.model} & {'--' if pd.isna(base) else f'{base:.2f}'} & {x.train_RMSE:.2f} & {x.test_MAE:.2f} & {x.test_MSE:.1f} & {x.test_RMSE:.2f} & "
                    f"[{x.test_RMSE_ci95_low:.2f}, {x.test_RMSE_ci95_high:.2f}] & {x.train_R2:.3f} & {x.test_R2:.3f} & "
                    f"{x.cv_rmse_mean:.2f}$\\pm${x.cv_rmse_std:.2f} & {x.cv_r2_mean:.3f}$\\pm${x.cv_r2_std:.3f} & {x.fit_time_s:.1f} & {x.predict_time_s:.2f}\\\\")
    write("reg_final.tex", r"""\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\caption{Superconductivity: tuned regressors, sorted by GroupKFold CV RMSE (the selection criterion). Test set =
4,177 rows of formulas unseen in training. RMSE, MAE in K; MSE in K$^2$; times in seconds.}\label{tab:reg_final}
\begin{tabular}{lcccccccccccc}\toprule
Model & base RMSE & train RMSE & MAE & MSE & RMSE & RMSE 95\% CI & train $R^2$ & test $R^2$ & CV RMSE & CV $R^2$ & fit & pred\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    fs = r[r.stage.isin(["baseline", "features_corr", "features_pca"]) &
           r.model.isin(["Linear Regression", "Ridge", "KNN", "Random Forest", "XGBoost"])]
    rows = []
    for m in ["Linear Regression", "Ridge", "KNN", "Random Forest", "XGBoost"]:
        cells = []
        for s in ("baseline", "features_corr", "features_pca"):
            x = fs[(fs.model == m) & (fs.stage == s)]
            if len(x):
                x = x.iloc[0]
                k = 81 if s == "baseline" and m != "Linear Regression" else x.get("n_features_used")
                k = "corr." if pd.isna(k) else int(k)
                cells.append(f"{x.cv_rmse_mean:.2f}$\\pm${x.cv_rmse_std:.2f} ({k})")
            else:
                cells.append("--")
        rows.append(f"{m} & " + " & ".join(cells) + r"\\")
    write("reg_features.tex", r"""\begin{table}[H]\centering\small
\caption{Feature representation study (baseline hyper-parameters): GroupKFold CV RMSE in K, number of inputs in brackets.
OLS always uses the correlation filter.}\label{tab:reg_features}
\begin{tabular}{lccc}\toprule Model & all features & correlation filter & PCA (95\%)\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    lk = r[r.stage == "leakage_random_kfold"].set_index("model")
    rows = []
    for m, x in lk.iterrows():
        g = b.loc[m]
        rows.append(f"{m} & {x.cv_rmse_mean:.2f}$\\pm${x.cv_rmse_std:.2f} & {g.cv_rmse_mean:.2f}$\\pm${g.cv_rmse_std:.2f} & "
                    f"{x.cv_r2_mean:.3f} & {g.cv_r2_mean:.3f} & {g.test_RMSE:.2f}\\\\")
    write("reg_leakage.tex", r"""\begin{table}[H]\centering\small
\caption{Random vs grouped 5-fold CV (baseline hyper-parameters) and the grouped test RMSE.}\label{tab:leak}
\begin{tabular}{lccccc}\toprule
Model & CV RMSE random & CV RMSE grouped & CV $R^2$ random & CV $R^2$ grouped & test RMSE (grouped)\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def stats_table():
    s = pd.read_csv(os.path.join(RESULTS_DIR, "statistical_tests.csv"))
    rows = []
    for _, x in s.iterrows():
        p = "$<10^{-4}$" if x.p_value < 1e-4 else f"{x.p_value:.4f}"
        rows.append(f"{PRETTY.get(x.dataset, 'Supercond.')} & {esc(x.test.split(' (')[0])} & {esc(x.comparison)} & "
                    f"{x.mean_difference:+.4f} & {x.statistic:.2f} & {p}\\\\")
    write("stats.tex", r"""\begin{longtable}{p{1.8cm}p{2.6cm}p{6.2cm}ccc}
\caption{Statistical tests. Difference = acc(A)$-$acc(B) for McNemar, mean CV difference for $t$-tests
(RMSE in K for regression: positive = worse than best).}\label{tab:stats}\\\toprule
Data & Test & Comparison & diff. & statistic & $p$\\\midrule\endhead
""" + "\n".join(rows) + "\n\\bottomrule\\end{longtable}\n")


def confused_table():
    d = pd.read_csv(os.path.join(RESULTS_DIR, "most_confused_pairs.csv"))
    rows = [f"{PRETTY[r.dataset]} & {r.model} & {esc(r.true)} & {esc(r.predicted)} & {r['count']}" + r"\\"
            for _, r in d.iterrows()]
    head = (r"\begin{table}[H]\centering\small" "\n"
            r"\caption{Five most frequent confusions (true $\to$ predicted) on the test sets for the CV-selected "
            r"classical model and the CNN.}\label{tab:confused}" "\n"
            r"\begin{tabular}{llllr}\toprule Data & Model & True & Predicted & Count\\\midrule" "\n")
    write("confused.tex", head + "\n".join(rows) + "\n" + r"\bottomrule\end{tabular}\end{table}" + "\n")


if __name__ == "__main__":
    confused_table(); eda_tables(); search_space_table(); classification_tables(); regression_tables(); stats_table()
    print("tables written to", OUT, sorted(os.listdir(OUT)))
