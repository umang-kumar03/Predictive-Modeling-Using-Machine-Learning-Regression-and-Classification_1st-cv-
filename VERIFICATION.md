# Independent verification

The nine archive parts were reassembled into a ZIP with SHA-256
`957070c5d608c5c49f28a54759c3968a0af962bfe9ec9701c2cc45d817ff7a28`.
All 336 archive entries passed integrity checks. The original ZIP is retained separately.
The saved models, experimental outputs, notebooks and thesis were preserved.

## Dataset and model checks

- Downloaded and checksum-verified MNIST and Fashion-MNIST, and downloaded the UCI Superconductivity archive from UCI and verified both content hashes.
- Matched the application image arrays and labels to the official holdout files. Rebuilt the superconductivity split and matched the app's 4,177 test rows, their target values and their order. Its 3,099 test formulas are disjoint from the training formulas. Independently checked all five outer grouped folds.
- Recomputed holdout accuracy and macro F1 for all 58 archived classification result rows. Recomputed MAE, MSE, RMSE and R² for the 23 regression rows with archived predictions. Those quantities match the result tables. Regression feature-study runs have ten test-result rows with logs and no saved predictions.
- Loaded and ran all 34 saved models. For tuned MNIST logistic regression, one output at zero-based test index 5000 differs from the archive. The saved model scored 91.83%, and the archived prediction file scored 91.82%. The other 21 image models reproduced every archived label. All 12 regressors agreed with the archived predictions to within 1.2e-11 K.
- Recreated all 41 statistical comparison rows from saved predictions and CV scores. All six notebooks have saved execution counts for every code cell and zero embedded error outputs.

| Dataset | Model | Verified held-out result |
|---|---|---|
| MNIST | CNN | 99.17% accuracy |
| Fashion-MNIST | CNN | 92.44% accuracy |
| Superconductivity | XGBoost, selected by grouped CV | 9.950159 K RMSE, R² approximately 0.914 |
| Superconductivity | Random Forest | 9.836907 K RMSE, R² approximately 0.916 |

## Research limitations

Classical preprocessing sits inside the fitted pipeline. PCA and scaling on the experiment paths are refit inside the CV folds. The randomized searches use training data and the reported outer regression evaluation is formula-disjoint. The ANN regressor fits its scaler and target normalization on its outer training partition before making a row-based early-stopping split. That internal validation can share formulas with the fitting rows and includes preprocessing statistics from those validation rows. The preserved ANN numbers should carry this caveat.

The CV searches and the training runs were not repeated. Some uncertainty estimates use row resampling despite repeated formulas, and the corrected paired tests use an approximate fold-size ratio. The statistical comparisons use nominal p-values without a multiple-comparison adjustment, and comparisons involving a CV-selected model are exploratory. Auxiliary feature studies, SHAP runs, learning curves, timings, notebook execution and the thesis build were retained from the archive. Model weights and thesis sources were not regenerated.

## Application tests and fixes

The supplied suite passed all 30 tests. The final run passed **34 tests** with no skips, including four regression checks added for drawing preprocessing, model label selection, manual regression and the Fashion-MNIST sample button. Chromium rendered all eight pages and verified a drawn 7, canvas clearing, sample predictions, valid and invalid image uploads, Fashion-MNIST sample changes, regression predictions, CSV error handling and both CSV downloads. A 390 px viewport exercised the canvas layout.

The app now uses each classical model's native prediction for the displayed class. The SVM score chart remains a visualization of decision scores. Image decoding handles invalid files, orientation and transparency. CSV input validates structure, row count, numeric data, and conflicts with generated column names. Manual prediction keeps the starting material's state separate and handles missing values. Single-image Keras inference uses the loaded network directly to avoid a browser-session error in the JAX prediction path. Model caches are bounded and the initial model selections are lighter.

## Environment and maintenance

Use Python 3.13. Install `requirements.txt`, download the raw datasets, then run
`python -m pytest -q` and `python -m scripts.verify_results` from the repository root.
For serving on Linux, the smaller `streamlit_app/requirements.txt` avoids the GPU XGBoost packages. A PyPI advisory scan of all resolved research dependencies reported zero known vulnerabilities at verification time. The original unavailable Pillow pin was replaced with the published 13.0.0 release.

The browser serves the figures and models from the project checkout. Maintain the model and library versions together. Retain predictions and logs when updating metrics. Test a clean serving environment before publishing a release.
