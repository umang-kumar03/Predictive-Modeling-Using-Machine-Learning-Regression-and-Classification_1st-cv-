# Placement Interview Preparation
### Thesis: *Predictive Modeling Using Machine Learning: Regression and Classification*
MSc Mathematics, IIT Delhi · Supervisor: Dr. Bhawani Sankar Panda

All numbers in this document are filled in automatically from `results/*.csv` by `scripts/fill_interview_numbers.py`.
Learn the numbers you quote; an interviewer may ask how you got them.

---

## 1. Project pitches

### 30-second introduction
"In my MSc thesis I built an end-to-end supervised machine-learning pipeline in Python and compared 23 models on
three public datasets. For classification I used MNIST and Fashion-MNIST, and for regression I predicted the critical
temperature of superconductors from 81 chemical features. My best CNN reached {{MNIST_CNN_ACC}} test accuracy on MNIST
and {{FASHION_CNN_ACC}} on Fashion-MNIST, and my best regressor, {{BEST_REG}}, reached an RMSE of {{BEST_REG_RMSE}} K on
materials it had never seen. I also deployed all trained models in a Streamlit web app."

### 1-minute explanation
"The goal was not only to get high accuracy but to compare models honestly. I used the official 60k/10k splits for the
image datasets and kept the test sets untouched until the end. Every preprocessing step that learns from data, like
scaling or PCA, is inside a scikit-learn Pipeline, so it is fitted only on training folds — that prevents data
leakage. I tuned hyper-parameters with RandomizedSearchCV and 5-fold stratified cross-validation.
For the superconductivity data I found that the same chemical formula appears many times, so I split train and test
by formula using GroupKFold; a normal random split would have given optimistic results. I compared logistic regression,
KNN, decision trees, random forests, SVM, XGBoost, bagging, AdaBoost, gradient boosting, an ANN and a CNN, and I used
bootstrap confidence intervals and McNemar tests to check whether differences are statistically significant. Finally I
explained the models with feature importance, SHAP and misclassification analysis."

### 2-minute detailed explanation
"My thesis has three parts — data, models and analysis.
**Data.** I downloaded the three datasets with a script that checks MD5 checksums, so I know my copies are identical to
the originals. In EDA I found that about {{MNIST_ZERO}} of MNIST pixels are zero and that 50 principal components keep
{{MNIST_PCA50}} of the variance. For superconductivity, there are no missing values, but there are 66 exact duplicate rows,
very strong multicollinearity — every feature has VIF above 10 — and only {{SC_UNIQUE}} unique formulas in 21,197 rows.
**Models.** For each image dataset I ran three stages: default models on raw pixels, default models after PCA, and tuned
models with PCA. Then I trained an ANN and a CNN in Keras with early stopping. For regression I trained 12 models,
including Ridge, Lasso and Elastic Net because of the multicollinearity, and tree ensembles.
**Results.** The CNN was best on both image datasets: {{MNIST_CNN_ACC}} and {{FASHION_CNN_ACC}}. The best classical model was
the RBF SVM with {{MNIST_SVM_ACC}} and {{FASHION_SVM_ACC}}. Every model lost accuracy on Fashion-MNIST, mostly by confusing
shirt, T-shirt, pullover and coat. PCA hurt all tree models, because trees split on single features and PCA rotates
the axes; it helped KNN and SVM on MNIST but not on Fashion-MNIST. For superconductivity, tree ensembles beat linear models by a large margin; {{BEST_REG}} had
test RMSE {{BEST_REG_RMSE}} K and R² {{BEST_REG_R2}}. Random K-fold CV gave a smaller error than group K-fold, which shows the
leakage problem.
**Analysis.** I used McNemar's test and the corrected t-test because one accuracy number can be misleading. SHAP showed that
thermal-conductivity and valence statistics drive the Tc predictions. Everything runs in a Streamlit app where you can draw a
digit and get predictions from every trained model."

---

## 2. Project architecture (explain it like this)

```
download_data.py ──► preprocessing.py ──► classification.py / regression.py / deep_learning.py
   (checksums)         (scaling, PCA,          (pipelines, RandomizedSearchCV,           │
                        group split,            ANN, CNN, early stopping)                │
                        correlation filter)                                               ▼
                                                     models/  (saved pipelines .joblib, .keras)
                                                     results/ (JSONL logs, predictions, CSVs)
                                                                 │
                     evaluation.py (metrics, bootstrap CI, McNemar, corrected t-test)
                     analysis.py + explainability.py (tables, figures, SHAP)
                                                                 │
                                    notebooks/ (6 executed notebooks)   streamlit_app/ (8 pages)
```
* **Why a modular `src/` package?** The same code is used by scripts, notebooks, tests and the app, so results are consistent.
* **Why JSONL logs?** Long runs can be resumed; each (stage, model) result is one line, and tables are generated from them.
* **Why save the full Pipeline?** The app then applies exactly the same preprocessing (PCA, scaler) as in training.

---

## 3. Challenges faced and how I solved them
1. **Limited compute (2 CPU cores, no GPU).** Hyper-parameter search on 60k images would take many hours. I tuned on a
   stratified 10k subset with 5-fold CV and then refitted the chosen settings on all 60k images. I disclosed this.
2. **Data leakage in superconductivity.** Same formula repeated up to 110 times. Solution: GroupShuffleSplit + GroupKFold.
3. **Multicollinearity.** VIF in the thousands. Solution: Ridge/Lasso/Elastic Net, a correlation filter, and careful
   interpretation of importance.
4. **Blocked dataset hosts.** The official MNIST and UCI servers were unreachable from my environment; I used mirrors and
   verified them with checksums / content hashes.
5. **Drawing canvas package broken with the new Streamlit version.** I wrote my own small canvas component.
6. **SVM has no probabilities.** For ROC-AUC I used decision scores; in the app I show a softmax of the scores and label it
   as a confidence score.
7. **A "tuned" gradient-boosting model was worse than the default.** The first cause was a sklearn default (early stopping
   switches on only above 10,000 rows, so the search and the refit behaved differently); after fixing it, the selected
   setting with no L2 regularisation was numerically unstable on 60k rows. I documented both runs and explained it with
   the Newton leaf formula w* = −G/(H + λ).
8. **AdaBoost with stumps failed on 10 classes** ({{MNIST_ADA_BASE}} on MNIST). Stumps are too weak for 10 classes; deeper
   base trees fixed it after tuning ({{MNIST_ADA_TUNED}}).

## 4. Limitations (say them before the interviewer does)
* Small random-search budget (6 configurations per image model); Bayesian optimisation could find better settings.
* CNN is small, no data augmentation, no CNN cross-validation (CPU cost).
* Superconductivity features only describe composition, not crystal structure; repeated formulas have conflicting Tc values.
* Errors are largest for high-Tc materials — the most interesting ones.
* Uploaded photos in the app differ from the training distribution, so predictions on them are less reliable.

---

## 5. 100 technical interview questions with answers

### A. Project and data (1–12)
1. **What problem does your thesis solve?** It builds and compares supervised models for image classification
   (MNIST, Fashion-MNIST) and regression (critical temperature of superconductors), with honest evaluation.
2. **Why these three datasets?** MNIST is easy and well known, Fashion-MNIST has the same format but is harder, and the
   superconductivity data is tabular, collinear and has repeated materials — so each tests something different.
3. **How big are the datasets?** MNIST and Fashion-MNIST: 60,000 train + 10,000 test images of 28×28 = 784 pixels, 10 classes.
   Superconductivity: 21,263 rows, 81 features, target critical_temp in kelvin.
4. **How did you verify the data?** MD5 checksums against the official values for the image files; shape checks and a
   content hash for the CSV files; assertions on labels and pixel ranges.
5. **Were there missing values?** No, in none of the datasets. I still checked and plotted it.
6. **Were there duplicates?** 66 exact duplicate rows in superconductivity (removed). More important: {{SC_REPEATED}} formulas
   appear more than once with identical features.
7. **Why did you use group-based splitting?** Rows with the same formula have identical features. If one copy is in train and
   another in test, the model just memorises it and the score is too optimistic.
8. **How much did random CV overestimate performance?** For {{LEAK_MODEL}}, random K-fold CV RMSE was {{LEAK_RANDOM}} K vs
   {{LEAK_GROUP}} K with GroupKFold.
9. **Is the class distribution balanced?** Fashion-MNIST exactly (6,000 per class); MNIST nearly (5,421 to 6,742).
10. **Why did you not remove outliers in Tc?** High Tc values are real cuprate superconductors, not errors. Removing them would
    bias the model.
11. **What is the target distribution in regression?** Right-skewed and bimodal; median 20 K, mean about 35 K, max 185 K.
12. **Which features correlate most with Tc?** Weighted std of thermal conductivity (r ≈ 0.72) positively, weighted mean
    valence (r ≈ −0.63) negatively.

### B. Preprocessing and leakage (13–22)
13. **What is data leakage?** When information from the test data (or from the future) influences training, making the
    evaluation over-optimistic.
14. **How did you prevent leakage?** Pipelines for every fitted transform, test set used only at the end, EDA on training
    data only, group splits for repeated formulas.
15. **Why is scaling pixels by 255 safe before splitting?** It is a fixed constant; it does not learn anything from the data.
16. **Why is StandardScaler not safe before splitting?** It learns the mean and std; fitting it on all data leaks test statistics.
17. **What does a scikit-learn Pipeline do?** Chains transforms and a model; `fit` fits each step on the training data and
    `predict` applies the same fitted steps. Inside CV it is refitted in every fold.
18. **Why flatten images for classical models?** They need a feature vector; 28×28 becomes 784 numbers.
19. **Why keep the 2-D shape for the CNN?** Convolutions need the neighbourhood structure of pixels.
20. **What is stratified splitting?** Each fold keeps the same class proportions as the full data.
21. **Why did you de-duplicate before splitting?** Duplicates would otherwise be counted twice and could end up on both sides.
22. **What is a correlation filter?** Drop one feature from every pair with |correlation| > 0.95, learned on training folds only.

### C. Algorithms and mathematics (23–52)
23. **Derive the OLS solution.** Minimise ‖y − Xβ‖². Gradient −2Xᵀ(y − Xβ) = 0 ⇒ XᵀXβ = Xᵀy ⇒ β = (XᵀX)⁻¹Xᵀy.
24. **What are the OLS assumptions?** Linearity, independent errors with mean 0 and constant variance, no perfect
    multicollinearity (for inference also normal errors).
25. **What is multicollinearity and why is it a problem?** Features are nearly linear combinations of each other; XᵀX is
    nearly singular, so coefficient variance σ²(XᵀX)⁻¹ explodes and coefficients become unstable.
26. **What is VIF?** VIF_j = 1/(1 − R_j²), where R_j² is from regressing feature j on the others. Above 10 is a warning sign.
27. **Ridge vs Lasso?** Ridge adds α‖β‖² — shrinks coefficients, never exactly zero, closed form (XᵀX + αI)⁻¹Xᵀy. Lasso adds
    α‖β‖₁ — can set coefficients exactly to zero (feature selection), solved by coordinate descent.
28. **Why does Lasso give zeros?** The L1 ball has corners on the axes; the optimum often touches a corner. Algebraically it is
    soft-thresholding: β = sign(z)(|z| − α)₊.
29. **What is Elastic Net?** L1 + L2 penalty; selects groups of correlated features together and is more stable than Lasso.
30. **What is the sigmoid function?** σ(z) = 1/(1 + e^(−z)), maps real numbers to (0, 1); σ′ = σ(1 − σ).
31. **What is softmax?** p_k = e^(z_k)/Σ_j e^(z_j); turns K scores into probabilities. For K = 2 it is the sigmoid.
32. **What is cross-entropy loss?** −Σ_k t_k log p_k, the negative log-likelihood of the true class. With softmax its gradient
    w.r.t. the logits is simply p − t.
33. **Why not use MSE for classification?** With sigmoid/softmax it gives a non-convex problem and weak gradients when the
    prediction is very wrong; cross-entropy is convex for logistic regression and gives strong gradients.
34. **What does C mean in logistic regression?** Inverse regularisation strength: small C = strong L2 penalty.
35. **How does KNN work?** Find the k closest training points (Euclidean distance) and take a majority vote (or average for
    regression). No training, but slow prediction.
36. **Why must features be scaled for KNN?** Distance is dominated by features with large ranges.
37. **What is the curse of dimensionality?** In high dimensions all points are far apart and distances become similar, so
    nearest neighbours are less meaningful. PCA helped my KNN.
38. **How does a decision tree choose a split?** It tries every feature and threshold and picks the one with the largest
    impurity decrease (Gini or entropy).
39. **Gini vs entropy?** Gini = 1 − Σp_k², entropy = −Σp_k log p_k. Both are 0 for pure nodes and maximal for uniform classes;
    they usually give similar trees; Gini is slightly faster.
40. **What is information gain?** Parent entropy minus the weighted average entropy of the children.
41. **Why do single trees overfit?** A fully grown tree can memorise every training point (training accuracy 1.0). My tree had
    test accuracy {{MNIST_DT_TEST}} on MNIST.
42. **What is bootstrap sampling?** Sampling n points with replacement; about 63.2% unique points per sample (1 − 1/e).
43. **What is bagging?** Train many models on bootstrap samples and average them; reduces variance.
44. **How is a random forest different from bagging?** Each split also considers only a random subset of features, which
    de-correlates the trees and reduces variance further: Var = ρσ² + (1 − ρ)σ²/B.
45. **What is boosting?** Models are trained sequentially, each focusing on the mistakes of the previous ones; reduces bias.
46. **How does AdaBoost work?** Increase weights of misclassified points; each learner gets a vote α = log((1 − err)/err) +
    log(K − 1) (SAMME).
47. **How does gradient boosting work?** Each new tree fits the negative gradient of the loss (the residuals for squared
    loss); prediction F_m = F_(m−1) + ν·h_m.
48. **What makes XGBoost special?** Second-order (Newton) step, L2 regularisation on leaf weights and a penalty per leaf,
    optimal leaf weight w* = −G/(H + λ), fast histogram split finding, row/column subsampling.
49. **Explain the SVM maximum margin idea.** Find the hyperplane with the largest distance to the closest points; minimise
    ½‖w‖² subject to y_i(wᵀx_i + b) ≥ 1.
50. **What is the soft margin and C?** Slack ξ_i allows violations; C trades margin width against violations (large C = less
    regularisation).
51. **Why is the SVM dual useful?** Data appear only as inner products, so we can use a kernel; only support vectors (α_i > 0)
    matter in the final model.
52. **What is the RBF kernel and γ?** K(x, x′) = exp(−γ‖x − x′‖²). Large γ = very local, wiggly boundary (overfitting risk);
    small γ = smooth boundary.

### D. Evaluation, cross-validation and tuning (53–67)
53. **Why do we need a separate test set?** To estimate performance on new data; it must not be used for any decision.
54. **What is k-fold cross-validation?** Split training data into k folds, train on k − 1 and validate on 1, rotate, average.
55. **Why stratified CV for classification?** Keeps class proportions in each fold, giving lower-variance estimates.
56. **What is GroupKFold?** All rows of a group (here a chemical formula) go to the same fold.
57. **GridSearchCV vs RandomizedSearchCV?** Grid tries every combination; random samples a fixed number. Random search is more
    efficient when only a few hyper-parameters matter (Bergstra & Bengio, 2012).
58. **Why did you tune on a 10k subset?** CPU budget. I then refitted on all 60k and tested on the full test set, and
    disclosed it.
59. **How did you choose the best model?** By cross-validation score, not by the test score.
60. **Accuracy vs F1?** Accuracy = correct/total. F1 = harmonic mean of precision and recall; macro-F1 treats every class equally.
61. **Precision vs recall?** Precision = TP/(TP + FP): of predicted positives, how many are right. Recall = TP/(TP + FN): of
    actual positives, how many we found.
62. **What is ROC-AUC?** Probability that a random positive gets a higher score than a random negative. For 10 classes I used
    one-vs-rest and averaged.
63. **MAE vs RMSE?** MAE is the average absolute error; RMSE squares errors first, so it penalises large errors more. Both in kelvin.
64. **What is R²?** 1 − SS_res/SS_tot: the fraction of variance explained. 0 means no better than predicting the mean.
65. **Why bootstrap confidence intervals?** A single test accuracy has sampling error; resampling the test set 1,000 times gives a 95% interval.
66. **What is McNemar's test?** Compares two classifiers on the same test set using only the points where they disagree:
    χ² = (|b − c| − 1)²/(b + c).
67. **Why a corrected t-test for CV?** CV folds share training data, so scores are correlated; Nadeau–Bengio inflate the variance
    by (1/k + n_test/n_train).

### E. Overfitting, bias–variance, PCA (68–77)
68. **What is overfitting?** Low training error but high test error — the model learned noise.
69. **What is underfitting?** High error on both training and test data — the model is too simple.
70. **How did you detect them?** Train–test gap and learning curves. E.g. decision tree train ≈ 1.0 vs test {{MNIST_DT_TEST}} on
    MNIST (overfitting); logistic regression has a small gap but lower accuracy (bias).
71. **Explain the bias–variance trade-off.** Expected error = noise + bias² + variance. Simple models: high bias; flexible
    models: high variance. Regularisation and ensembles balance them.
72. **What is PCA?** Projects data onto the directions of largest variance — the eigenvectors of the covariance matrix.
73. **Derive the first principal component.** Maximise wᵀSw with ‖w‖ = 1; Lagrangian gives Sw = λw; the variance is λ, so
    take the eigenvector with the largest eigenvalue.
74. **How many components did you keep?** 50 for the baseline; the search chose from {35, 50, 80}. 50 components keep
    {{MNIST_PCA50}} of MNIST variance.
75. **Did PCA help or hurt?** It depends on the model. It hurt every tree model on both datasets: trees split on one feature
    at a time, and PCA rotates the axes so simple pixel rules become oblique. On MNIST it helped KNN and SVM by removing
    noisy directions before computing distances; on Fashion-MNIST it was neutral for KNN and slightly hurt the SVM, because
    the dropped low-variance directions carry fine texture details. It always made training much faster.
76. **Is PCA supervised?** No. Maximum variance is not necessarily maximum class separation; that is why I tuned the number
    of components by CV.
77. **Should PCA be fitted before the train/test split?** No — that is leakage. I put PCA inside the Pipeline.

### F. Deep learning (78–87)
78. **Describe your ANN.** 784 → 256 → 128 → 10, ReLU, dropout 0.2, softmax, Adam, cross-entropy, early stopping.
79. **Describe your CNN.** Two blocks of 3×3 convolution + ReLU + 2×2 max-pooling (32 and 64 filters), dense 128, dropout, softmax.
    About 422k parameters.
80. **Why does a CNN beat an MLP on images?** Local filters and weight sharing exploit pixel neighbourhoods and make the model
    translation-equivariant with far fewer parameters per layer.
81. **What is pooling?** Takes the max (or average) over small windows; reduces size and gives small translation invariance.
82. **What is backpropagation?** Chain rule applied layer by layer from the output backwards: δ^(l) = (W^(l+1)ᵀδ^(l+1)) ⊙ g′(z^(l)).
83. **What is the Adam optimiser?** Gradient descent with momentum (moving average of gradients) and per-parameter step sizes
    (moving average of squared gradients), with bias correction.
84. **What is dropout?** Randomly turns off neurons during training; acts like averaging many sub-networks; reduces overfitting.
85. **What is early stopping?** Stop when validation loss stops improving and restore the best weights.
86. **Why ReLU instead of sigmoid?** ReLU does not saturate for positive inputs, so gradients do not vanish; it is cheap.
87. **How many epochs did your CNN train?** {{MNIST_CNN_EPOCHS}} on MNIST and {{FASHION_CNN_EPOCHS}} on Fashion-MNIST, chosen by early stopping.

### G. Python and code (88–95)
88. **How did you make results reproducible?** Fixed seed 42 everywhere, pinned library versions, saved models and logs.
89. **How do you save and load models?** joblib for scikit-learn/XGBoost pipelines (`joblib.dump(pipe, path)`), `.keras` files
    for neural networks.
90. **What does `RandomizedSearchCV(..., refit=False)` do in your code?** It only searches; I refit the best setting myself on the
    full 60k training set.
91. **How did you compute ROC-AUC for SVM?** From `decision_function` scores, one AUC per class (one-vs-rest), then averaged.
92. **Why `n_jobs=-1`?** Use all CPU cores for parallel folds/trees.
93. **How did you test your code?** pytest unit tests (data shapes, leakage rules, metrics, preprocessing) and Streamlit AppTest
    smoke tests that load every page.
94. **What is the difference between `fit`, `transform` and `predict`?** `fit` learns parameters, `transform` applies a fitted
    transformer, `predict` applies a fitted model.
95. **How does your app preprocess a drawn digit?** Invert if needed, crop the bounding box, resize to fit 20×20, place in a
    28×28 frame centred by centre of mass — the same way MNIST was built.

### H. Deployment and practice (96–100)
96. **How did you deploy the models?** Streamlit app that loads the saved pipelines with caching (`st.cache_resource`).
97. **How would you deploy it publicly?** Push to GitHub, connect to Streamlit Community Cloud (or Docker on a VM); large model
    files go to Git LFS or are rebuilt by the training scripts.
98. **What happens if a user uploads a strange photo?** It is outside the training distribution; the model may be confidently
    wrong. The app shows a warning.
99. **How would you improve the project?** Data augmentation, deeper CNN, Bayesian optimisation, probability calibration,
    conformal prediction intervals for Tc, structure-aware materials features.
100. **Which model would you put in production for Fashion-MNIST and why?** The CNN for accuracy; if the device has no GPU and
     latency matters, the SVM on PCA features is a good, simpler alternative. The decision depends on constraints, not just accuracy.

---

## 6. Explanation of every major code component
| File | What it does | One line to say in an interview |
|---|---|---|
| `src/download_data.py` | Downloads data, checks MD5 / content hash, reads IDX files | "I verify that my data are exactly the published data." |
| `src/config.py` | Seed, folds, PCA size, subsets | "All settings in one place for reproducibility." |
| `src/preprocessing.py` | Loading, scaling, group split, correlation filter | "Every learned transform is a sklearn transformer, so it can sit in a Pipeline." |
| `src/eda.py` | All EDA plots | "EDA functions return figures and the numbers behind them." |
| `src/classification.py` | 9 classical classifiers, search spaces, 3 stages | "Baseline raw → baseline PCA → tuned, all logged." |
| `src/regression.py` | 11 regressors, feature studies, leakage study | "GroupKFold everywhere because formulas repeat." |
| `src/deep_learning.py` | Keras ANN, CNN, ANN regressor | "Early stopping on a validation split of the training data." |
| `src/evaluation.py` | Metrics, bootstrap CI, McNemar, corrected t-test | "I don't trust a single accuracy number." |
| `src/analysis.py` | Result tables, comparison plots, learning curves | "Tables are generated from logs, not typed by hand." |
| `src/explainability.py` | Importance, permutation importance, SHAP, occlusion | "I explain what the models use and where they fail." |
| `src/prediction.py` | Load models, preprocess uploads, predict | "The app and tests share this inference code." |
| `streamlit_app/` | 8-page dashboard | "Draw a digit and compare 11 models live." |
| `tests/` | Unit + smoke tests | "Tests catch leakage-rule and preprocessing bugs." |

---

## 7. Hinglish explanations of difficult concepts

**Data leakage:** "Leakage matlab test data ki koi bhi information training ke time model tak pahunch jaaye. Jaise exam se
pehle question paper leak ho jaaye — marks achhe aayenge, lekin asli knowledge nahi hai. Isliye maine scaler aur PCA ko
Pipeline ke andar rakha, taaki woh sirf training folds par fit ho."

**Cross-validation:** "Data ko 5 hisson mein baanto. Har baar 4 hisson par train karo aur 1 par check karo, phir average
lo. Ek hi split par bharosa karne se result luck par depend karta hai; 5-fold se estimate zyada stable hota hai."

**GroupKFold:** "Ek hi material ka formula dataset mein kai baar aata hai, same features ke saath. Agar ek copy train mein
aur doosri test mein ho, to model sirf yaad karke sahi answer de dega. GroupKFold poore group ko ek hi side rakhta hai."

**Bias–variance:** "Bias matlab model bahut simple hai, pattern hi nahi pakad pa raha — underfitting. Variance matlab model
training data ke noise ko bhi ratt leta hai — overfitting. Achha model dono ke beech balance banata hai."

**Regularisation (Ridge/Lasso):** "Coefficients ko bahut bada hone se rokne ke liye penalty lagate hain. Ridge sabko thoda
chhota karta hai, Lasso kuch ko bilkul zero kar deta hai — yaani feature selection bhi ho jaata hai."

**PCA:** "PCA data ko naye axes par ghuma deta hai jahan variance sabse zyada hai. 784 pixels ki jagah 50 numbers mein
zyada-tar information aa jaati hai. Lekin trees ke liye yeh nuksaan karta hai, kyunki tree ek-ek feature par split karta hai."

**SVM and kernel:** "SVM do classes ke beech sabse chauda gap (margin) dhoondhta hai. Kernel trick se hum bina features
explicitly banaye high-dimensional space mein kaam kar lete hain — sirf similarity K(x, x′) chahiye."

**Bagging vs boosting:** "Bagging mein bahut saare models parallel mein alag-alag bootstrap samples par train hote hain aur
unka average lete hain — variance kam hota hai. Boosting mein models ek ke baad ek aate hain, har naya model pichhli
galtiyon ko sudharta hai — bias kam hota hai."

**Backpropagation:** "Output par error nikaalo, phir chain rule se peeche ki taraf har layer ka gradient nikaalo. Har weight
ko pata chal jaata hai ki usse kitna badalna hai taaki loss kam ho."

**Convolution:** "Ek chhota 3×3 filter poori image par slide karta hai aur har jagah same weights use karta hai. Isse
model edges aur shapes pakadta hai, aur image thodi shift ho jaaye to bhi pehchaan leta hai."

**McNemar test:** "Do models ko same test set par compare karte hain, sirf un images ko dekhte hain jahan dono alag answer
dete hain. Agar ek model in disagreements mein bahut zyada baar sahi hai, to difference significant hai."

**SHAP:** "Game theory ka Shapley value — har feature ne prediction mein kitna contribution diya, fair tarike se baanta jaata
hai. Sab contributions ka sum = prediction minus average prediction."
