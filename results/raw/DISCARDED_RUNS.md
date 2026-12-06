# Discarded gradient-boosting runs (kept for transparency)

The "Gradient Boosting" (HistGradientBoostingClassifier) image experiments were run three times. Only the third run is in
`mnist_classical.jsonl` / `fashion_mnist_classical.jsonl` and in every table. The console logs of all runs are kept:
`results/log_classification.txt` (run 1), `results/log_classification2.txt` (run 2), `results/log_classification3.txt` (run 3).

| Run | Setting | MNIST baseline raw | MNIST baseline PCA | MNIST tuned PCA | Why discarded |
|---|---|---|---|---|---|
| 1 | `early_stopping="auto"` (sklearn default) | 0.9779 | 0.9661 | 0.9460 (CV 0.9414) | early stopping off in the 8k-row CV folds but on in the 60k refit -> tuned `max_iter` not comparable |
| 2 | `early_stopping=False` | 0.9790 | 0.9666 | 0.8423 (CV 0.9414; train acc 0.8829) | selected config (lr 0.1, 300 iter, l2 = 0) diverged on 60k: training accuracy fell, staged accuracy peaked near iteration 100 |
| 3 | `early_stopping=True` in every stage (final) | see tables | see tables | see tables | - |

Fashion-MNIST gradient boosting was only run with the final setting.
The tuned configuration in runs 1 and 2 was the same: `pca__n_components=80, max_leaf_nodes=15, max_iter=300, learning_rate=0.1, l2_regularization=0.0`.
