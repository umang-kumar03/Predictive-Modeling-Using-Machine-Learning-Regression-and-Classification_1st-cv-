"""Central experiment configuration: every script reads its settings from here,
so every experiment can be reproduced exactly."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "datasets")
MODEL_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "visualizations")

SEED = 42                 # global random seed (numpy, sklearn, keras)
CV_FOLDS = 5              # k in k-fold cross-validation
PCA_COMPONENTS = 50       # PCA dimension used for the "with PCA" image experiments
TUNE_SUBSET = 10_000      # stratified training subset used ONLY for hyper-parameter search (images)
TRAIN_EVAL_SUBSET = 10_000  # stratified training subset used to report training accuracy (images)
SEARCH_ITER = 6           # RandomizedSearchCV iterations per model (images)
REG_SEARCH_ITER = 10      # RandomizedSearchCV iterations per model (regression)
REG_TEST_SIZE = 0.20      # fraction of material GROUPS held out as the regression test set
N_JOBS = -1               # use all CPU cores

MNIST_CLASSES = [str(i) for i in range(10)]
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

for d in (MODEL_DIR, RESULTS_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)
