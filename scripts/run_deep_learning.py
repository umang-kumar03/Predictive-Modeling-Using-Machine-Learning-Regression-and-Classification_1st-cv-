"""Train ANN and CNN classifiers on MNIST and Fashion-MNIST.
Usage: python scripts/run_deep_learning.py [mnist] [fashion_mnist] [--no-ann-cv]
In Colab select a GPU runtime first; Keras then uses the GPU automatically."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.deep_learning import run_deep_classification

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for ds in (args or ["mnist", "fashion_mnist"]):
        run_deep_classification(ds, ann_cv="--no-ann-cv" not in sys.argv)
