"""Train and evaluate the 9 classical classifiers.
Usage:  python scripts/run_classification.py mnist
        python scripts/run_classification.py fashion_mnist
Re-running skips finished (stage, model) pairs, so the run can be resumed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.classification import run_classical_experiments

if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["mnist", "fashion_mnist"]):
        run_classical_experiments(ds)
