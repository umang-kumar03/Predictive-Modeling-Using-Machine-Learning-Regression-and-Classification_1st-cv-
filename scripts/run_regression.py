"""Train/evaluate the 12 regression models (11 sklearn/XGBoost + Keras ANN) on Superconductivity.
Usage: python scripts/run_regression.py   (resumable)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.regression import run_regression_experiments
from src.deep_learning import run_ann_regression

if __name__ == "__main__":
    run_regression_experiments()
    run_ann_regression()
