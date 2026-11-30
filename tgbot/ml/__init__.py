"""Gradient-boosted classifiers (XGBoost, LightGBM) on our own bars, for learning and research.

features.py (causal inputs) + labels.py (triple barrier) -> dataset.py (samples, purged time splits) -> train.py
(CV against baselines, importance, holdout, backtest with costs) -> registry.py (<root>/ml/runs/). models.py and
train.py need the packages in requirements-ml.txt; everything else, the CLI's dataset/runs/show and the UI's ML tab
work without them.
"""
