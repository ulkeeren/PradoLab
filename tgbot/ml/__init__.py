"""Gradient-boosted classifiers (XGBoost, LightGBM) on our own bars, for learning and research.

features.py (causal inputs) + labels.py (triple barrier) -> dataset.py (samples, purged time splits) -> train.py
(CV against baselines, importance, holdout, backtest with costs) -> tracking.py (MLflow runs, Model Registry);
tune.py searches hyperparameters with Optuna. models.py, train.py, tracking.py and tune.py need the packages in
requirements-ml.txt; features, labels, datasets and the CLI's `dataset` command work without them.
"""
