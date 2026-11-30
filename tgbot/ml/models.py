"""XGBoost / LightGBM binary classifiers behind one small interface, plus the baselines they must beat.

The libraries are imported inside the functions, so the rest of tgbot (and the UI) runs without them. A fitted
model keeps only the trees up to the best early-stopping round, so predictions, SHAP values, gain and the saved file
all describe the same model. Files use the libraries' own formats (XGBoost JSON, LightGBM text), never pickle.
"""
import importlib.util
import os

import numpy as np

LIBS = {"xgboost": "xgboost", "lightgbm": "lightgbm", "scikit-learn": "sklearn"}
FILES = {"xgboost": "model.json", "lightgbm": "model.txt"}
THREADS = max(1, (os.cpu_count() or 2) // 2)  # leave cores for the live recorder on the same machine
SETUP = ("py -3.14 -m venv .venv\n.venv\\Scripts\\python -m pip install -r requirements-ml.txt\n"
         ".venv\\Scripts\\python -m tgbot.ui --root E:\\tgdata")


def missing() -> list[str]:
    """ML packages that are not installed in this interpreter."""
    return [pkg for pkg, mod in LIBS.items() if importlib.util.find_spec(mod) is None]


def require():
    gone = missing()
    if gone:
        raise ValueError(f"training needs {', '.join(gone)}: run the UI or CLI from the project venv\n{SETUP}")


class Model:
    def __init__(self, kind: str, booster, names: list, curve: dict | None = None):
        self.kind, self.booster, self.names = kind, booster, list(names)
        self.curve = curve or {}  # {"train": [...], "valid": [...], "trees": best number of trees}

    def _x(self, X):
        if self.kind == "xgboost":
            import xgboost as xgb
            return xgb.DMatrix(np.asarray(X, dtype=float), feature_names=self.names, nthread=THREADS)
        return np.asarray(X, dtype=float)

    def predict(self, X) -> np.ndarray:
        """P(label = 1) per row."""
        return np.asarray(self.booster.predict(self._x(X)), dtype=float)

    def contribs(self, X) -> np.ndarray:
        """TreeSHAP values in log-odds, rows x (features + 1); the last column is the bias. Each row sums to the
        model's log-odds for that row."""
        if self.kind == "xgboost":
            return self.booster.predict(self._x(X), pred_contribs=True)
        return np.asarray(self.booster.predict(self._x(X), pred_contrib=True))

    def gain(self) -> np.ndarray:
        """Total loss reduction of the splits on each feature."""
        if self.kind == "xgboost":
            score = self.booster.get_score(importance_type="total_gain")
            return np.array([score.get(n, 0.0) for n in self.names])
        return np.asarray(self.booster.feature_importance(importance_type="gain"), dtype=float)

    def save(self, folder) -> str:
        name = FILES[self.kind]
        self.booster.save_model(os.path.join(folder, name))
        return name

    @classmethod
    def load(cls, path, kind: str | None = None) -> "Model":
        kind = kind or next(k for k, f in FILES.items() if str(path).endswith(f))
        if kind == "xgboost":
            import xgboost as xgb
            b = xgb.Booster(model_file=str(path))
            b.set_param({"nthread": THREADS})
            return cls(kind, b, b.feature_names)
        import lightgbm as lgb
        b = lgb.Booster(model_file=str(path))
        return cls(kind, b, b.feature_name())


def fit(kind: str, X, y, X_val, y_val, cfg: dict, names: list) -> Model:
    """Boosted trees on (X, y), early-stopped on (X_val, y_val); `cfg` holds the config.PARAMS values."""
    rounds, patience, seed = cfg["n_estimators"], cfg["early_stopping_rounds"], cfg["seed"]
    if kind == "xgboost":
        import xgboost as xgb
        params = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
                  "eta": cfg["learning_rate"], "max_depth": cfg["max_depth"], "min_child_weight": cfg["min_child_weight"],
                  "subsample": cfg["subsample"], "colsample_bytree": cfg["colsample"], "alpha": cfg["reg_alpha"],
                  "lambda": cfg["reg_lambda"], "seed": seed, "nthread": THREADS}
        d_fit = xgb.DMatrix(X, y, feature_names=names, nthread=THREADS)
        d_val = xgb.DMatrix(X_val, y_val, feature_names=names, nthread=THREADS)
        hist = {}
        b = xgb.train(params, d_fit, rounds, evals=[(d_fit, "train"), (d_val, "valid")],
                      early_stopping_rounds=patience, evals_result=hist, verbose_eval=False)
        trees = b.best_iteration + 1
        curve = {"train": hist["train"]["logloss"], "valid": hist["valid"]["logloss"], "trees": trees}
        return Model(kind, b[:trees], names, curve)
    if kind == "lightgbm":
        import lightgbm as lgb
        params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": cfg["learning_rate"],
                  "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_data_in_leaf"],
                  "bagging_fraction": cfg["subsample"], "bagging_freq": 1 if cfg["subsample"] < 1 else 0,
                  "feature_fraction": cfg["colsample"], "lambda_l1": cfg["reg_alpha"], "lambda_l2": cfg["reg_lambda"],
                  "seed": seed, "deterministic": True, "force_row_wise": True, "num_threads": THREADS,
                  "verbose": -1}
        d_fit = lgb.Dataset(X, y, feature_name=names, free_raw_data=False)
        d_val = lgb.Dataset(X_val, y_val, reference=d_fit, free_raw_data=False)
        hist = {}
        b = lgb.train(params, d_fit, rounds, valid_sets=[d_fit, d_val], valid_names=["train", "valid"],
                      callbacks=[lgb.early_stopping(patience, verbose=False), lgb.record_evaluation(hist)])
        trees = b.best_iteration or b.current_iteration()
        curve = {"train": hist["train"]["binary_logloss"], "valid": hist["valid"]["binary_logloss"], "trees": trees}
        return Model(kind, lgb.Booster(model_str=b.model_to_string(num_iteration=trees)), names, curve)
    raise ValueError(f"unknown model {kind!r}")


def logistic(X, y, X_test) -> np.ndarray:
    """Baseline: L2 logistic regression on standardised features (a linear model of the same inputs)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return m.fit(X, y).predict_proba(X_test)[:, 1]


def scores(y, p) -> dict:
    """Log loss (lower = better; ln 2 = 0.693 for a coin flip), ROC AUC (0.5 = no skill), Brier score (mean squared
    error of the probability) and accuracy at p > 0.5."""
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    if not len(y):
        return {"logloss": None, "auc": None, "brier": None, "accuracy": None, "n": 0}
    return {"logloss": float(log_loss(y, p, labels=[0, 1])),
            "auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None,
            "brier": float(brier_score_loss(y, p)), "accuracy": float(np.mean((p > 0.5) == y)), "n": len(y)}
