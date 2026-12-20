"""Learned models (logistic regression, random forest, one LightGBM config) and two baselines."""
import numpy as np
from . import data as D
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric, categorical, cfg):
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                          min_frequency=cfg["preprocessing"]["ohe_min_frequency"]))])
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    parts = []
    if categorical: parts.append(("cat", cat, categorical))
    if numeric: parts.append(("num", num, numeric))
    return ColumnTransformer(parts, sparse_threshold=1.0)


class TupleLookup:
    """Late rate of the exact feature tuple seen in training; unseen tuples get the training base rate."""
    def fit(self, X, y):
        h = pd.util.hash_pandas_object(X, index=False).to_numpy()
        s = pd.Series(np.asarray(y, float)).groupby(h).mean()
        self.rate_, self.base_ = s, float(np.mean(y))
        return self

    def predict_proba(self, X):
        h = pd.util.hash_pandas_object(X, index=False).to_numpy()
        p = pd.Series(h).map(self.rate_).fillna(self.base_).to_numpy()
        return np.c_[1 - p, p]


class ShipModeRule:
    """Late rate of the shipping mode in training (a four-valued rule)."""
    def __init__(self, col="Shipping Mode"): self.col = col
    def fit(self, X, y):
        self.rate_ = pd.Series(np.asarray(y, float)).groupby(X[self.col].to_numpy()).mean()
        self.base_ = float(np.mean(y)); return self
    def predict_proba(self, X):
        p = X[self.col].map(self.rate_).fillna(self.base_).to_numpy(float)
        return np.c_[1 - p, p]


def model_keys(cfg):
    learned = [f"{m}_{w}" for m in ("lr", "rf", "lgbm") for w in cfg["class_weights"]]
    return learned + list(cfg["baselines"])


def make_model(key, numeric, categorical, cfg, smoke=False):
    seed = cfg["seed"]
    if key == "lookup": return TupleLookup()
    if key == "shipmode_rule":
        pl = D.plugin(cfg)
        return pl.RuleByColumn() if pl is not None and hasattr(pl, "RuleByColumn") else ShipModeRule()
    name, weight = key.split("_")
    cw = "balanced" if weight == "balanced" else None
    mc = dict(cfg["models"][name])
    if smoke:
        if name == "rf": mc["n_estimators"] = cfg["smoke"]["rf_trees"]
        if name == "lgbm": mc["n_estimators"] = cfg["smoke"]["lgbm_trees"]
    if name == "lr":
        est = LogisticRegression(C=mc["C"], max_iter=mc["max_iter"], class_weight=cw, random_state=seed)
    elif name == "rf":
        est = RandomForestClassifier(class_weight=cw, random_state=seed, **mc)
    else:
        est = LGBMClassifier(class_weight=cw, random_state=seed, verbosity=-1, **mc)
    return Pipeline([("prep", build_preprocessor(numeric, categorical, cfg)), ("model", est)])


def finalize_for_prediction(model):
    """Random forests average trees across threads in a non-deterministic order, which changes the last bits of the
    probabilities between runs (and, through ties, isotonic fits). Predict single-threaded so results are bitwise reproducible."""
    est = getattr(model, "named_steps", {}).get("model")
    if est is not None and hasattr(est, "n_jobs"):
        est.set_params(n_jobs=1)
    return model
