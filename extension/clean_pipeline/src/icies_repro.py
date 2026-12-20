"""Recompute the ICIES 3.40 % saving under its real conditions, and under corrected ones, with the same cost code."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .costs import summarize_saving


def _icies_pipeline(cfg):
    a = cfg["feature_set_A"]
    pre = ColumnTransformer([
        ("categorical", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                  ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), a["categorical"]),
        ("numeric", Pipeline([("imp", SimpleImputer(strategy="median"))]), a["numeric"])])
    params = dict(cfg["icies_reproduction"]["lgbm"])
    return Pipeline([("preprocessor", pre), ("model", LGBMClassifier(random_state=cfg["seed"], n_jobs=-1, verbosity=-1, **params))])


def icies_reproduction(df, parts_item, cfg, clean_rows):
    """clean_rows: list of (label, p, y, low, high) coming from the clean pipeline (train-only models, test rows)."""
    a = cfg["feature_set_A"]; feats = a["categorical"] + a["numeric"]
    X, y = df[feats], df[cfg["data"]["target"]].to_numpy()
    served = _icies_pipeline(cfg).fit(X, y)                      # ICIES: fitted on ALL rows (scripts/09 line 372)
    p_all = served.predict_proba(X)[:, 1]
    test = parts_item["test"]
    pol = cfg["icies_reproduction"]["policy"]; main = cfg["policy"]["main"]
    rows = []
    def add(label, rows_desc, model_desc, p, yy, lo, hi):
        rows.append({"condition": label, "rows": rows_desc, "model": model_desc, "low": lo, "high": hi, **summarize_saving(p, yy, lo, hi, cfg)})
    add("ICIES as published (real conditions)", "all rows", "served: fitted on all rows", p_all, y, pol["low"], pol["high"])
    add("same model and policy, test rows only", "item-split test rows", "served: fitted on all rows (saw these rows)", p_all[test], y[test], pol["low"], pol["high"])
    add("same model, paper policy", "all rows", "served: fitted on all rows", p_all, y, main["low"], main["high"])
    for label, p, yy, lo, hi in clean_rows:
        add(label, "item-split test rows", "clean: LightGBM set A, train part only, uncalibrated", p, yy, lo, hi)
    out = pd.DataFrame(rows)
    ref = Path(cfg["_dir"]) / cfg["icies_reproduction"]["committed_model_path"]
    note = "committed model not found; no cross-check"
    if ref.exists():
        import joblib
        d = np.abs(joblib.load(ref.resolve()).predict_proba(X)[:, 1] - p_all).max()
        note = f"max |p(refit from config) - p(committed models/lightgbm_model.joblib)| over all rows = {d:.3g}"
    out.attrs["crosscheck"] = note
    return out
