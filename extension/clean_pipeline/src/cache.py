"""Prediction cache: raw model outputs per (split, feature set, model), fitted once and reused (never retrained by later tasks).
The key hashes everything that influences the fit (config sections, data size), so a stale cache is refitted, not reused."""
import hashlib, json
from pathlib import Path

import numpy as np

from . import models as M, splits as SP


def _key(cfg, split, fs, model, n_rows, smoke):
    blob = json.dumps({k: cfg.get(k) for k in ("seed", "models", "preprocessing", "splits", "class_weights", "feature_set_A", "columns")}, sort_keys=True, default=str)
    return hashlib.sha256(f"{blob}|{split}|{fs}|{model}|{n_rows}|{smoke}".encode()).hexdigest()[:16]


def get_predictions(df, cfg, split, fs, model_key, num, cat, smoke=False, cache_dir=None, log=print):
    """Returns dict(p_train_prior, p_cal, p_te, ca, te, pi). Fits only on a cache miss."""
    cdir = Path(cache_dir or Path(cfg["_dir"]) / cfg["task3"]["cache_dir"]); cdir.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if smoke else ""
    f = cdir / f"{tag}{split}_{fs}_{model_key}.npz"
    key = _key(cfg, split, fs, model_key, len(df), smoke)
    if f.exists():
        z = np.load(f)
        if str(z["key"]) == key:
            return {k: z[k] for k in ("p_cal", "p_te", "ca", "te", "pi")}
    parts = SP.make_splits(df, cfg, split); tr, ca, te = parts["train"], parts["cal"], parts["test"]
    y = df[cfg["data"]["target"]].to_numpy(); X = df[num + cat]
    model = M.finalize_for_prediction(M.make_model(model_key, num, cat, cfg, smoke=smoke).fit(X.iloc[tr], y[tr]))
    out = dict(p_cal=model.predict_proba(X.iloc[ca])[:, 1], p_te=model.predict_proba(X.iloc[te])[:, 1], ca=ca, te=te, pi=float(y[tr].mean()))
    np.savez_compressed(f, key=key, **out)
    log(f"  cache miss -> fitted and saved {f.name}")
    return out
