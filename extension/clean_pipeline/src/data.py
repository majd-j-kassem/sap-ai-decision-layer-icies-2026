"""Data loading, derived date parts, feature sets and the feature-availability table."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(open(path))
    cfg["_dir"] = str(path.parent)
    return cfg


def load_raw(cfg, n_orders=None):
    """Load DataCo once. Adds order-date parts known at order time. Optional order subsample (smoke tests)."""
    d = cfg["data"]
    df = pd.read_csv((Path(cfg["_dir"]) / d["path"]).resolve(), encoding=d["encoding"])
    ts = pd.to_datetime(df[d["order_date"]], format=d["date_format"])
    df["_order_ts"] = ts
    df["order_weekday"] = ts.dt.dayofweek.astype(str)
    df["order_month"] = ts.dt.month.astype(str)
    df["order_hour"] = ts.dt.hour.astype(str)
    df["order_dom"] = ts.dt.day.astype(float)
    if n_orders:
        rng = np.random.default_rng(cfg["seed"])
        ids = df[d["order_id"]].unique()
        keep = rng.choice(ids, size=min(n_orders, len(ids)), replace=False)
        df = df[df[d["order_id"]].isin(keep)]
    return df.reset_index(drop=True)


def availability_table(cfg, df_columns=None):
    """One row per column: known at order time? + reason, role, membership of feature sets A and B."""
    rows = []
    a = cfg["feature_set_A"]
    a_cols = set(a["categorical"]) | set(a["numeric"])
    for c in cfg["columns"]:
        in_b = c["role"] == "feature" and bool(c["known"])
        rows.append({"column": c["name"], "known_at_order_time": "yes" if c["known"] else "no",
                     "role": c["role"], "reason": c["reason"],
                     "feature_kind": c.get("kind", ""),
                     "in_feature_set_A": c["name"] in a_cols, "in_feature_set_B": in_b})
    t = pd.DataFrame(rows)
    if df_columns is not None:
        missing = [c for c in df_columns if not c.startswith("_") and c not in set(t["column"])]
        if missing:
            raise ValueError(f"columns without an availability decision: {missing}")
    bad = t[t.in_feature_set_A & ~t.in_feature_set_B]
    if len(bad):
        raise ValueError(f"set A contains non-available/non-feature columns: {bad.column.tolist()}")
    return t


def feature_lists(cfg, which):
    """(numeric, categorical) column lists of feature set 'A' or 'B'."""
    if which == "A":
        a = cfg["feature_set_A"]
        return list(a["numeric"]), list(a["categorical"])
    t = availability_table(cfg)
    b = t[t.in_feature_set_B]
    return (b[b.feature_kind == "num"].column.tolist(), b[b.feature_kind == "cat"].column.tolist())
