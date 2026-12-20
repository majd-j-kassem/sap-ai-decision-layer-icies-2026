"""Three splits, each with a train / calibration / test part. Parts are arrays of positional row indices."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def item_split(y, seed, test_size, cal_fraction_of_total):
    """ICIES-style random item split. The first call is the exact ICIES call, so the test rows are identical to
    the conference paper; the calibration part is then carved out of the ICIES training part."""
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    cal_frac = cal_fraction_of_total / (1 - test_size)
    train, cal = train_test_split(rest, test_size=cal_frac, stratify=np.asarray(y)[rest], random_state=seed)
    return {"train": np.sort(train), "cal": np.sort(cal), "test": np.sort(test)}


def order_split(order_ids, seed, fractions):
    """Grouped by order id: whole orders go to one part. Fractions are fractions of ORDERS."""
    order_ids = np.asarray(order_ids)
    uniq = np.unique(order_ids)
    perm = np.random.default_rng(seed).permutation(uniq)
    n = len(perm)
    n_tr = int(round(fractions["train"] * n))
    n_ca = int(round(fractions["cal"] * n))
    part_of = {}
    for o in perm[:n_tr]: part_of[o] = 0
    for o in perm[n_tr:n_tr + n_ca]: part_of[o] = 1
    for o in perm[n_tr + n_ca:]: part_of[o] = 2
    code = pd.Series(order_ids).map(part_of).to_numpy()
    return {k: np.flatnonzero(code == i) for i, k in enumerate(["train", "cal", "test"])}


def temporal_split(order_ids, timestamps, fractions):
    """Sorted by (order timestamp, order id); cut at ORDER boundaries so no order is split across parts.
    Fractions are fractions of ROWS (cut at the first order boundary at or after the target share)."""
    df = pd.DataFrame({"o": np.asarray(order_ids), "t": np.asarray(timestamps)})
    per_order = df.groupby("o").agg(t=("t", "min"), n=("t", "size")).reset_index().sort_values(["t", "o"])
    cum = per_order["n"].cumsum().to_numpy() / per_order["n"].sum()
    part = np.where(cum <= fractions["train"] + 1e-12, 0, np.where(cum <= fractions["train"] + fractions["cal"] + 1e-12, 1, 2))
    part_of = dict(zip(per_order["o"], part))
    code = df["o"].map(part_of).to_numpy()
    return {k: np.flatnonzero(code == i) for i, k in enumerate(["train", "cal", "test"])}


def make_splits(df, cfg, kind):
    d, s = cfg["data"], cfg["splits"][kind]
    if kind == "item":
        return item_split(df[d["target"]].to_numpy(), cfg["seed"], s["test_size"], s["cal_fraction_of_total"])
    if kind == "order":
        return order_split(df[d["order_id"]].to_numpy(), cfg["seed"], s["fractions"])
    if kind == "temporal":
        return temporal_split(df[d["order_id"]].to_numpy(), df["_order_ts"].to_numpy(), s["fractions"])
    raise ValueError(kind)


def split_summary(df, parts, cfg, kind):
    d = cfg["data"]
    rows = []
    train_orders = set(df.iloc[parts["train"]][d["order_id"]])
    for name, idx in parts.items():
        sub = df.iloc[idx]
        rows.append({"share_orders_also_in_train": (float(sub[d["order_id"]].drop_duplicates().isin(train_orders).mean()) if name != "train" else float("nan")),"split": kind, "part": name, "n_rows": len(idx), "n_orders": sub[d["order_id"]].nunique(),
                     "late_rate": sub[d["target"]].mean(),
                     "first_order_date": sub["_order_ts"].min(), "last_order_date": sub["_order_ts"].max()})
    out = pd.DataFrame(rows)
    out["row_share"] = out["n_rows"] / out["n_rows"].sum()
    return out
