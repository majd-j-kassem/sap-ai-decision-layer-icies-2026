"""Evaluate one (split, feature set, model, calibration) cell on the TEST rows: metrics, calibration, policy grid, costs.
Every statistic is a function of weighted column sums W @ V, so its grouped-bootstrap CI comes from the same matrix."""
import numpy as np

from .calibration import local_gap, reliability_table
from .costs import baseline_costs, per_row_savings
from .metrics import Cols, ratio, weighted_auc_ap
from .policy import BANDS, assign_band, grid_policies


def _put(row, name, summ):
    row[name], row[name + "_lo"], row[name + "_hi"] = summ


def evaluate_cell(key, p, y, boot, cfg):
    """key: dict(split, feature_set, model, calibration). Returns dict of row-lists + arrays for paired comparisons."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    cal = cfg["calibration"]; nb = cal["ece_bins"]
    cols = Cols()
    cols.add("one", np.ones_like(p)); cols.add("brier", (p - y) ** 2)
    b = np.minimum((p * nb).astype(int), nb - 1)
    for i in range(nb):
        m = (b == i).astype(float); cols.add(f"ece_n{i}", m); cols.add(f"ece_p{i}", m * p); cols.add(f"ece_y{i}", m * y)
    for t in cal["local_thresholds"]:
        m = (np.abs(p - t) <= cal["local_window"]).astype(float)
        cols.add(f"loc{t}_n", m); cols.add(f"loc{t}_p", m * p); cols.add(f"loc{t}_y", m * y)
    b_exp, b_real = baseline_costs(p, y, cfg)
    cols.add("base_exp", b_exp); cols.add("base_real", b_real); cols.add("ysum", y)
    pols = grid_policies(cfg)
    for lo, hi in pols:
        band = assign_band(p, lo, hi)
        sx, sr = per_row_savings(p, y, band, cfg)
        for k, nm in enumerate(BANDS):
            m = (band == k).astype(float)
            cols.add(f"{lo}|{hi}|n_{nm}", m); cols.add(f"{lo}|{hi}|y_{nm}", m * y)
            cols.add(f"{lo}|{hi}|sx_{nm}", sx * m); cols.add(f"{lo}|{hi}|sr_{nm}", sr * m)
    S = boot.W @ cols.matrix()          # (n_boot+1, n_cols)
    ix = cols.index()
    col = lambda n: S[:, ix[n]]
    one = col("one")
    out = {"metrics": [], "ece": [], "policy": [], "cost": [], "rel": []}

    # ---- discrimination and Brier
    auc, ap = weighted_auc_ap(p, y, boot.W)
    for name, arr in (("roc_auc", auc), ("pr_auc", ap), ("brier", col("brier") / one)):
        pt, lo, hi = boot.summarize(arr)
        out["metrics"].append({**key, "metric": name, "value": pt, "ci_lo": lo, "ci_hi": hi})

    # ---- calibration: global ECE and local gaps around the thresholds
    row = {**key}
    eceA = sum(np.abs(col(f"ece_p{i}") - col(f"ece_y{i}")) for i in range(nb)) / one
    _put(row, "ece", boot.summarize(eceA))
    for t in cal["local_thresholds"]:
        n = col(f"loc{t}_n")
        gap = ratio(np.abs(col(f"loc{t}_p") - col(f"loc{t}_y")), n)
        _put(row, f"local_gap_t{t}", boot.summarize(gap))
        row[f"local_n_t{t}"] = int(n[0])
    row["mean_p"] = float(p.mean()); row["observed_rate"] = float(y.mean())
    out["ece"].append(row)
    for r in reliability_table(y, p, cal["ece_bins"]): out["rel"].append({**key, **r})

    # ---- policy grid + costs
    store = {}
    for lo, hi in pols:
        pk = f"{lo}|{hi}"
        row = {**key, "low": lo, "high": hi, "is_main": (lo == cfg["policy"]["main"]["low"] and hi == cfg["policy"]["main"]["high"])}
        for nm in BANDS:
            _put(row, f"share_{nm}", boot.summarize(col(f"{pk}|n_{nm}") / one))
            row[f"n_{nm}"] = int(col(f"{pk}|n_{nm}")[0])
            _put(row, f"late_rate_{nm}", boot.summarize(ratio(col(f"{pk}|y_{nm}"), col(f"{pk}|n_{nm}"))))
        esc = (col(f"{pk}|n_MEDIUM") + col(f"{pk}|n_HIGH")) / one
        _put(row, "escalation_share", boot.summarize(esc))
        out["policy"].append(row)
        crow = {**key, "low": lo, "high": hi, "is_main": row["is_main"], "n_test_rows": int(one[0])}
        for kind, sfx, base in (("expected", "sx", "base_exp"), ("realised", "sr", "base_real")):
            tot = sum(col(f"{pk}|{sfx}_{nm}") for nm in BANDS)
            _put(crow, f"{kind}_saving", boot.summarize(tot))
            _put(crow, f"{kind}_saving_rate", boot.summarize(tot / col(base)))
            crow[f"{kind}_baseline_cost"] = float(col(base)[0])
            for nm in BANDS:
                _put(crow, f"{kind}_saving_{nm}", boot.summarize(col(f"{pk}|{sfx}_{nm}")))
        out["cost"].append(crow)
        if row["is_main"]:
            store = {"ece": eceA, "escalation_share": esc, "share_MEDIUM": col(f"{pk}|n_MEDIUM") / one, "share_HIGH": col(f"{pk}|n_HIGH") / one}
    out["main_arrays"] = store
    return out
