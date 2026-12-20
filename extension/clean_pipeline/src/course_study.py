"""Part A.4: reproduce the course study (empirical_data_modeling) workflow numbers in its exact setting, then compare with the
published values copied into config. Setting: script-12 LightGBM (class_weight=balanced) fitted on the ICIES 80% item training
part; predictions on the ICIES 20% item holdout; prior shift with pi = late rate of that training part; indicators of
`workflow()`; evaluation half = order-grouped StratifiedGroupKFold(2, shuffle, seed) first test fold."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .calibration import Calibrator
from .metrics import Bootstrap, Cols, ratio, summarize
from .policy import assign_band

INDICATORS = ["review_load", "escalation_load", "late_capture_HIGH", "HIGH_precision", "missed_late_LOW", "expected_overrides"]


def _model(cfg):
    a = cfg["feature_set_A"]; c = cfg["task2"]["course_study"]["lgbm"]
    pre = ColumnTransformer([
        ("categorical", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), a["categorical"]),
        ("numeric", Pipeline([("imp", SimpleImputer(strategy="median"))]), a["numeric"])])
    return Pipeline([("preprocessor", pre), ("model", LGBMClassifier(random_state=cfg["seed"], n_jobs=-1, verbosity=-1, objective="binary", **c))])


def _indicator_columns(cols, tag, p, y, cfg):
    pol = cfg["policy"]["main"]; ov = cfg["task2"]["course_study"]["override_rates"]
    b = assign_band(p, pol["low"], pol["high"]); late = y == 1
    cols.add(f"{tag}_n", np.ones_like(y)); cols.add(f"{tag}_rev", (b >= 1) * 1.0); cols.add(f"{tag}_high", (b == 2) * 1.0)
    cols.add(f"{tag}_highlate", ((b == 2) & late) * 1.0); cols.add(f"{tag}_lowlate", ((b == 0) & late) * 1.0)
    cols.add(f"{tag}_late", late * 1.0); cols.add(f"{tag}_ov", ov["HIGH"] * (b == 2) + ov["MEDIUM"] * (b == 1))


def _indicators(S, ix, tag):
    c = lambda n: S[:, ix[f"{tag}_{n}"]]
    return {"review_load": c("rev") / c("n"), "escalation_load": c("high") / c("n"), "late_capture_HIGH": c("highlate") / c("late"),
            "HIGH_precision": ratio(c("highlate"), c("high")), "missed_late_LOW": c("lowlate") / c("late"), "expected_overrides": c("ov") / c("n")}


def reproduce(df, cfg):
    d, tgt, oid = cfg["data"], cfg["data"]["target"], cfg["data"]["order_id"]
    a = cfg["feature_set_A"]; feats = a["categorical"] + a["numeric"]
    y_all = df[tgt].to_numpy()
    rest, test = train_test_split(np.arange(len(df)), test_size=cfg["splits"]["item"]["test_size"], stratify=y_all, random_state=cfg["seed"])
    model = _model(cfg).fit(df[feats].iloc[rest], y_all[rest])
    p_raw = model.predict_proba(df[feats].iloc[test])[:, 1]
    pi = float(y_all[rest].mean())
    p_ps = Calibrator("prior_shift", cfg["calibration"]["platt_clip"], prior=pi).fit(p_raw, y_all[test], []).transform(p_raw)  # y unused
    y, g = y_all[test], df[oid].to_numpy()[test]
    folds = cfg["task2"]["course_study"]["eval_half_folds"]
    sgk = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=cfg["seed"])
    idx_cal, idx_eval = next(sgk.split(p_raw, y, groups=g))
    pub = cfg["task2"]["course_study"]["published"]
    rows = []
    pol = cfg["policy"]["main"]
    for scope, idx in (("order-grouped evaluation half (the study's setting)", idx_eval), ("all 36,104 holdout rows", np.arange(len(y)))):
        boot = Bootstrap(g[idx], cfg["bootstrap"]["n"], cfg["seed"], cfg["bootstrap"]["ci"])
        cols = Cols(); _indicator_columns(cols, "o", p_raw[idx], y[idx], cfg); _indicator_columns(cols, "c", p_ps[idx], y[idx], cfg)
        S = boot.W @ cols.matrix(); ix = cols.index()
        o, c = _indicators(S, ix, "o"), _indicators(S, ix, "c")
        for nm in INDICATORS:
            r = {"scope": scope, "indicator": nm, "n_rows": len(idx), "n_orders": int(len(np.unique(g[idx])))}
            for lab, arr in (("original", o[nm]), ("prior_shift", c[nm]), ("difference", c[nm] - o[nm])):
                r[lab], r[lab + "_lo"], r[lab + "_hi"] = boot.summarize(arr)
            r["published_original"], r["published_prior_shift"] = pub[nm]
            r["abs_diff_original_vs_published"] = abs(r["original"] - pub[nm][0]); r["abs_diff_prior_shift_vs_published"] = abs(r["prior_shift"] - pub[nm][1])
            rows.append(r)
    meta = {"train_prior_pi": pi, "holdout_rows": int(len(y)), "holdout_late_rate": float(y.mean()), "mean_p_raw": float(p_raw.mean()), "mean_p_prior_shift": float(p_ps.mean()),
            "eval_half_rows": int(len(idx_eval)), "eval_half_orders": int(len(np.unique(g[idx_eval]))),
            "n_LOW_MEDIUM_HIGH_raw": [int(((assign_band(p_raw, pol['low'], pol['high'])) == k).sum()) for k in range(3)]}
    return pd.DataFrame(rows), meta
