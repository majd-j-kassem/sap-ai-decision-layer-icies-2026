"""Task 12 step 8: head-to-head counts of the value-of-review rule on Olist with the random forest as the model
(rf_plain / no calibration and rf_balanced / prior-shift, feature sets A and B, full 14-setting reviewer grid x 4 loads = 224 settings).
Cached predictions only. Same counting rule as cross_dataset.part1."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cross_dataset as X
from src import reviewer as RV

cfg = X.D.load_config(str(X.CFGS["olist"])); settings = [s for s in RV.reviewer_settings(cfg) if s["setting"] != "perfect"]; variants = {"existing": cfg["costs"]["medium_residual_factor"]}
strategies = ["none", "fifo", "topC_confident", "topC_uncertain", "vor", "vor_perfect_plan"]
rows = []
for mk in ("rf_plain", "rf_balanced"):
    for fs in ("A", "B"):
        s = X.Source("olist", mk, fs=fs, methods=("none", X.MAIN[mk]), capacity="queue")
        jobs = [(s.task(X.MAIN[mk], ld, cfg, settings, variants, strategies), dict(model=mk, feature_set=fs, calibration=X.MAIN[mk])) for ld in sorted(s.C)]
        rows += [r for g in Parallel(n_jobs=4)(delayed(X.one)(*j) for j in jobs) for r in g]
T = pd.DataFrame(rows); T = T[(T.cost_variant == "existing") & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band")]
T.to_csv(HERE / "results" / "cross" / "rf_grid.csv.gz", index=False)
v = T[T.strategy == "vor"]; out, sh = [], []
for lab, sub in (("all loads", v), ("loads >= 1.0", v[v.load_target >= 1.0])):
    for nm, col in X.ALT:
        out.append(dict(subset=lab, alternative=nm, n=len(sub), wins=int((sub[col + "_lo"] > 0).sum()), not_significant=int(((sub[col + "_lo"] <= 0) & (sub[col + "_hi"] >= 0)).sum()),
                        losses=int((sub[col + "_hi"] < 0).sum()), mean_diff=float(sub[col].mean()), worst_diff=float(sub[col].min()), best_diff=float(sub[col].max())))
H = pd.DataFrame(out); H.to_csv(HERE / "results" / "cross" / "rf_h2h_counts.csv", index=False)
ref = f"acc0={cfg['task2']['reviewer']['reference']['acc_0']}|min={cfg['task2']['reviewer']['reference']['acc_min']}|k={cfg['task2']['reviewer']['reference']['k']}"
v = v.assign(share=v.reviews_per_day / v.mean_daily_escalated)
S = v[v.setting == ref].groupby("load_target").agg(share=("share", "mean"), reviews=("reviews_per_day", "mean"), escalated=("mean_daily_escalated", "mean")).reset_index(); S.to_csv(HERE / "results" / "cross" / "rf_rule_review_share.csv", index=False)
print(H.to_string(index=False, float_format=lambda x: f"{x:.1f}")); print(S.to_string(index=False)); print("settings:", len(v))
