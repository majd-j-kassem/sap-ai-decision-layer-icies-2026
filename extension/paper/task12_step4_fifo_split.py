"""Task 12 step 4: FIFO significantly worse than no review (132 of 168 loaded DataCo settings) split by k and acc_0, and the break-even reviewer accuracy.
Same selection as clean_pipeline_olist/cross_dataset.py main_settings. Writes results_extra/fifo_harm_split.csv and fifo_breakeven.csv."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent
sys.path.insert(0, str(EXT / "clean_pipeline"))
from src import data as D
MAIN = {"lgbm_plain": "none", "lgbm_balanced": "prior_shift", "rf_plain": "none", "rf_balanced": "prior_shift"}
T = pd.read_csv(EXT / "clean_pipeline/results/task3/partT3_results.csv.gz")
M = T[(T.thresholds == "fixed") & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting != "perfect")]
M = M[[MAIN[m] == c for m, c in zip(M.model, M.calibration)]]
F = M[(M.strategy == "fifo") & (M.load_target >= 1.0)].copy()
F["acc0"] = F.setting.str.extract(r"acc0=([\d.]+)")[0].astype(float); F["k"] = F.setting.str.extract(r"k=([\d.]+)")[0].astype(float)
F["sig_worse"] = F.d_none_hi < 0; F["sig_better"] = F.d_none_lo > 0
print("settings", len(F), "significantly worse", int(F.sig_worse.sum()), "better", int(F.sig_better.sum()))
rows = []
for (k, a0), g in F.groupby(["k", "acc0"]):
    rows.append(dict(k=k, acc0=a0, settings=len(g), significantly_worse=int(g.sig_worse.sum()), significantly_better=int(g.sig_better.sum()), mean_diff_vs_none=g.d_none.mean()))
R = pd.DataFrame(rows); R.to_csv(HERE / "results_extra" / "fifo_harm_split.csv", index=False); print(R.round(0).to_string())
print(F.groupby("load_target").agg(n=("sig_worse", "size"), worse=("sig_worse", "sum")).T.to_string())
print(F.groupby("k").sig_worse.agg(["size", "sum"]).T.to_string()); print(F.groupby("acc0").sig_worse.agg(["size", "sum"]).T.to_string())
cfg = D.load_config(str(EXT / "clean_pipeline/config.yaml")); c = cfg["costs"]
print({k: v for k, v in c.items() if not isinstance(v, (dict, list))})
print(R.assign(mean_diff_vs_none=R.mean_diff_vs_none.round(0)).to_string())
G = c["late_cost"] * (1 - c["high_residual_factor"]); C = c["intervention_cost"]
rows = []
for p in (0.75, 0.90):
    # HIGH band action = always intervene. Review (accuracy a) beats it iff  -(1-a) p G + C (a + p - 2 p a) > 0,
    # with G = late_cost (1 - high_residual_factor) the gain of a successful intervention and C the intervention cost; i.e. a > (p G - p C) / (p G + C (1 - 2p)).
    a = (p * G - C * p) / (p * G + C * (1 - 2 * p)); odds = 3 * p / (1 - p)     # the prompt's form a/(1-a) > 3p/(1-p) is the same condition when G/C = 4
    rows.append(dict(p=p, gain_G=G, cost_C=C, breakeven_accuracy=a, prompt_form_accuracy=odds / (1 + odds)))
B = pd.DataFrame(rows); B.to_csv(HERE / "results_extra" / "fifo_breakeven.csv", index=False); print(B.round(4).to_string())
