"""Order-level 'no review, band action' value (task-3 definition) for calibrations that are not in the task-3 grid (Platt, Venn-Abers).
Uses the cached predictions, the same calibrators, cost model, capacity C and day bootstrap as run_task3.py; nothing is retrained.
The calibrations already in the grid (none, prior_shift, isotonic) are recomputed too and must equal partT3_results.csv.gz (checked)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; CP = HERE.parent / "clean_pipeline"; sys.path.insert(0, str(CP))
from src import data as D, cache as CA, calibration as CAL, reviewer as RV, vor_grid as VG
import run_task3 as T3

cfg = D.load_config(str(CP / "config.yaml")); t3 = cfg["task3"]; rv = cfg["task2"]["reviewer"]; R = rv["reference"]
ref = f"acc0={R['acc_0']}|min={R['acc_min']}|k={R['k']}"
settings = [s for s in RV.reviewer_settings(cfg) if s["setting"] == ref]
df = D.load_raw(cfg); y_all = df[cfg["data"]["target"]].to_numpy(); num, cat = D.feature_lists(cfg, "A")
cap = pd.read_csv(CP / "results/task3/partT3_capacity.csv"); fx = t3["thresholds"]["fixed"]
out = []
for mk in t3["models"]:
    pr = CA.get_predictions(df, cfg, t3["split"], "A", mk, num, cat)
    p_by = {}
    for me in ("none", "platt", "isotonic", "prior_shift", "venn_abers"):
        cal = CAL.Calibrator(me, cfg["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], y_all[pr["ca"]], pr["ca"])
        assert not (set(cal.fit_row_ids) & set(pr["te"])), "calibrator saw test rows"
        p_by[me] = cal.transform(pr["p_te"])
    o, day, nd = T3.to_orders(df, pr["te"], p_by, cfg)
    W = T3.day_bootstrap(nd, cfg["bootstrap"]["n"], cfg["seed"])
    ts = o.ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
    C = int(cap[(cap.model == mk) & (cap.feature_set == "A") & (cap.load_target == 1.0)].capacity_C.iloc[0])
    for me in p_by:
        rows = VG.run_group(dict(model=mk, fs="A", calibration=me, thr="fixed", low=fx["low"], high=fx["high"], load_target=1.0, load_def="backlog", C=C, p=o["p_" + me].to_numpy(),
                                 y=o.y.to_numpy(), ids=o.oid.to_numpy(), ts=ts, day=day, D=nd, cfg=cfg, W=W, ci=cfg["bootstrap"]["ci"], settings=settings,
                                 variants={"existing": cfg["costs"]["medium_residual_factor"]}, strategies=["none", "fifo", "topC_confident", "topC_uncertain", "vor_perfect_plan"]))
        out += [r for r in rows if r["strategy"] == "none" and r["mode"] == "auto" and r["medium_action"] == "band"]
X = pd.DataFrame(out)[["model", "calibration", "saving", "saving_lo", "saving_hi"]]
# validation against the committed task-3 grid
T = pd.read_csv(CP / "results/task3/partT3_results.csv.gz")
for _, r in X.iterrows():
    t = T[(T.model == r.model) & (T.feature_set == "A") & (T.calibration == r.calibration) & (T.thresholds == "fixed") & (T.strategy == "none") & (T.load_target == 1.0) & (T.load_def == "backlog") &
          (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting == ref)]
    if len(t): assert abs(t.iloc[0].saving - r.saving) < 0.2 and abs(t.iloc[0].saving_lo - r.saving_lo) < 0.2, (r.model, r.calibration)
(HERE / "results_extra").mkdir(exist_ok=True)
X.to_csv(HERE / "results_extra/T2b_value_all_calibrations.csv", index=False); print(X.to_string())
