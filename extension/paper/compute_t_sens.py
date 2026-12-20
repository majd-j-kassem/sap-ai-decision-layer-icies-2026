"""Cost sensitivity of the task-3 evaluation (Task 6, Part B2). Cached predictions only, no retraining.
Grid: late cost in {50,100,200} x intervention cost in {5,10,20} x MEDIUM residual factor in {1.0,0.6}.
Class-weighted LightGBM, set A, temporal split, reference reviewer, loads 1.0 and 2.0, thresholds 0.50/0.75, over-capacity orders get the band action.
Capacity C is kept at the value of the main analysis (it depends on the escalation counts, not on the costs).
Writes results_extra/T_sens.csv (all cells, the table generator reads it)."""
import copy, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent; CP = HERE.parent / "clean_pipeline"; sys.path.insert(0, str(CP))
from src import data as D, cache as CA, calibration as CAL, reviewer as RV, vor_grid as VG
import run_task3 as T3

cfg = D.load_config(str(CP / "config.yaml")); t3 = cfg["task3"]; R = cfg["task2"]["reviewer"]["reference"]
ref = f"acc0={R['acc_0']}|min={R['acc_min']}|k={R['k']}"
settings = [s for s in RV.reviewer_settings(cfg) if s["setting"] == ref]
mk, fs = "lgbm_balanced", "A"
df = D.load_raw(cfg); y_all = df[cfg["data"]["target"]].to_numpy(); num, cat = D.feature_lists(cfg, fs)
cap = pd.read_csv(CP / "results/task3/partT3_capacity.csv"); fx = t3["thresholds"]["fixed"]
pr = CA.get_predictions(df, cfg, t3["split"], fs, mk, num, cat)
p_by = {}
for me in ("none", t3["main_calibration"][mk]):
    cal = CAL.Calibrator(me, cfg["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], y_all[pr["ca"]], pr["ca"])
    assert not (set(cal.fit_row_ids) & set(pr["te"])), "calibrator saw test rows"
    p_by[me] = cal.transform(pr["p_te"])
o, day, nd = T3.to_orders(df, pr["te"], p_by, cfg)
W = T3.day_bootstrap(nd, cfg["bootstrap"]["n"], cfg["seed"]); ts = o.ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
LOADS = (1.0, 2.0); STRATS = ["none", "fifo", "topC_confident", "topC_uncertain", "vor", "vor_perfect_plan"]
tasks = []
for CL in (50.0, 100.0, 200.0):
    for CI in (5.0, 10.0, 20.0):
        for fm in (1.0, 0.6):
            c2 = copy.deepcopy(cfg); c2["costs"]["late_cost"] = CL; c2["costs"]["intervention_cost"] = CI
            for me in p_by:
                for ld in LOADS:
                    C = int(cap[(cap.model == mk) & (cap.feature_set == fs) & (cap.load_target == ld)].capacity_C.iloc[0])
                    tasks.append((dict(model=mk, fs=fs, calibration=me, thr="fixed", low=fx["low"], high=fx["high"], load_target=ld, load_def="backlog", C=C, p=o["p_" + me].to_numpy(),
                                       y=o.y.to_numpy(), ids=o.oid.to_numpy(), ts=ts, day=day, D=nd, cfg=c2, W=W, ci=cfg["bootstrap"]["ci"], settings=settings,
                                       variants={"existing": fm}, strategies=STRATS), CL, CI, fm))
def one(a, CL, CI, fm):
    rows = [r for r in VG.run_group(a) if r["mode"] == "auto" and r["medium_action"] == "band"]
    for r in rows: r.update(late_cost=CL, intervention_cost=CI, medium_factor=fm)
    return rows
res = Parallel(n_jobs=-1, batch_size=1)(delayed(one)(*t) for t in tasks)
X = pd.DataFrame([r for g in res for r in g])
keep = ["late_cost", "intervention_cost", "medium_factor", "calibration", "load_target", "capacity_C", "strategy", "reviews_per_day", "saving", "saving_lo", "saving_hi",
        "d_none", "d_none_lo", "d_none_hi", "d_fifo", "d_fifo_lo", "d_fifo_hi", "d_topC_confident", "d_topC_confident_lo", "d_topC_confident_hi", "d_topC_uncertain", "d_topC_uncertain_lo", "d_topC_uncertain_hi"]
X = X[keep]
# consistency check: the main cell (100, 10, 1.0) must equal the committed task-3 grid
T = pd.read_csv(CP / "results/task3/partT3_results.csv.gz")
for _, r in X[(X.late_cost == 100) & (X.intervention_cost == 10) & (X.medium_factor == 1.0)].iterrows():
    t = T[(T.model == mk) & (T.feature_set == fs) & (T.calibration == r.calibration) & (T.thresholds == "fixed") & (T.strategy == r.strategy) & (T.load_target == r.load_target) & (T.load_def == "backlog") &
          (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting == ref)]
    assert len(t) == 1 and abs(t.iloc[0].saving - r.saving) < 0.2, (r.calibration, r.strategy, r.load_target)
(HERE / "results_extra").mkdir(exist_ok=True); X.to_csv(HERE / "results_extra/T_sens.csv", index=False)
print(len(X), "rows; main-cell check passed")
