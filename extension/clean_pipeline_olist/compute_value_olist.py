"""Order-level value of the band actions without review (task-3 definition) for all five calibration methods, main policy, load 1.0, reference reviewer.
Same code path as the task-3 grid (vor_grid.run_group, same capacity, same day bootstrap); for the calibrations in the grid the result is asserted equal to partT3_results."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; CP = HERE.parent / "clean_pipeline"; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(CP))
import olist_data as O
from src import data as D, cache as CA, calibration as CAL, reviewer as RV, vor_grid as VG
import run_task3 as T3


def main():
    cfg = D.load_config(str(HERE / "config.generated.yaml")); O.install(cfg); t3 = cfg["task3"]; R = cfg["task2"]["reviewer"]["reference"]
    ref = f"acc0={R['acc_0']}|min={R['acc_min']}|k={R['k']}"; settings = [s for s in RV.reviewer_settings(cfg) if s["setting"] == ref]
    df = D.load_raw(cfg); y_all = df[cfg["data"]["target"]].to_numpy(); num, cat = D.feature_lists(cfg, "A")
    cap = pd.read_csv(HERE / "results/task3/partT3_capacity.csv"); fx = t3["thresholds"]["fixed"]; out = []
    for mk in t3["models"]:
        pr = CA.get_predictions(df, cfg, t3["split"], "A", mk, num, cat); p_by = {}
        for me in cfg["task2"]["methods"]:
            cal = CAL.Calibrator(me, cfg["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], y_all[pr["ca"]], pr["ca"])
            assert not (set(cal.fit_row_ids) & set(pr["te"])); p_by[me] = cal.transform(pr["p_te"])
        o, day, nd = T3.to_orders(df, pr["te"], p_by, cfg); W = T3.day_bootstrap(nd, cfg["bootstrap"]["n"], cfg["seed"]); ts = o.ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
        C = int(cap[(cap.model == mk) & (cap.feature_set == "A") & (cap.load_target == 1.0)].capacity_C.iloc[0])
        for me in p_by:
            rows = VG.run_group(dict(model=mk, fs="A", calibration=me, thr="fixed", low=fx["low"], high=fx["high"], load_target=1.0, load_def="backlog", C=C, p=o["p_" + me].to_numpy(), y=o.y.to_numpy(),
                                     ids=o.oid.to_numpy(), ts=ts, day=day, D=nd, cfg=cfg, W=W, ci=cfg["bootstrap"]["ci"], settings=settings, variants={"existing": cfg["costs"]["medium_residual_factor"]},
                                     strategies=["none", "fifo", "topC_confident", "topC_uncertain", "vor_perfect_plan"]))
            out += [r for r in rows if r["strategy"] == "none" and r["mode"] == "auto" and r["medium_action"] == "band"]
    X = pd.DataFrame(out)[["model", "calibration", "saving", "saving_lo", "saving_hi"]]
    T = pd.read_csv(HERE / "results/task3/partT3_results.csv.gz")
    for _, r in X.iterrows():
        t = T[(T.model == r.model) & (T.feature_set == "A") & (T.calibration == r.calibration) & (T.thresholds == "fixed") & (T.strategy == "none") & (T.load_target == 1.0) & (T.load_def == "backlog") &
              (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting == ref)]
        if len(t): assert abs(t.iloc[0].saving - r.saving) < 0.2 and abs(t.iloc[0].saving_lo - r.saving_lo) < 0.2, (r.model, r.calibration)
    X.to_csv(HERE / "results/value_all_calibrations.csv", index=False); print(X.to_string())


if __name__ == "__main__":
    main()
