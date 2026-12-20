"""Step 3: UPPAAL SMC estimates vs the Python simulation (results/task3/partT3_results.csv.gz), same settings.
Writes verification/validation.csv.  Agreement = the SMC mean lies inside the Python day-bootstrap CI of the same quantity."""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src import data as D

SETTING = {"ref": "acc0=0.95|min=0.7|k=0.1", "worst": "acc0=0.95|min=0.6|k=0.2"}


def main(res_csv=None, out_csv=None):
    cfg = D.load_config(str(HERE.parent / "config.yaml")); t3 = cfg["task3"]
    S = pd.read_csv(res_csv or HERE / "results.csv"); T = pd.read_csv(HERE.parent / "results" / "task3" / "partT3_results.csv.gz")
    rows = []
    for (src, pol, load, rev, mode), g in S[S.property == "SMC"].groupby(["source", "policy", "load", "reviewer", "mode"]):
        mk, fs = src.split(":")
        thr, cal, strat = {"fixed": ("fixed", t3["main_calibration"][mk], "fifo"), "icies": ("icies", "none", "fifo"), "vor": ("fixed", t3["main_calibration"][mk], "vor")}[pol]
        sel = (T.model == mk) & (T.feature_set == fs) & (T.calibration == cal) & (T.thresholds == thr) & (T.load_target == load) & (T.load_def == "backlog") & \
              (T["mode"] == mode) & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting == SETTING[rev])
        py = T[sel & (T.strategy == strat)]; pn = T[sel & (T.strategy == "none")]
        assert len(py) == 1 and len(pn) == 1, (src, pol, load, rev, mode, len(py))
        py, pn = py.iloc[0], pn.iloc[0]
        days = 285
        def smc(detail): r = g[g.detail == detail].iloc[0]; return r.value, r.lo, r.hi
        for metric, (v, lo, hi), pv, plo, phi in [
            ("mean daily value ($)", smc("value per day"), py.saving / days, py.saving_lo / days, py.saving_hi / days),
            ("mean daily value, no review ($)", smc("norev per day"), pn.saving / days, pn.saving_lo / days, pn.saving_hi / days),
            ("reviews per day", smc("reviews per day"), py.reviews_per_day, py.reviews_per_day, py.reviews_per_day)]:
            inside = (plo - 1e-9 <= v <= phi + 1e-9)
            rows.append({"source": src, "policy": pol, "load": load, "reviewer": rev, "mode": mode, "metric": metric, "smc": v, "smc_lo": lo, "smc_hi": hi,
                         "python": pv, "python_lo": plo, "python_hi": phi, "rel_diff_pct": 100 * (v - pv) / abs(pv) if pv else float("nan"),
                         "agrees": bool(inside) if metric != "reviews per day" else bool(abs(v - pv) <= max(0.02 * abs(pv), 1e-9) or lo <= pv <= hi)})
    V = pd.DataFrame(rows); V.to_csv(out_csv or HERE / "validation.csv", index=False)
    return V


if __name__ == "__main__":
    V = main(); print(V.groupby(["metric", "policy"]).agg(n=("agrees", "size"), agree=("agrees", "sum"), max_abs_rel_diff_pct=("rel_diff_pct", lambda s: s.abs().max())))
