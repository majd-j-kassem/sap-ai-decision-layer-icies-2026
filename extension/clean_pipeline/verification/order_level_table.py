"""Q18: one unit (orders) for every paper number. Recomputes the task-2 headline comparisons at order level from results/task3 and sets them
next to the item-level task-2 values of the same cell.  Writes verification/order_level_headlines.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src import data as D, cache as CA, calibration as C

SET = {"perfect": "perfect", "reference": "acc0=0.95|min=0.7|k=0.1", "worst": "acc0=0.95|min=0.6|k=0.2"}


def late_orders(cfg):
    df = D.load_raw(cfg); num, cat = D.feature_lists(cfg, "A"); t3 = cfg["task3"]
    pr = CA.get_predictions(df, cfg, t3["split"], "A", "lgbm_plain", num, cat)
    te = pr["te"]; o = pd.DataFrame({"oid": df[cfg["data"]["order_id"]].to_numpy()[te], "y": df[cfg["data"]["target"]].to_numpy()[te]}).groupby("oid").y.max()
    return int(o.sum()), int(len(o))


def main():
    cfg = D.load_config(str(HERE.parent / "config.yaml")); t3 = cfg["task3"]; CL = cfg["costs"]["late_cost"]
    T = pd.read_csv(HERE.parent / "results" / "task3" / "partT3_results.csv.gz")
    I = pd.read_csv(HERE.parent / "results" / "task2" / "partB_reviewer_sims.csv.gz"); NR = pd.read_csv(HERE.parent / "results" / "task2" / "partB_no_review_baseline.csv")
    n_late, n_orders = late_orders(cfg); base_cost = n_late * CL
    pols = [("fixed 0.50/0.75, raw p", "fixed", "none", 0.5, 0.75), ("fixed 0.50/0.75, calibrated", "fixed", "main", 0.5, 0.75), ("ICIES 0.30/0.70, raw p", "icies", "none", 0.3, 0.7)]
    rows = []
    for mk in t3["models"]:
        for fs in ("A", "B"):
            for name, thr, cal, lo, hi in pols:
                cal_ = t3["main_calibration"][mk] if cal == "main" else cal
                if cal == "main" and cal_ == "none": continue
                for load in (1.5, 2.0):
                    for who, st in SET.items():
                        for strat in (["none"] if who == "perfect" else []) + ["fifo"] + (["vor"] if who != "perfect" and thr == "fixed" else []):
                            if strat == "none" and who != "perfect": continue
                            sel = (T.model == mk) & (T.feature_set == fs) & (T.calibration == cal_) & (T.thresholds == thr) & (T.load_target == load) & (T.load_def == "backlog") & \
                                  (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting == st) & (T.strategy == strat)
                            r = T[sel]
                            if len(r) != 1: continue
                            r = r.iloc[0]
                            isel = (I.model == mk) & (I.feature_set == fs) & (I.calibration == cal_) & (I.low == lo) & (I.high == hi) & (I.load_target == load) & (I["mode"] == "auto") & (I.setting == st) & (I.selection == "fifo")
                            item = I[isel].saving_existing.iloc[0] if strat == "fifo" and isel.any() else np.nan
                            if strat == "none":
                                n_ = NR[(NR.model == mk) & (NR.feature_set == fs) & (NR.calibration == cal_) & (NR.low == lo) & (NR.high == hi)]
                                item = n_.saving_existing.iloc[0] if len(n_) else np.nan
                            rows.append({"model": mk, "feature_set": fs, "policy": name, "load": load, "review": strat if strat != "none" else "no review",
                                         "reviewer": who if strat != "none" else "-", "saving_orders": r.saving, "lo": r.saving_lo, "hi": r.saving_hi,
                                         "pct_of_late_cost": 100 * r.saving / base_cost, "task2_item_level_saving": item})
    df = pd.DataFrame(rows); df.attrs["base"] = (n_late, n_orders)
    df.to_csv(HERE / "order_level_headlines.csv", index=False)
    (HERE / "order_level_base.txt").write_text(f"test orders = {n_orders}; late orders = {n_late}; late cost without any action = {base_cost:.0f}\n")
    return df


if __name__ == "__main__":
    d = main(); print(len(d), "rows"); print(open(HERE / "order_level_base.txt").read())
