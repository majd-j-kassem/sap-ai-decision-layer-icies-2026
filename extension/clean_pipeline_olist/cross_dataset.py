"""Task 8: cross-dataset numbers. Uses cached predictions only (no retraining).
  Part 1  head-to-head counts of the value-of-review rule, both datasets, full main-scenario grid      -> results/cross/h2h_counts.csv, rule_review_share.csv
  Part 2  review-cost sensitivity (review cost in {0,2,5} per reviewed order), both datasets            -> results/cross/review_cost.csv
  Part 3  Olist robustness: random forest (C2, C3) and drift (mean predicted p vs observed late rate)  -> results/cross/rf_*.csv, drift.csv
The review cost is `costs.review_cost` (default 0 = main analysis): the value-of-review rule reviews an order only if its value exceeds the cost, every reviewed order pays it."""
import copy, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; CP = HERE.parent / "clean_pipeline"
sys.path.insert(0, str(CP)); sys.path.insert(0, str(HERE))
from src import data as D, cache as CA, calibration as CAL, reviewer as RV, vor_grid as VG, vor as V
from src.policy import assign_band
import run_task3 as T3

OUT = HERE / "results" / "cross"; OUT.mkdir(parents=True, exist_ok=True)
CFGS = {"dataco": CP / "config.yaml", "olist": HERE / "config.generated.yaml"}
ROOT = {"dataco": CP, "olist": HERE}
MAIN = {"lgbm_plain": "none", "lgbm_balanced": "prior_shift", "rf_plain": "none", "rf_balanced": "prior_shift"}
ALT = (("no review", "d_none"), ("FIFO", "d_fifo"), ("top-C most confident", "d_topC_confident"), ("top-C most uncertain", "d_topC_uncertain"))


def ref_setting(cfg):
    R = cfg["task2"]["reviewer"]["reference"]; ref = f"acc0={R['acc_0']}|min={R['acc_min']}|k={R['k']}"
    return ref, [s for s in RV.reviewer_settings(cfg) if s["setting"] == ref]


def main_settings(T):
    M = T[(T.thresholds == "fixed") & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting != "perfect")]
    return M[[MAIN[m] == c for m, c in zip(M.model, M.calibration)]]


# ---------------------------------------------------------------- Part 1
def part1():
    rows, shares = [], []
    for ds in CFGS:
        T = pd.read_csv(ROOT[ds] / "results/task3/partT3_results.csv.gz"); v = main_settings(T); v = v[v.strategy == "vor"]
        for lab, sub in (("all loads", v), ("loads >= 1.0", v[v.load_target >= 1.0])):
            for nm, col in ALT:
                rows.append(dict(dataset=ds, subset=lab, alternative=nm, n=len(sub), wins=int((sub[col + "_lo"] > 0).sum()), not_significant=int(((sub[col + "_lo"] <= 0) & (sub[col + "_hi"] >= 0)).sum()),
                                 losses=int((sub[col + "_hi"] < 0).sum()), mean_diff=float(sub[col].mean()), worst_diff=float(sub[col].min()), best_diff=float(sub[col].max())))
        v = v.assign(share=v.reviews_per_day / v.mean_daily_escalated)
        ref, _ = ref_setting(D.load_config(str(CFGS[ds])))
        for ld, g in v.groupby("load_target"):
            r = g[g.setting == ref]
            shares.append(dict(dataset=ds, load_target=ld, share_reference=float(r.share.mean()), share_min=float(g.share.min()), share_max=float(g.share.max()), reviews_per_day_reference=float(r.reviews_per_day.mean()),
                               escalated_per_day=float(g.mean_daily_escalated.mean()), capacity_C=float(g.capacity_C.mean())))
    pd.DataFrame(rows).to_csv(OUT / "h2h_counts.csv", index=False); pd.DataFrame(shares).to_csv(OUT / "rule_review_share.csv", index=False)


# ---------------------------------------------------------------- shared preparation
class Source:
    """Order-level calibrated probabilities of one (dataset, model, feature set) on the temporal split, from the prediction cache."""
    def __init__(self, ds, mk, fs="A", methods=None, capacity="file"):
        self.ds, self.mk, self.fs = ds, mk, fs
        self.cfg = D.load_config(str(CFGS[ds])); cfg = self.cfg; t3 = cfg["task3"]
        self.df = D.load_raw(cfg); self.y_all = self.df[cfg["data"]["target"]].to_numpy(); num, cat = D.feature_lists(cfg, fs)
        pr = CA.get_predictions(self.df, cfg, t3["split"], fs, mk, num, cat, log=lambda m: print("   ", m)); self.pr = pr
        self.methods = methods or ("none", MAIN[mk]); self.p_by, self.p_cal_by = {}, {}
        for me in self.methods:
            cal = CAL.Calibrator(me, cfg["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], self.y_all[pr["ca"]], pr["ca"])
            assert not (set(cal.fit_row_ids) & set(pr["te"])), "calibrator saw test rows"
            self.p_by[me] = cal.transform(pr["p_te"]); self.p_cal_by[me] = cal.transform(pr["p_cal"])
        self.o, self.day, self.nd = T3.to_orders(self.df, pr["te"], self.p_by, cfg)
        self.W = T3.day_bootstrap(self.nd, cfg["bootstrap"]["n"], cfg["seed"]); self.ts = self.o.ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
        self.fx = t3["thresholds"]["fixed"]
        if capacity == "file":
            cap = pd.read_csv(ROOT[ds] / "results/task3/partT3_capacity.csv"); self.C = {float(t): int(cap[(cap.model == mk) & (cap.feature_set == fs) & (cap.load_target == t)].capacity_C.iloc[0]) for t in cap.load_target.unique()}
        else:                                                                   # capacity from the queue of the main calibrated policy, as run_task3 does with capacity_basis main_calibration
            q = np.bincount(self.day[assign_band(self.o["p_" + MAIN[mk]].to_numpy(), self.fx["low"], self.fx["high"]) >= 1], minlength=self.nd)
            self.C = {float(t): int(max(1, round(q.mean() / t))) for t in cfg["task2"]["reviewer"]["load_targets"]}

    def task(self, me, ld, cfg, settings, variants, strategies, low=None, high=None, thr="fixed"):
        return dict(model=self.mk, fs=self.fs, calibration=me, thr=thr, low=self.fx["low"] if low is None else low, high=self.fx["high"] if high is None else high, load_target=ld, load_def="backlog", C=self.C[ld],
                    p=self.o["p_" + me].to_numpy(), y=self.o.y.to_numpy(), ids=self.o.oid.to_numpy(), ts=self.ts, day=self.day, D=self.nd, cfg=cfg, W=self.W, ci=cfg["bootstrap"]["ci"], settings=settings,
                    variants=variants, strategies=strategies)


def one(a, extra):
    rows = [r for r in VG.run_group(a) if r["mode"] == "auto" and r["medium_action"] == "band"]
    for r in rows: r.update(extra)
    return rows


# ---------------------------------------------------------------- Part 2
def part2():
    out = []
    for ds in CFGS:
        s = Source(ds, "lgbm_balanced"); ref, settings = ref_setting(s.cfg); variants = {"existing": s.cfg["costs"]["medium_residual_factor"]}
        jobs = []
        for rc in (0.0, 2.0, 5.0):
            c2 = copy.deepcopy(s.cfg); c2["costs"]["review_cost"] = rc
            for ld in (1.0, 2.0):
                jobs.append((s.task(MAIN["lgbm_balanced"], ld, c2, settings, variants, ["none", "fifo", "topC_confident", "topC_uncertain", "vor", "vor_perfect_plan"]), dict(dataset=ds, review_cost=rc)))
        res = Parallel(n_jobs=-1, batch_size=1)(delayed(one)(*j) for j in jobs); X = pd.DataFrame([r for g in res for r in g])
        # check: review cost 0 equals the committed grid
        T = pd.read_csv(ROOT[ds] / "results/task3/partT3_results.csv.gz")
        for _, r in X[X.review_cost == 0].iterrows():
            t = T[(T.model == "lgbm_balanced") & (T.feature_set == "A") & (T.calibration == MAIN["lgbm_balanced"]) & (T.thresholds == "fixed") & (T.strategy == r.strategy) & (T.load_target == r.load_target) &
                  (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting == ref)]
            assert len(t) == 1 and abs(t.iloc[0].saving - r.saving) < 0.2, (ds, r.strategy, r.load_target)
        out.append(X)
    pd.concat(out).to_csv(OUT / "review_cost.csv", index=False); print("part 2 done; review-cost 0 equals the committed grids")


# ---------------------------------------------------------------- Part 3
def routing(s, me_raw, me_cal, low, high):
    """Order-level routing change raw -> calibrated with paired day-bootstrap CIs."""
    pr_, pc_ = s.o["p_" + me_raw].to_numpy(), s.o["p_" + me_cal].to_numpy(); br, bc = assign_band(pr_, low, high), assign_band(pc_, low, high); n = np.bincount(s.day, minlength=s.nd).astype(float)
    cnt = lambda m: np.bincount(s.day, weights=m.astype(float), minlength=s.nd)
    def est(m): return float((s.W[0] @ cnt(m)) / (s.W[0] @ n))
    def ci(m):
        r = (s.W @ cnt(m)) / (s.W @ n); return float(np.percentile(r[1:], 2.5)), float(np.percentile(r[1:], 97.5))
    out = {}
    for nm, b in (("raw", br), ("cal", bc)):
        for k_, m in (("LOW", b == 0), ("MEDIUM", b == 1), ("HIGH", b == 2)): out[f"{k_}_{nm}"] = est(m)
        out[f"review_{nm}"] = est(b >= 1); out[f"expedite_{nm}"] = est(b == 2)
    out["band_change"] = est(br != bc)
    dr = ((s.W @ cnt(bc >= 1)) - (s.W @ cnt(br >= 1))) / (s.W @ n); out["review_diff"] = float(dr[0]); out["review_diff_lo"], out["review_diff_hi"] = np.percentile(dr[1:], [2.5, 97.5])
    return out


def part3():
    cfgd = D.load_config(str(CFGS["olist"])); ref, settings = ref_setting(cfgd); variants = {"existing": cfgd["costs"]["medium_residual_factor"]}
    lo, hi = cfgd["task3"]["thresholds"]["fixed"]["low"], cfgd["task3"]["thresholds"]["fixed"]["high"]
    c2, c3, drift = [], [], []
    for mk in ("lgbm_plain", "lgbm_balanced", "rf_plain", "rf_balanced"):
        meths = ("none", "platt", "isotonic", "prior_shift", "venn_abers")
        s = Source("olist", mk, methods=meths, capacity="file" if mk.startswith("lgbm") else "queue")
        jobs = [(s.task(me, 1.0, cfgd, settings, variants, ["none", "fifo", "topC_confident", "topC_uncertain", "vor_perfect_plan"]), dict(model=mk, calibration=me)) for me in meths]
        val = {r["calibration"]: r for g in Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs) for r in g if r["strategy"] == "none"}
        for me in meths:
            if me == "none": continue
            d = routing(s, "none", me, lo, hi); d.update(model=mk, calibration=me, value_raw=val["none"]["saving"], value_raw_lo=val["none"]["saving_lo"], value_raw_hi=val["none"]["saving_hi"], value_cal=val[me]["saving"],
                                                         value_cal_lo=val[me]["saving_lo"], value_cal_hi=val[me]["saving_hi"]); c2.append(d)
        main = MAIN[mk]; jobs = [(s.task(main, ld, cfgd, settings, variants, ["none", "fifo", "topC_confident", "topC_uncertain", "vor", "vor_perfect_plan"]), dict(model=mk, calibration=main)) for ld in sorted(s.C)]
        c3 += [r for g in Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs) for r in g]
        # drift: mean predicted probability vs observed late rate per part (train: observed only, its predictions are not cached)
        y_ca, y_te = s.y_all[s.pr["ca"]], s.y_all[s.pr["te"]]; ytr = s.pr["pi"]
        for me in meths:
            drift.append(dict(model=mk, calibration=me, train_observed=ytr, cal_mean_p=float(s.p_cal_by[me].mean()), cal_observed=float(y_ca.mean()), test_mean_p=float(s.pr["p_te"].mean() if me == "none" else (s.o["p_" + me].mean())), test_observed=float(s.o.y.mean())))
        if mk == "lgbm_balanced" or mk == "lgbm_plain":                       # value of the main policy if the test set had the training late rate (class-prior reweighting)
            CI, G1, G2 = V.gains(cfgd, cfgd["costs"]["medium_residual_factor"]); w1, w0 = ytr / s.o.y.mean(), (1 - ytr) / (1 - s.o.y.mean())
            for me in dict.fromkeys(("none", MAIN[mk])):
                b = assign_band(s.o["p_" + me].to_numpy(), lo, hi); G = np.where(b == 2, G2, G1); yv = s.o.y.to_numpy(); esc = b >= 1
                sav = np.where(esc, np.where(yv == 1, G, -CI), 0.0)
                drift.append(dict(model=mk, calibration=me, kind="reweighted", value_observed=float(sav.sum()), value_at_train_rate=float((sav * np.where(yv == 1, w1, w0)).sum()),
                                  note=f"test orders reweighted so the late rate equals the training rate {ytr:.4f}; no review, main policy"))
    V0 = pd.read_csv(HERE / "results/value_all_calibrations.csv")
    for d in c2:
        if d["model"].startswith("lgbm"):
            x = V0[(V0.model == d["model"]) & (V0.calibration == d["calibration"])].iloc[0]; assert abs(x.saving - d["value_cal"]) < 0.2, (d["model"], d["calibration"], x.saving, d["value_cal"])
    pd.DataFrame(c2).to_csv(OUT / "rf_c2.csv", index=False); pd.DataFrame(c3).to_csv(OUT / "rf_c3.csv", index=False); pd.DataFrame(drift).to_csv(OUT / "drift.csv", index=False)


if __name__ == "__main__":
    steps = sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "2", "3"]
    if "1" in steps: part1()
    if "2" in steps: part2()
    if "3" in steps: part3()
