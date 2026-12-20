"""Task 10, Part A: robust value-of-review rule on the 224-setting main grid, both datasets, review cost in {0, 2, 5}.
Robust rule: review an order only if it pays at the worst accuracy of [acc - delta, acc + delta] (delta = 0.05), same ranking and capacity.
Also: misspecification test (plan with the nominal curve, evaluate with a curve 0.05 and 0.10 worse). Cached predictions only.
Writes results/robust/grid.csv.gz, h2h_robust.csv, misspec.csv, robust_share.csv."""
import copy, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import cross_dataset as X
from src import reviewer as RV

OUT = HERE / "results" / "robust"; OUT.mkdir(parents=True, exist_ok=True)
STRATS = ["none", "fifo", "topC_confident", "topC_uncertain", "vor", "vor_perfect_plan", "vor_robust"]
DELTA = 0.05


def run():
    jobs = []
    for ds in X.CFGS:
        for mk in ("lgbm_plain", "lgbm_balanced"):
            for fs in ("A", "B"):
                s = X.Source(ds, mk, fs); cfg0 = s.cfg; settings = [t for t in RV.reviewer_settings(cfg0) if t["setting"] != "perfect"]
                variants = {"existing": cfg0["costs"]["medium_residual_factor"]}
                for rc in (0.0, 2.0, 5.0):
                    c2 = copy.deepcopy(cfg0); c2["costs"]["review_cost"] = rc; c2["robust"] = {"delta": DELTA}
                    for ld in sorted(s.C):
                        jobs.append((s.task(X.MAIN[mk], ld, c2, settings, variants, STRATS), dict(dataset=ds, review_cost=rc, model=mk, feature_set=fs)))
    print(len(jobs), "groups", flush=True)
    res = Parallel(n_jobs=-1, batch_size=1)(delayed(X.one)(*j) for j in jobs)
    G = pd.DataFrame([r for g in res for r in g]); G.to_csv(OUT / "grid.csv.gz", index=False); return G


def summaries(G):
    V = G[(G.strategy == "vor_robust") & (G.setting != "perfect")]
    rows = []
    for (ds, rc), g in V.groupby(["dataset", "review_cost"]):
        n = len(g)
        for nm, col in (("nominal rule", "d_vor"), ("no review", "d_none"), ("FIFO", "d_fifo"), ("top-C confident", "d_topC_confident"), ("top-C uncertain", "d_topC_uncertain")):
            lo, hi = (g[col + "_lo"], g[col + "_hi"]) if col != "d_vor" else (g["d_vor_lo"], g["d_vor_hi"])
            rows.append(dict(dataset=ds, review_cost=rc, alternative=nm, n=n, wins=int((lo > 0).sum()), not_significant=int(((lo <= 0) & (hi >= 0)).sum()), losses=int((hi < 0).sum()), mean_diff=float(g[col].mean()), worst_diff=float(g[col].min()), best_diff=float(g[col].max())))
    pd.DataFrame(rows).to_csv(OUT / "h2h_robust.csv", index=False)
    sh = []
    for (ds, rc, st), g in G[G.strategy.isin(["vor", "vor_robust"])].groupby(["dataset", "review_cost", "strategy"]):
        g = g[g.setting != "perfect"]; sh.append(dict(dataset=ds, review_cost=rc, strategy=st, share_reviewed=float((g.reviews_per_day / g.mean_daily_escalated).mean()), reviews_per_day=float(g.reviews_per_day.mean()),
                                                      value_mean=float(g.saving.mean())))
    pd.DataFrame(sh).to_csv(OUT / "robust_share.csv", index=False)
    mm = []
    for (ds, rc, st), g in G[G.strategy.isin(["vor", "vor_robust", "fifo"])].groupby(["dataset", "review_cost", "strategy"]):
        g = g[(g.setting != "perfect") & (g.load_target >= 1.0)]
        for sh_, col in (("0.00", "d_none"), ("0.05", "d_none_s05"), ("0.10", "d_none_s10")):
            mm.append(dict(dataset=ds, review_cost=rc, strategy=st, curve_worse_by=sh_, n=len(g), point_below_no_review=int((g[col] < 0).sum()), significantly_below=int((g[col + "_hi"] < 0).sum()), mean_vs_no_review=float(g[col].mean())))
    pd.DataFrame(mm).to_csv(OUT / "misspec.csv", index=False)


if __name__ == "__main__":
    G = pd.read_csv(OUT / "grid.csv.gz") if len(sys.argv) > 1 and sys.argv[1] == "summ" else run()
    summaries(G); print("done")
