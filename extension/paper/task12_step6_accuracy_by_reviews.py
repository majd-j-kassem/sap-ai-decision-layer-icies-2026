"""Task 12 step 6: sensitivity analysis in which the day's reviewer accuracy depends on the number of reviews actually done, acc(|R|/C), instead of on the backlog acc(n_esc/C).
Class-weighted LightGBM, feature set A, main calibration (prior-shift), main fixed policy, reference reviewer, temporal test period, band action over capacity, orders.
FIFO reviews min(n_esc, C) orders. The rule searches r = 0..C each day: for r reviews the accuracy is acc(r/C), the r orders with the highest value of review at that accuracy
(all with value > 0) are chosen, and the r with the largest expected total value is kept (r = 0 allowed). Realised values use the true labels and the same accuracy.
Predictions come from the cache; nothing is retrained."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent
sys.path.insert(0, str(EXT / "clean_pipeline"))
from src import data as D, calibration as C, cache as CA, vor as V, reviewer as RV
from src.policy import assign_band
import run_task3 as T3

def prep(root, cfgname):
    cfg = D.load_config(str(root / cfgname)); t3 = cfg["task3"]; df = D.load_raw(cfg); y_all = df[cfg["data"]["target"]].to_numpy(); num, cat = D.feature_lists(cfg, "A")
    pr = CA.get_predictions(df, cfg, t3["split"], "A", "lgbm_balanced", num, cat)
    cal = C.Calibrator("prior_shift", cfg["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], y_all[pr["ca"]], pr["ca"])
    o, day, nd = T3.to_orders(df, pr["te"], {"prior_shift": cal.transform(pr["p_te"])}, cfg)
    cap = pd.read_csv(root / "results/task3/partT3_capacity.csv"); cap = cap[(cap.model == "lgbm_balanced") & (cap.feature_set == "A")].set_index("load_target").capacity_C
    return cfg, o, day, nd, cap


def day_value(sel, a_day, esc, band, y, day, nd, CI, G1, G2, d):
    ar = a_day[day]; G = np.where(band == 2, G2, G1)
    qi = np.where(sel, np.where(y == 1, ar, 1 - ar), d) * esc
    return np.bincount(day, weights=qi * np.where(y == 1, G, -CI), minlength=nd)


def run(ds, root, cfgname, B_override=None):
    cfg, o, day, nd, cap = prep(root, cfgname); fx = cfg["task3"]["thresholds"]["fixed"]; R = cfg["task2"]["reviewer"]["reference"]
    p = o.p_prior_shift.to_numpy(); y = o.y.to_numpy(); ids = o.oid.to_numpy(); ts = o.ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
    band = assign_band(p, fx["low"], fx["high"]); esc = band >= 1; q = np.bincount(day[esc], minlength=nd)
    CI, G1, G2 = V.gains(cfg, cfg["costs"]["medium_residual_factor"]); d = V.default_action(band, "auto", "band")
    B = cfg["bootstrap"]["n"]; W = T3.day_bootstrap(nd, B, cfg["seed"]); acc = lambda load: RV.acc_curve(load, R["acc_0"], R["acc_min"], R["k"])
    out = []
    by_day = [np.flatnonzero(day == t) for t in range(nd)]
    for ld in (0.5, 1.0, 1.5, 2.0):
        Cc = int(cap.loc[ld])
        # none
        s_none = day_value(np.zeros(len(p), bool), acc(q / Cc), esc, band, y, day, nd, CI, G1, G2, d)
        # FIFO: reviews min(q, C) orders -> accuracy acc(min(q, C)/C)
        sel_f = V.rank_select(esc, day, ts.astype(float), ids, Cc); s_fifo = day_value(sel_f, acc(np.minimum(q, Cc) / Cc), esc, band, y, day, nd, CI, G1, G2, d)
        # rule with accuracy depending on the number of reviews done
        sel_r = np.zeros(len(p), bool); r_star = np.zeros(nd, int)
        for t in range(nd):
            ix = by_day[t]; ix = ix[esc[ix]]
            if ix.size == 0: continue
            best, bestr, bsel = 0.0, 0, None
            for r in range(1, min(Cc, ix.size) + 1):
                Vr = V.value_of_review(p[ix], band[ix], acc(r / Cc), CI, G1, G2, d[ix]); pos = np.flatnonzero(Vr > 1e-12)
                if pos.size < r: continue
                o_ = pos[np.lexsort((ids[ix][pos], -Vr[pos]))][:r]; tot = Vr[o_].sum()
                if tot > best + 1e-12: best, bestr, bsel = tot, r, ix[o_]
            if bestr: sel_r[bsel] = True; r_star[t] = bestr
        s_rule = day_value(sel_r, acc(r_star / Cc), esc, band, y, day, nd, CI, G1, G2, d)
        # the main-analysis rule (backlog definition) for reference
        sel_m = V.select_reviews("vor", esc, band, p, ts, ids, day, q, Cc, {"acc_0": R["acc_0"], "acc_min": R["acc_min"], "k": R["k"]}, "backlog", "auto", "band", cfg, cfg["costs"]["medium_residual_factor"])
        s_main = day_value(sel_m, acc(q / Cc), esc, band, y, day, nd, CI, G1, G2, d)
        ci = lambda v: tuple(np.percentile(W[1:] @ v, [2.5, 97.5]))
        for nm, s, rev in (("No review", s_none, 0.0), ("FIFO", s_fifo, sel_f.sum() / nd), ("Rule, accuracy by reviews done", s_rule, sel_r.sum() / nd), ("Rule, accuracy by backlog (main analysis)", s_main, sel_m.sum() / nd)):
            lo, hi = ci(s); dn = ci(s - s_none); df_ = ci(s - s_fifo)
            out.append(dict(dataset=ds, load=ld, C=Cc, strategy=nm, value=s.sum(), lo=lo, hi=hi, reviews_per_day=rev, d_none=(s - s_none).sum(), d_none_lo=dn[0], d_none_hi=dn[1], d_fifo=(s - s_fifo).sum(), d_fifo_lo=df_[0], d_fifo_hi=df_[1],
                            mean_r_star=(float(r_star[esc.any() & (q > 0)].mean()) if nm.startswith("Rule, accuracy by reviews") else np.nan)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    R = pd.concat([run("DataCo", EXT / "clean_pipeline", "config.yaml"), run("Olist", EXT / "clean_pipeline_olist", "config.generated.yaml")], ignore_index=True)
    R.to_csv(HERE / "results_extra" / "accuracy_by_reviews.csv", index=False)
    k = lambda v, lo=None, hi=None: f"{v / 1000:.1f}" if lo is None else f"{v / 1000:.1f} [{lo / 1000:.1f}, {hi / 1000:.1f}]"
    L = []
    for ds in ("DataCo", "Olist"):
        for i, st in enumerate(R.strategy.unique()):
            g = R[(R.dataset == ds) & (R.strategy == st)].sort_values("load")
            L.append(f"{ds if i == 0 else ''} & {st} & " + " & ".join(k(r.value, r.lo, r.hi) for r in g.itertuples()) + " & " + " & ".join(f"{r.reviews_per_day:.1f}" for r in g.itertuples()) + " \\\\")
        L.append("\\midrule")
    tex = ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\caption{Sensitivity analysis: reviewer accuracy depends on the number of reviews done that day, $\\mathrm{acc}(|R|/C)$, instead of on the backlog $\\mathrm{acc}(n_{\\mathrm{esc}}/C)$. Value in k cost units per test period with 95\\% CI over days; class-weighted model with prior-shift correction, feature set A, reference reviewer. FIFO reviews $\\min(n_{\\mathrm{esc}}, C)$ orders. The rule searches, for each day, the number of reviews $r=0,\\dots,C$ that maximises its expected value when accuracy is $\\mathrm{acc}(r/C)$. The last row repeats the rule of the main analysis for comparison.}\n\\label{tab:planned-accuracy}\n"
           "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{llcccccccc}\n\\toprule\nDataset & Strategy & value @0.5 & value @1 & value @1.5 & value @2 & rev./d @0.5 & rev./d @1 & rev./d @1.5 & rev./d @2 \\\\\n\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    (HERE / "tables" / "T_planned_acc.tex").write_text(tex)
    pd.set_option("display.width", 250); print(R[["dataset", "load", "C", "strategy", "value", "d_none", "d_none_lo", "d_none_hi", "d_fifo", "d_fifo_lo", "d_fifo_hi", "reviews_per_day"]].round(0).to_string())
