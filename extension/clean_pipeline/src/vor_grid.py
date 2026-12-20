"""One (source, thresholds, load target, load definition) group of the task-3 grid. Top-level function so joblib can run groups in parallel."""
import numpy as np

from . import vor as V
from .policy import assign_band

SERIES = ["saving", "d_none", "d_fifo", "d_topC_confident", "d_topC_uncertain", "d_vor_perfect_plan", "optimism", "d_medium_review_only", "d_vor", "d_none_s05", "d_none_s10"]


def run_group(a):
    p, y, ids, ts, day, D = a["p"], a["y"], a["ids"], a["ts"], a["day"], a["D"]
    cfg, C, W = a["cfg"], a["C"], a["W"]
    band = assign_band(p, a["low"], a["high"]); esc = band >= 1
    q = np.bincount(day[esc], minlength=D).astype(float)
    load = q / C if a["load_def"] == "backlog" else np.minimum(q, C) / C
    static = {s: V.select_reviews(s, esc, band, p, ts, ids, day, q, C, None, a["load_def"], "auto", "band", cfg, 1.0)
              for s in ("none", "fifo", "topC_confident", "topC_uncertain") if s in a["strategies"]}
    meta, daily, perf_eval = [], [], []
    for st in a["settings"]:
        for mode, mediums in (("auto", ("band", "none")), ("unreviewed", ("band",))):
            for vn, mf in a["variants"].items():
                res = {}
                for s in a["strategies"]:
                    sel = static[s] if s in static else V.select_reviews(s, esc, band, p, ts, ids, day, q, C, st, a["load_def"], mode, mediums[0], cfg, mf)
                    for med in mediums:
                        if s not in static: sel = V.select_reviews(s, esc, band, p, ts, ids, day, q, C, st, a["load_def"], mode, med, cfg, mf)
                        sv, cg, un, nrev, acc = V.evaluate(sel, esc, band, y, day, D, q, C, st, a["load_def"], mode, med, cfg, mf)
                        pe = V.evaluate(sel, esc, band, y, day, D, q, C, st, a["load_def"], mode, med, cfg, mf, acc_override=1.0)[0]
                        sh = [V.evaluate(sel, esc, band, y, day, D, q, C, st, a["load_def"], mode, med, cfg, mf, acc_shift=x)[0] for x in (0.05, 0.10)]
                        res[(s, med)] = (sv, cg, un, nrev, acc, pe, sh)
                for med in mediums:
                    for s in a["strategies"]:
                        sv, cg, un, nrev, acc, pe, sh = res[(s, med)]
                        base = {k: res[(k, med)][0] for k in ("none", "fifo", "topC_confident", "topC_uncertain", "vor_perfect_plan")}
                        v_nom = res[("vor", med)][0] if ("vor", med) in res else np.zeros(D)       # (not `vn`: that is the cost-variant loop variable)
                        daily.append([sv, sv - base["none"], sv - base["fifo"], sv - base["topC_confident"], sv - base["topC_uncertain"], sv - base["vor_perfect_plan"], pe - sv,
                                      (res[(s, "none")][0] - res[(s, "band")][0]) if mode == "auto" else np.zeros(D),
                                      sv - v_nom, sh[0] - base["none"], sh[1] - base["none"]])
                        meta.append({"load_def": a["load_def"], "mode": mode, "medium_action": med, "cost_variant": vn, "setting": st["setting"], "acc_0": st["acc_0"],
                                     "acc_min": st["acc_min"], "k": st["k"], "strategy": s, "reviews_per_day": float(nrev.mean()), "mean_review_accuracy": float(acc.mean()),
                                     "late_caught": float(cg.sum()), "unnecessary": float(un.sum()), "saving_if_perfect_eval": float(pe.sum())})
    X = np.array(daily).reshape(len(meta) * len(SERIES), D)                       # (rows*len(SERIES), D)
    T = a["W"] @ X.T                                                             # (B+1, rows*7)
    al = (1 - a["ci"]) / 2
    lo, hi = np.percentile(T[1:], [100 * al, 100 * (1 - al)], axis=0)
    pt = T[0]
    base_row = {"model": a["model"], "feature_set": a["fs"], "calibration": a["calibration"], "thresholds": a["thr"], "low": a["low"], "high": a["high"],
                "load_target": a["load_target"], "capacity_C": C, "mean_daily_load": float(load.mean()), "max_daily_load": float(load.max()),
                "days_over_capacity": int((load > 1).sum()), "mean_daily_escalated": float(q.mean())}
    rows = []
    for i, m in enumerate(meta):
        r = dict(base_row); r.update(m)
        for j, nm in enumerate(SERIES):
            k = i * len(SERIES) + j
            r[nm], r[nm + "_lo"], r[nm + "_hi"] = round(float(pt[k]), 1), round(float(lo[k]), 1), round(float(hi[k]), 1)
        rows.append(r)
    return rows
