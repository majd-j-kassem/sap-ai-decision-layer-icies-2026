"""Task 3:  python run_task3.py [--config config.yaml] [--out results/task3] [--smoke] [--n-jobs N]
Value-of-review rule, unit = ORDER, temporal split. Model predictions come from results/cache (fitted once, never retrained here)."""
import argparse, hashlib, json, platform, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import data as D, calibration as C, cache as CA, reviewer as RV
from src.policy import assign_band
from src.vor_grid import run_group


def day_bootstrap(n_days, n, seed):
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n_days), rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n).astype(float)])


def to_orders(df, te, p_by, cfg):
    oid, tgt = cfg["data"]["order_id"], cfg["data"]["target"]
    sub = pd.DataFrame({"oid": df[oid].to_numpy()[te], "ts": df["_order_ts"].to_numpy()[te], "y": df[tgt].to_numpy()[te]})
    for m, p in p_by.items(): sub["p_" + m] = p
    agg = {"ts": ("ts", "min"), "y": ("y", "max"), "ymin": ("y", "min")}
    agg.update({"p_" + m: ("p_" + m, "mean") for m in p_by})
    o = sub.groupby("oid", sort=False).agg(**agg).reset_index().sort_values(["ts", "oid"], kind="stable").reset_index(drop=True)
    assert (o.y == o.ymin).all(), "label must be constant within an order"
    day_id, nd, days = RV.day_structure(o.ts.to_numpy())
    return o, day_id, nd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "task3"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--handoff-only", action="store_true", help="only rewrite verification_inputs.json from the cache (no grid)")
    a = ap.parse_args(argv)
    t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)
    cfg = D.load_config(a.config); t3 = cfg["task3"]; rv = cfg["task2"]["reviewer"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nj = a.n_jobs if a.n_jobs is not None else t3["n_jobs"]
    B = cfg["smoke"]["bootstrap_n"] if a.smoke else cfg["bootstrap"]["n"]; CI = cfg["bootstrap"]["ci"]
    df = D.load_raw(cfg, n_orders=cfg["smoke"]["n_orders"] if a.smoke else None)
    y_all = df[cfg["data"]["target"]].to_numpy()
    sets = {s: D.feature_lists(cfg, s) for s in ("A", "B")}
    settings = RV.reviewer_settings(cfg)
    loads = [float(x) for x in rv["load_targets"] if np.isfinite(float(x))]
    variants = {k: (cfg["costs"]["medium_residual_factor"] if v is None else v) for k, v in rv["cost_variants"].items()}
    fx, ic = t3["thresholds"]["fixed"], t3["thresholds"]["icies"]
    log(f"rows={len(df)} bootstrap={B} jobs={nj} smoke={a.smoke}")

    # ---- predictions from cache -> calibrated order-level probabilities
    src = {}; W = None; nd0 = None
    for fs, (num, cat) in sets.items():
        for mk in t3["models"]:
            pr = CA.get_predictions(df, cfg, t3["split"], fs, mk, num, cat, smoke=a.smoke, log=log)
            ca, te = pr["ca"], pr["te"]
            p_by = {}
            for method in t3["calibrations"][mk]:
                cal = C.Calibrator(method, cfg["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], y_all[ca], ca)
                assert not (set(cal.fit_row_ids) & set(te)), "calibrator saw test rows"
                p_by[method] = cal.transform(pr["p_te"])
            o, day_id, nd = to_orders(df, te, p_by, cfg)
            if nd0 is None: nd0 = nd; W = day_bootstrap(nd, B, cfg["seed"])
            assert nd == nd0
            src[(mk, fs)] = dict(o=o, day=day_id, D=nd, methods=list(p_by))
    log("order-level probabilities ready")

    # ---- capacity per source from the RAW fixed policy (as task 2), in ORDERS per day
    cap_rows, Cs = [], {}
    for (mk, fs), s in src.items():
        basis = "p_" + (t3["main_calibration"][mk] if t3.get("capacity_basis", "raw") == "main_calibration" else "none")   # default "raw" = DataCo behaviour; Olist sets main_calibration
        qraw = np.bincount(s["day"][assign_band(s["o"][basis].to_numpy(), fx["low"], fx["high"]) >= 1], minlength=s["D"])
        for t in loads:
            c_ = int(max(1, round(qraw.mean() / t))); Cs[(mk, fs, t)] = c_
            cap_rows.append({"model": mk, "feature_set": fs, "load_target": t, "capacity_C": c_, "days": s["D"], "orders_per_day": len(s["o"]) / s["D"],
                             "mean_daily_escalated_raw_fixed": float(qraw.mean()), "realised_mean_load_raw_fixed": float(qraw.mean() / c_)})
    if a.handoff_only:
        write_verification(out, cfg, a, src, Cs, loads, settings, variants, fx, ic); log("handoff only: verification_inputs.json rewritten"); return
    pd.DataFrame(cap_rows).to_csv(out / "partT3_capacity.csv", index=False)

    # ---- grid, parallel over groups
    tasks = []
    for (mk, fs), s in src.items():
        o = s["o"]; ts = o.ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
        for method in s["methods"]:
            for thr, th in (("fixed", fx), ("icies", ic)):
                for t in loads:
                    for ld in ("backlog", "planned"):
                        if ld == "planned" and not (method == t3["main_calibration"][mk] and thr == "fixed"): continue
                        tasks.append(dict(model=mk, fs=fs, calibration=method, thr=thr, low=th["low"], high=th["high"], load_target=t, load_def=ld, C=Cs[(mk, fs, t)],
                                          p=o["p_" + method].to_numpy(), y=o.y.to_numpy(), ids=o.oid.to_numpy(), ts=ts, day=s["day"], D=s["D"], cfg=cfg, W=W, ci=CI,
                                          settings=settings, variants=variants, strategies=t3["strategies"]))
    log(f"{len(tasks)} groups")
    res = Parallel(n_jobs=nj, batch_size=1)(delayed(run_group)(x) for x in tasks)
    rows = [r for g in res for r in g]
    R = pd.DataFrame(rows); R.to_csv(out / "partT3_results.csv.gz", index=False)
    log(f"grid done: {len(R)} rows")

    # ---- handoff: three policies to verify
    write_verification(out, cfg, a, src, Cs, loads, settings, variants, fx, ic)
    man = {"smoke": a.smoke, "bootstrap_n": B, "config_sha256": hashlib.sha256(Path(a.config).read_bytes()).hexdigest(), "runtime_seconds": round(time.time() - t0, 1),
           "n_jobs": nj, "python": platform.python_version(), "rows": len(R), "unit": "order", "test_days": int(nd0),
           "test_orders": {f"{k[0]}|{k[1]}": int(len(v["o"])) for k, v in src.items()}}
    import numpy, pandas, scipy, sklearn, lightgbm
    man["libraries"] = {"numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__}
    (out / "run_manifest_task3.json").write_text(json.dumps(man, indent=2))
    from src import results_task3_md as R3
    R3.write(out, cfg, man, (out.parent.parent / "RESULTS_TASK3.md") if not a.smoke else out / "RESULTS_TASK3.md")
    log("done")


def class_table(p, band, y, day, nd, kq):
    """Abstraction for the UPPAAL model: each escalated band is split into kq equal-count classes by p. Returns class stats and daily counts [day][class]."""
    cls, cols = [], []
    for b in (1, 2):
        idx = np.flatnonzero(band == b)
        if idx.size == 0: continue
        edges = np.unique(np.quantile(p[idx], np.linspace(0, 1, kq + 1)[1:-1]))
        k = np.searchsorted(edges, p[idx], side="right")
        for j in range(len(edges) + 1):
            m = idx[k == j]
            if m.size == 0: continue
            cls.append({"band": "MEDIUM" if b == 1 else "HIGH", "p_mean": float(p[m].mean()), "late_rate": float(y[m].mean()), "n": int(m.size)})
            cols.append(np.bincount(day[m], minlength=nd))
    return cls, np.array(cols).T.astype(int).tolist()


def write_verification(out, cfg, a, src, Cs, loads, settings, variants, fx, ic):
    t3 = cfg["task3"]; rv = cfg["task2"]["reviewer"]
    target = out.parent / cfg["task2"]["verification_file"] if not a.smoke else out / "verification_inputs.json"
    old = json.loads(target.read_text()) if target.exists() else {}
    ver = {k: v for k, v in old.items() if k != "policies"}
    if "policies" in old and "task2_policies" not in ver and "policies_to_verify" not in old: ver["task2_policies"] = old["policies"]
    ver.update({"generated_by": "run_task3.py (policies_to_verify); task2_policies come from run_task2.py", "config_sha256_task3": hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),
                "unit": "order (one scored order per row; its p = mean of its items' calibrated p); day = calendar day of the order timestamp",
                "reviewer_model": {"acc": "max(acc_min, acc_0 - k * max(0, load - 1))", "load": "escalated queue / capacity_C (backlog definition)", "settings": settings,
                                   "reference_setting": rv["reference"]},
                "cost_model": cfg["costs"], "cost_variants": variants,
                "value_of_review_rule": {"value": "V = [a*p*G_b - (1-a)*(1-p)*CI] - d*[p*G_b - (1-p)*CI],  G_b = CL*(1-f_b) - CI,  d = default action without review",
                                         "selection": "per day: highest V first, only V > 0, at most C orders; a = acc(load_d) for the day", "model_confidence": "max(p, 1-p)"},
                "over_capacity_modes": {"main": "auto (band action)", "secondary": "unreviewed (no action)"}})
    pols = []
    for (mk, fs), s in src.items():
        o = s["o"]; day = s["day"]; nd = s["D"]
        for pv in t3["verification"]:
            method = t3["main_calibration"][mk] if pv["calibration"] == "main" else pv["calibration"]
            th = t3["thresholds"][pv["thresholds"]]
            p = o["p_" + method].to_numpy(); band = assign_band(p, th["low"], th["high"]); arr = {}
            for k, nm in enumerate(["LOW", "MEDIUM", "HIGH"]):
                cnt = np.bincount(day[band == k], minlength=nd); vals, c_ = np.unique(cnt, return_counts=True)
                arr[nm] = {"mean": float(cnt.mean()), "std": float(cnt.std()), "max": int(cnt.max()), "p50": float(np.percentile(cnt, 50)), "p95": float(np.percentile(cnt, 95)),
                           "pmf": {str(int(v)): float(n / nd) for v, n in zip(vals, c_)}, "late_rate_in_band": float(o.y.to_numpy()[band == k].mean()) if (band == k).any() else None}
            cls, cnts = class_table(p, band, o.y.to_numpy(), day, nd, t3.get("verification_classes_per_band", 4))
            pols.append({"model": mk, "feature_set": fs, "label": pv["label"], "calibration": method, "threshold_low": th["low"], "threshold_high": th["high"], "selection": pv["selection"],
                         "capacity_C_by_load_target": {str(t): Cs[(mk, fs, t)] for t in loads}, "days": nd, "daily_arrivals_per_band_orders": arr,
                         "classes": cls, "daily_class_counts": cnts})
    ver["policies_to_verify"] = pols
    target.write_text(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
