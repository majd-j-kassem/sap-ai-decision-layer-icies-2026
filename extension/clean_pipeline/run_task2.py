"""Task 2:  python run_task2.py [--config config.yaml] [--out results/task2] [--smoke]
Part A  calibration methods (prior shift, Venn-Abers added) + course-study reproduction
Part B  workload-dependent reviewer   Part C  capacity-aware rule   Part D  handoff json for verification"""
import argparse, hashlib, json, platform, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import data as D, splits as SP, models as M, calibration as C, metrics as MT, ext_eval as XE, course_study as CS, reviewer as RV
from src.policy import assign_band, grid_policies


def day_bootstrap(n_days, n, seed):
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n).astype(float)
    return np.vstack([np.ones(n_days), counts])


def ci_of(W, X, ci):
    """X: (series, days). Returns point, lo, hi arrays over series for the SUM over days."""
    T = W @ X.T
    a = (1 - ci) / 2
    lo, hi = np.percentile(T[1:], [100 * a, 100 * (1 - a)], axis=0)
    return T[0], lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "task2"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)
    cfg = D.load_config(a.config); t2 = cfg["task2"]; rv = t2["reviewer"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B = cfg["smoke"]["bootstrap_n"] if a.smoke else cfg["bootstrap"]["n"]; CI = cfg["bootstrap"]["ci"]
    df = D.load_raw(cfg, n_orders=cfg["smoke"]["n_orders"] if a.smoke else None)
    tgt, oid = cfg["data"]["target"], cfg["data"]["order_id"]; y_all = df[tgt].to_numpy()
    sets = {s: D.feature_lists(cfg, s) for s in ("A", "B")}
    pol_main = cfg["policy"]["main"]
    log(f"rows={len(df)} bootstrap={B} smoke={a.smoke}")

    # ------------------------------------------------------------------ Part A
    rowsA, probs = [], {}
    for split in t2["splits"]:
        parts = SP.make_splits(df, cfg, split); tr, ca, te = parts["train"], parts["cal"], parts["test"]
        boot = MT.Bootstrap(df[oid].to_numpy()[te], B, cfg["seed"], CI)
        pi = float(y_all[tr].mean())
        for fs, (num, cat) in sets.items():
            X = df[num + cat]
            for mk in t2["models"]:
                ts = time.time()
                model = M.finalize_for_prediction(M.make_model(mk, num, cat, cfg, smoke=a.smoke).fit(X.iloc[tr], y_all[tr]))
                p_cal, p_te = model.predict_proba(X.iloc[ca])[:, 1], model.predict_proba(X.iloc[te])[:, 1]
                p_by = {}
                for method in t2["methods"]:
                    cal = C.Calibrator(method, cfg["calibration"]["platt_clip"], prior=pi).fit(p_cal, y_all[ca], ca)
                    assert not (set(cal.fit_row_ids) & set(te)), "calibrator saw test rows"
                    p_by[method] = cal.transform(p_te)
                    key = {"split": split, "feature_set": fs, "model": mk, "calibration": method}
                    rowsA.append(XE.evaluate_pair(key, p_by["none"], p_by[method], y_all[te], boot, cfg))
                if split == rv["split"]: probs[(mk, fs)] = (p_by, te)
                log(f"  A {split}/{fs}/{mk}: {time.time()-ts:.1f}s")
    pd.DataFrame(rowsA).to_csv(out / "partA_calibration_methods.csv", index=False)

    cs, meta = CS.reproduce(df, cfg)
    cs.to_csv(out / "partA_course_study.csv", index=False)
    (out / "partA_course_study_meta.json").write_text(json.dumps(meta, indent=2))
    log("course study reproduced")

    # ------------------------------------------------------------------ Part B / C
    settings = RV.reviewer_settings(cfg)
    loads = [float(x) for x in rv["load_targets"]]
    policies = grid_policies(cfg)
    variants = {k: (cfg["costs"]["medium_residual_factor"] if v is None else v) for k, v in rv["cost_variants"].items()}
    rowsB, daily, load_rows, nr_rows = [], {}, [], []
    Wd = None
    for (mk, fs), (p_by, te) in probs.items():
        ts_ = df["_order_ts"].to_numpy()[te]
        order = np.lexsort((te, ts_))                                  # arrival order: timestamp, then row index
        y = y_all[te][order]; day_id, nd, days = RV.day_structure(ts_[order])
        if Wd is None: Wd = day_bootstrap(nd, B, cfg["seed"])
        P = {m: p_by[m][order] for m in p_by}
        raw_q = np.bincount(day_id[assign_band(P["none"], pol_main["low"], pol_main["high"]) >= 1], minlength=nd)
        Cs = {t: (float("inf") if not np.isfinite(t) else float(max(1, round(raw_q.mean() / t)))) for t in loads}
        for t, c_ in Cs.items():
            load_rows.append({"model": mk, "feature_set": fs, "load_target": t, "capacity_C": c_, "days": nd, "mean_daily_queue_raw_main": raw_q.mean(),
                              "realised_mean_load_raw_main": (raw_q.mean() / c_ if np.isfinite(c_) else 0.0)})
        for method in p_by:
            p = P[method]
            for lo, hi in policies:
                band = assign_band(p, lo, hi); esc = band >= 1
                q = np.bincount(day_id[esc], minlength=nd).astype(float)
                nr = {vn: RV.no_review_daily(band, y, day_id, nd, cfg, mf) for vn, mf in variants.items()}
                X = np.array([nr[vn][0] for vn in variants] + [nr["existing"][1], nr["existing"][2]]); pt, lo_, hi_ = ci_of(Wd, X, CI)
                row = {"model": mk, "feature_set": fs, "calibration": method, "low": lo, "high": hi}
                for i, vn in enumerate(variants): row[f"saving_{vn}"], row[f"saving_{vn}_lo"], row[f"saving_{vn}_hi"] = pt[i], lo_[i], hi_[i]
                row["late_caught"], row["unnecessary_interventions"] = pt[len(variants)], pt[len(variants) + 1]
                nr_rows.append(row)
                for t, Cap in Cs.items():
                    for sel in rv["selections"]:
                        rev = RV.review_slots(esc, day_id, nd, Cap, sel, p)
                        assert (np.bincount(day_id[rev], minlength=nd) <= (Cap if np.isfinite(Cap) else 1e18)).all()
                        cnt = RV.counts(band, y, day_id, nd, rev, esc)
                        loadv = q / Cap if np.isfinite(Cap) else np.zeros(nd)
                        late_total = float(y.sum())
                        for mode in rv["over_capacity_modes"]:
                            series, meta_rows = [], []
                            for st in settings:
                                for vn, mf in variants.items():
                                    sv, cg, un, acc = RV.apply_reviewer(cnt, q, Cap, st, mode, cfg, mf)
                                    series.append(sv); meta_rows.append((st, vn, "saving"))
                                    if vn == "existing":
                                        series.append(cg); meta_rows.append((st, vn, "caught")); series.append(un); meta_rows.append((st, vn, "unnecessary"))
                                        series.append(acc * 1.0); meta_rows.append((st, vn, "acc_sum"))
                            X = np.array(series); pt, lo_, hi_ = ci_of(Wd, X, CI)
                            res = {}
                            for i, (st, vn, kind) in enumerate(meta_rows):
                                res.setdefault(st["setting"], {})[(vn, kind)] = (pt[i], lo_[i], hi_[i])
                                if kind == "saving": daily[(mk, fs, method, lo, hi, sel, t, mode, st["setting"], vn)] = X[i].astype(np.float32)
                            for st in settings:
                                r = res[st["setting"]]
                                row = {"model": mk, "feature_set": fs, "calibration": method, "low": lo, "high": hi, "selection": sel, "load_target": t,
                                       "capacity_C": Cap, "mode": mode, "setting": st["setting"], "acc_0": st["acc_0"], "acc_min": st["acc_min"], "k": st["k"],
                                       "mean_daily_load": float(loadv.mean()), "max_daily_load": float(loadv.max()), "days_over_capacity": int((loadv > 1).sum()),
                                       "days": nd, "mean_daily_queue": float(q.mean()), "late_total": late_total,
                                       "mean_review_accuracy": r[("existing", "acc_sum")][0] / nd}
                                for vn in variants: row[f"saving_{vn}"], row[f"saving_{vn}_lo"], row[f"saving_{vn}_hi"] = r[(vn, "saving")]
                                row["late_caught"], row["late_caught_lo"], row["late_caught_hi"] = r[("existing", "caught")]
                                row["unnecessary_interventions"], row["unnecessary_lo"], row["unnecessary_hi"] = r[("existing", "unnecessary")]
                                rowsB.append(row)
        log(f"  B {mk}/{fs}: {len(rowsB)} rows")
    sims = pd.DataFrame(rowsB)
    sims.to_csv(out / "partB_reviewer_sims.csv.gz", index=False)
    pd.DataFrame(load_rows).to_csv(out / "partB_capacity.csv", index=False)
    pd.DataFrame(nr_rows).to_csv(out / "partB_no_review_baseline.csv", index=False)

    # ---- ranking: does the best (calibration, thresholds) under load-dependent accuracy differ from the perfect-reviewer / unlimited-capacity pick?
    rank_rows = []
    cand_keys = sims[["calibration", "low", "high"]].drop_duplicates().itertuples(index=False, name=None)
    cands = list(cand_keys)
    for (mk, fs), g0 in sims.groupby(["model", "feature_set"]):
        for vn in variants:
            col = f"saving_{vn}"
            base = g0[(g0.load_target == float("inf")) & (g0.setting == "perfect") & (g0["mode"] == rv["over_capacity_modes"][0]) & (g0.selection == rv["selections"][0])].set_index(["calibration", "low", "high"])[col]
            base_best = base.idxmax(); base_raw = base.xs("none", level=0); base_raw_best = base_raw.idxmax()
            for (sel, t, mode, st), g in g0.groupby(["selection", "load_target", "mode", "setting"]):
                s = g.set_index(["calibration", "low", "high"])[col]
                best = s.idxmax(); b_raw = s.xs("none", level=0); best_raw = b_raw.idxmax()
                rho = spearmanr(base.reindex(s.index).to_numpy(), s.to_numpy())[0]
                dk = [f"{mk}|{fs}|{m}|{lo}|{hi}|{sel}|{t}|{mode}|{st}|{vn}" for m, lo, hi in (best, base_best)]
                da, db = (daily[(mk, fs, best[0], best[1], best[2], sel, t, mode, st, vn)], daily[(mk, fs, base_best[0], base_best[1], base_best[2], sel, t, mode, st, vn)])
                reg_pt, reg_lo, reg_hi = ci_of(Wd, (da - db)[None, :].astype(float), CI)
                rank_rows.append({"model": mk, "feature_set": fs, "cost_variant": vn, "selection": sel, "load_target": t, "mode": mode, "setting": st,
                                  "best_calibration": best[0], "best_low": best[1], "best_high": best[2], "best_saving": float(s.max()),
                                  "literature_best_calibration": base_best[0], "literature_best_low": base_best[1], "literature_best_high": base_best[2],
                                  "saving_of_literature_best_under_this_reviewer": float(s.loc[base_best]),
                                  "regret_of_literature_pick": float(s.max() - s.loc[base_best]),
                                  "gain_of_best_over_literature_pick": float(reg_pt[0]), "gain_lo": float(reg_lo[0]), "gain_hi": float(reg_hi[0]),
                                  "best_differs": best != base_best, "spearman_vs_literature": rho,
                                  "best_thresholds_with_raw_p": f"{best_raw[0]}/{best_raw[1]}", "literature_best_thresholds_with_raw_p": f"{base_raw_best[0]}/{base_raw_best[1]}",
                                  "raw_thresholds_pick_differs": best_raw != base_raw_best,
                                  "saving_main_policy_raw": float(s.loc[("none", pol_main["low"], pol_main["high"])])})
    ranking = pd.DataFrame(rank_rows); ranking.to_csv(out / "partB_ranking.csv", index=False)
    log("ranking done")

    # ---- Part C: capacity-aware (topC) minus fixed (fifo), paired by day
    cr = []
    key_cols = ["model", "feature_set", "calibration", "low", "high", "load_target", "mode", "setting"]
    for (mk, fs, method, lo, hi, t, mode, st), g in sims[sims.load_target.apply(np.isfinite)].groupby(key_cols):
        d = {}
        row = {"model": mk, "feature_set": fs, "calibration": method, "low": lo, "high": hi, "load_target": t, "mode": mode, "setting": st}
        for vn in variants:
            diff = daily[(mk, fs, method, lo, hi, "topC", t, mode, st, vn)].astype(float) - daily[(mk, fs, method, lo, hi, "fifo", t, mode, st, vn)].astype(float)
            pt, lo_, hi_ = ci_of(Wd, diff[None, :], CI)
            row[f"saving_gain_{vn}"], row[f"saving_gain_{vn}_lo"], row[f"saving_gain_{vn}_hi"] = float(pt[0]), float(lo_[0]), float(hi_[0])
        cr.append(row)
    pd.DataFrame(cr).to_csv(out / "partC_capacity_aware_vs_fixed.csv.gz", index=False)
    log("part C done")

    # ------------------------------------------------------------------ Part D: handoff
    ref = rv["reference"]
    chosen = {}
    for (mk, fs), g0 in sims.groupby(["model", "feature_set"]):
        col = f"saving_{ref['cost_variant']}"
        picks = {"main_policy_raw": ("none", pol_main["low"], pol_main["high"], ref["selection"], ref["load_target"])}
        b = g0[(g0.load_target == float("inf")) & (g0.setting == "perfect") & (g0["mode"] == ref["mode"])].sort_values(col).iloc[-1]
        picks["best_literature_perfect_unlimited"] = (b.calibration, b.low, b.high, "fifo", ref["load_target"])
        sub = g0[(g0.load_target == ref["load_target"]) & (g0.setting == f"acc0={ref['acc_0']}|min={ref['acc_min']}|k={ref['k']}") & (g0["mode"] == ref["mode"])]
        for sel, nm in (("fifo", "best_fixed_thresholds_reference_reviewer"), ("topC", "best_capacity_aware_reference_reviewer")):
            b = sub[sub.selection == sel].sort_values(col).iloc[-1]; picks[nm] = (b.calibration, b.low, b.high, sel, ref["load_target"])
        chosen[(mk, fs)] = picks
    ver = {"generated_by": "run_task2.py", "config_sha256": hashlib.sha256(Path(a.config).read_bytes()).hexdigest(), "seed": cfg["seed"], "smoke": a.smoke,
           "unit": "one scored order item per row; day = calendar day of the order timestamp", "split": rv["split"],
           "reviewer_model": {"acc": "max(acc_min, acc_0 - k * max(0, load - 1))", "load": "queue / capacity_C", "settings": settings,
                              "over_capacity_modes": rv["over_capacity_modes"], "selections": rv["selections"], "reference_setting": ref},
           "cost_model": cfg["costs"], "policies": []}
    for (mk, fs), picks in chosen.items():
        p_by, te = probs[(mk, fs)]
        ts_ = df["_order_ts"].to_numpy()[te]; order = np.lexsort((te, ts_)); y = y_all[te][order]; day_id, nd, days = RV.day_structure(ts_[order])
        for label, (method, lo, hi, sel, t) in picks.items():
            p = p_by[method][order]; band = assign_band(p, lo, hi)
            arr = {}
            for k, nm in enumerate(["LOW", "MEDIUM", "HIGH"]):
                cnt_d = np.bincount(day_id[band == k], minlength=nd)
                vals, c_ = np.unique(cnt_d, return_counts=True)
                arr[nm] = {"mean": float(cnt_d.mean()), "std": float(cnt_d.std()), "max": int(cnt_d.max()), "p50": float(np.percentile(cnt_d, 50)), "p95": float(np.percentile(cnt_d, 95)),
                           "pmf": {str(int(v)): float(n / nd) for v, n in zip(vals, c_)}, "late_rate_in_band": float(y[band == k].mean()) if (band == k).any() else None}
            ver["policies"].append({"model": mk, "feature_set": fs, "label": label, "calibration": method, "threshold_low": lo, "threshold_high": hi, "selection": sel,
                                    "capacity_C": float(next(r["capacity_C"] for r in load_rows if r["model"] == mk and r["feature_set"] == fs and r["load_target"] == t)),
                                    "load_target": t, "days": nd, "daily_arrivals_per_band": arr})
    (out.parent / t2["verification_file"]).write_text(json.dumps(ver, indent=2, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else str(o)))
    manifest = {"smoke": a.smoke, "bootstrap_n": B, "config_sha256": hashlib.sha256(Path(a.config).read_bytes()).hexdigest(), "runtime_seconds": round(time.time() - t0, 1),
                "python": platform.python_version(), "libraries": {m: __import__(m).__version__ for m in ("numpy", "pandas", "scipy", "sklearn", "lightgbm")},
                "sim_rows": int(len(sims)), "course_study": meta}
    try: manifest["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cfg["_dir"], text=True).strip()
    except Exception: manifest["git_commit"] = None
    (out / "run_manifest_task2.json").write_text(json.dumps(manifest, indent=2))
    from src import results_task2_md as R2
    R2.write(out, cfg, manifest, out.parent.parent / "RESULTS_TASK2.md" if not a.smoke else out / "RESULTS_TASK2.md")
    log("done")


if __name__ == "__main__":
    main()
