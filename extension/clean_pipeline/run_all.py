"""Run the whole clean pipeline end to end:  python run_all.py [--config config.yaml] [--out results] [--smoke]
The test rows are touched once per (split, model) for final evaluation. Calibrators are fitted on the calibration part only."""
import argparse, hashlib, json, platform, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import data as D, splits as SP, models as M, calibration as C, metrics as MT, evaluate as EV, icies_repro as IR


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--figures", default=None)
    ap.add_argument("--smoke", action="store_true", help="small sample + few bootstrap resamples (tests only)")
    a = ap.parse_args(argv)
    t0 = time.time()
    cfg = D.load_config(a.config)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(a.figures) if a.figures else out.parent / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    B = cfg["smoke"]["bootstrap_n"] if a.smoke else cfg["bootstrap"]["n"]
    df = D.load_raw(cfg, n_orders=cfg["smoke"]["n_orders"] if a.smoke else None)
    tgt, oid = cfg["data"]["target"], cfg["data"]["order_id"]
    y_all = df[tgt].to_numpy()
    log = lambda m: print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)
    log(f"rows={len(df)} orders={df[oid].nunique()} bootstrap={B} smoke={a.smoke}")

    avail = D.availability_table(cfg, df.columns); avail.to_csv(out / "feature_availability.csv", index=False)
    sets = {s: D.feature_lists(cfg, s) for s in ("A", "B")}
    pd.DataFrame([{"feature_set": s, "n_numeric": len(n), "n_categorical": len(c), "numeric": "; ".join(n), "categorical": "; ".join(c)}
                  for s, (n, c) in sets.items()]).to_csv(out / "feature_sets.csv", index=False)

    R = {k: [] for k in ("split", "metrics", "ece", "policy", "cost", "rel")}
    esc_store, parts_by_split, clean_rows = {}, {}, []
    for split in ("item", "order", "temporal"):
        parts = SP.make_splits(df, cfg, split); parts_by_split[split] = parts
        assert not (set(parts["train"]) & set(parts["test"])) and not (set(parts["cal"]) & set(parts["test"])) and not (set(parts["train"]) & set(parts["cal"]))
        R["split"].append(SP.split_summary(df, parts, cfg, split))
        te, ca, tr = parts["test"], parts["cal"], parts["train"]
        boot = MT.Bootstrap(df[oid].to_numpy()[te], B, cfg["seed"], cfg["bootstrap"]["ci"])
        log(f"split={split} train/cal/test = {len(tr)}/{len(ca)}/{len(te)}")
        for fs, (num, cat) in sets.items():
            X = df[num + cat]
            for key in M.model_keys(cfg):
                ts = time.time()
                model = M.finalize_for_prediction(M.make_model(key, num, cat, cfg, smoke=a.smoke).fit(X.iloc[tr], y_all[tr]))
                p_cal = model.predict_proba(X.iloc[ca])[:, 1]; p_te = model.predict_proba(X.iloc[te])[:, 1]
                for method in cfg["calibration"]["methods"]:
                    cal = C.Calibrator(method, cfg["calibration"]["platt_clip"]).fit(p_cal, y_all[ca], ca)
                    assert not (set(cal.fit_row_ids) & set(te)), "calibrator saw test rows"
                    pt = cal.transform(p_te)
                    k = {"split": split, "feature_set": fs, "model": key, "calibration": method}
                    r = EV.evaluate_cell(k, pt, y_all[te], boot, cfg)
                    for n in ("metrics", "ece", "policy", "cost", "rel"): R[n] += r[n]
                    esc_store[(split, fs, key, method)] = r["main_arrays"]
                    if split == "item" and fs == "A" and key == "lgbm_plain" and method == "none":
                        for lo, hi, lab in ((cfg["icies_reproduction"]["policy"]["low"], cfg["icies_reproduction"]["policy"]["high"], "clean pipeline, ICIES policy"),
                                            (cfg["policy"]["main"]["low"], cfg["policy"]["main"]["high"], "clean pipeline, paper policy")):
                            clean_rows.append((lab, pt, y_all[te], lo, hi))
                log(f"  {split}/{fs}/{key}: fit+eval {time.time()-ts:.1f}s")

    # ---- paired raw-vs-calibrated escalation (the paper's key table)
    rows = []
    for (split, fs, key, method), arr in esc_store.items():
        if method == "none": continue
        raw = esc_store[(split, fs, key, "none")]
        ci = cfg["bootstrap"]["ci"]
        row = {"split": split, "feature_set": fs, "model": key, "calibration": method}
        for nm in ("escalation_share", "share_MEDIUM", "share_HIGH", "ece"):
            for tag, v in (("raw", raw[nm]), (method, arr[nm])):
                pt, lo, hi = MT.summarize(v, ci); row[f"{nm}_{'raw' if tag == 'raw' else 'cal'}"] = pt; row[f"{nm}_{'raw' if tag == 'raw' else 'cal'}_lo"] = lo; row[f"{nm}_{'raw' if tag == 'raw' else 'cal'}_hi"] = hi
            pt, lo, hi = MT.summarize(arr[nm] - raw[nm], ci)
            row[f"{nm}_diff"], row[f"{nm}_diff_lo"], row[f"{nm}_diff_hi"] = pt, lo, hi
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "escalation_raw_vs_calibrated.csv", index=False)

    for name, fn in (("split", "split_summary"), ("metrics", "model_metrics"), ("ece", "calibration_ece"),
                     ("policy", "policy_bands"), ("cost", "cost_savings"), ("rel", "reliability_bins")):
        table = pd.concat(R[name]) if name == "split" else pd.DataFrame(R[name])
        table.to_csv(out / f"{fn}.csv", index=False)

    ic = IR.icies_reproduction(df, parts_by_split["item"], cfg, clean_rows)
    ic.to_csv(out / "cost_icies_reproduction.csv", index=False)
    log("ICIES reproduction: " + ic.attrs["crosscheck"])

    from src import figures as FG, results_md as RM
    FG.reliability_figures(pd.read_csv(out / "reliability_bins.csv"), cfg, fig_dir)
    manifest = {"seed": cfg["seed"], "smoke": a.smoke, "bootstrap_n": B, "rows": int(len(df)), "orders": int(df[oid].nunique()),
                "config_sha256": hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),
                "python": platform.python_version(), "icies_crosscheck": ic.attrs["crosscheck"],
                "libraries": {m: __import__(m).__version__ for m in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "matplotlib", "yaml")},
                "runtime_seconds": round(time.time() - t0, 1)}
    try: manifest["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cfg["_dir"], text=True).strip()
    except Exception: manifest["git_commit"] = None
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    RM.write_results_md(out, cfg, manifest, Path(out).parent / "RESULTS.md" if not a.smoke else out / "RESULTS.md")
    log(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
