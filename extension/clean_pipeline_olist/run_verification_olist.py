"""UPPAAL verification of the three Olist policies (class-weighted model, feature set A): 3 policies x 4 loads x 2 reviewers x 2 over-capacity modes.
Reuses extension/clean_pipeline/verification/{gen_model,run_verification}.py unchanged; only the policy labels and output paths differ.
Then validates the SMC estimates against the Python simulation (partT3_results.csv.gz).   python run_verification_olist.py [--jobs 6] [--runs 200] [--quick]"""
import argparse, json, re, sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CP = HERE.parent / "clean_pipeline"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(CP)); sys.path.insert(0, str(CP / "verification"))
import gen_model as G          # noqa: E402
import run_verification as RV  # noqa: E402
from src import data as D      # noqa: E402

_ONE_SIDED = re.compile(r"\((\d+) runs\) E\(max\) = ([≥≤]) ([-\d.eE+]+) \(95% CI\)(.*?)mean=([-\d.eE+]+)", re.S)


def fix_one_sided(out):
    """verifyta prints `E(max) = >= L` (or `<=`) instead of `x +- h` when almost all runs give the same value (e.g. 192 of 200 runs equal 0). The DataCo parser has no
    rule for it. Here the sample mean (printed on the 'Values in' line) is used as the estimate and the one-sided bound is mirrored: half-width = |mean - bound|."""
    def sub(m):
        n, _, b, mid, mean = m.group(1), m.group(2), float(m.group(3)), m.group(4), float(m.group(5))
        return f"({n} runs) E(max) = {mean} ± {abs(mean - b)} (95% CI){mid}mean={mean}"
    return _ONE_SIDED.sub(sub, out)


# The reused queries read the final value as E(max: value_total), which is right only if the counter never decreases (DataCo: every day adds a positive saving).
# On Olist the daily value is negative, so the maximum over a run is the initial 0. Fix without touching the shared code: the generated model gets two extra counters
# value_off / norev_off that add (daily value + OFFSET) with OFFSET large enough to make every increment non-negative; the queries read them and the offset is removed afterwards.
OFFSET = 0
_build, _smc_queries = G.build, RV.smc_queries


def build_with_offset(ver, cfg, smc):
    xml, P = _build(ver, cfg, smc)
    if smc:
        a, b = "big norev_total = 0;", "value_total += val_day; norev_total += val_norev;"
        assert a in xml and b in xml, "generated model changed: update the offset patch"
        xml = xml.replace(a, a + " big value_off = 0; big norev_off = 0;").replace(b, b + f" value_off += val_day + {OFFSET}; norev_off += val_norev + {OFFSET};")
    return xml, P


G.build = build_with_offset
RV.smc_queries = lambda P, runs: [q.replace("max: value_total", "max: value_off").replace("max: norev_total", "max: norev_off") for q in _smc_queries(P, runs)]

_parse = RV.parse
RV.parse = lambda out: _parse(fix_one_sided(out))
G.POLICY_KEYS = {"fixed": "fixed_cost_thresholds", "icies": "review_share_35", "vor": "value_of_review_on_cost_thresholds"}   # labels of results/verification_inputs.json
SETTING = {"ref": "acc0=0.95|min=0.7|k=0.1", "worst": "acc0=0.95|min=0.6|k=0.2"}


def validate(res_csv, out_csv, cfg, days):
    """SMC mean inside the Python day-bootstrap CI (reviews per day: within 2% or inside the SMC CI); same rule as clean_pipeline/verification/validate.py."""
    t3 = cfg["task3"]; S = pd.read_csv(res_csv); T = pd.read_csv(HERE / "results" / "task3" / "partT3_results.csv.gz"); rows = []
    for (src, pol, load, rev, mode), g in S[S.property == "SMC"].groupby(["source", "policy", "load", "reviewer", "mode"]):
        mk, fs = src.split(":")
        thr, cal, strat = {"fixed": ("fixed", t3["main_calibration"][mk], "fifo"), "icies": ("icies", t3["main_calibration"][mk], "fifo"), "vor": ("fixed", t3["main_calibration"][mk], "vor")}[pol]
        sel = (T.model == mk) & (T.feature_set == fs) & (T.calibration == cal) & (T.thresholds == thr) & (T.load_target == load) & (T.load_def == "backlog") & \
              (T["mode"] == mode) & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting == SETTING[rev])
        py, pn = T[sel & (T.strategy == strat)], T[sel & (T.strategy == "none")]
        assert len(py) == 1 and len(pn) == 1, (src, pol, load, rev, mode)
        py, pn = py.iloc[0], pn.iloc[0]
        smc = lambda d: (lambda r: (r.value, r.lo, r.hi))(g[g.detail == d].iloc[0])
        for metric, (v, lo, hi), pv, plo, phi in [("mean daily value ($)", smc("value per day"), py.saving / days, py.saving_lo / days, py.saving_hi / days),
                                                  ("mean daily value, no review ($)", smc("norev per day"), pn.saving / days, pn.saving_lo / days, pn.saving_hi / days),
                                                  ("reviews per day", smc("reviews per day"), py.reviews_per_day, py.reviews_per_day, py.reviews_per_day)]:
            inside = plo - 1e-9 <= v <= phi + 1e-9
            rows.append({"source": src, "policy": pol, "load": load, "reviewer": rev, "mode": mode, "metric": metric, "smc": v, "smc_lo": lo, "smc_hi": hi, "python": pv, "python_lo": plo, "python_hi": phi,
                         "rel_diff_pct": 100 * (v - pv) / abs(pv) if pv else float("nan"),
                         "agrees": bool(inside) if metric != "reviews per day" else bool(abs(v - pv) <= max(0.02 * abs(pv), 1e-9) or lo <= pv <= hi)})
    V = pd.DataFrame(rows); V.to_csv(out_csv, index=False); return V


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--runs", type=int, default=200); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args(argv)
    out = HERE / "verification"; out.mkdir(exist_ok=True); js = HERE / "results" / "verification_inputs.json"
    global OFFSET
    ver = json.loads(js.read_text()); CI = ver["cost_model"]["intervention_cost"]
    OFFSET = int(CI * max(sum(r) for p in ver["policies_to_verify"] for r in p["daily_class_counts"])) + 1       # every daily value is >= -CI * (orders of the day)
    if not a.validate_only:
        RV.main(["--json", str(js), "--out", str(out), "--jobs", str(a.jobs), "--runs", str(a.runs), "--sources", "lgbm_balanced:A"] + (["--quick"] if a.quick else []))
    rc = out / ("results_quick.csv" if a.quick else "results.csv"); R = pd.read_csv(rc)
    if not a.validate_only:                                                         # remove the offset (value per day = E(max value_off) / DAYS - OFFSET)
        m = R.property.eq("SMC") & R.detail.isin(["value per day", "norev per day"])
        for c in ("value", "lo", "hi"): R.loc[m, c] = R.loc[m, c] - OFFSET
        R.to_csv(rc, index=False)
    cfg = D.load_config(str(HERE / "config.yaml")); days = json.loads(js.read_text())["policies_to_verify"][0]["days"]
    V = validate(out / ("results_quick.csv" if a.quick else "results.csv"), out / "validation.csv", cfg, days)
    print(V.groupby(["metric", "policy"]).agg(n=("agrees", "size"), agree=("agrees", "sum"), max_abs_rel_diff_pct=("rel_diff_pct", lambda s: s.abs().max())))


if __name__ == "__main__":
    main()
