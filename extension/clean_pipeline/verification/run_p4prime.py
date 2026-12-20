"""Task 10, Part B: property P4' = "Pr[a day on which review is worse than no review] <= alpha", alpha in {0.05, 0.10}, by UPPAAL SMC hypothesis testing.
Each SMC run simulates ONE day drawn from the arrival table of the test period (Config.oneday), so the probability is per day. Hypothesis test: verifyta -a 0.05 -B 0.05 -E 0.01
(false negative and false positive probability 0.05, indifference region +-0.01 around alpha), i.e. 95% confidence. An estimate with 1000 runs and its 95% CI is reported next to each verdict.
Policies: fixed 0.50/0.75 + FIFO (fixed), nominal value-of-review rule (vor), robust rule with accuracy interval +-0.05 (vorr). Both datasets.
Usage: python verification/run_p4prime.py [--jobs 8] [--quick]"""
import argparse, itertools, json, os, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_model as G
from run_verification import VERIFYTA, ANSI

OLIST = HERE.parents[1] / "clean_pipeline_olist"
DATA = {"dataco": (HERE.parent / "results" / "verification_inputs.json", G.POLICY_KEYS.copy()),
        "olist": (OLIST / "results" / "verification_inputs.json", {"fixed": "fixed_cost_thresholds", "icies": "review_share_35", "vor": "value_of_review_on_cost_thresholds", "vorr": "value_of_review_on_cost_thresholds"})}
ALPHAS = (0.05, 0.10)


def parse(out):
    res, cur = [], None
    for ln in out.splitlines():
        if ln.startswith("Verifying formula"): cur = {"verdict": None}; res.append(cur)
        elif cur is not None and "Formula is satisfied" in ln: cur["verdict"] = True
        elif cur is not None and "Formula is NOT satisfied" in ln: cur["verdict"] = False
        m = re.search(r"\((\d+)/(\d+) runs\)", ln)
        if m and cur is not None:
            cur.update(succ=int(m.group(1)), runs=int(m.group(2)))
            m2 = re.search(r"in \[([-\d.eE+]+),([-\d.eE+]+)\]", ln)
            if m2: cur.update(lo=float(m2.group(1)), hi=float(m2.group(2)))
            elif "H0" not in ln and "H1" not in ln:
                from scipy.stats import beta
                n, k = cur["runs"], cur["succ"]; cur.update(lo=0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), hi=1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)))
    return res


def run_one(args):
    ds, pol, load, rev, mode, build, seed = args
    ver_path, keys = DATA[ds]; G.POLICY_KEYS.clear(); G.POLICY_KEYS.update(keys)
    ver = json.loads(Path(ver_path).read_text()); cfg = G.Config("lgbm_balanced", "A", pol, load, rev, mode, oneday=True)
    d = Path(build) / ds / cfg.tag(); d.mkdir(parents=True, exist_ok=True)
    xml, P = G.build(ver, cfg, True); (d / "model.xml").write_text(xml); H = 2 * P["C"] + 1 + 5
    q = [f"Pr[<={H}](<> harm_days >= 1) <= {a}" for a in ALPHAS] + [f"Pr[<={H}; 1000](<> harm_days >= 1)"]; (d / "p4prime.q").write_text("\n".join(q) + "\n")
    t0 = time.time()
    r = subprocess.run([VERIFYTA, "-q", "-s", "-a", "0.05", "-B", "0.05", "-E", "0.01", "-r", str(seed), str(d / "model.xml"), str(d / "p4prime.q")], capture_output=True, text=True, timeout=1800)
    res = parse(ANSI.sub("", r.stdout))
    if len(res) != 3 or any(x["verdict"] is None for x in res): raise RuntimeError(f"P4' run failed for {ds} {cfg.tag()}:\n{r.stdout[-600:]}\n{r.stderr[-600:]}")
    est = res[2]; rows = []
    for a, x in zip(ALPHAS, res[:2]):
        rows.append(dict(dataset=ds, policy=pol, load=load, C=P["C"], reviewer=rev, mode=mode, alpha=a, verdict="holds" if x["verdict"] else "VIOLATED", test_runs=x["runs"], confidence=0.95,
                         p_harm_day=est["succ"] / est["runs"], p_lo=est["lo"], p_hi=est["hi"], seconds=round(time.time() - t0, 1)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--quick", action="store_true"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv); t0 = time.time(); build = HERE / "build_p4prime"
    cfgs = [(ds, pol, load, rev, mode, str(build), a.seed + i) for i, (ds, pol, load, rev, mode) in enumerate(itertools.product(
        DATA, ["fixed", "vor", "vorr"], [1.0, 2.0] if a.quick else [0.5, 1.0, 1.5, 2.0], ["ref"] if a.quick else ["ref", "worst"], ["auto"] if a.quick else ["auto", "unreviewed"]))]
    print(f"{len(cfgs)} configs", flush=True); rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for i, r in enumerate(ex.map(run_one, cfgs)): rows += r; print(f"  [{time.time() - t0:5.0f}s] {i + 1}/{len(cfgs)}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(HERE / ("results_p4prime_quick.csv" if a.quick else "results_p4prime.csv"), index=False)
    (HERE / "run_manifest_p4prime.json").write_text(json.dumps({"wall_seconds": round(time.time() - t0), "configs": len(cfgs), "rows": len(df), "alphas": list(ALPHAS), "alpha_beta": 0.05, "epsilon": 0.01, "seed": a.seed}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
