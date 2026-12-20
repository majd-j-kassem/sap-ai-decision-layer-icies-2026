"""Re-run all UPPAAL queries:  python verification/run_verification.py [--jobs 6] [--runs 200] [--sources lgbm_balanced:A] [--quick]
For every (policy, load, reviewer, over-capacity mode) it generates the model from results/verification_inputs.json, runs the symbolic queries
(properties 1-3, smallest queue bound) and the SMC queries (properties 4-5, value and reviews per day), and writes results.csv + traces/.
verifyta: $VERIFYTA or /opt/uppaal/lib/app/bin/verifyta. Nothing else is simulated here: no substitute checker."""
import argparse, itertools, json, os, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_model as G

VERIFYTA = os.environ.get("VERIFYTA", "/opt/uppaal/lib/app/bin/verifyta")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LOADS = [0.5, 1.0, 1.5, 2.0]


def vt(args, timeout=1800):
    r = subprocess.run([VERIFYTA, "-q", "-s"] + args, capture_output=True, text=True, timeout=timeout)
    return ANSI.sub("", r.stdout), ANSI.sub("", r.stderr)


def parse(out):
    """-> list per formula: dict(verdict=True/False/None, mean, half, lo, hi, runs)."""
    res, cur = [], None
    for ln in out.splitlines():
        if ln.startswith("Verifying formula"):
            cur = {"verdict": None}; res.append(cur)
        elif cur is not None and "Formula is satisfied" in ln: cur["verdict"] = True
        elif cur is not None and "Formula is NOT satisfied" in ln: cur["verdict"] = False
        elif cur is not None and "Aborted" in ln: cur["verdict"] = None; cur["aborted"] = True
        m = re.search(r"\((\d+) runs\) E\(max\) = ([-\d.eE+]+) ± ([-\d.eE+]+)", ln)
        if m and cur is not None: cur.update(runs=int(m.group(1)), mean=float(m.group(2)), half=float(m.group(3)))
        m = re.search(r"\((\d+) runs\) E\(max\) = ≈ ([-\d.eE+]+)", ln)
        if m and cur is not None: cur.update(runs=int(m.group(1)), mean=float(m.group(2)), half=0.0)
        m = re.search(r"\((\d+)/(\d+) runs\)", ln)
        if m and cur is not None:
            succ, n = int(m.group(1)), int(m.group(2)); cur.update(runs=n, succ=succ)
            m2 = re.search(r"in \[([-\d.eE+]+),([-\d.eE+]+)\]", ln)
            if m2: cur.update(lo=float(m2.group(1)), hi=float(m2.group(2)))
            else:                                                         # verifyta prints no interval for this outcome: exact Clopper-Pearson 95%
                from scipy.stats import beta
                cur.update(lo=0.0 if succ == 0 else float(beta.ppf(0.025, succ, n - succ + 1)), hi=1.0 if succ == n else float(beta.ppf(0.975, succ + 1, n - succ)))
    return res


def smc_queries(P, runs):
    DL = 2 * P["C"] + 1; H = P["DAYS"] * DL + 5
    return [f"E[<={H}; {runs}](max: value_total)", f"E[<={H}; {runs}](max: reviews_total)", f"E[<={H}; {runs}](max: harm_days)",
            f"E[<={H}; {runs}](max: lowacc_days)", f"E[<={H}; {runs}](max: norev_total)", f"E[<={H}; {runs}](max: late_caught)",
            f"E[<={H}; {runs}](max: unnecessary)", f"Pr[<={H}; {runs}](<> harm_days >= 1)"]


def sym_queries(P):
    maxq = max(sum(r) for r in P["CNT"])
    qs = ["A[] reviews_today <= C", "A[] R.EOD imply undecided == 0", "A[] not deadlock", "A[] overflow <= 0"]
    qs += [f"A[] qlen <= {b}" for b in range(0, maxq + 1)]
    return qs, maxq


def acc_milli(P, q):
    e = q - P["C"]
    if e <= 0: return P["A0"]
    return max(P["AMIN"], P["A0"] - (2 * P["KK"] * e + P["C"]) // (2 * P["C"]))


def run_config(args):
    cfg, ver_path, build, runs, seed, trace_dir = args
    ver = json.loads(Path(ver_path).read_text())
    d = Path(build) / cfg.tag(); d.mkdir(parents=True, exist_ok=True)
    smc_xml, P = G.build(ver, cfg, True); sym_xml, _ = G.build(ver, cfg, False)
    (d / "model.xml").write_text(smc_xml); (d / "model_symbolic.xml").write_text(sym_xml)
    sq, maxq = sym_queries(P); (d / "symbolic.q").write_text("\n".join(sq) + "\n")
    mq = smc_queries(P, runs); (d / "smc.q").write_text("\n".join(mq) + "\n")
    base = {"source": f"{cfg.model}:{cfg.fs}", "policy": cfg.policy, "load": cfg.load, "C": P["C"], "reviewer": cfg.reviewer, "mode": cfg.mode}
    rows = []
    t0 = time.time()
    out, err = vt(["-T", str(d / "model_symbolic.xml"), str(d / "symbolic.q")])
    r = parse(out)
    if len(r) != len(sq) or any(x.get("aborted") for x in r): raise RuntimeError(f"symbolic run failed for {cfg.tag()}:\n{out[-800:]}\n{err[-800:]}")
    names = [("P1", "never more than C reviews in a day: A[] reviews_today <= C"), ("P3", "every escalated order decided by end of day: A[] EOD imply undecided == 0"),
             ("deadlock", "A[] not deadlock"), ("P2-overflow", "no order waits beyond capacity: A[] overflow <= 0")]
    for k, (pn, detail) in enumerate(names):
        rows.append({**base, "property": pn, "detail": detail, "verdict": "holds" if r[k]["verdict"] else "VIOLATED"})
        if not r[k]["verdict"] and k in (0, 1, 3):
            q1 = d / f"cex_{k}.q"; q1.write_text(sq[k] + "\n")
            o2, e2 = vt(["-t", "1", str(d / "model_symbolic.xml"), str(q1)])
            tr = (e2 or o2).splitlines()
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            (Path(trace_dir) / f"{cfg.tag()}__{pn}.txt").write_text(f"query: {sq[k]}\nconfig: {cfg}\n" + "\n".join(tr[:160]) + ("\n... (trace truncated)" if len(tr) > 160 else "") + "\n")
    bq = [x["verdict"] for x in r[4:]]
    smallest = next((b for b, v in zip(range(maxq + 1), bq) if v), None)
    rows.append({**base, "property": "P2", "detail": "smallest B with A[] qlen <= B", "value": smallest, "verdict": "holds" if smallest is not None and smallest <= P["C"] else "VIOLATED (queue exceeds C)",
                 "note": f"max orders per day in data = {maxq}; capacity C = {P['C']}; overflow beyond C = {max(0, (smallest or 0) - P['C'])}"})
    t_sym = time.time() - t0
    out, err = vt([str(d / "model.xml"), str(d / "smc.q"), "-r", str(seed)])
    r = parse(out)
    if len(r) != len(mq) or any(x.get("aborted") for x in r): raise RuntimeError(f"SMC run failed for {cfg.tag()}:\n{out[-800:]}\n{err[-800:]}")
    DAYS = P["DAYS"]
    def e(k): return r[k]["mean"], r[k]["mean"] - r[k]["half"], r[k]["mean"] + r[k]["half"]
    m = {n: e(i) for i, n in enumerate(["value", "reviews", "harm", "lowacc", "norev", "caught", "unnec"])}
    for n in ("value", "reviews", "norev", "caught", "unnec"):
        v, lo, hi = m[n]; rows.append({**base, "property": "SMC", "detail": f"{n} per day", "value": v / DAYS, "lo": lo / DAYS, "hi": hi / DAYS, "runs": runs})
    v, lo, hi = m["harm"]
    rows.append({**base, "property": "P4", "detail": "P(day with review is worse than the same day without review), per day", "value": v / DAYS, "lo": max(0, lo / DAYS), "hi": hi / DAYS, "runs": runs})
    rows.append({**base, "property": "P4", "detail": f"Pr[<={DAYS} days](<> at least one harmful day)", "value": r[7]["succ"] / r[7]["runs"], "lo": r[7]["lo"], "hi": r[7]["hi"], "runs": r[7]["runs"]})
    v, lo, hi = m["lowacc"]
    exact = sum(1 for row in P["CNT"] if acc_milli(P, sum(row)) < G.LOWACC) / DAYS
    rows.append({**base, "property": "P5", "detail": "P(effective accuracy of a day < 0.8), per day", "value": v / DAYS, "lo": max(0, lo / DAYS), "hi": hi / DAYS, "runs": runs,
                 "note": f"exact from the arrival table: {exact:.4f}"})
    for x in rows: x["seconds"] = round(time.time() - t0, 1)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(HERE.parent / "results" / "verification_inputs.json"))
    ap.add_argument("--out", default=str(HERE)); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--sources", default="lgbm_balanced:A"); ap.add_argument("--quick", action="store_true", help="2 loads, 1 reviewer, auto mode only")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    out = Path(a.out); build = out / "build"; t0 = time.time()
    if not Path(VERIFYTA).exists(): raise SystemExit(f"verifyta not found at {VERIFYTA}; set $VERIFYTA")
    cfgs = []
    for src in a.sources.split(","):
        mk, fs = src.split(":")
        for pol, load, rev, mode in itertools.product(["fixed", "icies", "vor"], [1.0, 2.0] if a.quick else LOADS, ["ref"] if a.quick else ["ref", "worst"], ["auto"] if a.quick else ["auto", "unreviewed"]):
            cfgs.append(G.Config(mk, fs, pol, load, rev, mode))
    jobs = [(c, a.json, str(build), a.runs, a.seed + i, str(out / "traces")) for i, c in enumerate(cfgs)]
    print(f"{len(cfgs)} configs, {a.jobs} jobs, {a.runs} SMC runs per query", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for i, r in enumerate(ex.map(run_config, jobs)):
            rows += r; print(f"  [{time.time()-t0:6.0f}s] {i+1}/{len(cfgs)} {cfgs[i].tag()}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / ("results_quick.csv" if a.quick else "results.csv"), index=False)
    mk, fs = a.sources.split(",")[0].split(":"); ref = G.Config(mk, fs, "vor", 1.5, "ref", "auto")
    ver = json.loads(Path(a.json).read_text()); G.main(["--json", a.json, "--out", str(out), "--model", mk, "--fs", fs, "--policy", "vor", "--load", "1.5"])
    P = G.params(ver, ref); sq, maxq = sym_queries(P)
    (out / "queries.q").write_text("// symbolic queries, run on model_symbolic.xml (reference config: " + ref.tag() + ")\n" + "\n".join(sq[:4]) +
                                   f"\nA[] qlen <= B     // repeated for B = 0..{maxq}; the smallest B that holds is reported\n\n// SMC queries, run on model.xml (N = runs per query)\n" + "\n".join(smc_queries(P, a.runs)) + "\n")
    (out / ("run_manifest_quick.json" if a.quick else "run_manifest.json")).write_text(json.dumps({"wall_seconds": round(time.time() - t0), "jobs": a.jobs, "runs_per_query": a.runs, "configs": len(cfgs), "rows": len(df), "seed": a.seed}, indent=2))
    print(f"done in {time.time()-t0:.0f}s, {len(df)} rows")


if __name__ == "__main__":
    main()
