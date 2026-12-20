"""Exact check of the reduced game model of gen_game.py (4 classes, 8 day types, one-day horizon): the game is deterministic given the day type, so the optimum can be
enumerated (2^4 review sets per day type, subject to the safety constraint qlen <= C). Compares: no review, optimum under the constraint, the nominal value-of-review rule
(reviews every class with positive value while the queue stays within C, best value first), and the UPPAAL numbers of the learned strategy (parsed from the log).
Usage: python verification/game_exact.py [uppaal_log]  -> verification/results_game_exact.csv"""
import itertools, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import gen_model as G, gen_game as GG


def exact(ver, cfg):
    P = GG.reduce(G.params(ver, cfg)); NC = P["NC"]; rows = []
    accm = lambda q: P["A0"] if q <= P["C"] else max(P["AMIN"], P["A0"] - (2 * P["KK"] * (q - P["C"]) + P["C"]) // (2 * P["C"]))
    for i, cnt in enumerate(P["CNT"]):
        acc = accm(sum(cnt)); vdef = [P["DEF"][k] * (P["PM"][k] * P["GC"][k] - (1000 - P["PM"][k]) * P["CI"]) for k in range(NC)]
        vrev = [int((acc * P["PM"][k] * P["GC"][k] - (1000 - acc) * (1000 - P["PM"][k]) * P["CI"]) / 1000) for k in range(NC)]            # C-style truncation like UPPAAL
        gain = [cnt[k] * (vrev[k] - vdef[k]) for k in range(NC)]; base = sum(cnt[k] * vdef[k] for k in range(NC))
        best = max(sum(gain[k] for k in S) for r in range(NC + 1) for S in itertools.combinations(range(NC), r) if sum(cnt[k] for k in S) <= P["C"])
        left, rule = P["C"], 0
        for k in sorted(range(NC), key=lambda k: -(vrev[k] - vdef[k])):
            if vrev[k] - vdef[k] > 0 and cnt[k] > 0 and cnt[k] <= left: rule += gain[k]; left -= cnt[k]
        rows.append(dict(day_type=i, escalated=sum(cnt), acc_milli=acc, no_review=base, optimum=base + best, rule=base + rule))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ver = json.loads((HERE.parent / "results" / "verification_inputs.json").read_text()); cfg = G.Config("lgbm_balanced", "A", "vor", 1.0, "ref", "auto")
    D = exact(ver, cfg); D.to_csv(HERE / "results_game_exact.csv", index=False)
    print(D[["no_review", "optimum", "rule"]].mean().round(0).to_string())
    if len(sys.argv) > 1:
        t = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", Path(sys.argv[1]).read_text()); v = re.findall(r"E\(max\) = ([-\d.eE+]+) ± ([-\d.eE+]+)", t)
        print("UPPAAL (learned, safe random, no review):", v)
