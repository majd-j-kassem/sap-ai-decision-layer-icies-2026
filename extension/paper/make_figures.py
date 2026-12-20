"""Generate figures/F1..F5.pdf (vector, greyscale-safe: grey fills with hatches, black lines with different dashes and markers).
All data come from extension/clean_pipeline results; F4 and F5 are computed from the cached temporal-split predictions (no retraining)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CP = HERE.parent / "clean_pipeline"
sys.path.insert(0, str(CP))
from src import data as D, cache as CA, calibration as CAL, reviewer as RV, vor as V
from src.policy import assign_band
import run_task3 as T3

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.2, "figure.dpi": 150, "savefig.bbox": "tight"})
CFG = D.load_config(str(CP / "config.yaml"))
MAIN = CFG["task3"]["main_calibration"]["lgbm_balanced"]; REF = CFG["task2"]["reviewer"]["reference"]
REF_SET = f"acc0={REF['acc_0']}|min={REF['acc_min']}|k={REF['k']}"
GREY = ["0.0", "0.35", "0.6", "0.8"]; HATCH = ["", "//", "..", "xx"]; LS = ["-", "--", ":", "-."]; MK = ["o", "s", "^", "D", "v"]


def f1():
    A = pd.read_csv(CP / "results" / "task2" / "partA_calibration_methods.csv")
    A = A[(A.model == "lgbm_balanced") & (A.feature_set == "A") & A.calibration.isin(["none", MAIN])]
    fig, ax = plt.subplots(figsize=(3.4, 2.5)); x = 0; ticks, labs = [], []
    for sp in ("order", "temporal"):
        for me in ("none", MAIN):
            r = A[(A.split == sp) & (A.calibration == me)].iloc[0]; bottom = 0
            for j, (b, col) in enumerate((("LOW", "share_LOW"), ("MEDIUM", "share_MEDIUM"), ("HIGH", "share_HIGH"))):
                ax.bar(x, 100 * r[col], bottom=bottom, color=["0.9", "0.65", "0.3"][j], edgecolor="black", hatch=["", "///", ""][j], linewidth=0.5, width=0.7, label=b if x == 0 else None)
                if r[col] > 0.04: ax.text(x, bottom + 50 * r[col], f"{100 * r[col]:.0f}", ha="center", va="center", fontsize=7, color="white" if j == 2 else "black")
                bottom += 100 * r[col]
            ticks.append(x); labs.append(f"{sp}\n{'raw' if me == 'none' else 'calibrated'}"); x += 1
        x += 0.4
    ax.set_xticks(ticks); ax.set_xticklabels(labs); ax.set_ylabel("share of test rows (%)"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=7)
    fig.savefig(FIG / "F1.pdf"); plt.close(fig)


def t3sel(T, strat, **kw):
    g = T[(T.model == "lgbm_balanced") & (T.feature_set == "A") & (T.calibration == MAIN) & (T.thresholds == "fixed") & (T.load_def == "backlog") & (T["mode"] == "auto") &
          (T.medium_action == "band") & (T.cost_variant == "existing") & (T.strategy == strat)]
    for kk, v in kw.items(): g = g[g[kk] == v]
    return g.sort_values("load_target")


def f2(T):
    names = {"none": "no review", "fifo": "FIFO", "topC_confident": "top-C confident", "topC_uncertain": "top-C uncertain", "vor": "value-of-review rule"}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, (st, nm) in enumerate(names.items()):
        g = t3sel(T, st, setting=REF_SET)
        ax.plot(g.load_target, g.saving / 1000, color="black", ls=LS[i % 4], marker=MK[i], ms=3.5, label=nm, mfc="white" if i % 2 else "black")
        ax.fill_between(g.load_target, g.saving_lo / 1000, g.saving_hi / 1000, color="0.5", alpha=0.15, lw=0)
    ax.set_xlabel("load (escalated orders per day / capacity)"); ax.set_ylabel("value (k cost units per test period)"); ax.set_xticks(sorted(T.load_target.unique())); ax.legend(fontsize=6.5, loc="lower left")
    fig.savefig(FIG / "F2.pdf"); plt.close(fig)


def f3(T):
    fig, ax = plt.subplots(figsize=(3.4, 2.5)); ks = sorted(T.k.unique())
    for i, kk in enumerate(ks):
        s = f"acc0={REF['acc_0']}|k=0" if kk == 0 else f"acc0={REF['acc_0']}|min={REF['acc_min']}|k={kk:g}"
        g = t3sel(T, "vor", setting=s)
        ax.plot(g.load_target, g.reviews_per_day, color="black", ls=LS[i % 4], marker=MK[i], ms=3.5, mfc="white" if i % 2 else "black", label=f"k = {kk:g}")
    c = t3sel(T, "none", setting=REF_SET)
    ax.plot(c.load_target, c.capacity_C, color="0.5", ls=(0, (1, 3)), lw=1.0, label="capacity C"); ax.plot(c.load_target, c.mean_daily_escalated, color="0.5", ls=(0, (5, 2)), lw=1.0, label="escalated orders")
    ax.set_xlabel("load"); ax.set_ylabel("reviews per day (orders)"); ax.set_xticks(sorted(T.load_target.unique())); ax.legend(fontsize=6.5)
    fig.savefig(FIG / "F3.pdf"); plt.close(fig)


def orders():
    df = D.load_raw(CFG); y_all = df[CFG["data"]["target"]].to_numpy(); num, cat = D.feature_lists(CFG, "A")
    pr = CA.get_predictions(df, CFG, CFG["task3"]["split"], "A", "lgbm_balanced", num, cat)
    p_by = {"none": pr["p_te"]}
    cal = CAL.Calibrator("prior_shift", CFG["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], y_all[pr["ca"]], pr["ca"]); p_by["prior_shift"] = cal.transform(pr["p_te"])
    o, day, nd = T3.to_orders(df, pr["te"], p_by, CFG)
    return o, day, nd


def items():
    """Item-level temporal test predictions (the level of Table 4): raw and prior-shift probabilities with the item labels."""
    df = D.load_raw(CFG); y_all = df[CFG["data"]["target"]].to_numpy(); num, cat = D.feature_lists(CFG, "A")
    pr = CA.get_predictions(df, CFG, CFG["task3"]["split"], "A", "lgbm_balanced", num, cat)
    cal = CAL.Calibrator("prior_shift", CFG["calibration"]["platt_clip"], prior=pr["pi"]).fit(pr["p_cal"], y_all[pr["ca"]], pr["ca"])
    return pd.DataFrame({"p_none": pr["p_te"], "p_prior_shift": cal.transform(pr["p_te"]), "y": y_all[pr["te"]]})


def f4(o):
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.6), sharey=True)
    for ax, (me, nm) in zip(axs, (("none", "raw"), ("prior_shift", "prior-shift corrected"))):
        p, y = o["p_" + me].to_numpy(), o.y.to_numpy(); edges = np.linspace(0, 1, 11); b = np.clip(np.digitize(p, edges) - 1, 0, 9)
        n = np.bincount(b, minlength=10); m = np.array([p[b == i].mean() if n[i] else np.nan for i in range(10)]); r = np.array([y[b == i].mean() if n[i] else np.nan for i in range(10)])
        ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=0.8); ok = n >= 20
        ax.plot(m[ok], r[ok], color="black", marker="o", ms=3.5); ax.set_title(nm, fontsize=8); ax.set_xlabel("mean predicted probability")
        ax2 = ax.inset_axes([0.58, 0.08, 0.38, 0.22]); ax2.bar(range(10), n, color="0.6"); ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_title("n per bin", fontsize=5, pad=1)
        for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
    axs[0].set_ylabel("observed late rate"); fig.savefig(FIG / "F4.pdf"); plt.close(fig)


def f5(o, day, nd, T):
    load = 1.5; cap = pd.read_csv(CP / "results" / "task3" / "partT3_capacity.csv"); C = int(cap[(cap.model == "lgbm_balanced") & (cap.feature_set == "A") & (cap.load_target == load)].capacity_C.iloc[0])
    fx = CFG["task3"]["thresholds"]["fixed"]; p = o["p_" + MAIN].to_numpy(); y = o.y.to_numpy(); ids = o.oid.to_numpy(); ts = o.ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
    band = assign_band(p, fx["low"], fx["high"]); esc = band >= 1; q = np.bincount(day[esc], minlength=nd).astype(float)
    st = {"acc_0": REF["acc_0"], "acc_min": REF["acc_min"], "k": REF["k"]}
    sel = V.select_reviews("vor", esc, band, p, ts, ids, day, q, C, st, "backlog", "auto", "band", CFG, CFG["costs"]["medium_residual_factor"])
    rule = np.bincount(day[sel], minlength=nd)
    fig, ax = plt.subplots(figsize=(5.2, 2.4)); d = np.arange(nd)
    ax.step(d, q, where="mid", color="black", lw=0.8, label="fixed 0.50/0.75: all escalated orders queue"); ax.step(d, rule, where="mid", color="0.5", lw=0.9, ls="--", label="value-of-review rule: planned reviews")
    ax.axhline(C, color="black", ls=":", lw=1.0, label=f"capacity C = {C}"); ax.set_xlabel("day of the test period"); ax.set_ylabel("review queue (orders)"); ax.legend(fontsize=6.5, ncol=1, loc="upper right")
    fig.savefig(FIG / "F5.pdf"); plt.close(fig)


def main():
    T = pd.read_csv(CP / "results" / "task3" / "partT3_results.csv.gz")
    f1(); f2(T); f3(T)
    o, day, nd = orders(); f4(items()); f5(o, day, nd, T)
    (FIG / "_sources.json").write_text(json.dumps({"F1": ["results/task2/partA_calibration_methods.csv"], "F2": ["results/task3/partT3_results.csv.gz"], "F3": ["results/task3/partT3_results.csv.gz", "results/task3/partT3_capacity.csv"],
                                                    "F4": ["results/cache/temporal_A_lgbm_balanced.npz (cached predictions)"], "F5": ["results/cache/temporal_A_lgbm_balanced.npz", "results/task3/partT3_capacity.csv"]}, indent=2))
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
