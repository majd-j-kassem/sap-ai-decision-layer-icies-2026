"""LaTeX tables T1o-T5o for the Olist study, generated from results/ (no number is typed here). Uses the table helper of extension/paper/gen_tables.py."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper")); sys.path.insert(0, str(HERE.parent / "clean_pipeline"))
import gen_tables as G
from src import data as D

RES = HERE / "results"; TAB = HERE / "tables"; TAB.mkdir(exist_ok=True); G.TAB = TAB
CFG = D.load_config(str(HERE / "config.generated.yaml")); T3C = CFG["task3"]; REF = CFG["task2"]["reviewer"]["reference"]
REF_SET = f"acc0={REF['acc_0']}|min={REF['acc_min']}|k={REF['k']}"; MAINCAL = T3C["main_calibration"]; FX = T3C["thresholds"]["fixed"]; IC = T3C["thresholds"]["icies"]
MODELS = G.MODELS; METH = G.METH; ci, pc, k = G.ci, G.pc, G.k
NAMES = {"lr_plain": "Logistic regression", "lr_balanced": "Logistic regression, class-weighted", "rf_plain": "Random forest", "rf_balanced": "Random forest, class-weighted",
         "lgbm_plain": "LightGBM", "lgbm_balanced": "LightGBM, class-weighted", "lookup": "Lookup (feature tuple)", "shipmode_rule": "Customer-state rule"}
SRC = {}


def t1o():
    M = pd.read_csv(RES / "model_metrics.csv"); M = M[M.calibration == "none"]; rows, brk = [], []
    for sp, sn in (("order", "random"), ("temporal", "temporal")):
        brk.append(len(rows))
        for mk, nm in NAMES.items():
            r = [sn if mk == "lr_plain" else "", nm]
            for fs in ("A", "B"):
                for met, d in (("roc_auc", 3), ("pr_auc", 3), ("brier", 4)):
                    x = M[(M.split == sp) & (M.feature_set == fs) & (M.model == mk) & (M.metric == met)].iloc[0]; r.append(ci(x.value, x.ci_lo, x.ci_hi, d))
            rows.append(r)
    G.table("T1o", "Olist: discrimination and Brier score on the test part by split, model and feature set (95\\% bootstrap CIs, resampling orders).", "tab:olist-auc",
            ["Split", "Model", "A: ROC-AUC", "A: PR-AUC", "A: Brier", "B: ROC-AUC", "B: PR-AUC", "B: Brier"], rows, "llcccccc", group_breaks=tuple(brk[1:]), star=True,
            note="One row per order, so metrics are at order level. Random = random split of orders; temporal = sorted by purchase time (70/10/20). Set A: promised days, price, freight, customer state, category; set B: all purchase-time columns.")


def t2o():
    A = pd.read_csv(RES / "task2" / "partA_calibration_methods.csv"); V = pd.read_csv(RES / "value_all_calibrations.csv"); A = A[(A.feature_set == "A") & (A.split == "temporal")]; rows, brk = [], []
    for mk in MODELS:
        brk.append(len(rows))
        for me in METH:
            x = A[(A.model == mk) & (A.calibration == me)].iloc[0]; v = V[(V.model == mk) & (V.calibration == me)].iloc[0]
            rows.append([MODELS[mk] if me == "none" else "", METH[me], ci(x.ece, x.ece_lo, x.ece_hi, 4), pc(x.share_LOW), pc(x.share_MEDIUM), pc(x.share_HIGH),
                         pc(x.review_share, x.review_share_lo, x.review_share_hi), pc(x.expedite_share, x.expedite_share_lo, x.expedite_share_hi), k(v.saving, v.saving_lo, v.saving_hi)])
    G.table("T2o", f"Olist, temporal test period, feature set A, thresholds {FX['low']:g}/{FX['high']:g}: calibration, band shares (\\%), review share (MEDIUM+HIGH) and expedite share (HIGH) with 95\\% CIs, and value (k\\$, band actions without review).", "tab:olist-calib",
            ["Model", "Method", "ECE [95\\% CI]", "LOW", "MEDIUM", "HIGH", "Review [95\\% CI]", "Expedite [95\\% CI]", "Value [95\\% CI]"], rows, "llcrrrccc", group_breaks=tuple(brk[1:]), star=True,
            note="Prediction metrics at order level (one row per order); decision and value metrics at order level. Value: cost units summed over the test period, 95\\% CI over days; thresholds are the cost-derived pair $\\tau_M=\\tau_H/2$, $\\tau_H=C_I/(C_L(1-r_H))$.")


def sel(T, mk, thr="fixed"):
    return T[(T.model == mk) & (T.feature_set == "A") & (T.calibration == MAINCAL[mk]) & (T.thresholds == thr) & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing")]


def t3o():
    T = pd.read_csv(RES / "task3" / "partT3_results.csv.gz"); loads = sorted(T.load_target.unique())
    names = {"none": "No review", "fifo": "FIFO", "topC_confident": "Top-$C$ most confident", "topC_uncertain": "Top-$C$ most uncertain", "vor": "Value-of-review rule"}; rows, brk = [], []
    for mk in MODELS:
        g = sel(T, mk); g = g[g.setting == REF_SET]; brk.append(len(rows))
        for st, nm in names.items():
            r = [MODELS[mk] if st == "none" else "", nm] + [k(*[g[(g.strategy == st) & (g.load_target == l)].iloc[0][c] for c in ("saving", "saving_lo", "saving_hi")]) for l in loads]
            r += [f"{g[(g.strategy == st) & (g.load_target == l)].iloc[0].reviews_per_day:.1f}" for l in loads]; rows.append(r)
    G.table("T3o", f"Olist: review strategies by load (reference reviewer $a_0={REF['acc_0']}$, $a_{{min}}={REF['acc_min']}$, $k={REF['k']}$; thresholds {FX['low']:g}/{FX['high']:g}; feature set A, temporal test period, orders). Value in k\\$ per test period with 95\\% CI over days; reviews per day in orders.", "tab:olist-strategies",
            ["Model", "Strategy"] + [f"value @{l:g}" for l in loads] + [f"rev./d @{l:g}" for l in loads], rows, "ll" + "c" * len(loads) + "r" * len(loads), group_breaks=tuple(brk[1:]), star=True,
            note="Load is the escalated backlog per day divided by the review capacity $C$; over-capacity orders get their band action; calibration is prior-shift for the class-weighted model and none otherwise.")


def t4o():
    T = pd.read_csv(RES / "task3" / "partT3_results.csv.gz"); loads = sorted(T.load_target.unique()); ks = sorted(T.k.unique()); rows, brk = [], []
    for mk in MODELS:
        g = sel(T, mk)
        for blk, (strat, col, nm) in enumerate([("vor", "d_vor_perfect_plan", "Planning gap"), ("vor_perfect_plan", "optimism", "Optimism")]):
            brk.append(len(rows))
            for kk in ks:
                s = f"acc0={REF['acc_0']}|k=0" if kk == 0 else f"acc0={REF['acc_0']}|min={REF['acc_min']}|k={kk:g}"
                r = [MODELS[mk] if (blk == 0 and kk == ks[0]) else "", nm if kk == ks[0] else "", f"{kk:g}"]
                for l in loads:
                    x = g[(g.strategy == strat) & (g.load_target == l) & (g.setting == s)].iloc[0]; r.append(k(x[col], x[col + "_lo"], x[col + "_hi"]))
                rows.append(r)
    G.table("T4o", "Olist: cost of the perfect-reviewer assumption (k\\$ per test period, 95\\% CI over days; feature set A). Planning gap: value of planning with the true accuracy curve minus planning with accuracy 1, both evaluated with load-dependent accuracy. Optimism: value promised by the perfect-reviewer analysis minus the value realised.",
            "tab:olist-planning-gap", ["Model", "Quantity", "$k$"] + [f"load {l:g}" for l in loads], rows, "lllcccc", group_breaks=tuple(brk[1:]), star=True,
            note=f"Reviewer: $a_0={REF['acc_0']}$, $a_{{min}}={REF['acc_min']}$ (for $k=0$ accuracy stays at $a_0$). Over-capacity orders get the band action.")


def t5o():
    V = pd.read_csv(HERE / "verification" / "results.csv"); VAL = pd.read_csv(HERE / "verification" / "validation.csv")
    pols = {"fixed": f"(1) fixed {FX['low']:g}/{FX['high']:g}, FIFO", "icies": f"(2) review share 35\\% ({IC['low']:g}/{IC['high']:g}), FIFO", "vor": "(3) value-of-review rule"}; rows, brk = [], []
    for mode, mn in (("auto", "band action"), ("unreviewed", "no action")):
        brk.append(len(rows))
        for pk, pn in pols.items():
            g = V[(V["mode"] == mode) & (V.policy == pk)]
            holds = lambda prop: (lambda x: f"{int((x.verdict == 'holds').sum())}/{len(x)}")(g[g.property == prop])
            sm = g[g.detail == "smallest B with A[] qlen <= B"]; p4 = g[(g.property == "P4") & g.detail.str.startswith("P(day")]; p5 = g[g.property == "P5"]
            rows.append([mn if pk == "fixed" else "", pn, holds("P1"), f"{int(sm.value.min())}--{int(sm.value.max())}; {int((sm.verdict == 'holds').sum())}/{len(sm)} $\\le C$", holds("P2-overflow"), holds("P3"),
                         f"{pc(p4.value.min())}--{pc(p4.value.max())}", f"{pc(p5.value.min())}--{pc(p5.value.max())}"])
    G.table("T5o", "Olist: verification of the three routing policies in UPPAAL (class-weighted model, feature set A; 4 loads $\\times$ 2 reviewers = 8 configurations per cell). Entries are the number of configurations in which the property holds, or ranges over configurations.",
            "tab:olist-verification", ["Over capacity", "Policy", "P1 sanity (holds by the timing abstraction)", "P2 smallest queue bound $B$", "P2 no wait beyond $C$", "P3 timeliness", "P4 harmful day, \\% of days", "P5 environment property (depends only on arrivals and $C$), \\% of days"],
            rows, "p{.06\\linewidth}p{.15\\linewidth}p{.10\\linewidth}p{.10\\linewidth}p{.08\\linewidth}p{.08\\linewidth}p{.10\\linewidth}p{.12\\linewidth}", star=True, group_breaks=tuple(brk[1:]),
            note="P4 and P5 are SMC estimates; P1 holds because a day has room for exactly $C$ reviews; P5 depends only on arrivals and $C$.")
    rows = []
    for met in ("mean daily value ($)", "mean daily value, no review ($)", "reviews per day"):
        for pk, pn in pols.items():
            x = VAL[(VAL.metric == met) & (VAL.policy == pk)]
            rows.append([met.replace("($)", "").replace("$", "").strip() if pk == "fixed" else "", pn, f"{int(x.agrees.sum())}/{len(x)}", f"{x.rel_diff_pct.mean():.2f}", f"{x.rel_diff_pct.abs().max():.2f}"])
    G.table("T5o_val", f"Olist: validation of the UPPAAL SMC model against the Python simulation ({len(VAL) // 3} configurations per metric and policy set).", "tab:olist-validation", ["Metric", "Policy", "Agree", "Mean diff (\\%)", "Max $|$diff$|$ (\\%)"], rows, "llccc",
            note="Agreement: SMC mean inside the Python day-bootstrap CI (reviews per day: within 2\\% or inside the SMC CI).")


def main(only=None):
    for f in (t1o, t2o, t3o, t4o, t5o):
        if only and f.__name__ not in only: continue
        f()
    print("wrote", sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
