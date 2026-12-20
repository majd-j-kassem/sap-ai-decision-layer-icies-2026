"""LaTeX tables T1o-T5o for the Olist study, generated from results/ (no number is typed here). Uses the table helper of extension/paper/gen_tables.py."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper")); sys.path.insert(0, str(HERE.parent / "clean_pipeline"))
import gen_tables as G
from src import data as D

ROOT_DC = HERE.parent / "clean_pipeline"; RES = HERE / "results"; TAB = HERE / "tables"; TAB.mkdir(exist_ok=True); G.TAB = TAB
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
    G.table("T2o", f"Olist, temporal test period, feature set A, thresholds {FX['low']:g}/{FX['high']:g}: calibration, band shares (\\%), review share (MEDIUM+HIGH) and expedite share (HIGH) with 95\\% CIs, and value (k cost units, band actions without review).", "tab:olist-calib",
            ["Model", "Method", "ECE [95\\% CI]", "LOW", "MEDIUM", "HIGH", "Review [95\\% CI]", "Expedite [95\\% CI]", "Value [95\\% CI]"], rows, "llcrrrccc", group_breaks=tuple(brk[1:]), star=True,
            note="Prediction metrics at order level (one row per order); decision and value metrics at order level. Value: cost units summed over the test period, 95\\% CI over days; thresholds are the cost-derived pair $\\tau_M=\\tau_H/2$, $\\tau_H=C_I/(C_L(1-r_H))$.")


def sel(T, mk, thr="fixed"):
    return T[(T.model == mk) & (T.feature_set == "A") & (T.calibration == MAINCAL[mk]) & (T.thresholds == thr) & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing")]


def t3o():
    T = pd.read_csv(RES / "task3" / "partT3_results.csv.gz"); loads = sorted(T.load_target.unique())
    names = {"none": "No review", "fifo": "FIFO", "topC_confident": "Top-$C$ most confident", "topC_uncertain": "Top-$C$ most uncertain", "vor": "Value-of-review rule"}; rows, brk = [], []
    for mk in MODELS:
        g = sel(T, mk); g = g[g.setting == REF_SET]; brk.append(len(rows))
        rows.append([MODELS[mk], "No action"] + ["0.0 [0.0, 0.0]"] * len(loads) + ["0.0"] * len(loads))   # values are savings relative to taking no action, so doing nothing is 0 by definition
        for st, nm in names.items():
            r = ["", nm] + [k(*[g[(g.strategy == st) & (g.load_target == l)].iloc[0][c] for c in ("saving", "saving_lo", "saving_hi")]) for l in loads]
            r += [f"{g[(g.strategy == st) & (g.load_target == l)].iloc[0].reviews_per_day:.1f}" for l in loads]; rows.append(r)
    G.table("T3o", f"Olist: review strategies by load (reference reviewer $a_0={REF['acc_0']}$, $a_{{min}}={REF['acc_min']}$, $k={REF['k']}$; thresholds {FX['low']:g}/{FX['high']:g}; feature set A, temporal test period, orders). Value in k cost units per test period with 95\\% CI over days; reviews per day in orders.", "tab:olist-strategies",
            ["Model", "Strategy"] + [f"value @{l:g}" for l in loads] + [f"rev./d @{l:g}" for l in loads], rows, "ll" + "c" * len(loads) + "r" * len(loads), group_breaks=tuple(brk[1:]), star=True,
            note="Load is the escalated backlog per day divided by the review capacity $C$; over-capacity orders get their band action; calibration is prior-shift for the class-weighted model and none otherwise. Values are savings relative to taking no action on any order (``No action'', 0 by definition); ``No review'' applies the band actions without any review.")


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
    G.table("T4o", "Olist: cost of the perfect-reviewer assumption (k cost units per test period, 95\\% CI over days; feature set A). Planning gap: value of planning with the true accuracy curve minus planning with accuracy 1, both evaluated with load-dependent accuracy. Optimism: value promised by the perfect-reviewer analysis minus the value realised.",
            "tab:olist-planning-gap", ["Model", "Quantity", "$k$"] + [f"load {l:g}" for l in loads], rows, "lllcccc", group_breaks=tuple(brk[1:]), star=True,
            note=f"Reviewer: $a_0={REF['acc_0']}$, $a_{{min}}={REF['acc_min']}$ (for $k=0$ accuracy stays at $a_0$). Over-capacity orders get the band action.")


def t5o():
    V = pd.read_csv(HERE / "verification" / "results.csv"); VAL = pd.read_csv(HERE / "verification" / "validation.csv")
    pols = {"fixed": f"(1) Fixed {FX['low']:g}/{FX['high']:g}, FIFO", "icies": f"(2) Review share 35\\% ({IC['low']:g}/{IC['high']:g}), FIFO", "vor": "(3) Value of review rule"}; rows, brk = [], []
    for mode, mn in (("auto", "Band action"), ("unreviewed", "No action")):
        brk.append(len(rows))
        for pk, pn in pols.items():
            g = V[(V["mode"] == mode) & (V.policy == pk)]
            holds = lambda prop: (lambda x: f"{int((x.verdict == 'holds').sum())}/{len(x)}")(g[g.property == prop])
            sm = g[g.detail == "smallest B with A[] qlen <= B"]; p4 = g[(g.property == "P4") & g.detail.str.startswith("P(day")]; p5 = g[g.property == "P5"]
            rows.append([mn if pk == "fixed" else "", pn, holds("P1"), (f"{int(sm.value.min())}" if sm.value.min() == sm.value.max() else f"{int(sm.value.min())}--{int(sm.value.max())}") + f" ({int((sm.verdict == 'holds').sum())}/{len(sm)})", holds("P3"),
                         G.cp_cells(g, "P4", V), G.cp_cells(g, "P5", V)])
    G.table("T5o", "Olist: verification of the three routing policies in UPPAAL (class-weighted model, feature set A; 4 loads $\\times$ 2 reviewers = 8 configurations per cell). " + G.REVDEF,
            "tab:olist-verification", ["Over capacity", "Policy", "P1", "P2", "P3", "P4 (\\%)", "P5 (\\%)"], rows, "llccccc", star=True, group_breaks=tuple(brk[1:]),
            note="P1 sanity check, holds by the timing abstraction (configurations in which it holds). P2 largest review queue over the 8 configurations, in orders (configurations in which the queue stays within the capacity $C$). "
                 "P3 timeliness (configurations in which it holds). P4 harmful days: share of days on which review is worse than no review, range over configurations (SMC estimate). "
                 "P5 environment property, depends only on arrivals and $C$: share of days on which the effective reviewer accuracy falls below 0.8, range over configurations (SMC estimate). Square brackets: lowest lower and highest upper limit of the exact (Clopper--Pearson) 95\\% intervals of the configurations in the cell; one simulated day is one sample, so each estimate rests on 200 runs $\\times$ the days of the test period.")
    rows = []
    for met in ("mean daily value ($)", "mean daily value, no review ($)", "reviews per day"):
        for pk, pn in pols.items():
            x = VAL[(VAL.metric == met) & (VAL.policy == pk)]
            rows.append([met.replace("($)", "").replace("$", "").strip() if pk == "fixed" else "", pn, f"{int(x.agrees.sum())}/{len(x)}", f"{x.rel_diff_pct.mean():.2f}", f"{x.rel_diff_pct.abs().max():.2f}"])
    G.table("T5o_val", f"Olist: validation of the UPPAAL SMC model against the Python simulation ({len(VAL) // 3} configurations per metric and policy set).", "tab:olist-validation", ["Metric", "Policy", "Agree", "Mean diff (\\%)", "Max $|$diff$|$ (\\%)"], rows, "llccc",
            note="Agreement: SMC mean inside the Python day-bootstrap CI (reviews per day: within 2\\% or inside the SMC CI).")


CR = RES / "cross"


def t_gen():
    j = json.load(open(RES / "T_gen.json")); d, o = j["dataco"], j["olist"]; kk = lambda v: f"{v / 1000:.1f}k"
    def key(c, x):
        f = x[c][2]
        return {"C1": lambda: f"AUC {f['random_B'][0]:.3f} vs {f['temporal_B'][0]:.3f} (set B, random vs temporal)",
                "C2": lambda: f"value {kk(f['value_raw'])} to {kk(f['value_cal'])}; review share {100 * f['d_review']:+.1f} pp; {100 * f['band_change']:.0f}\\% of orders change band",
                "C3a": lambda: f"{f['sig']} of {f['n']} loaded settings",
                "C3b": lambda: "significant wins vs FIFO / top-$C$ confident / top-$C$ uncertain: " + " / ".join(str(f['res'][k_][0]) for k_ in ("FIFO", "top-C confident", "top-C uncertain")) + f" of {f['n']}",
                "C3c": lambda: f"gap above zero in {f['gap']}, optimism in {f['opt']} of {f['n']}",
                "C4": lambda: f"only the rule meets P2 and P3: {'yes' if f['rule_ok'] and f['others_violate'] else 'no'}; P4 lower for the rule: {'yes' if f['p4_ok'] else 'no'}"}[c]()
    lab = {"C1": "C1 Random split overstates performance vs temporal", "C2": "C2 Recalibration changes the action mix much more than the review share, and raises value", "C3a": "C3a FIFO review is worse than no review in most loaded settings",
           "C3b": "C3b The value of review rule beats FIFO and both top-$C$ rules in all settings", "C3c": "C3c Perfect-reviewer planning has a positive gap and optimism", "C4": "C4 Only the rule satisfies P2 and P3 in both scenarios; P4 lower for the rule"}
    rows = [[lab[c], key(c, d), f"\\textbf{{{d[c][1]}}}", key(c, o), f"\\textbf{{{o[c][1]}}}"] for c in lab]
    G.table("T_gen", "Generalisation: the headline claims of the paper on DataCo (item level split for C1) and on Olist, with the key number of each cell and the verdict (same rules for both datasets, see GENERALISATION.md; values in cost units).", "tab:gen",
            ["Claim", "DataCo", "", "Olist", ""], rows, "p{.18\\linewidth}p{.27\\linewidth}p{.07\\linewidth}p{.27\\linewidth}p{.07\\linewidth}", star=True,
            note="Verdict rules: holds, partly or does not hold; fixed before the Olist numbers were seen. Counts are over the 224 settings of the reviewer grid (main scenario) unless stated.")


def t_h2h():
    H = pd.read_csv(CR / "h2h_counts.csv"); S = pd.read_csv(CR / "rule_review_share.csv"); rows, brk = [], []
    names = {"dataco": "DataCo", "olist": "Olist"}
    for ds in names:
        brk.append(len(rows))
        for alt in H.alternative.unique():
            r = [names[ds] if alt == "no review" else "", alt]
            for sub in ("all loads", "loads >= 1.0"):
                x = H[(H.dataset == ds) & (H.subset == sub) & (H.alternative == alt)].iloc[0]; r += [str(x.wins), str(x.not_significant), str(x.losses)]
            x = H[(H.dataset == ds) & (H.subset == "all loads") & (H.alternative == alt)].iloc[0]; r.append(f"{x.mean_diff / 1000:.2f} [{x.worst_diff / 1000:.2f}, {x.best_diff / 1000:.2f}]"); rows.append(r)
    G.table("T_h2h", "Value of review rule against each alternative over the 224 settings of the reviewer grid (main scenario, class-weighted model and plain model, feature sets A and B): number of settings with a significant win, no significant difference and a significant loss (95\\% paired day bootstrap CI), for all loads and for loads of at least 1.0 (168 settings); mean difference in value and range (k cost units).",
            "tab:h2h", ["Dataset", "Alternative", "wins", "n.s.", "losses", "wins", "n.s.", "losses", "Mean diff. [worst, best]"], rows, "llcccccccc"[:9], group_breaks=tuple(brk[1:]), star=True,
            note="Columns 3--5: all four loads (224 settings); columns 6--8: loads 1.0, 1.5 and 2.0 (168 settings). At load 0.5 all escalated orders can be reviewed, so FIFO and both top-$C$ rules coincide with the rule up to its value test.")
    rows = []
    for ds in names:
        for ld in sorted(S.load_target.unique()):
            x = S[(S.dataset == ds) & (S.load_target == ld)].iloc[0]
            rows.append([names[ds] if ld == S.load_target.min() else "", f"{ld:g}", f"{x.capacity_C:.0f}", f"{x.escalated_per_day:.1f}", f"{x.reviews_per_day_reference:.1f}", f"{100 * x.share_reference:.1f}", f"{100 * x.share_min:.1f}--{100 * x.share_max:.1f}"])
    T0 = pd.read_csv(ROOT_DC / "results/task3/partT3_results.csv.gz"); MAINC = {"lgbm_plain": "none", "lgbm_balanced": "prior_shift"}
    r0 = T0[(T0.thresholds == "fixed") & (T0.load_def == "backlog") & (T0["mode"] == "auto") & (T0.medium_action == "band") & (T0.cost_variant == "existing") & (T0.strategy == "vor") & (T0.load_target == 0.5)
            & (T0.setting == "acc0=0.95|min=0.7|k=0.1") & T0.model.isin(list(MAINC))]
    r0 = r0[[MAINC[m] == c for m, c in zip(r0.model, r0.calibration)]]
    a_cw = r0[(r0.model == "lgbm_balanced") & (r0.feature_set == "A")].reviews_per_day.mean(); b_cw = r0[(r0.model == "lgbm_balanced") & (r0.feature_set == "B")].reviews_per_day.mean(); mean4 = r0.reviews_per_day.mean()
    note = ("Reference reviewer. Capacity, escalated orders and reviews per day are means over four model cells: LightGBM without calibration and class-weighted LightGBM with the prior-shift correction, each with feature sets A and B. "
            "The share reviewed is computed in each cell as reviews per day divided by escalated orders per day and then averaged over the four cells, so it is not the ratio of the two averaged columns; the range is the lowest and highest share over the whole reviewer grid. "
            f"Table~\\ref{{tab:strategies}} shows class-weighted LightGBM with feature set A only, so its reviews per day on DataCo differ from the four-cell mean in this table (load 0.5: {a_cw:.1f} against {mean4:.1f}; class-weighted with feature set B gives {b_cw:.1f}).")
    G.table("T_h2h_share", "Share of the escalated orders that the value of review rule sends to review, by load (reference reviewer; mean over LightGBM plain and class-weighted, feature sets A and B; range over the whole reviewer grid).", "tab:h2h-share",
            ["Dataset", "Load", "Capacity $C$", "Escalated per day", "Reviews per day", "Share reviewed (\\%)", "Range over grid (\\%)"], rows, "llrrrrr", group_breaks=(4,), note=note)


def t_sens_rc():
    R = pd.read_csv(CR / "review_cost.csv"); rows = []
    for ds, nm in (("dataco", "DataCo"), ("olist", "Olist")):
        for ld in (1.0, 2.0):
            for rc in (0.0, 2.0, 5.0):
                g = R[(R.dataset == ds) & (R.load_target == ld) & (R.review_cost == rc)].set_index("strategy"); v = g.loc["vor"]
                best = all(v[c] > 0 for c in ("d_none_lo", "d_fifo_lo", "d_topC_confident_lo", "d_topC_uncertain_lo"))
                rows.append([nm if (ld == 1.0 and rc == 0) else "", f"{ld:g}" if rc == 0 else "", f"{rc:g}", k(g.loc["none"].saving), k(g.loc["fifo"].saving), k(g.loc["topC_confident"].saving), k(g.loc["topC_uncertain"].saving), k(v.saving, v.saving_lo, v.saving_hi), f"{v.reviews_per_day:.1f}", "yes" if best else "no"])
    G.table("T_sens_rc", "Review cost sensitivity: value by strategy (k cost units per test period) when every reviewed order costs 0, 2 or 5 cost units (reference reviewer, class-weighted model with its main calibration, main policy of each dataset).", "tab:sens-rc",
            ["Dataset", "Load", "Review cost", "No review", "FIFO", "Top-$C$ conf.", "Top-$C$ unc.", "Rule [95\\% CI]", "Rule reviews/day", "Rule best"], rows, "lllrrrrcrc", group_breaks=(6,), star=True,
            note="The rule reviews an order only if its value exceeds the review cost; the other strategies review up to $C$ orders per day whatever the cost. Rule best: the rule beats no review, FIFO and both top-$C$ rules with a paired 95\\% CI above zero. Review cost 0 reproduces the main results.")


def t_olist_rf():
    C2 = pd.read_csv(CR / "rf_c2.csv"); C3 = pd.read_csv(CR / "rf_c3.csv"); nm = {"lgbm_plain": "LightGBM", "lgbm_balanced": "LightGBM, class-weighted", "rf_plain": "Random forest", "rf_balanced": "Random forest, class-weighted"}; rows, brk = [], []
    for mk in nm:
        brk.append(len(rows))
        for me in ("platt", "isotonic", "prior_shift", "venn_abers"):
            x = C2[(C2.model == mk) & (C2.calibration == me)].iloc[0]
            rows.append([nm[mk] if me == "platt" else "", METH[me], f"{100 * x.review_raw:.1f} to {100 * x.review_cal:.1f}", f"{100 * x.review_diff:+.1f} [{100 * x.review_diff_lo:+.1f}, {100 * x.review_diff_hi:+.1f}]", f"{100 * x.expedite_raw:.1f} to {100 * x.expedite_cal:.1f}",
                         f"{100 * x.band_change:.1f}", f"{k(x.value_raw, x.value_raw_lo, x.value_raw_hi)} to {k(x.value_cal, x.value_cal_lo, x.value_cal_hi)}"])
    G.table("T_olist_rf", f"Olist, temporal split, feature set A, thresholds {FX['low']:g}/{FX['high']:g}: effect of recalibration on routing (\\%) and on value (k cost units, band actions without review) for the two LightGBM and the two random forest models.", "tab:olist-rf",
            ["Model", "Method", "Review share, raw to calibrated", "Change [95\\% CI] (pp)", "Expedite share (\\%)", "Orders changing band (\\%)", "Value raw to calibrated"], rows, "llccccc", group_breaks=tuple(brk[1:]), star=True,
            note="One row per order. Calibration methods are fitted on the calibration part only; prior-shift uses the late rate of the training part (7.8\\%), while the test period has 3.5\\%.")
    loads = sorted(C3.load_target.unique()); names = {"none": "No review", "fifo": "FIFO", "topC_confident": "Top-$C$ most confident", "topC_uncertain": "Top-$C$ most uncertain", "vor": "Value of review rule"}; rows = []
    for mk in ("lgbm_balanced", "rf_balanced", "lgbm_plain", "rf_plain"):
        for st, sn in names.items():
            r = [nm[mk] if st == "none" else "", sn]
            for ld in loads:
                x = C3[(C3.model == mk) & (C3.strategy == st) & (C3.load_target == ld) & (C3.setting == REF_SET)].iloc[0]; r.append(k(x.saving, x.saving_lo, x.saving_hi))
            rows.append(r)
    G.table("T_olist_rf3", f"Olist: review strategies by load for LightGBM and random forest (reference reviewer; thresholds {FX['low']:g}/{FX['high']:g}; feature set A, temporal test period). Value in k cost units per test period with 95\\% CI over days.", "tab:olist-rf3",
            ["Model", "Strategy"] + [f"load {l:g}" for l in loads], rows, "ll" + "c" * len(loads), group_breaks=(5, 10, 15), star=True,
            note="Calibration: prior-shift for the class-weighted models, none for the plain models. Capacity is set from the queue of the main calibrated policy of each model.")


def t_drift():
    Dr = pd.read_csv(CR / "drift.csv"); nm = {"lgbm_plain": "LightGBM", "lgbm_balanced": "LightGBM, class-weighted", "rf_plain": "Random forest", "rf_balanced": "Random forest, class-weighted"}; rows = []
    P = Dr[Dr.kind.isna()]
    for mk in nm:
        for me in ("none", "platt", "isotonic", "prior_shift", "venn_abers"):
            x = P[(P.model == mk) & (P.calibration == me)].iloc[0]
            rows.append([nm[mk] if me == "none" else "", METH[me], f"{100 * x.cal_mean_p:.2f}", f"{100 * x.cal_observed:.2f}", f"{100 * x.test_mean_p:.2f}", f"{100 * x.test_observed:.2f}"])
    G.table("T_drift", "Olist drift: mean predicted probability against the observed late rate on the calibration part and on the test part (\\%), raw and after each calibration method.", "tab:drift",
            ["Model", "Method", "Calibration part: mean $p$", "Calibration part: observed", "Test part: mean $p$", "Test part: observed"], rows, "llcccc", group_breaks=(5, 10, 15),
            note=f"Observed late rate of the training part: {100 * P.train_observed.iloc[0]:.2f}\\%. Predictions on the training part are not cached, so only its observed rate is shown.")
    W = Dr[Dr.kind == "reweighted"].drop_duplicates(["model", "calibration"]); rows = []
    for _, x in W.iterrows():
        rows.append([nm[x.model], METH[x.calibration], k(x.value_observed), k(x.value_at_train_rate), f"{100 * (x.value_at_train_rate - x.value_observed) / abs(x.value_observed):+.1f}"])
    G.table("T_drift_value", f"Olist: value of the main policy ({FX['low']:g}/{FX['high']:g}, band actions, no review) on the test period as observed and with the test orders reweighted so that the late rate equals the training rate (k cost units).", "tab:drift-value",
            ["Model", "Method", "Value, observed", "Value at training late rate", "Change (\\%)"], rows, "llrrr",
            note="Class-prior reweighting: late orders get weight (training rate / test rate), on-time orders the complementary weight. It isolates the effect of the base rate drop (7.8\\% to 3.5\\%) from the effect of the model and the cost model.")


def main(only=None):
    for f in (t1o, t2o, t3o, t4o, t5o, t_gen, t_h2h, t_sens_rc, t_olist_rf, t_drift):
        if only and f.__name__ not in only: continue
        f()
    print("wrote", sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
