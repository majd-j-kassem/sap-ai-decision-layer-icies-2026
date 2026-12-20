import re
"""Generate tables/T1..T6.tex (booktabs) from the result files of extension/clean_pipeline. No number is typed here: every value is read from
a CSV/JSON (or, for the ICIES 'reported' column, parsed from the camera-ready .tex). tables/_sources.json lists the files each table reads."""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CP = HERE.parent / "clean_pipeline"
RES = CP / "results"
TAB = HERE / "tables"; TAB.mkdir(exist_ok=True)
sys.path.insert(0, str(CP))
from src import data as D

CFG = D.load_config(str(CP / "config.yaml"))
MAINCAL = CFG["task3"]["main_calibration"]
REF = CFG["task2"]["reviewer"]["reference"]
REF_SET = f"acc0={REF['acc_0']}|min={REF['acc_min']}|k={REF['k']}"
MODELS = {"lgbm_plain": "LightGBM", "lgbm_balanced": "LightGBM, class-weighted"}
METH = {"none": "raw", "platt": "Platt", "isotonic": "isotonic", "prior_shift": "prior-shift", "venn_abers": "Venn-Abers"}
SRC = {}


def tex(s): return str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")
def ci(v, lo, hi, d=3): return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
def pc(v, lo=None, hi=None, d=1): return f"{100 * v:.{d}f}" if lo is None else f"{100 * v:.{d}f} [{100 * lo:.{d}f}, {100 * hi:.{d}f}]"
def k(v, lo=None, hi=None): return f"{v / 1000:.1f}" if lo is None else f"{v / 1000:.1f} [{lo / 1000:.1f}, {hi / 1000:.1f}]"


import importlib.util as _ilu, re as _re
_spec = _ilu.spec_from_file_location("gen_model_consts", str(Path(__file__).resolve().parent.parent / "clean_pipeline" / "verification" / "gen_model.py")); _gm = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_gm)
_R, _W = _gm.REVIEWERS["ref"], _gm.REVIEWERS["worst"]
REVDEF = (f"Reference reviewer: $\\mathrm{{acc}}_0={_R[0]:g}$, $\\mathrm{{acc}}_{{\\min}}={_R[1]:g}$, $k={_R[2]:g}$; worst-case reviewer: $\\mathrm{{acc}}_0={_W[0]:g}$, $\\mathrm{{acc}}_{{\\min}}={_W[1]:g}$, $k={_W[2]:g}$ "
          "(accuracy falls from $\\mathrm{acc}_0$ by $k$ per unit of backlog load above one, down to $\\mathrm{acc}_{\\min}$).")


def norm(t):
    """Wording shared by all tables: no internal file names, one notation, one name for the rule."""
    t = _re.sub(r"\s*\(see QUESTIONS\.md Q\d+\)", " (see the repository)", t)
    t = t.replace("(extension/REPRODUCTION.md)", "(see the repository)").replace("see GENERALISATION.md", "see the repository").replace("listed in GENERALISATION.md", "described in the repository")
    t = t.replace("in results\\_extra/T\\_sens.csv", "in the repository")
    t = t.replace("$a_0=", "$\\mathrm{acc}_0=").replace("$a_{min}=", "$\\mathrm{acc}_{\\min}=").replace("stays at $a_0$", "stays at $\\mathrm{acc}_0$")
    t = t.replace("value of review rule", "value-of-review rule").replace("Value of review rule", "Value-of-review rule").replace("The value of review", "The value-of-review")
    t = _re.sub(r"top-C(?!\$)", "top-$C$", t); t = _re.sub(r"Top-C(?!\$)", "Top-$C$", t)
    return t


def table(name, caption, label, header, rows, colspec, note=None, size="footnotesize", star=False, group_breaks=()):
    env = "table*" if star else "table"
    L = [f"\\begin{{{env}}}[t]", "\\centering", f"\\{size}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", ("\\resizebox{\\linewidth}{!}{%" if "p{" not in colspec else "\\setlength{\\tabcolsep}{3pt}"), f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
         " & ".join(header) + r" \\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in group_breaks: L.append("\\midrule")
        L.append(" & ".join(r) + r" \\")
    L += ["\\bottomrule", "\\end{tabular}" + ("}" if "p{" not in colspec else "")]
    if note: L.append(f"\\par\\smallskip\\parbox{{0.95\\linewidth}}{{\\{size}\\emph{{Note.}} {note}}}")
    L.append(f"\\end{{{env}}}")
    (TAB / f"{name}.tex").write_text(norm("\n".join(L) + "\n"))


def t1():
    M = pd.read_csv(RES / "model_metrics.csv"); SRC["T1"] = ["clean_pipeline/results/model_metrics.csv"]
    M = M[(M.metric == "roc_auc") & (M.calibration == "none") & M.model.isin(MODELS)]
    rows = []
    for sp in ("item", "order", "temporal"):
        r = [sp]
        for fs in ("A", "B"):
            for mk in MODELS:
                x = M[(M.split == sp) & (M.feature_set == fs) & (M.model == mk)].iloc[0]
                r.append(ci(x.value, x.ci_lo, x.ci_hi))
        rows.append(r)
    table("T1", "ROC-AUC on the test part by split and feature set, with 95\\% bootstrap CIs.", "tab:auc",
          ["Split", "A, plain", "A, class-weighted", "B, plain", "B, class-weighted"], rows, "lcccc",
          note="Prediction metrics at item level, order-clustered CIs; decision and value metrics at order level. "
               "Set A: the five ICIES features; set B: all columns known at order time.")


def t2():
    A = pd.read_csv(RES / "task2" / "partA_calibration_methods.csv"); T = pd.read_csv(RES / "task3" / "partT3_results.csv.gz")
    SRC["T2"] = ["clean_pipeline/results/task2/partA_calibration_methods.csv", "clean_pipeline/results/task3/partT3_results.csv.gz"]
    A = A[A.feature_set == "A"]
    VAL = pd.read_csv(HERE / "results_extra/T2b_value_all_calibrations.csv"); SRC["T2"].append("paper/results_extra/T2b_value_all_calibrations.csv (compute_t2b_value.py)")
    rowsA, rowsB, rowsO, breaks = [], [], [], []
    for sp in ("order", "temporal"):
        for mk in MODELS:
            breaks.append(len(rowsA))
            for me in METH:
                x = A[(A.split == sp) & (A.model == mk) & (A.calibration == me)].iloc[0]
                lab = [sp, MODELS[mk] if me == "none" else "", METH[me]]
                rowsA.append(lab + [ci(x.ece, x.ece_lo, x.ece_hi, 4), pc(x["local_gap_t0.5"], d=1), pc(x["local_gap_t0.75"], d=1)])
                v = ""
                if sp == "temporal":
                    x2 = VAL[(VAL.model == mk) & (VAL.calibration == me)].iloc[0]; v = k(x2.saving, x2.saving_lo, x2.saving_hi)
                if sp == "order": rowsO.append(lab[1:] + [pc(x.share_LOW), pc(x.share_MEDIUM), pc(x.share_HIGH), pc(x.review_share, x.review_share_lo, x.review_share_hi), pc(x.expedite_share, x.expedite_share_lo, x.expedite_share_hi)])
                if sp == "temporal": rowsB.append(lab + [pc(x.share_LOW), pc(x.share_MEDIUM), pc(x.share_HIGH), pc(x.review_share, x.review_share_lo, x.review_share_hi), pc(x.expedite_share, x.expedite_share_lo, x.expedite_share_hi), v])
    table("T2a", "Calibration of the LightGBM models, feature set A: global ECE (10 bins) with 95\\% CI and local calibration gap in a $\\pm0.05$ window around the thresholds (percentage points).", "tab:calib-ece",
          ["Split", "Model", "Method", "ECE [95\\% CI]", "gap at 0.50", "gap at 0.75"], rowsA, "lllccc", group_breaks=tuple(breaks[1:]),
          note="Prediction metrics at item level, order-clustered CIs; decision and value metrics at order level. Methods are fitted on the calibration part only; prior-shift uses the late rate of the training part.")
    breaksB = [0, len(rowsB) // 2]
    table("T2b", "Effect of calibration on routing, thresholds 0.50/0.75, feature set A: band shares, review share (MEDIUM+HIGH), expedite share (HIGH), in \\%; value in k cost units per test period at order level (no review, band actions).", "tab:calib-routing",
          ["Split", "Model", "Method", "LOW", "MEDIUM", "HIGH", "Review [95\\% CI]", "Expedite [95\\% CI]", "Value"], rowsB, "lllrrrccc", group_breaks=tuple(breaksB[1:]), star=True,
          note="Temporal split (primary evaluation). Prediction metrics at item level, order-clustered CIs; decision and value metrics at order level. Value: band actions with no review, 95\\% CI over test days.")

    nO = len(METH)
    table("T2b_order", "Effect of calibration on routing on the order split, thresholds 0.50/0.75, feature set A: band shares, review share (MEDIUM+HIGH) and expedite share (HIGH), in \\%. Companion of the routing table for the temporal split in the main text; no value is reported because value is evaluated on the temporal test period only.", "tab:calib-routing-order",
          ["Model", "Method", "LOW", "MEDIUM", "HIGH", "Review [95\\% CI]", "Expedite [95\\% CI]"], rowsO, "llrrrcc", group_breaks=tuple(range(nO, len(rowsO), nO)), star=True,
          note="Order split (70/10/20 of orders). Prediction metrics at item level, order-clustered CIs; band shares are shares of test items.")


def reviewers(T, mk, fs=("A",)):
    cal = MAINCAL[mk]
    return T[(T.model == mk) & T.feature_set.isin(fs) & (T.calibration == cal) & (T.thresholds == "fixed") & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing")]


def t3():
    T = pd.read_csv(RES / "task3" / "partT3_results.csv.gz"); SRC["T3"] = ["clean_pipeline/results/task3/partT3_results.csv.gz"]
    loads = sorted(T.load_target.unique()); names = {"none": "No review", "fifo": "FIFO", "topC_confident": "Top-$C$ most confident", "topC_uncertain": "Top-$C$ most uncertain", "vor": "Value-of-review rule"}
    rows, breaks = [], []
    for mk in MODELS:
        g = reviewers(T, mk); g = g[g.setting == REF_SET]
        breaks.append(len(rows))
        for st, nm in names.items():
            r = [MODELS[mk] if st == "none" else "", nm]
            for l in loads:
                x = g[(g.strategy == st) & (g.load_target == l)].iloc[0]
                r.append(k(x.saving, x.saving_lo, x.saving_hi))
            for l in loads:
                x = g[(g.strategy == st) & (g.load_target == l)].iloc[0]
                r.append(f"{x.reviews_per_day:.1f}")
            rows.append(r)
    table("T3", f"Review strategies by load (reference reviewer $a_0={REF['acc_0']}$, $a_{{min}}={REF['acc_min']}$, $k={REF['k']}$; thresholds 0.50/0.75; feature set A, temporal test period, orders). "
          "Value in k cost units per test period with 95\\% CI over days; reviews per day in orders.", "tab:strategies",
          ["Model", "Strategy"] + [f"value @{l:g}" for l in loads] + [f"rev./d @{l:g}" for l in loads], rows, "ll" + "c" * len(loads) + "r" * len(loads), group_breaks=tuple(breaks[1:]), star=True,
          note="Load is the escalated backlog per day divided by the review capacity $C$; over-capacity orders get their band action; calibration is prior-shift for the class-weighted model and none otherwise.")


def t4():
    T = pd.read_csv(RES / "task3" / "partT3_results.csv.gz"); SRC["T4"] = ["clean_pipeline/results/task3/partT3_results.csv.gz"]
    loads = sorted(T.load_target.unique()); ks = sorted(T.k.unique())
    rows, breaks = [], []
    for mk in MODELS:
        g = reviewers(T, mk)
        for blk, (strat, col, nm) in enumerate([("vor", "d_vor_perfect_plan", "Planning gap"), ("vor_perfect_plan", "optimism", "Optimism")]):
            breaks.append(len(rows))
            for kk in ks:
                s = f"acc0={REF['acc_0']}|k=0" if kk == 0 else f"acc0={REF['acc_0']}|min={REF['acc_min']}|k={kk:g}"
                r = [MODELS[mk] if (blk == 0 and kk == ks[0]) else "", nm if kk == ks[0] else "", f"{kk:g}"]
                for l in loads:
                    x = g[(g.strategy == strat) & (g.load_target == l) & (g.setting == s)].iloc[0]
                    r.append(k(x[col], x[col + "_lo"], x[col + "_hi"]))
                rows.append(r)
    table("T4", "Cost of the perfect-reviewer assumption (k cost units per test period, 95\\% CI over days; feature set A). Planning gap: value of planning with the true accuracy curve minus planning with accuracy 1, both evaluated with load-dependent accuracy. "
          "Optimism: value promised by the perfect-reviewer analysis minus the value realised.", "tab:planning-gap", ["Model", "Quantity", "$k$"] + [f"load {l:g}" for l in loads], rows, "lllcccc", group_breaks=tuple(breaks[1:]), star=True,
          note=f"Reviewer: $a_0={REF['acc_0']}$, $a_{{min}}={REF['acc_min']}$ (for $k=0$ accuracy stays at $a_0$). Over-capacity orders get the band action.")


def cp_cells(g, prop, V):
    """Range of the SMC point estimates over configurations, with the lowest lower and highest upper Clopper-Pearson 95% limit.
    One SMC sample = one simulated day: n = runs x days per run (days read from the 'Pr[<=N days]' query text)."""
    from scipy.stats import beta
    days = int(re.search(r"Pr\[<=(\d+) days\]", V[(V.property == "P4") & V.detail.str.startswith("Pr[")].detail.iloc[0]).group(1))
    x = g[(g.property == prop) & g.detail.str.contains("per day")]; n = (x.runs * days).to_numpy(); k = np.round(x.value.to_numpy() * n)
    lo = np.where(k == 0, 0.0, beta.ppf(0.025, k, n - k + 1)); hi = np.where(k == n, 1.0, beta.ppf(0.975, k + 1, n - k))
    return f"{pc(x.value.min())}--{pc(x.value.max())} [{pc(lo.min())}, {pc(hi.max())}]"


def t5():
    V = pd.read_csv(CP / "verification" / "results.csv"); VAL = pd.read_csv(CP / "verification" / "validation.csv")
    SRC["T5"] = ["clean_pipeline/verification/results.csv", "clean_pipeline/verification/validation.csv"]
    pols = {"fixed": "(1) fixed 0.50/0.75, FIFO", "icies": "(2) ICIES 0.30/0.70, FIFO", "vor": "(3) value-of-review rule"}
    pols5 = {"fixed": "(1) Fixed 0.50/0.75, FIFO", "icies": "(2) ICIES 0.30/0.70, FIFO", "vor": "(3) Value of review rule"}
    rows, breaks = [], []
    for mode, mn in (("auto", "Band action"), ("unreviewed", "No action")):
        breaks.append(len(rows))
        for pk, pn in pols5.items():
            g = V[(V["mode"] == mode) & (V.policy == pk)]
            def holds(prop):
                x = g[g.property == prop]; return f"{int((x.verdict == 'holds').sum())}/{len(x)}"
            sm = g[g.detail == "smallest B with A[] qlen <= B"]; p4 = g[(g.property == "P4") & g.detail.str.startswith("P(day")]; p5 = g[g.property == "P5"]
            rows.append([mn if pk == "fixed" else "", pn, holds("P1"), (f"{int(sm.value.min())}" if sm.value.min() == sm.value.max() else f"{int(sm.value.min())}--{int(sm.value.max())}") + f" ({int((sm.verdict == 'holds').sum())}/{len(sm)})", holds("P3"),
                         cp_cells(g, "P4", V), cp_cells(g, "P5", V)])
    table("T5a", "Verification of the three routing policies in UPPAAL (class-weighted model, feature set A; 4 loads $\\times$ 2 reviewers = 8 configurations per cell). " + REVDEF,
          "tab:verification", ["Over capacity", "Policy", "P1", "P2", "P3", "P4 (\\%)", "P5 (\\%)"], rows, "llccccc", star=True, group_breaks=tuple(breaks[1:]),
          note="P1 sanity check, holds by the timing abstraction (configurations in which it holds). P2 largest review queue over the 8 configurations, in orders (configurations in which the queue stays within the capacity $C$). "
               "P3 timeliness: every escalated order gets a decision by the end of its day (configurations in which it holds). P4 harmful days: share of days on which review is worse than no review, range over configurations (SMC estimate). "
               "P5 environment property, depends only on arrivals and $C$: share of days on which the effective reviewer accuracy falls below 0.8, range over configurations (SMC estimate); it is the same for every policy at a given load. Square brackets: lowest lower and highest upper limit of the exact (Clopper--Pearson) 95\\% intervals of the configurations in the cell; one simulated day is one sample, so each estimate rests on 200 runs $\\times$ the days of the test period.")
    rows = []
    for met in ("mean daily value ($)", "mean daily value, no review ($)", "reviews per day"):
        for pk, pn in pols.items():
            x = VAL[(VAL.metric == met) & (VAL.policy == pk)]
            rows.append([met.replace("($)", "").replace("$", "").strip() if pk == "fixed" else "", pn, f"{int(x.agrees.sum())}/{len(x)}", f"{x.rel_diff_pct.mean():.2f}", f"{x.rel_diff_pct.abs().max():.2f}"])
    table("T5b", "Validation of the UPPAAL SMC model against the Python simulation for the same policy, load, reviewer and scenario (48 configurations).", "tab:validation",
          ["Metric", "Policy", "Agree", "Mean diff (\\%)", "Max $|$diff$|$ (\\%)"], rows, "llccc",
          note="Agreement: SMC mean inside the Python day-bootstrap CI (reviews per day: within 2\\% or inside the SMC CI).")


def parse_paper():
    t = (CP.parents[1] / "latex" / "release" / "ICIES2026_Kassem_Explainable__SAP.tex").read_text()
    g = lambda pat: float(re.search(pat, t).group(1))
    return {"auc": g(r"ROC-AUC\}=([0-9]+\.[0-9]+)"), "ece": g(r"ECE\}=([0-9]+\.[0-9]+)"), "medium": g(r"MEDIUM\}\) &= ([0-9]+\.[0-9]+)"), "high": g(r"HIGH\}\) &= ([0-9]+\.[0-9]+)"), "saving": g(r"Estimated saving rate & ([0-9]+\.[0-9]+)")}


def t6():
    P = parse_paper(); J = json.loads((CP.parent / "reproduction" / "verify_issues_output.json").read_text())
    C = pd.read_csv(RES / "cost_icies_reproduction.csv"); M = pd.read_csv(RES / "model_metrics.csv"); E = pd.read_csv(RES / "calibration_ece.csv")
    SRC["T6"] = ["latex/release/ICIES2026_Kassem_Explainable__SAP.tex", "extension/reproduction/verify_issues_output.json", "clean_pipeline/results/cost_icies_reproduction.csv", "clean_pipeline/results/model_metrics.csv", "clean_pipeline/results/calibration_ece.csv"]
    auc = lambda sp: M[(M.split == sp) & (M.feature_set == "A") & (M.model == "lgbm_plain") & (M.metric == "roc_auc") & (M.calibration == "none")].iloc[0]
    eceo = E[(E.split == "order") & (E.feature_set == "A") & (E.model == "lgbm_plain") & (E.calibration == "none")].iloc[0]
    c_real, c_ices, c_paper = C.iloc[0], C.iloc[3], C.iloc[4]
    a = auc("order")
    rows = [
        ["Test AUC", f"{P['auc']:.4f}", f"{J['m12_auc']:.4f} (script-12 model); {J['served_auc_on_test_split']:.4f} (served model)", f"{ci(a.value, a.ci_lo, a.ci_hi)} (order split, train-only)",
         f"Served model was fitted on all rows including the test rows (AUC +{J['served_minus_refit09_auc']:.3f} over a train-only refit); item-level split."],
        ["ECE on test rows", f"{P['ece']:.4f}", f"{J['served_testrows_ece10']:.4f} (served); {J['m12_ece10']:.4f} (script-12, raw)", f"{ci(eceo.ece, eceo.ece_lo, eceo.ece_hi, 4)} (train-only)",
         "Reported ECE belongs to the model that saw the test rows; the model of script 12 was never calibrated (measured, not applied)."],
        ["P(late $\\mid$ MEDIUM)", f"{P['medium']:.4f}", f"{P['medium']:.4f} (unweighted mean of sub-groups)", f"{J['rerun_decision_layer_bands']['MEDIUM']['late_rate']:.4f} (row-weighted)",
         "Script 17 averages the per-action rates of a band without weighting by their sizes."],
        ["P(late $\\mid$ HIGH)", f"{P['high']:.4f}", f"{P['high']:.4f} (unweighted)", f"{J['rerun_decision_layer_bands']['HIGH']['late_rate']:.4f} (row-weighted)", "Same cause."],
        ["Economic saving", f"{P['saving']:.2f}\\%", f"{100 * c_real.expected_saving_rate:.2f}\\% (0.30/0.70, all rows, served model); {100 * C.iloc[2].expected_saving_rate:.1f}\\% under 0.50/0.75 (all rows, served model)",
         f"{100 * c_paper.expected_saving_rate:.1f}\\% (0.50/0.75); {100 * c_ices.expected_saving_rate:.2f}\\% (0.30/0.70), train-only model, test rows",
         "The figure comes from the 0.30/0.70 policy of scripts 26/27, not the 0.50/0.75 policy described in the text; leakage changes it little (served model on test rows only: " + f"{100 * C.iloc[1].expected_saving_rate:.2f}\\%), the policy changes it by a factor of {c_paper.expected_saving_rate / c_ices.expected_saving_rate:.1f}."],
        ["Orders escalated under the policy behind the 3.40\\%", "not reported", f"{100 * c_real.escalation_share:.2f}\\% (0.30/0.70, all rows, served model); {100 * C.iloc[2].escalation_share:.2f}\\% under 0.50/0.75",
         f"{100 * c_ices.escalation_share:.1f}\\% (0.30/0.70), {100 * c_paper.escalation_share:.1f}\\% (0.50/0.75), train-only model, test rows", "Under 0.30/0.70 almost every order is sent to review, so the saving of the conference paper is not the saving of a selective decision layer."],
        ["Rows in label-conflicting feature tuples", "not reported", f"{100 * J['share_rows_in_conflicting_tuples']:.1f}\\%", "grouped splits by order",
         f"Item-level split: {100 * J['share_test_rows_tuple_in_train']:.1f}\\% of test rows share their feature tuple with training rows."],
    ]
    table("T6", "ICIES conference results: reported, reproduced and corrected values.", "tab:icies", ["Quantity", "Reported (ICIES)", "Reproduced", "Corrected (this paper)", "Cause"], rows, "p{.12\\linewidth}p{.10\\linewidth}p{.15\\linewidth}p{.17\\linewidth}p{.20\\linewidth}", star=True,
          note="Reported values are read from the camera-ready LaTeX source; reproduced values from re-running the unchanged ICIES scripts (extension/REPRODUCTION.md); corrected values from the clean pipeline.")


def t_costs():
    c = CFG["costs"]; SRC["tab:costs"] = ["clean_pipeline/config.yaml (costs)"]
    CL, CI, fh, fm = c["late_cost"], c["intervention_cost"], c["high_residual_factor"], c["medium_residual_factor"]
    f = lambda v: f"{v:g}"
    rows = [["LOW", "no action", "late", "0", f(CL), f(CL)],
            ["LOW", "no action", "on time", "0", "0", "0"]]
    for band, fac in (("MEDIUM", fm), ("HIGH", fh)):
        rows.append([band, "intervention", "late", f(CI), f(CL * fac), f(CI + CL * fac)])
        rows.append([band, "intervention", "on time", f(CI), "0", f(CI)])
    table("T_costs", "Cost model: cost per order by band action and outcome (cost units, parameters from \\texttt{config.yaml}).", "tab:costs",
          ["Band", "Action", "Outcome", "Intervention cost", "Residual late cost", "Total cost"], rows, "lllrrr",
          note=f"Late cost {f(CL)}, intervention cost {f(CI)}; the residual late cost of an intervened late order is the late cost times the residual factor ({f(fh)} for HIGH, {f(fm)} for MEDIUM, i.e.\\ no reduction as in ICIES). "
               "Saving of an intervention on a late order = late cost $\\times$ (1 $-$ residual factor) $-$ intervention cost.", group_breaks=(2, 4))


def s1():
    F = pd.read_csv(RES / "feature_availability.csv"); SRC["S1"] = ["clean_pipeline/results/feature_availability.csv"]
    yn = lambda v: "yes" if v in (True, "True", "yes") else "no"
    L = ["\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{longtable}{p{3.7cm}p{1.5cm}p{2.1cm}p{3.8cm}p{0.9cm}p{0.9cm}}",
         "\\caption{Feature availability audit: which columns are known at order time and which are used in feature sets A and B.}\\label{tab:S1}\\\\",
         "\\toprule Column & Known at order time & Role & Reason & Set A & Set B \\\\ \\midrule \\endfirsthead",
         "\\toprule Column & Known at order time & Role & Reason & Set A & Set B \\\\ \\midrule \\endhead", "\\bottomrule \\endfoot"]
    for _, r in F.iterrows():
        L.append(" & ".join([tex(r.column), yn(r.known_at_order_time), tex(r.role), tex(r.reason), yn(r.in_feature_set_A), yn(r.in_feature_set_B)]) + " \\\\")
    L.append("\\end{longtable}")
    (TAB / "S1.tex").write_text(norm("\n".join(L) + "\n"))


def t1b():
    M = pd.read_csv(RES / "model_metrics.csv"); SRC["T1b"] = ["clean_pipeline/results/model_metrics.csv"]
    M = M[M.calibration == "none"]
    names = {"lr_plain": "Logistic regression", "lr_balanced": "Logistic regression, class-weighted", "rf_plain": "Random forest", "rf_balanced": "Random forest, class-weighted",
             "lgbm_plain": "LightGBM", "lgbm_balanced": "LightGBM, class-weighted", "lookup": "Baseline: lookup of the training late rate per feature tuple", "shipmode_rule": "Baseline: shipping mode rule"}
    rows, breaks = [], []
    for sp in ("order", "temporal"):
        for fs in ("A", "B"):
            breaks.append(len(rows))
            for i, (mk, nm) in enumerate(names.items()):
                r = [f"{sp}, set {fs}" if i == 0 else "", nm]
                for me in ("roc_auc", "pr_auc", "brier"):
                    x = M[(M.split == sp) & (M.feature_set == fs) & (M.model == mk) & (M.metric == me)].iloc[0]; r.append(ci(x.value, x.ci_lo, x.ci_hi))
                rows.append(r)
    table("T1b", "Prediction quality of all models and baselines on the test part: ROC-AUC, PR-AUC and Brier score with 95\\% bootstrap CIs, order and temporal split, feature sets A and B.", "tab:models",
          ["Split, feature set", "Model", "ROC-AUC", "PR-AUC", "Brier"], rows, "llccc", group_breaks=tuple(breaks[1:]), star=True,
          note="Prediction metrics at item level, order-clustered CIs; decision and value metrics at order level. The lookup baseline predicts the late rate observed in the training part for the same feature tuple (the overall training rate for unseen tuples); "
               "the shipping mode rule predicts the training late rate of the order's shipping mode.")


def t_sens():
    X = pd.read_csv(HERE / "results_extra/T_sens.csv"); SRC["T_sens"] = ["paper/results_extra/T_sens.csv (compute_t_sens.py)"]
    P = X[X.calibration == "prior_shift"]; g = ["late_cost", "intervention_cost", "medium_factor", "load_target"]
    S = {st: P[P.strategy == st].set_index(g) for st in ("none", "fifo", "topC_confident", "topC_uncertain", "vor")}
    raw = X[(X.calibration == "none") & (X.strategy == "none")].set_index(g)
    rows, breaks = [], []
    for CL in sorted(X.late_cost.unique()):
        for CI in sorted(X.intervention_cost.unique()):
            for fm in (1.0, 0.6):
                key = lambda l: (CL, CI, fm, l)
                v1 = S["vor"].loc[key(1.0)]
                r = [f"{CL:g}" if (CI == 5 and fm == 1.0) else "", f"{CI:g}" if fm == 1.0 else "", f"{fm:g}", k(raw.loc[key(1.0)].saving), k(S["none"].loc[key(1.0)].saving)]
                flags = []
                for l in (1.0, 2.0):
                    r += [k(S["fifo"].loc[key(l)].saving), k(S["topC_uncertain"].loc[key(l)].saving), k(S["vor"].loc[key(l)].saving)]
                    v = S["vor"].loc[key(l)]; f = S["fifo"].loc[key(l)]
                    beats = all(v[c] > 0 for c in ("d_none_lo", "d_fifo_lo", "d_topC_confident_lo", "d_topC_uncertain_lo"))
                    fw = "worse" if f.d_none_hi < 0 else ("better" if f.d_none_lo > 0 else "same")
                    flags += ["yes" if beats else "no", fw]
                rows.append(r + flags)
            if not (CI == 20): pass
        breaks.append(len(rows))
    table("T_sens", "Cost sensitivity, class-weighted LightGBM, feature set A, temporal split, reference reviewer, thresholds 0.50/0.75 (k cost units per test period). Costs in cost units per order; MEDIUM factor = residual late cost of an intervened MEDIUM order relative to the late cost.", "tab:sens",
          ["Late cost", "Interv. cost", "MEDIUM factor", "No review, raw", "No review, prior-shift", "FIFO @1", "Top-$C$ unc. @1", "Rule @1", "FIFO @2", "Top-$C$ unc. @2", "Rule @2", "Rule best @1", "FIFO vs none @1", "Rule best @2", "FIFO vs none @2"],
          rows, "lllrrrrrrrrcccc", star=True, group_breaks=tuple(breaks[:-1]),
          note="@1 and @2: load 1.0 and 2.0. Rule best = the value of review rule beats no review, FIFO, top-$C$ most confident and top-$C$ most uncertain with a 95\\% paired day bootstrap CI above zero. FIFO vs none: worse or better when the paired CI excludes zero. "
               "Capacity $C$ is the one of the main analysis; all columns except the first use prior-shift calibration. Confidence intervals for every cell are in results\\_extra/T\\_sens.csv.")


def main():
    for f in (t1, t1b, t2, t3, t4, t5, t6, t_costs, s1, t_sens): f()
    (TAB / "_sources.json").write_text(json.dumps(SRC, indent=2))
    print("wrote", sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
