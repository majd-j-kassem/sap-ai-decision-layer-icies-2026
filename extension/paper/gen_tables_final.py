"""Task 11 tables and figure F6, generated from result files only (no new experiments):
T_game (verification/results_game_table.csv + GAME.md), T_robust (clean_pipeline_olist/results/robust), T_p4prime (verification/results_p4prime.csv),
T_bpic (bpic2019_feasibility/results), figures/F6.pdf (bpic2019_feasibility/results/q2_deciles.csv)."""
import re, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; EXT = HERE.parent
sys.path.insert(0, str(HERE)); import gen_tables as G
V = EXT / "clean_pipeline" / "verification"; RB = EXT / "clean_pipeline_olist" / "results" / "robust"; BP = EXT / "bpic2019_feasibility" / "results"
T = HERE / "tables"; F = HERE / "figures"; src = {}
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.2, "figure.dpi": 150, "savefig.bbox": "tight"})
fmt = lambda x: f"{x:,.0f}".replace(",", "{,}")
ci = lambda a, lo, hi: f"{a:.3f} [{lo:.3f}, {hi:.3f}]"


def wrap(body, cap, label, cols, note=None, star=True):
    env = "table*" if star else "table"
    s = f"\\begin{{{env}}}[t]\n\\centering\n\\footnotesize\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\resizebox{{\\linewidth}}{{!}}{{%\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n{body}\n\\bottomrule\n\\end{{tabular}}}}\n"
    if note: s += f"\\par\\smallskip\\parbox{{0.95\\linewidth}}{{\\footnotesize\\emph{{Note.}} {note}}}\n"
    return G.norm(s + f"\\end{{{env}}}\n")


# ---------------- T_game
def t_game():
    G = pd.read_csv(V / "results_game_table.csv"); gm = (V / "GAME.md").read_text()
    qmax = int(G.smc_max_qlen_learned.max()); C = int(re.search(r"against C = (\d+)", gm).group(1))
    rows = []
    for r in G.itertuples(): rows.append(f"{int(r.day_type)} & {int(r.escalated)} & {fmt(r.no_review)} & {fmt(r.rule)} & {fmt(r.optimum)} & {fmt(r.smc_learned)} & {fmt(r.smc_safe_random)} \\\\")
    m = G[["no_review", "rule", "optimum", "smc_learned", "smc_safe_random"]].mean()
    rows.append("\\midrule\nMean & & " + " & ".join(fmt(m[c]) for c in ["no_review", "rule", "optimum", "smc_learned", "smc_safe_random"]) + " \\\\")
    cap = "Reduced routing game, per day type (milli cost units per day): exact optimum found by enumeration, nominal value-of-review rule, no review (exact), strategy learned by UPPAAL Stratego (statistical model checking, SMC) and random safe controller (SMC)."
    note = (f"Four order classes, six backlog levels, one-day horizon, capacity $C={C}$. The exact optimum equals the rule in every day type. A safe strategy for the constraint ``queue $\\le C$'' exists (UPPAAL: satisfied); the largest queue of the learned strategies was {qmax} orders against $C={C}$. "
            "The learned strategy is learned separately for each day type with a small learning budget.")
    (T / "T_game.tex").write_text(wrap("Day type & Escalated & No review & Rule & Exact optimum & Learned (SMC) & Random safe (SMC) \\\\\n\\midrule\n" + "\n".join(rows), cap, "tab:game", "rrrrrrr", note))
    src["T_game"] = ["clean_pipeline/verification/results_game_table.csv", "clean_pipeline/verification/GAME.md"]


# ---------------- T_robust
def t_robust():
    H = pd.read_csv(RB / "h2h_robust.csv"); M = pd.read_csv(RB / "misspec.csv"); S = pd.read_csv(RB / "robust_share.csv")
    M["shift"] = M.curve_worse_by.round(2); name = {"dataco": "DataCo", "olist": "Olist"}
    rows = []
    for ds in ["dataco", "olist"]:
        for rc in [0.0, 2.0, 5.0]:
            h = H[(H.dataset == ds) & (H.review_cost == rc)].set_index("alternative"); s = S[(S.dataset == ds) & (S.review_cost == rc)].set_index("strategy")
            c = lambda a: f"{int(h.loc[a, 'wins'])}/{int(h.loc[a, 'not_significant'])}/{int(h.loc[a, 'losses'])}"
            mm = M[(M.dataset == ds) & (M.review_cost == rc)]
            sig = lambda st, sh: int(mm[(mm.strategy == st) & (mm["shift"] == sh)].significantly_below.iloc[0])
            first = name[ds] if rc == 0.0 else ""
            rows.append(f"{first} & {rc:g} & {c('nominal rule')} & {c('no review')} & {c('FIFO')} & {100 * s.loc['vor_robust', 'share_reviewed']:.1f} & {100 * s.loc['vor', 'share_reviewed']:.1f} & "
                        f"{sig('vor', 0.05)}/{sig('vor_robust', 0.05)}/{sig('fifo', 0.05)} & {sig('vor', 0.10)}/{sig('vor_robust', 0.10)}/{sig('fifo', 0.10)} \\\\")
        if ds == "dataco": rows.append("\\midrule")
    head = ("Dataset & Review cost & vs nominal & vs no review & vs FIFO & Robust & Nominal & 0.05 worse & 0.10 worse \\\\\n"
            " & & \\multicolumn{3}{c}{wins/n.s./losses of robust} & \\multicolumn{2}{c}{reviewed (\\%)} & \\multicolumn{2}{c}{below no review (nominal/robust/FIFO)} \\\\\n\\midrule")
    cap = "Robust value-of-review rule. Left: wins, non-significant differences and losses of the robust rule against the nominal rule, no review and FIFO over the 224 settings of the reviewer grid (95\\% paired day bootstrap), and the share of escalated orders reviewed by the robust and the nominal rule. Right: of the 168 loaded settings (load $\\ge 1$), the number in which a strategy planned with the nominal curve falls significantly below no review when the true accuracy curve is 0.05 or 0.10 worse than planned."
    note = "Review cost is in cost units per reviewed order. The robust rule reviews only if review pays at the lower end of an accuracy interval of $\\pm 0.05$. FIFO, the nominal rule and the robust rule are evaluated on the same days."
    (T / "T_robust.tex").write_text(wrap(head + "\n" + "\n".join(rows), cap, "tab:robust", "llcccccrr", note))
    src["T_robust"] = [f"clean_pipeline_olist/results/robust/{f}" for f in ["h2h_robust.csv", "misspec.csv", "robust_share.csv"]]


# ---------------- T_p4prime
def t_p4():
    P = pd.read_csv(V / "results_p4prime.csv"); name = {"dataco": "DataCo", "olist": "Olist"}; sc = {"auto": "Band action", "unreviewed": "No action"}; rows = []
    for ds in ["dataco", "olist"]:
        for mode in ["auto", "unreviewed"]:
            cells = []
            for pol in ["fixed", "vor", "vorr"]:
                for a in [0.05, 0.10]:
                    d = P[(P.dataset == ds) & (P["mode"] == mode) & (P.policy == pol) & (P.alpha.round(2) == a)]
                    assert len(d) == 8, (ds, mode, pol, a, len(d)); cells.append(f"{int((d.verdict == 'holds').sum())}/8")
            rows.append(f"{name[ds] if mode == 'auto' else ''} & {sc[mode]} & " + " & ".join(cells) + " \\\\")
        if ds == "dataco": rows.append("\\midrule")
    head = ("Dataset & Over capacity & \\multicolumn{2}{c}{(1) Fixed + FIFO} & \\multicolumn{2}{c}{(3) Nominal rule} & \\multicolumn{2}{c}{(3') Robust rule} \\\\\n"
            " & & $\\alpha=0.05$ & $0.10$ & $\\alpha=0.05$ & $0.10$ & $\\alpha=0.05$ & $0.10$ \\\\\n\\midrule")
    cap = "Property P4$'$: probability that a day on which review is worse than no review is at most $\\alpha$, tested by UPPAAL statistical model checking (hypothesis testing, 95\\% confidence). Entries are the number of configurations out of eight (four loads $\\times$ reference and worst-case reviewer) in which P4$'$ holds. " + G.REVDEF
    (T / "T_p4prime.tex").write_text(wrap(head + "\n" + "\n".join(rows), cap, "tab:p4prime", "llcccccc", "Class-weighted model, feature set A, temporal test period. The rule in (3) and (3') is the value-of-review rule on 0.50/0.75; (3') plans with the lower end of the accuracy interval.", star=False))
    src["T_p4prime"] = ["clean_pipeline/verification/results_p4prime.csv"]


# ---------------- T_bpic and F6
def t_bpic():
    M = pd.read_csv(BP / "q2_models.csv"); S = pd.read_csv(BP / "q2_models_secondary_proxy.csv"); ut = pd.read_csv(BP / "q2_user_types.csv").set_index("utype")
    auc = pd.read_csv(BP / "q1_auc.csv"); base = pd.read_csv(BP / "q1_base_rates.csv")
    sel = [(M.iloc[0], "Main: events per day, user fixed effects"), (M.iloc[1], "Distinct items per day"), (M.iloc[2], "Excluding the five busiest users"), (M.iloc[3], "Excluding the five users with most errors"),
           (S.iloc[0], "Other proxy: price or quantity change within 30 days of creation")]
    rows = [f"{lab} & {fmt(r.n_events)} & {int(r.n_users)} & {fmt(r.n_errors)} & {ci(r.odds_ratio, r.or_lo, r.or_hi)} \\\\" for r, lab in sel]
    main = M.iloc[0]; rob = M.iloc[1:4]
    b_main = main.coef_per_unit > 0 and main.ci_lo > 0; b_rob = bool(((rob.coef_per_unit > 0) & (rob.ci_lo > 0)).any()); nh = int(ut.loc["human", "users"])
    l3 = auc[(auc.label == "L3") & (auc.features == "all") & (auc.model == "LightGBM")].iloc[0]; l3c = auc[(auc.label == "L3") & (auc.features == "case_only") & (auc.model == "LightGBM")].iloc[0]
    br = base[base.label == "L3"].set_index("part").base_rate
    a_ok = all(0.02 <= br[p] <= 0.40 for p in br.index) and l3.auc >= 0.65 and l3.auc_lo >= 0.62 and l3c.auc >= 0.65 and l3c.auc_lo >= 0.62
    c_ok = int(main.n_users) >= 30; go = a_ok and b_main and b_rob and c_ok
    yn = lambda x: "met" if x else "not met"
    crit = ["\\midrule", "\\multicolumn{5}{l}{\\emph{Go/no-go rule}} \\\\",
            f"(a) A label with base rate 2--40\\%, no leakage, AUC $\\ge 0.65$ (lower CI $\\ge 0.62$) & \\multicolumn{{3}}{{l}}{{invoice later unblocked: AUC {l3.auc:.3f} [{l3.auc_lo:.3f}, {l3.auc_hi:.3f}]}} & {yn(a_ok)} \\\\",
            f"(b) Odds ratio above 1, CI excluding 1, in the main model and one check & \\multicolumn{{3}}{{l}}{{main OR {main.odds_ratio:.3f}, CI includes 1}} & {yn(b_main and b_rob)} \\\\",
            f"(c) At least 30 human users identify the slope & \\multicolumn{{3}}{{l}}{{{int(main.n_users)} of {nh}}} & {yn(c_ok)} \\\\",
            f"\\multicolumn{{4}}{{l}}{{\\textbf{{Verdict}}}} & \\textbf{{{'GO' if go else 'NO-GO'}}} \\\\"]
    head = "Model & Entries & Users & Reversed & Odds ratio per +100 events/day [95\\% CI] \\\\\n\\midrule"
    cap = "BPI Challenge 2019: effect of a user's daily workload on the odds that a human-recorded goods or invoice receipt is later cancelled (logistic regression, user fixed effects, controls for activity, item category, weekday and vendor size; standard errors clustered by user), and the go/no-go rule for using the log as a third case."
    note = "Users: users with at least 50 entries and both outcomes, who identify the within-user slope; " + f"{nh} human users appear in the log. The last row uses a different outcome (human-created purchase-order items followed by a price or quantity change). Excluding the five busiest users removes only three users from the sample (106 left), because two of them have no reversal that could be recorded; excluding the five users with most errors removes five (104 left). Criterion (a): the label is an invoice receipt that is later unblocked, and the models use only information available at receipt; the CI bounds come from a bootstrap that resamples whole purchase documents."
    (T / "T_bpic.tex").write_text(wrap(head + "\n" + "\n".join(rows) + "\n" + "\n".join(crit), cap, "tab:bpic", "p{5.6cm}rrrl", note, star=True))
    src["T_bpic"] = [f"bpic2019_feasibility/results/{f}" for f in ["q2_models.csv", "q2_models_secondary_proxy.csv", "q2_user_types.csv", "q1_auc.csv", "q1_base_rates.csv"]]
    # F6
    D = pd.read_csv(BP / "q2_deciles.csv"); fig, ax = plt.subplots(figsize=(3.4, 2.5)); x = np.arange(len(D))
    ax.errorbar(x, D.error_rate * 100, yerr=[(D.error_rate - D.ci_lo) * 100, (D.ci_hi - D.error_rate) * 100], fmt="o-", color="0.0", ecolor="0.35", capsize=2.5, ms=4)
    ax.set_xticks(x); ax.set_xticklabels([str(i + 1) for i in x]); ax.set_xlabel("Decile of the user's daily workload (events per day)"); ax.set_ylabel("Receipts later cancelled (%)"); ax.grid(axis="y", lw=0.3, color="0.8")
    fig.savefig(F / "F6.pdf"); plt.close(fig)
    src["F6"] = ["bpic2019_feasibility/results/q2_deciles.csv"]


if __name__ == "__main__":
    t_game(); t_robust(); t_p4(); t_bpic()
    (T / "_sources_task11.json").write_text(json.dumps(src, indent=1)); print("ok")
