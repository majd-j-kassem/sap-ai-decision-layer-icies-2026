"""Task 12 step 5: RQ3 with MEDIUM residual factor 0.6 ('equal_effect' cost variant, already in the task-3 grid of both datasets; no new run is needed).
Everything else as in the main run (fixed policy, backlog load, band action over capacity, class-weighted model with its main calibration, set A, reference reviewer for the values;
head-to-head counts over the same 224 main settings)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent
MAIN = {"lgbm_plain": "none", "lgbm_balanced": "prior_shift", "rf_plain": "none", "rf_balanced": "prior_shift"}
REF = "acc0=0.95|min=0.7|k=0.1"; ALT = (("no review", "d_none"), ("FIFO", "d_fifo"), ("top-C most confident", "d_topC_confident"), ("top-C most uncertain", "d_topC_uncertain"))
vals, h2h = [], []
for ds, p in (("DataCo", "clean_pipeline"), ("Olist", "clean_pipeline_olist")):
    T = pd.read_csv(EXT / p / "results/task3/partT3_results.csv.gz")
    for var in ("existing", "equal_effect"):
        M = T[(T.thresholds == "fixed") & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == var) & (T.setting != "perfect")]
        M = M[[MAIN.get(m) == c for m, c in zip(M.model, M.calibration)]]
        r = M[(M.model == "lgbm_balanced") & (M.feature_set == "A") & (M.setting == REF)]
        for ld in (0.5, 1.0, 1.5, 2.0):
            for st in ("none", "fifo", "topC_confident", "topC_uncertain", "vor"):
                x = r[(r.strategy == st) & (r.load_target == ld)].iloc[0]
                vals.append(dict(dataset=ds, medium_factor=0.6 if var == "equal_effect" else 1.0, load=ld, strategy=st, value=x.saving, lo=x.saving_lo, hi=x.saving_hi, reviews_per_day=x.reviews_per_day))
        v = M[M.strategy == "vor"]
        for sub, s in (("all loads", v), ("loads >= 1.0", v[v.load_target >= 1.0])):
            for nm, col in ALT:
                h2h.append(dict(dataset=ds, medium_factor=0.6 if var == "equal_effect" else 1.0, subset=sub, alternative=nm, n=len(s), wins=int((s[col + "_lo"] > 0).sum()), not_significant=int(((s[col + "_lo"] <= 0) & (s[col + "_hi"] >= 0)).sum()),
                                 losses=int((s[col + "_hi"] < 0).sum()), mean_diff=s[col].mean()))
V = pd.DataFrame(vals); H = pd.DataFrame(h2h); V.to_csv(HERE / "results_extra" / "medium06_values.csv", index=False); H.to_csv(HERE / "results_extra" / "medium06_h2h.csv", index=False)
k = lambda x: f"{x / 1000:.1f}"
name = {"none": "No review", "fifo": "FIFO", "topC_confident": "Top-$C$ most confident", "topC_uncertain": "Top-$C$ most uncertain", "vor": "Value-of-review rule"}
L = []
for ds in ("DataCo", "Olist"):
    for mf in (1.0, 0.6):
        for st in name:
            g = V[(V.dataset == ds) & (V.medium_factor == mf) & (V.strategy == st)].sort_values("load")
            L.append(f"{ds if (mf == 1.0 and st == 'none') else ''} & {(format(mf, 'g') if st == 'none' else '')} & {name[st]} & " + " & ".join(k(x) for x in g.value) + " \\\\")
        L.append("\\midrule" if mf == 0.6 and ds == "DataCo" else "")
    if ds == "DataCo": pass
L2 = []
for ds in ("DataCo", "Olist"):
    for mf in (1.0, 0.6):
        for nm, _ in ALT:
            a = H[(H.dataset == ds) & (H.medium_factor == mf) & (H.alternative == nm)]; x = a[a.subset == "all loads"].iloc[0]; y = a[a.subset == "loads >= 1.0"].iloc[0]
            L2.append(f"{ds if (mf == 1.0 and nm == 'no review') else ''} & {(format(mf, 'g') if nm == 'no review' else '')} & {nm} & {x.wins}/{x.not_significant}/{x.losses} & {y.wins}/{y.not_significant}/{y.losses} & {x.mean_diff / 1000:.2f} \\\\")
tex = ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\caption{Sensitivity to the effect of MEDIUM interventions: value by review strategy (k cost units per test period, class-weighted model, feature set A, reference reviewer) for load 0.5, 1, 1.5 and 2, with MEDIUM residual factor 1.0 (main analysis: a MEDIUM intervention does not reduce the cost of a late order) and 0.6 (as effective as HIGH). Below: wins/not significant/losses of the value-of-review rule against each alternative over the 224 settings of the reviewer grid (all loads; loads $\\ge 1$) and mean difference in k cost units.}\n\\label{tab:medium06}\n"
       "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{llrrrrr}\n\\toprule\nDataset & MEDIUM factor & Strategy & load 0.5 & load 1 & load 1.5 & load 2 \\\\\n\\midrule\n" + "\n".join(L).replace("\\midrule\n\n", "\\midrule\n") + "\n\\bottomrule\n\\end{tabular}}\n\n\\medskip\n"
       "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{lllccr}\n\\toprule\nDataset & MEDIUM factor & Rule against & all loads & loads $\\ge 1$ & Mean diff. \\\\\n\\midrule\n" + "\n".join(L2) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
(HERE / "tables" / "T_medium06.tex").write_text(__import__("gen_tables").norm(tex))
pd.set_option("display.width", 250)
print(V.pivot_table(index=["dataset", "medium_factor", "strategy"], columns="load", values="value").div(1000).round(1).to_string()); print(H.round(0).to_string())
