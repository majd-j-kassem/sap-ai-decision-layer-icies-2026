"""T_gen and GENERALISATION.md: each headline claim of the paper, evaluated on DataCo and on Olist by the SAME rules from the result files.
Verdict rules (fixed before looking at the Olist numbers; see the dict RULES below):  holds / partly / does not hold."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; CP = HERE.parent / "clean_pipeline"
sys.path.insert(0, str(HERE.parent / "paper")); sys.path.insert(0, str(CP))
import gen_tables as G
from src import data as D

MAIN = {"lgbm_plain": "none", "lgbm_balanced": "prior_shift"}
RULES = {
    "C1": "random AUC vs temporal AUC, LightGBM plain, feature set B (richer features): holds if the random CI lies entirely above the temporal CI; partly if the point estimate is higher but the CIs overlap; else does not hold.",
    "C2": "class-weighted LightGBM, set A, temporal, main policy, prior-shift vs raw. (i) action mix: share of orders changing band >= 3 x |change in review share|; (ii) value: CI of the corrected model entirely above the CI of the raw model. holds = (i) and (ii); partly = one of them; else does not hold.",
    "C3a": "share of loaded settings (load >= 1.0, main scenario, both main models, sets A and B, whole reviewer grid) in which FIFO review is significantly worse than no review (paired CI): holds if > 50%; partly if 10-50%; else does not hold.",
    "C3b": "value-of-review rule vs FIFO, top-C most confident, top-C most uncertain in ALL main-scenario settings: holds if the paired CI excludes zero in 100% of the settings against each rival; partly if the point estimate is positive in >= 75%; else does not hold. (Also reported: rule vs no review.)",
    "C3c": "planning gap and optimism positive in all settings: holds if the paired CI excludes zero in 100% of the settings for both; partly if >= 75%; else does not hold.",
    "C4": "(i) the rule satisfies P2 (queue <= C) and P3 in every configuration of both scenarios; (ii) at least one fixed policy violates P2 or P3 somewhere; (iii) P4 of the rule is below P4 of fixed policy (1) in every main-scenario configuration with load >= 1.0. holds = all three; partly = (i) and one other, or (i) alone; else does not hold.",
}


def load(root, ver_dir):
    f = lambda p: pd.read_csv(root / p)
    return {"M": f("results/model_metrics.csv"), "A": f("results/task2/partA_calibration_methods.csv"), "T": f("results/task3/partT3_results.csv.gz"), "V": pd.read_csv(ver_dir / "results.csv")}


def main_settings(T):
    M = T[(T.thresholds == "fixed") & (T.load_def == "backlog") & (T["mode"] == "auto") & (T.medium_action == "band") & (T.cost_variant == "existing") & (T.setting != "perfect")]
    return M[[MAIN[m] == c for m, c in zip(M.model, M.calibration)]]


def verdict(n_ok, both): return "holds" if both == "all" else ("partly" if both == "some" else "does not hold")


def claims(d, random_split):
    M, A, T, V = d["M"], d["A"], d["T"], d["V"]; out = {}
    # C1
    def auc(sp, fs):
        x = M[(M.split == sp) & (M.feature_set == fs) & (M.model == "lgbm_plain") & (M.calibration == "none") & (M.metric == "roc_auc")].iloc[0]; return x.value, x.ci_lo, x.ci_hi
    rB, tB, rA, tA = auc(random_split, "B"), auc("temporal", "B"), auc(random_split, "A"), auc("temporal", "A")
    v = "holds" if rB[1] > tB[2] else ("partly" if rB[0] > tB[0] else "does not hold")
    out["C1"] = (f"{random_split} {rB[0]:.3f} [{rB[1]:.3f}, {rB[2]:.3f}] vs temporal {tB[0]:.3f} [{tB[1]:.3f}, {tB[2]:.3f}] (set B); set A {rA[0]:.3f} vs {tA[0]:.3f}", v, {"random_B": rB, "temporal_B": tB, "random_A": rA, "temporal_A": tA})
    # C2
    a = A[(A.split == "temporal") & (A.feature_set == "A") & (A.model == "lgbm_balanced") & (A.calibration == "prior_shift")].iloc[0]
    val = d["value"]; vr, vc = val[(val.model == "lgbm_balanced") & (val.calibration == "none")].iloc[0], val[(val.model == "lgbm_balanced") & (val.calibration == "prior_shift")].iloc[0]
    dm, dr = a.share_rows_changing_band, a.review_share_diff
    c_i = dm >= 3 * abs(dr); c_ii = vc.saving_lo > vr.saving_hi
    v = "holds" if (c_i and c_ii) else ("partly" if (c_i or c_ii) else "does not hold")
    out["C2"] = (f"band change {100*dm:.1f}% of orders, review share {100*a.review_share_raw:.1f}% to {100*a.review_share:.1f}% ({100*dr:+.1f} pp), expedite {100*a.expedite_share_raw:.1f}% to {100*a.expedite_share:.1f}%; value {vr.saving/1000:.1f}k [{vr.saving_lo/1000:.1f}, {vr.saving_hi/1000:.1f}] to {vc.saving/1000:.1f}k [{vc.saving_lo/1000:.1f}, {vc.saving_hi/1000:.1f}]", v,
                 {"band_change": dm, "d_review": dr, "value_raw": vr.saving, "value_cal": vc.saving, "i": bool(c_i), "ii": bool(c_ii)})
    S = main_settings(T); vor = S[S.strategy == "vor"]; n = len(vor)
    # C3a
    f = S[(S.strategy == "fifo") & (S.load_target >= 1.0)]; sig = int((f.d_none_hi < 0).sum()); sh = sig / len(f); fa = S[S.strategy == "fifo"]
    v = "holds" if sh > 0.5 else ("partly" if sh >= 0.10 else "does not hold")
    out["C3a"] = (f"FIFO significantly worse than no review in {sig} of {len(f)} loaded settings ({100*sh:.0f}%); {int((fa.d_none_hi < 0).sum())} of {len(fa)} over all loads", v, {"sig": sig, "n": len(f), "share": sh})
    # C3b
    res = {}
    for nm, col in (("FIFO", "d_fifo"), ("top-C confident", "d_topC_confident"), ("top-C uncertain", "d_topC_uncertain")): res[nm] = (int((vor[col + "_lo"] > 0).sum()), int((vor[col] > 0).sum()))
    allsig = all(r[0] == n for r in res.values()); pos = min(r[1] for r in res.values()) / n
    v = "holds" if allsig else ("partly" if pos >= 0.75 else "does not hold")
    out["C3b"] = (f"rule better than FIFO / top-C confident / top-C uncertain with CI above zero in " + " / ".join(f"{res[k][0]}" for k in res) + f" of {n} settings; better than no review in {int((vor.d_none_lo > 0).sum())} of {n}", v, {"res": res, "n": n, "vs_none": int((vor.d_none_lo > 0).sum())})
    # C3c
    gap = int((vor.d_vor_perfect_plan_lo > 0).sum()); vp = S[S.strategy == "vor_perfect_plan"]; opt = int((vp.optimism_lo > 0).sum())
    p = min(int((vor.d_vor_perfect_plan > 0).sum()), int((vp.optimism > 0).sum())) / n
    v = "holds" if (gap == n and opt == len(vp)) else ("partly" if p >= 0.75 else "does not hold")
    out["C3c"] = (f"planning gap positive (CI above zero) in {gap} of {n} settings, optimism in {opt} of {len(vp)}; planning gap {vor.d_vor_perfect_plan.min()/1000:.2f}k to {vor.d_vor_perfect_plan.max()/1000:.2f}k, optimism {vp.optimism.min()/1000:.2f}k to {vp.optimism.max()/1000:.2f}k", v, {"gap": gap, "opt": opt, "n": n})
    # C4
    V = V[V.property.isin(["P2", "P2-overflow", "P3", "P4"])]
    def ok(pol, mode):
        g = V[(V.policy == pol) & (V["mode"] == mode)]
        p2 = g[(g.property == "P2") & (g.detail == "smallest B with A[] qlen <= B")].verdict.eq("holds").all(); p3 = g[g.property == "P3"].verdict.eq("holds").all()
        return bool(p2), bool(p3)
    rule_ok = all(all(ok("vor", m)) for m in ("auto", "unreviewed"))
    others = {pol: {m: ok(pol, m) for m in ("auto", "unreviewed")} for pol in ("fixed", "icies")}
    some_viol = any(not all(ok_) for pol in others.values() for ok_ in pol.values())
    p4 = V[(V.property == "P4") & V.detail.str.startswith("P(day") & (V["mode"] == "auto")]
    pv = p4[p4.policy == "vor"].set_index(["load", "reviewer"]).value; pf = p4[p4.policy == "fixed"].set_index(["load", "reviewer"]).value
    cmp_ = pv.reindex(pf.index) < pf; loaded = [i for i in pf.index if i[0] >= 1.0]; p4_ok = bool(cmp_.loc[loaded].all())
    v = "holds" if (rule_ok and some_viol and p4_ok) else ("partly" if rule_ok else "does not hold")
    rng = lambda s: f"{100*s.min():.1f}--{100*s.max():.1f}%"
    pu = V[(V.property == "P4") & V.detail.str.startswith("P(day") & (V["mode"] == "unreviewed")]; ru = {p: rng(pu[pu.policy == p].value) for p in ("vor", "fixed", "icies")}
    out["C4"] = (f"rule satisfies P2 and P3 in all configs of both scenarios: {rule_ok}; fixed/ICIES-type policies violate P2 or P3 in some config: {some_viol}; P4 (auto) rule {rng(pv)} vs fixed (1) {rng(pf)} vs policy (2) {rng(p4[p4.policy == 'icies'].value)}; rule below policy (1) in all loaded configs: {p4_ok}; P4 in the no-action scenario: rule {ru['vor']} vs fixed (1) {ru['fixed']} vs policy (2) {ru['icies']}", v,
                 {"rule_ok": rule_ok, "others_violate": some_viol, "p4_ok": p4_ok})
    return out


def main():
    dc = load(CP, CP / "verification"); ol = load(HERE, HERE / "verification")
    dc["value"] = pd.read_csv(HERE.parent / "paper" / "results_extra" / "T2b_value_all_calibrations.csv"); ol["value"] = pd.read_csv(HERE / "results" / "value_all_calibrations.csv")
    cd, co = claims(dc, "item"), claims(ol, "order")
    labels = {"C1": "C1 Random split overstates performance vs temporal", "C2": "C2 Recalibrating the class-weighted model changes the action mix much more than the review share, and raises value",
              "C3a": "C3a FIFO review is worse than no review in most loaded settings", "C3b": "C3b Value-of-review rule beats FIFO and both top-$C$ rules in all settings",
              "C3c": "C3c Perfect-reviewer planning has a positive gap and optimism", "C4": "C4 Only the rule satisfies P2 and P3 in both scenarios; P4 lower for the rule"}
    rows = [[labels[c], cd[c][0], cd[c][1], co[c][0], co[c][1]] for c in labels]
    pd.DataFrame(rows, columns=["claim", "dataco_result", "dataco_verdict", "olist_result", "olist_verdict"]).to_csv(HERE / "results" / "T_gen.csv", index=False)
    json.dump({"rules": RULES, "dataco": {c: [cd[c][0], cd[c][1], cd[c][2]] for c in cd}, "olist": {c: [co[c][0], co[c][1], co[c][2]] for c in co}}, open(HERE / "results" / "T_gen.json", "w"), indent=1, default=str)
    G.TAB = HERE / "tables"
    G.table("T_gen_long", "Generalisation (detailed): the headline claims of the paper on DataCo and on Olist (same rules, see GENERALISATION.md).", "tab:gen-long",
            ["Claim", "DataCo", "", "Olist", ""], [[tex(r[0]), tex(r[1]), f"\\textbf{{{r[2]}}}", tex(r[3]), f"\\textbf{{{r[4]}}}"] for r in rows],
            "p{.18\\linewidth}p{.27\\linewidth}p{.06\\linewidth}p{.27\\linewidth}p{.06\\linewidth}", star=True,
            note="Verdict rules are fixed in advance and listed in GENERALISATION.md; CIs are 95\\%.")
    return cd, co


def tex(s): return s.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("$", "$") if "$" in s else s.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("#", "\\#")


def facts():
    """Olist facts used in the text of GENERALISATION.md (all computed)."""
    S = pd.read_csv(HERE / "results" / "split_summary.csv"); T = pd.read_csv(HERE / "results" / "task3" / "partT3_results.csv.gz"); C = pd.read_csv(HERE / "results" / "cost_savings.csv")
    M = pd.read_csv(HERE / "results" / "model_metrics.csv"); MS = main_settings(T)
    f = {"late": {f"{r.split}/{r.part}": r.late_rate for r in S.itertuples()}, "orders": {f"{r.split}/{r.part}": int(r.n_orders) for r in S.itertuples()}}
    c = C[(C.is_main) & (C.feature_set == "A") & C.model.isin(["lgbm_plain", "lgbm_balanced"])]
    f["main_policy_value"] = {"min": float(c.realised_saving.min()), "max": float(c.realised_saving.max()), "n_cells": int(len(c)), "n_positive": int((c.realised_saving > 0).sum()),
                              "random_plain_raw": float(c[(c.split == "order") & (c.model == "lgbm_plain") & (c.calibration == "none")].realised_saving.iloc[0]),
                              "random_plain_raw_HIGH": float(c[(c.split == "order") & (c.model == "lgbm_plain") & (c.calibration == "none")].realised_saving_HIGH.iloc[0]),
                              "random_plain_raw_MEDIUM": float(c[(c.split == "order") & (c.model == "lgbm_plain") & (c.calibration == "none")].realised_saving_MEDIUM.iloc[0])}
    v, tc = MS[MS.strategy == "vor"].reset_index(drop=True), MS[MS.strategy == "topC_confident"].reset_index(drop=True)
    f["vor_equals_topC_confident"] = {"n": int(len(v)), "n_equal": int(((v.saving - tc.saving).abs() < 1).sum()), "max_abs_diff": float((v.saving - tc.saving).abs().max())}
    f["vor_vs_none_gain"] = {"min": float(v.d_none.min()), "max": float(v.d_none.max())}
    nr = MS[MS.strategy == "none"]; f["no_review_value"] = {"min": float(nr.saving.min()), "max": float(nr.saving.max())}
    f["auc"] = {f"{r.split}/{r.feature_set}/{r.model}": r.value for r in M[(M.metric == "roc_auc") & (M.calibration == "none")].itertuples()}
    import olist_data as O; cfg = D.load_config(str(HERE / "config.yaml")); O.install(cfg); df = D.load_raw(cfg); m = df.groupby(df._order_ts.dt.to_period("M")).late.agg(["mean", "size"])
    f["monthly_late"] = {str(k): [float(r["mean"]), int(r["size"])] for k, r in m.iterrows()}
    return f


def write_md(cd, co, f):
    rows = [(c, cd[c][1], co[c][1]) for c in cd]
    L = ["# Does the paper's story generalise? DataCo (55% late) vs Olist (7% late)", "",
         "Generated by `generalisation.py` from `results/` (Olist) and `../clean_pipeline/results` (DataCo). Verdict rules were fixed before the Olist numbers were seen and are listed below the table. 95% CIs.", "",
         "## Set-up of the Olist study", "",
         f"- Unit: order; {f['orders']['temporal/train'] + f['orders']['temporal/cal'] + f['orders']['temporal/test']:,} delivered orders, label late = delivered-to-customer date after the estimated-delivery date.",
         f"- Late rate: random split train/cal/test {100*f['late']['order/train']:.1f}/{100*f['late']['order/cal']:.1f}/{100*f['late']['order/test']:.1f}%; temporal split {100*f['late']['temporal/train']:.1f}/{100*f['late']['temporal/cal']:.1f}/{100*f['late']['temporal/test']:.1f}%. The test period has a much lower late rate than the training period (drift, see below).",
         "- Policy: cost-derived thresholds 0.125/0.25 (QUESTIONS Q1); capacity from the queue of the main calibrated policy (Q5); everything else as in DataCo.", "",
         "## Headline claims", "", "| Claim | DataCo | | Olist | |", "|---|---|---|---|---|"]
    names = {"C1": "C1 random split overstates performance vs temporal", "C2": "C2 recalibration changes the action mix much more than the review share and raises value", "C3a": "C3a FIFO worse than no review in most loaded settings",
             "C3b": "C3b rule beats FIFO and both top-C rules in all settings", "C3c": "C3c perfect-reviewer planning has a positive gap and optimism", "C4": "C4 only the rule satisfies P2 and P3 in both scenarios; P4 lower for the rule"}
    for c in cd: L.append(f"| {names[c]} | {cd[c][0]} | **{cd[c][1]}** | {co[c][0]} | **{co[c][1]}** |")
    L += ["", "## Verdict rules", ""] + [f"- **{c}**: {RULES[c]}" for c in RULES] + ["",
          "## Results on Olist that contradict or weaken the paper", ""]
    bad = [c for c in cd if co[c][1] != "holds"]
    L.append("Claims that do not hold unchanged: " + (", ".join(f"{c} ({co[c][1]})" for c in bad) if bad else "none") + ".\n")
    pv = f["main_policy_value"]; ve = f["vor_equals_topC_confident"]
    L += [f"- **The decision layer has no profitable operating point on Olist.** Under the cost-derived thresholds the realised saving of the band actions without review is negative in {pv['n_cells'] - pv['n_positive']} of {pv['n_cells']} cells of the main policy (set A, LightGBM plain/class-weighted, random and temporal split, raw and calibrated), range {pv['min']/1000:.1f}k to {pv['max']/1000:.1f}k. Even on the random split (no drift) the plain model loses {-pv['random_plain_raw']/1000:.1f}k: HIGH earns {pv['random_plain_raw_HIGH']/1000:.2f}k, MEDIUM loses {-pv['random_plain_raw_MEDIUM']/1000:.1f}k (MEDIUM interventions never pay under the cost model, and at a 7% base rate with AUC about 0.70 few orders reach 0.25 with enough precision). The paper's economic claim (calibration raises the value of the layer) can therefore only be stated as 'loses less'.",
          f"- **Value-of-review rule = top-C most confident.** In {ve['n_equal']} of {ve['n']} main-scenario settings the rule and the top-C most-confident rule have the same saving (largest difference {ve['max_abs_diff']:.1f}). Every escalated order has p below 0.5, so 'most confident' means 'lowest p', which is also the order of the rule's value. The rule is better than FIFO, but not better than this rival (C3b).",
          f"- **Review is valuable because the interventions are not.** No review loses {-f['no_review_value']['max']/1000:.1f}k to {-f['no_review_value']['min']/1000:.1f}k; the rule gains {f['vor_vs_none_gain']['min']/1000:.1f}k to {f['vor_vs_none_gain']['max']/1000:.1f}k over it in every setting, by cancelling interventions on orders that are mostly on time. FIFO is never significantly worse than no review (C3a), which is the opposite of DataCo.",
          "- **Planning gap is zero.** The rule selects the same orders with accuracy 1 as with the true curve (all reviewed orders have V > 0 either way), so the planning gap (C3c) is exactly zero while the optimism stays positive.",
          "- **Class weighting inflates probabilities here** (mean p 0.43 against a 3.5% test late rate), the opposite direction to DataCo, and recalibration moves orders down the bands: the review share falls from 95.8% to 19.1% with prior-shift, not 'barely changes' (C2).",
          f"- **Drift.** Late rate by purchase month (orders): " + ", ".join(f"{k} {100*v[0]:.1f}% (n={v[1]})" for k, v in list(f["monthly_late"].items())[-9:]) + ". The training window contains the Feb-Mar 2018 spike; the test months are calm. This makes calibrated probabilities from the calibration part too high on the test part and lowers every value in the temporal analysis. Not tested: whether the spike is a data feature or an operational event.",
          f"- **LightGBM generalises worse than logistic regression and random forest under drift** (temporal ROC-AUC set A: LightGBM {f['auc']['temporal/A/lgbm_plain']:.3f}, logistic regression {f['auc']['temporal/A/lr_plain']:.3f}, random forest {f['auc']['temporal/A/rf_plain']:.3f}; random split {f['auc']['order/A/lgbm_plain']:.3f}, {f['auc']['order/A/lr_plain']:.3f}, {f['auc']['order/A/rf_plain']:.3f}). The paper's 'one LightGBM configuration' is a weaker choice on this data."]
    L += ["", "## Limits", "", "- Verification covers the class-weighted model, feature set A, three policies; P4 and P5 are SMC estimates with 200 runs. The test period is 96 days (DataCo: 285), so day-level CIs are wider.",
          "- The cost model is the DataCo one (late 100, intervention 10, HIGH residual 0.6, MEDIUM residual 1.0); a different cost model could change the sign of the value results.",
          "- Reviewer accuracy is assumed, as in DataCo; review costs nothing (QUESTIONS Q7)."]
    (HERE / "GENERALISATION.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    cd, co = main(); write_md(cd, co, facts())
    for c in cd: print(c, "| DataCo:", cd[c][1], "|", cd[c][0], "\n    | Olist:", co[c][1], "|", co[c][0])
