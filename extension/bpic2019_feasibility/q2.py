"""Q2: does human error rise with workload?  Error proxies, workload, user fixed-effects logistic model, robustness.
Run: python -I q2.py   (writes results/q2_*.csv and figures/q2_error_vs_load.pdf)"""
import json, numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CFG = json.load(open(HERE / "config.json")); Q = CFG["q2"]
D = HERE / CFG["data_dir"]; R = HERE / "results"; F = HERE / "figures"; R.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
TZ = "Europe/Amsterdam"


def load():
    E = pd.read_csv(D / "events.csv.gz", parse_dates=["ts"]); C = pd.read_csv(D / "cases.csv.gz")
    E["ts"] = E.ts.dt.tz_convert(TZ)
    E["utype"] = np.where(E.user.str.startswith(Q["human_prefix"]), "human", np.where(E.user.str.startswith(Q["batch_prefix"]), "batch", "system"))
    E = E.sort_values(["case_id", "pos"]).reset_index(drop=True)
    return E, C


def reversal_flags(E):
    """An event of the pair's first activity is 'reversed' when the next event of that pair on the same item is the cancel activity."""
    E["reversed"] = np.nan
    for a, c in Q["reversal_pairs"].items():
        m = E.activity.isin([a, c]); sub = E[m]
        nxt = sub.groupby("case_id").activity.shift(-1)
        idx = sub.index[sub.activity == a]
        E.loc[idx, "reversed"] = (nxt.loc[idx] == c).astype(float)
        E.loc[idx, "pair"] = a
    return E


def correction_flags(E):
    cr = E[E.activity.isin(Q["correction_origin"]) & (E.utype == "human")][["case_id", "pos", "ts"]].rename(columns={"pos": "p0", "ts": "t0"})
    ch = E[E.activity.isin(Q["correction_events"])][["case_id", "pos", "ts"]]
    j = cr.merge(ch, on="case_id"); j = j[j.pos > j.p0]
    first = j.groupby(["case_id", "p0"]).ts.min().rename("t1").reset_index()
    cr = cr.merge(first, on=["case_id", "p0"], how="left")
    cr["corrected30"] = ((cr.t1 - cr.t0) <= pd.Timedelta(days=Q["correction_window_days"])).astype(float)
    return cr


def workload(E):
    H = E[E.utype == "human"].copy(); H["day"] = H.ts.dt.date
    H = H.sort_values(["user", "ts", "case_id", "pos"]); g = H.groupby(["user", "day"])
    H["load_events"] = g.case_id.transform("size"); H["load_items"] = g.case_id.transform("nunique")
    H["order_in_day"] = g.cumcount() + 1; H["pos_frac"] = H.order_in_day / H.load_events
    return H


def design(d, loadcol, users):
    X = pd.concat([d[[loadcol]].astype(float), pd.get_dummies(d.pair, drop_first=True, dtype=float), pd.get_dummies(d["Item Category"].astype(str), drop_first=True, dtype=float),
                   pd.get_dummies(d.weekday, prefix="wd", drop_first=True, dtype=float), d[["log_vendor_items"]].astype(float),
                   pd.get_dummies(d.user, prefix="u", drop_first=True, dtype=float)], axis=1)
    return X


def fit_fe(d, loadcol, label):
    """Logistic regression, user fixed effects (users with >= min events and both outcomes), user-clustered SE."""
    s = d.groupby("user").reversed.agg(["size", "sum"])
    ok = s[(s["size"] >= Q["min_events_per_user"]) & (s["sum"] >= 1) & (s["sum"] < s["size"])].index
    d = d[d.user.isin(ok)].copy(); X = sm.add_constant(design(d, loadcol, ok)); y = d.reversed.values
    res = sm.Logit(y, X).fit(method="newton", maxiter=60, disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.user)[0]})
    b, se = res.params[loadcol], res.bse[loadcol]; lo, hi = b - 1.96 * se, b + 1.96 * se
    return dict(model=label, load=loadcol, n_events=len(d), n_users=len(ok), n_errors=int(y.sum()), coef_per_unit=b, se=se, ci_lo=lo, ci_hi=hi,
                odds_ratio=np.exp(b), or_lo=np.exp(lo), or_hi=np.exp(hi), p=res.pvalues[loadcol], converged=bool(res.mle_retvals["converged"]))


def decile_table(d, loadcol, B, seed):
    d = d.copy(); d["dec"] = pd.qcut(d[loadcol], 10, labels=False, duplicates="drop")
    agg = d.groupby(["user", "dec"]).reversed.agg(["size", "sum"]).reset_index()
    pt = d.groupby("dec").agg(load_lo=(loadcol, "min"), load_hi=(loadcol, "max"), n=("reversed", "size"), errors=("reversed", "sum"))
    pt["error_rate"] = pt.errors / pt.n
    r = np.random.default_rng(seed); users = agg.user.unique(); ui = {u: i for i, u in enumerate(users)}; agg["ui"] = agg.user.map(ui)
    nd = agg.dec.max() + 1; S = np.zeros((len(users), nd)); N = np.zeros((len(users), nd))
    S[agg.ui, agg.dec] = agg["sum"]; N[agg.ui, agg.dec] = agg["size"]
    rates = []
    for _ in range(B):
        k = r.integers(0, len(users), len(users)); s, n = S[k].sum(0), N[k].sum(0); rates.append(s / np.maximum(n, 1))
    rates = np.array(rates); pt["ci_lo"] = np.percentile(rates, 2.5, axis=0); pt["ci_hi"] = np.percentile(rates, 97.5, axis=0)
    return pt.reset_index()


if __name__ == "__main__":
    E, C = load(); E = reversal_flags(E)
    # ---- who is human?
    ut = E.groupby("utype").agg(events=("user", "size"), users=("user", "nunique")); ut.to_csv(R / "q2_user_types.csv"); print(ut)
    H = workload(E)
    C = C.set_index("case_id"); vsize = C.Vendor.map(C.Vendor.value_counts())
    # ---- error proxies and counts
    cr = correction_flags(E)
    counts = []
    for a in Q["reversal_pairs"]:
        for u in ["human", "batch"]:
            x = E[(E.activity == a) & (E.utype == u)]; counts.append(dict(proxy=f"{a} later cancelled", user_type=u, events=len(x), errors=int(x.reversed.sum()), rate=x.reversed.mean()))
    h = cr; counts.append(dict(proxy=f"Create PO Item (human) followed by price/quantity change within {Q['correction_window_days']} d", user_type="human", events=len(h), errors=int(h.corrected30.sum()), rate=h.corrected30.mean()))
    # same-user share of reversals
    cancel_user = E.assign(nxt_user=E.groupby("case_id").user.shift(-1), nxt_act=E.groupby("case_id").activity.shift(-1))
    pc = pd.DataFrame(counts); pc.to_csv(R / "q2_error_counts.csv", index=False); print(pc.to_string())
    # ---- modelling table: human events that can be reversed
    M = H[H.reversed.notna()].copy()
    M["Item Category"] = M.case_id.map(C["Item Category"]).fillna("unknown"); M["log_vendor_items"] = np.log1p(M.case_id.map(C.Vendor).map(vsize).fillna(1))
    M["weekday"] = M.ts.dt.day_of_week.astype(int)
    for c in ["load_events", "load_items"]: M[c + "_100"] = M[c] / 100.0
    M["pos_frac_10"] = M.pos_frac * 10
    print(M[["load_events", "load_items", "reversed"]].describe().round(3).to_string())
    users = M.groupby("user").reversed.agg(n="size", errors="sum"); users["rate"] = users.errors / users.n; users["events_all"] = H.groupby("user").size().reindex(users.index)
    users = users.sort_values("n", ascending=False); users.to_csv(R / "q2_users.csv")
    top_by_events = list(H.groupby("user").size().sort_values(ascending=False).head(Q["robust_exclude_top_users"]).index)
    top_by_errors = list(users.sort_values("errors", ascending=False).head(Q["robust_exclude_top_users"]).index)
    print("users in model table", len(users), "with >=1 error", int((users.errors > 0).sum()), "with >= min events", int((users.n >= Q["min_events_per_user"]).sum()))
    print("share of errors by top-5 error users", users.errors.sort_values(ascending=False).head(5).sum() / users.errors.sum(), "top-10", users.errors.sort_values(ascending=False).head(10).sum() / users.errors.sum())
    rows = [fit_fe(M, "load_events_100", "main: events/day (per 100), user FE")]
    rows.append(fit_fe(M, "load_items_100", "robustness: distinct items/day (per 100), user FE"))
    rows.append(fit_fe(M[~M.user.isin(top_by_events)], "load_events_100", f"robustness: excluding top-{Q['robust_exclude_top_users']} users by volume"))
    rows.append(fit_fe(M[~M.user.isin(top_by_errors)], "load_events_100", f"robustness: excluding top-{Q['robust_exclude_top_users']} users by errors"))
    for a in Q["reversal_pairs"]:
        rows.append(fit_fe(M[M.pair == a], "load_events_100", f"split: {a} only, events/day (per 100)"))
    M2 = M.copy(); rows.append(fit_fe(M2, "pos_frac_10", "secondary: position in day (per 10% of the day's events), user FE"))
    res = pd.DataFrame(rows); res.to_csv(R / "q2_models.csv", index=False); print(res.round(4).to_string())
    # ---- shape: deciles of load
    dec = decile_table(M, "load_events", CFG["q2"]["bootstrap_users"], CFG["seed"]); dec.to_csv(R / "q2_deciles.csv", index=False); print(dec.round(4).to_string())
    M.to_csv(R / "q2_model_table.csv.gz", index=False, columns=["case_id", "user", "activity", "ts", "load_events", "load_items", "pos_frac", "reversed", "pair"])
    # ---- figure
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(dec)); ax.errorbar(x, dec.error_rate * 100, yerr=[(dec.error_rate - dec.ci_lo) * 100, (dec.ci_hi - dec.error_rate) * 100], fmt="o-", color="#333333", capsize=3, lw=1.5, ms=5)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(a)}-{int(b)}" if a != b else f"{int(a)}" for a, b in zip(dec.load_lo, dec.load_hi)], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("User's events on the day (decile of load)"); ax.set_ylabel("Reversed human entries (%)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", lw=0.3)
    fig.tight_layout(); fig.savefig(F / "q2_error_vs_load.pdf"); print("figure done")
