"""Q1: is there a decision layer to build at 'Record Invoice Receipt'?  Labels L1/L2/L3, temporal split, LightGBM + LR.
Run: python -I q1.py   (writes results/q1_*.csv)"""
import json, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy import sparse

HERE = Path(__file__).resolve().parent
CFG = json.load(open(HERE / "config.json"))
D = HERE / CFG["data_dir"]; R = HERE / "results"; R.mkdir(exist_ok=True)
rng = np.random.default_rng(CFG["seed"])


def build():
    E = pd.read_csv(D / "events.csv.gz", parse_dates=["ts"]); C = pd.read_csv(D / "cases.csv.gz")
    E["ts"] = E.ts.dt.tz_convert("UTC")
    dec = CFG["decision_activity"]
    ir = E[E.activity == dec].sort_values(["case_id", "pos"]).groupby("case_id").first()[["pos", "ts", "user", "net_worth"]]
    ir.columns = ["ir_pos", "ir_ts", "ir_user", "ir_nw"]
    X = E.merge(ir, left_on="case_id", right_index=True)
    after = X[X.pos > X.ir_pos]
    clr = after[after.activity == "Clear Invoice"].groupby("case_id").agg(clr_pos=("pos", "min"), clr_ts=("ts", "min"))
    ir = ir.join(clr)
    after = after.merge(ir[["clr_pos"]], left_on="case_id", right_index=True)
    before_clear = after.clr_pos.isna() | (after.pos < after.clr_pos)
    L = CFG["labels"]
    ir["L1"] = ir.index.isin(after[after.activity.isin(L["L1_events"]) & before_clear].case_id).astype(int)
    ir["L1_noclear_bound"] = ir.index.isin(after[after.activity.isin(L["L1_events"])].case_id).astype(int)
    ir["L1_cancel_only"] = ir.index.isin(after[(after.activity == "Cancel Invoice Receipt") & before_clear].case_id).astype(int)
    ir["L1_price_only"] = ir.index.isin(after[(after.activity == "Change Price") & before_clear].case_id).astype(int)
    ir["L3"] = ir.index.isin(after[after.activity.isin(L["L3_events"])].case_id).astype(int)
    # features known at the decision moment: events strictly before the first invoice receipt
    pre = X[X.pos < X.ir_pos]
    g = pre.groupby("case_id")
    f = pd.DataFrame({"n_events_before": g.size(), "first_ts": g.ts.min()})
    for name, act in [("n_gr_before", "Record Goods Receipt"), ("n_price_chg_before", "Change Price"), ("n_qty_chg_before", "Change Quantity"),
                      ("n_vendor_inv_before", "Vendor creates invoice"), ("n_block_removed_before", "Remove Payment Block"), ("n_ses_before", "Record Service Entry Sheet")]:
        f[name] = pre[pre.activity == act].groupby("case_id").size()
    f = f.fillna(0)
    ir = ir.join(f)
    ir["days_since_po"] = (ir.ir_ts - ir.first_ts).dt.total_seconds() / 86400
    ir["days_since_po"] = ir.days_since_po.fillna(0)
    ir["weekday"] = ir.ir_ts.dt.day_of_week; ir["month"] = ir.ir_ts.dt.month; ir["hour"] = ir.ir_ts.dt.hour
    ir["recorder_type"] = np.where(ir.ir_user.str.startswith(CFG["q2"]["human_prefix"]), "human", "system")
    C = C.set_index("case_id")
    df = ir.join(C[CFG["case_features"] + ["Vendor", "Purchasing Document", "Goods Receipt"]])
    df = df[df.ir_ts.notna()].sort_values("ir_ts").reset_index()
    return df, E.ts.max()


def split(df):
    n = len(df); a = int(n * CFG["split"]["train"]); b = int(n * (CFG["split"]["train"] + CFG["split"]["calibration"]))
    df["part"] = np.where(np.arange(n) < a, "train", np.where(np.arange(n) < b, "calibration", "test"))
    return df


def add_l2(df, data_end):
    df = df.copy(); q = CFG["labels"]["L2_percentile"]
    df["days_to_clear"] = (df.clr_ts - df.ir_ts).dt.total_seconds() / 86400
    tr = df[(df.part == "train") & df.days_to_clear.notna()]
    thr = tr.groupby("Item Category").days_to_clear.quantile(q); df["l2_thr"] = df["Item Category"].map(thr)
    follow = (data_end - df.ir_ts).dt.total_seconds() / 86400
    df["L2"] = np.where(df.days_to_clear.notna(), (df.days_to_clear > df.l2_thr).astype(float), np.where(follow > df.l2_thr, 1.0, np.nan))
    return df, thr


NUM = ["n_events_before", "n_gr_before", "n_price_chg_before", "n_qty_chg_before", "n_vendor_inv_before", "n_block_removed_before", "n_ses_before",
       "days_since_po", "ir_nw", "weekday", "month", "hour", "vendor_items_train", "vendor_known"]
CAT = CFG["case_features"] + ["recorder_type"]


def features(df):
    tr = df[df.part == "train"]
    vc = tr.Vendor.value_counts(); df["vendor_items_train"] = df.Vendor.map(vc).fillna(0); df["vendor_known"] = (df.vendor_items_train > 0).astype(int)
    df["ir_nw"] = df.ir_nw.fillna(0)
    for c in CAT: df[c] = df[c].astype(str).astype("category")
    return df


def boot_auc(y, p, grp, B, seed):
    """AUC with a bootstrap CI that resamples whole purchase documents (items of one document are not independent)."""
    r = np.random.default_rng(seed); g, inv = np.unique(grp, return_inverse=True); G = len(g)
    idx_by = [[] for _ in range(G)]
    for i, k in enumerate(inv): idx_by[k].append(i)
    idx_by = [np.array(v) for v in idx_by]; out = []
    for _ in range(B):
        pick = r.integers(0, G, G); ii = np.concatenate([idx_by[k] for k in pick])
        if y[ii].min() == y[ii].max(): continue
        out.append(roc_auc_score(y[ii], p[ii]))
    return roc_auc_score(y, p), np.percentile(out, 2.5), np.percentile(out, 97.5)


def fit_eval(df, label, feats_num, feats_cat, tag):
    d = df[df[label].notna()]; tr = d[d.part == "train"]; te = d[d.part == "test"]
    cols = feats_num + feats_cat
    params = dict(CFG["lightgbm"], objective="binary", random_state=CFG["seed"], n_jobs=4, verbose=-1)
    m = lgb.LGBMClassifier(**params).fit(tr[cols], tr[label])
    p_gb = m.predict_proba(te[cols])[:, 1]
    imp = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False); imp = imp / imp.sum()
    # logistic regression: standardised numerics (log1p for counts) + one-hot categoricals fitted on train
    def mat(x, sc=None, cats=None):
        N = np.log1p(x[feats_num].clip(lower=0).astype(float).values)
        sc = sc or StandardScaler().fit(N); N = sc.transform(N)
        O = pd.get_dummies(x[feats_cat].astype(str), sparse=False)
        if cats is not None: O = O.reindex(columns=cats, fill_value=0)
        return sparse.hstack([sparse.csr_matrix(N), sparse.csr_matrix(O.values.astype(float))]).tocsr(), sc, list(O.columns)
    Xtr, sc, oc = mat(tr); Xte, _, _ = mat(te, sc, oc)
    lr = LogisticRegression(C=1.0, max_iter=2000, random_state=CFG["seed"]).fit(Xtr, tr[label]); p_lr = lr.predict_proba(Xte)[:, 1]
    y = te[label].values.astype(int); B = CFG["bootstrap"]["resamples"]; grp = te[CFG["bootstrap"]["group"]].values
    rows = []
    for name, p in [("LightGBM", p_gb), ("LogisticRegression", p_lr)]:
        a, lo, hi = boot_auc(y, p, grp, B, CFG["seed"]); rows.append(dict(label=label, features=tag, model=name, n_train=len(tr), n_test=len(te), base_rate_train=tr[label].mean(), base_rate_test=y.mean(), auc=a, auc_lo=lo, auc_hi=hi))
    names = np.array(feats_num + oc); top_lr = pd.Series(lr.coef_[0], index=names).reindex(pd.Series(lr.coef_[0], index=names).abs().sort_values(ascending=False).index).head(8)
    return rows, imp.head(8), top_lr


if __name__ == "__main__":
    df, data_end = build(); df = split(df); df, thr = add_l2(df, data_end); df = features(df)
    df.drop(columns=["clr_ts", "first_ts"]).to_csv(R / "q1_invoice_table.csv.gz", index=False)
    parts = df.groupby("part").agg(n=("case_id", "size"), start=("ir_ts", "min"), end=("ir_ts", "max"))
    parts.to_csv(R / "q1_parts.csv"); print(parts)
    labs = ["L1", "L1_noclear_bound", "L1_cancel_only", "L1_price_only", "L2", "L3"]
    base = []
    for l in labs:
        for part, g in df.groupby("part"):
            d = g[l].dropna(); base.append(dict(label=l, part=part, n=len(d), n_dropped_unknown=int(g[l].isna().sum()), base_rate=d.mean()))
    pd.DataFrame(base).to_csv(R / "q1_base_rates.csv", index=False); print(pd.DataFrame(base).pivot(index="label", columns="part", values="base_rate"))
    thr.to_csv(R / "q1_l2_thresholds_days.csv")
    allrows, imps, lrs = [], {}, {}
    sets = {"all": (NUM, CAT), "case_only": ([c for c in NUM if c in ("weekday", "month", "hour", "vendor_items_train", "vendor_known", "ir_nw")], CAT)}
    for l in ["L1", "L2", "L3"]:
        for tag, (fn, fc) in sets.items():
            rows, imp, lrc = fit_eval(df, l, fn, fc, tag); allrows += rows
            if tag == "all": imps[l] = imp; lrs[l] = lrc
    out = pd.DataFrame(allrows); out.to_csv(R / "q1_auc.csv", index=False); print(out.round(4).to_string())
    pd.concat(imps, names=["label", "feature"]).rename("gain_share").to_csv(R / "q1_lgbm_importance.csv")
    pd.concat(lrs, names=["label", "feature"]).rename("coef").to_csv(R / "q1_lr_coef.csv")
    print(pd.concat(imps).round(3).to_string())
