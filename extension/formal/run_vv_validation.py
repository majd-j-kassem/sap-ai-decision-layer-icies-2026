"""V&V data validation - run from the ROOT of sap-ai-decision-layer-icies-2026 (needs data/ and, optionally, models/).
    python run_vv_validation.py
Writes ONLY two small text files: vv_summary.txt (send me this) and vv_errors.txt (send me this if it exists).
Read-only for the repo: it does not modify or overwrite any existing file. Seeds fixed (42). Runtime: a few minutes.
Options: --data PATH  --model PATH  --synthetic (smoke test, not evidence)"""
import argparse, os, sys, json, traceback, platform
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/DataCoSupplyChainDataset.csv")
ap.add_argument("--model", default="models/lightgbm_model.joblib")
ap.add_argument("--synthetic", action="store_true")
A = ap.parse_args()
OUT, ERR = [], []
def w(*a): OUT.append(" ".join(str(x) for x in a))
def section(name, fn):
    w(f"\n## {name}")
    try: fn()
    except Exception as e:
        w(f"   ERROR in section (see vv_errors.txt): {type(e).__name__}: {str(e)[:150]}")
        ERR.append(f"### {name}\n{traceback.format_exc()[-1500:]}")

CAT = ["Shipping Mode", "Market", "Order Region"]; NUM = ["Order Item Quantity", "Product Price"]; FEAT = CAT + NUM; TARGET = "Late_delivery_risk"
PAPER = (0.50, 0.75); API = (0.30, 0.70)
PAPER_REPORTED = {"LOW": 0.3855, "MEDIUM": 0.6789, "HIGH": 0.9320, "hitl_rate": 0.3510, "test_n": 36104, "saving_rate_script27": 0.0340}
rng = np.random.default_rng(42)
S = {}   # shared state

def band(p, md, hg): return np.where(p >= hg, "HIGH", np.where(p >= md, "MEDIUM", "LOW"))
def ece(y, p, k=10):
    idx = np.minimum((p * k).astype(int), k - 1); e = 0.0
    for b in range(k):
        m = idx == b
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)
def ci(v, n=500):
    if len(v) < 2: return (float("nan"),) * 2
    s = [rng.choice(v, len(v)).mean() for _ in range(n)]; return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
def saving(p, md, hg, CL=100.0, CI=10.0):   # model of scripts 27/28 (HIGH x0.60, MEDIUM no reduction)
    r = band(p, md, hg); base = p * CL
    dec = np.where(r == "LOW", base, np.where(r == "MEDIUM", base + CI, 0.6 * p * CL + CI)); return float((base - dec).sum()), float(base.sum())

def estimator():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, num_leaves=31, min_child_samples=50, subsample=0.8,
                              colsample_bytree=0.8, class_weight="balanced", random_state=42, verbosity=-1), "lightgbm (params of 12_decision_layer.py)"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=42), "SUBSTITUTE HistGradientBoosting"
def pipe(est):
    from sklearn.compose import ColumnTransformer; from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler; from sklearn.impute import SimpleImputer
    pre = ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
                             ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM)])
    return Pipeline([("pre", pre), ("m", est)])

def synth(n=30000):
    d = pd.DataFrame({"Shipping Mode": rng.choice(["Standard Class", "First Class", "Second Class", "Same Day"], n, p=[.6, .15, .2, .05]),
        "Market": rng.choice(["USCA", "Europe", "LATAM"], n), "Order Region": rng.choice(["West of USA", "Western Europe", "Canada"], n),
        "Order Item Quantity": rng.integers(1, 6, n), "Product Price": rng.uniform(5, 400, n).round(2)})
    lp = d["Shipping Mode"].map({"Standard Class": 0.0, "First Class": 2.5, "Second Class": 1.0, "Same Day": -.5}) - .3 + .002 * d["Product Price"]
    d[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int); return d

def s_env():
    import sklearn; w("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__, "| sklearn", sklearn.__version__)
    try: import lightgbm; w("lightgbm", lightgbm.__version__)
    except Exception: w("lightgbm: NOT INSTALLED (substitute model -> results NOT comparable to paper)")
    w("mode:", "SYNTHETIC SMOKE TEST (not evidence)" if A.synthetic else "REAL DATA")
def s_data():
    S["df"] = synth() if A.synthetic else pd.read_csv(A.data, encoding="ISO-8859-1")
    df = S["df"]; miss = [c for c in FEAT + [TARGET] if c not in df.columns]
    if miss: raise ValueError(f"missing columns {miss}")
    w(f"rows={len(df)} (paper: 180519) | base late rate={df[TARGET].mean():.4f} | missing feature cells={int(df[FEAT].isna().sum().sum())}")
    g = df.groupby(FEAT, dropna=False)[TARGET].agg(["size", "nunique"])
    w(f"distinct feature tuples={len(g)} | rows in tuples with CONFLICTING labels={int(g.loc[g['nunique'] > 1, 'size'].sum())} ({g.loc[g['nunique']>1,'size'].sum()/len(df):.1%}) -> ceiling on achievable accuracy")
def s_split():
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
    df = S["df"]; X, y = df[FEAT], df[TARGET].astype(int).values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    est, nm = estimator(); m = pipe(est).fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]; ptr = m.predict_proba(Xtr)[:, 1]
    S.update(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, p=p, ptr=ptr, m=m, X=X, y=y)
    w(f"estimator: {nm}; split 80/20 stratified seed 42; n_train={len(Xtr)} n_test={len(Xte)} (paper n_test {PAPER_REPORTED['test_n']})")
    w(f"held-out ROC-AUC={roc_auc_score(yte,p):.4f} PR-AUC={average_precision_score(yte,p):.4f} | train ROC-AUC={roc_auc_score(ytr,ptr):.4f} (gap = overfit/in-sample optimism)")
    w(f"Brier={brier_score_loss(yte,p):.4f} (constant-base-rate Brier={brier_score_loss(yte,np.full(len(yte),ytr.mean())):.4f}) | ECE10={ece(yte,p):.4f}")
    w(f"mean predicted p={p.mean():.4f} vs observed late rate={yte.mean():.4f}  (class_weight='balanced' tends to inflate p)")
    # duplicates / leakage across the split
    k = lambda D: D.astype(str).agg("|".join, axis=1)
    tr_keys = set(k(Xtr)); share = float(np.mean([x in tr_keys for x in k(Xte)]))
    w(f"leakage check: {share:.1%} of held-out rows have a feature tuple that also occurs in train (high share = near-duplicate rows across the split; read together with the conflicting-label share above)")
def s_bands():
    p, yte = S["p"], S["yte"]
    for nm, (md, hg) in (("PAPER policy 0.50/0.75", PAPER), ("API policy 0.30/0.70", API)):
        r = band(p, md, hg); w(f"{nm}: HITL(non-LOW) rate={(r!='LOW').mean():.4f}" + (f" (paper {PAPER_REPORTED['hitl_rate']})" if md == 0.50 else ""))
        prev = -1
        for lv in ("LOW", "MEDIUM", "HIGH"):
            v = yte[r == lv]; lo, hi = ci(v)
            w(f"   {lv:6s} n={len(v):6d} ({len(v)/len(yte):.1%})  late rate={v.mean() if len(v) else float('nan'):.4f}  95%CI[{lo:.4f},{hi:.4f}]" + (f"  paper={PAPER_REPORTED[lv]}" if md == 0.50 else ""))
    w(f"policy disagreement rate (API vs paper) = {(band(p,*API)!=band(p,*PAPER)).mean():.4f}")
def s_cal():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import brier_score_loss, roc_auc_score
    Xtr, Xte, ytr, yte = S["Xtr"], S["Xte"], S["ytr"], S["yte"]
    cc = CalibratedClassifierCV(pipe(estimator()[0]), method="isotonic", cv=3).fit(Xtr, ytr); pc = cc.predict_proba(Xte)[:, 1]
    w(f"raw      : Brier={brier_score_loss(yte,S['p']):.4f} ECE10={ece(yte,S['p']):.4f} AUC={roc_auc_score(yte,S['p']):.4f}")
    w(f"isotonic : Brier={brier_score_loss(yte,pc):.4f} ECE10={ece(yte,pc):.4f} AUC={roc_auc_score(yte,pc):.4f}")
    w("   -> the paper says 'calibrated probabilities'; if raw ECE >> isotonic ECE, calibration was MEASURED but not PERFORMED in 12_decision_layer.py")
    for nm, (md, hg) in (("PAPER", PAPER), ("API", API)):
        r = band(pc, md, hg); w(f"   isotonic bands {nm}: " + ", ".join(f"{lv} n={int((r==lv).sum())} late={yte[r==lv].mean():.3f}" for lv in ("LOW", "MEDIUM", "HIGH") if (r == lv).any()))
def s_econ():
    p, ptr = S["p"], S["ptr"]
    for nm, (md, hg) in (("PAPER 0.50/0.75", PAPER), ("API 0.30/0.70", API)):
        sh, bh = saving(p, md, hg); si, bi = saving(ptr, md, hg)
        w(f"{nm}: saving rate held-out={sh/bh:.2%} | in-sample(train rows)={si/bi:.2%}   (C_L=100, C_I=10, HIGH x0.60 ASSUMED; MEDIUM no reduction)")
    w(f"paper/script-27 reported saving rate = {PAPER_REPORTED['saving_rate_script27']:.2%} (0.30/0.70, all rows, saved model)")
def s_served():
    if A.synthetic or not os.path.exists(A.model): w(f"BLOCKED: model file not found at {A.model}"); return
    import joblib
    from sklearn.metrics import roc_auc_score
    sm = joblib.load(A.model); X, y, p = S["X"], S["y"], S["p"]
    pa = sm.predict_proba(X)[:, 1]; pte = sm.predict_proba(S["Xte"])[:, 1]
    w(f"served model AUC on the split's test rows={roc_auc_score(S['yte'],pte):.4f} vs train-only refit {roc_auc_score(S['yte'],p):.4f}  gap={roc_auc_score(S['yte'],pte)-roc_auc_score(S['yte'],p):+.4f} (gap>0.005 suggests it saw these rows)")
    for nm, (md, hg) in (("API 0.30/0.70 (script 27 setting)", API), ("PAPER 0.50/0.75", PAPER)):
        s_, b_ = saving(pa, md, hg); w(f"served model on ALL rows, {nm}: saving rate={s_/b_:.2%}")
    w("served-vs-refit probability: mean abs diff on test rows=%.4f" % np.abs(pte - p).mean())
for n, f in (("1 environment", s_env), ("2 data", s_data), ("3 split, model quality, leakage", s_split), ("4 risk bands + HITL vs paper", s_bands),
             ("5 calibration: measure vs perform", s_cal), ("6 economics: in-sample vs held-out, both policies", s_econ), ("7 served model identity", s_served)):
    section(n, f)
open("vv_summary.txt", "w").write("\n".join(OUT) + "\n")
if ERR: open("vv_errors.txt", "w").write("\n".join(ERR))
print("\n".join(OUT)); print("\n=> send me vv_summary.txt" + (" and vv_errors.txt" if ERR else ""))
