"""Verification of paper numbers and the five V&V issues (read-only on the original repo).

Usage (from any directory):
    python3 -I verify_issues.py <REPO> <RUN_DIR> <OUT_JSON>
REPO    original repo root (data/, models/, scripts_and_models/ are only READ)
RUN_DIR directory holding the re-run outputs (results/, models/ produced by the unchanged pipeline)
Imports the ORIGINAL helper functions (12_decision_layer.py, 18_calibration_analysis.py) so the same
code path (preprocessing, LightGBM params, thresholds, ECE definition) is used. Seed 42, stratified 80/20.
"""
import importlib.util
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

REPO, RUN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.chdir(REPO)  # scripts use cwd-relative data path; nothing is written here


def load(name):
    spec = importlib.util.spec_from_file_location(name, f"{REPO}/scripts_and_models/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m12 = load("12_decision_layer")
m18 = load("18_calibration_analysis")
m09 = load("09_xgboost_lightgbm")
ece = m18.expected_calibration_error

R = {}
raw = pd.read_csv("data/DataCoSupplyChainDataset.csv", encoding="ISO-8859-1")
X, y = m12.load_data()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
# script 09/18 use the same split call (random_state=42, stratify=y, test_size=0.2) -> same rows
Xtr9, Xte9, _, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
R["split_identical_12_vs_09_18"] = bool(Xte.index.equals(Xte9.index))

# ---- B3 target share
R["rows"] = int(len(raw))
R["late_rate_full"] = float(y.mean())
R["late_count_full"] = int(y.sum())
R["late_rate_test"] = float(yte.mean())
R["late_rate_train"] = float(ytr.mean())
R["n_train"], R["n_test"] = int(len(ytr)), int(len(yte))

# ---- the model of script 12 (class_weight=balanced), unchanged
pipe12 = Pipeline([("preprocessor", m12.build_preprocessor()), ("model", m12.build_model())])
pipe12.fit(Xtr, ytr)
p12 = pipe12.predict_proba(Xte)[:, 1]
yt = yte.to_numpy()
R["m12_params"] = {k: str(v) for k, v in pipe12.named_steps["model"].get_params().items()
                   if k in ("n_estimators", "class_weight", "min_child_samples", "num_leaves", "max_depth", "learning_rate")}
R["m12_auc"] = float(roc_auc_score(yt, p12))
R["m12_mean_p_test"] = float(p12.mean())
R["m12_obs_late_test"] = float(yt.mean())
R["m12_brier"] = float(brier_score_loss(yt, p12))
R["m12_ece10"] = float(ece(yt, p12))

# ---- model of script 18 (no class_weight, 300 trees), unchanged
pipe18 = Pipeline([("preprocessor", m18.build_preprocessor()), ("model", m18.build_lightgbm())])
pipe18.fit(Xtr, ytr)
p18 = pipe18.predict_proba(Xte)[:, 1]
R["m18_params"] = {k: str(v) for k, v in pipe18.named_steps["model"].get_params().items()
                   if k in ("n_estimators", "class_weight", "min_child_samples", "num_leaves", "max_depth", "learning_rate")}
R["m18_auc"] = float(roc_auc_score(yt, p18))
R["m18_mean_p_test"] = float(p18.mean())
R["m18_brier"] = float(brier_score_loss(yt, p18))
R["m18_ece10"] = float(ece(yt, p18))
R["m18_obs_late_test"] = float(yt.mean())


def band(p, hi, mid):
    return np.where(p >= hi, "HIGH", np.where(p >= mid, "MEDIUM", "LOW"))


def band_stats(p, yv, hi, mid):
    b = band(p, hi, mid)
    out = {}
    for lv in ("LOW", "MEDIUM", "HIGH"):
        mk = b == lv
        out[lv] = {"n": int(mk.sum()), "share": float(mk.mean()),
                   "late_rate": float(yv[mk].mean()) if mk.any() else None}
    out["non_low_rate"] = float((b != "LOW").mean())
    out["non_low_n"] = int((b != "LOW").sum())
    return out


# ---- B4 / C6 / C8: bands on the script-12 model, test split
R["paper_policy_m12"] = band_stats(p12, yt, 0.75, 0.50)
R["api_policy_m12"] = band_stats(p12, yt, 0.70, 0.30)
R["policy_disagreement_m12"] = float((band(p12, 0.75, 0.50) != band(p12, 0.70, 0.30)).mean())
R["paper_policy_m18"] = band_stats(p18, yt, 0.75, 0.50)
R["api_policy_m18"] = band_stats(p18, yt, 0.70, 0.30)
R["policy_disagreement_m18"] = float((band(p18, 0.75, 0.50) != band(p18, 0.70, 0.30)).mean())
# decision_layer_results.csv produced by the unchanged script 12 / 14 in the re-run
dl = pd.read_csv(f"{RUN}/results/decision_layer_results.csv")
R["rerun_decision_layer_bands"] = {lv: {"n": int((dl.risk_level == lv).sum()),
                                        "late_rate": float(dl.loc[dl.risk_level == lv, "actual_late_delivery"].mean())}
                                   for lv in ("LOW", "MEDIUM", "HIGH")}
R["rerun_decision_layer_matches_in_script_bands"] = bool(
    (dl.risk_level.to_numpy() == band(dl.predicted_probability.to_numpy(), 0.75, 0.50)).all())
hl = pd.read_csv(f"{RUN}/results/human_in_the_loop_results.csv")
R["rerun_hitl_review_required"] = int(hl.human_review_required.sum())
R["rerun_hitl_rate"] = float(hl.human_review_required.mean())
R["rerun_hitl_status_counts"] = hl.decision_status.value_counts().to_dict()

# ---- C5: raw vs isotonic (calibration performed? not in 12). cross-fitted isotonic on TRAIN only
iso = CalibratedClassifierCV(Pipeline([("preprocessor", m12.build_preprocessor()), ("model", m12.build_model())]),
                             method="isotonic", cv=5)
iso.fit(Xtr, ytr)
pi = iso.predict_proba(Xte)[:, 1]
R["m12_iso"] = {"brier": float(brier_score_loss(yt, pi)), "ece10": float(ece(yt, pi)),
                "auc": float(roc_auc_score(yt, pi)), "mean_p": float(pi.mean())}
R["m12_iso_paper_policy"] = band_stats(pi, yt, 0.75, 0.50)
src12 = open(f"{REPO}/scripts_and_models/12_decision_layer.py").read()
R["script12_mentions_calibration"] = any(k in src12 for k in ("Calibrated", "isotonic", "Isotonic", "sigmoid", "calibration"))
iso18 = CalibratedClassifierCV(Pipeline([("preprocessor", m18.build_preprocessor()), ("model", m18.build_lightgbm())]),
                               method="isotonic", cv=5)
iso18.fit(Xtr, ytr)
pi18 = iso18.predict_proba(Xte)[:, 1]
R["m18_iso"] = {"brier": float(brier_score_loss(yt, pi18)), "ece10": float(ece(yt, pi18))}

# ---- C7: served model identity and economics
served = joblib.load(f"{REPO}/models/lightgbm_model.joblib")  # the committed served model (read only)
lgb_s = served.named_steps["model"]
R["served_params"] = {k: str(v) for k, v in lgb_s.get_params().items()
                      if k in ("n_estimators", "class_weight", "min_child_samples", "num_leaves", "max_depth", "learning_rate")}
ps = served.predict_proba(Xte)[:, 1]
R["served_auc_on_test_split"] = float(roc_auc_score(yt, ps))
R["served_mean_p_test"] = float(ps.mean())
# train-only refit with the SAME params as the served model (script 09 build_lightgbm)
refit = Pipeline([("preprocessor", m09.build_preprocessor()), ("model", m09.build_lightgbm())])
refit.fit(Xtr, ytr)
pr = refit.predict_proba(Xte)[:, 1]
R["refit09_train_only_auc_on_test"] = float(roc_auc_score(yt, pr))
R["served_minus_refit09_auc"] = R["served_auc_on_test_split"] - R["refit09_train_only_auc_on_test"]
R["served_vs_refit09_mean_abs_prob_diff"] = float(np.abs(ps - pr).mean())
# re-run model (script 09 re-run) vs committed served model
rr = f"{RUN}/models/lightgbm_model.joblib"
if os.path.exists(rr):
    ps2 = joblib.load(rr).predict_proba(Xte)[:, 1]
    R["rerun_served_auc_on_test"] = float(roc_auc_score(yt, ps2))
    allp_new = joblib.load(rr).predict_proba(X)[:, 1]
    allp_old = served.predict_proba(X)[:, 1]
    R["rerun_vs_committed_served_max_abs_prob_diff_all_rows"] = float(np.abs(allp_new - allp_old).max())


def econ(p, hi, mid, late=100.0, inter=10.0, eff=0.60):
    b = band(p, hi, mid)
    base = p * late
    dec = np.where(b == "LOW", base, np.where(b == "MEDIUM", base + inter, p * eff * late + inter))
    return {"baseline": float(base.sum()), "decision": float(dec.sum()), "saving": float((base - dec).sum()),
            "saving_rate": float((base - dec).sum() / base.sum())}


pall = served.predict_proba(X)[:, 1]
R["econ_served_allrows_api_policy"] = econ(pall, 0.70, 0.30)       # = script 27 setting (paper 3.40 %)
R["econ_served_allrows_paper_policy"] = econ(pall, 0.75, 0.50)
R["econ_served_testrows_api_policy"] = econ(ps, 0.70, 0.30)
R["econ_served_testrows_paper_policy"] = econ(ps, 0.75, 0.50)
R["econ_refit09_testrows_api_policy"] = econ(pr, 0.70, 0.30)
R["econ_refit09_testrows_paper_policy"] = econ(pr, 0.75, 0.50)
R["econ_m12_testrows_api_policy"] = econ(p12, 0.70, 0.30)
R["econ_m12_testrows_paper_policy"] = econ(p12, 0.75, 0.50)
R["served_allrows_bands_api"] = band_stats(pall, y.to_numpy(), 0.70, 0.30)
R["served_allrows_bands_paper"] = band_stats(pall, y.to_numpy(), 0.75, 0.50)
R["served_allrows_mean_p"] = float(pall.mean())
R["served_allrows_late_rate"] = float(y.mean())
R["served_testrows_bands_paper"] = band_stats(ps, yt, 0.75, 0.50)
R["served_testrows_bands_api"] = band_stats(ps, yt, 0.70, 0.30)
R["served_testrows_ece10"] = float(ece(yt, ps))

# ---- C9: feature tuples (5 model features)
F = m12.FEATURES
d = X.copy()
d["y"] = y.values
g = d.groupby(F, dropna=False)["y"].agg(["size", "mean"])
R["distinct_tuples"] = int(len(g))
conf = g[(g["mean"] > 0) & (g["mean"] < 1)]
R["tuples_with_conflicting_labels"] = int(len(conf))
R["rows_in_conflicting_tuples"] = int(conf["size"].sum())
R["share_rows_in_conflicting_tuples"] = float(conf["size"].sum() / len(d))
tr_keys = set(map(tuple, Xtr[F].astype(object).itertuples(index=False, name=None)))
te_keys = list(map(tuple, Xte[F].astype(object).itertuples(index=False, name=None)))
R["share_test_rows_tuple_in_train"] = float(np.mean([k in tr_keys for k in te_keys]))
R["distinct_tuples_test"] = int(len(set(te_keys)))
# ceiling: best achievable accuracy / AUC by an oracle that knows each tuple's empirical rate (in-sample, optimistic)
rate = d.groupby(F, dropna=False)["y"].transform("mean")
R["oracle_tuple_rate_auc_all_rows_in_sample"] = float(roc_auc_score(d["y"], rate))
R["oracle_tuple_majority_accuracy_all_rows"] = float((np.where(rate >= 0.5, 1, 0) == d["y"]).mean())

with open(OUT, "w") as f:
    json.dump(R, f, indent=2, default=str)
print(json.dumps(R, indent=2, default=str))
