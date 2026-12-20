from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from src import calibration as C, reviewer as RV


def test_prior_shift_leaves_ranking_and_auc_unchanged_and_uses_no_outcome_rows():
    rng = np.random.default_rng(0)
    p = rng.random(2000); y = (rng.random(2000) < p).astype(int)
    cal = C.Calibrator("prior_shift", prior=0.548).fit(p, y, np.arange(2000))
    q = cal.transform(p)
    assert abs(roc_auc_score(y, q) - roc_auc_score(y, p)) < 1e-12
    assert np.array_equal(np.argsort(p, kind="stable"), np.argsort(q, kind="stable"))
    assert len(cal.fit_row_ids) == 0                       # it saw no calibration or test row
    assert abs(C.Calibrator("prior_shift", prior=0.5).fit(p, y, []).transform(p) - p).max() < 1e-9   # pi = 0.5 -> identity


def test_venn_abers_equals_brute_force_definition_and_is_a_probability():
    rng = np.random.default_rng(1)
    pc = np.round(rng.random(200), 2); yc = (rng.random(200) < pc ** 2).astype(int)
    va = C.Calibrator("venn_abers").fit(pc, yc, np.arange(200))
    pt = np.array([0.0, 0.13, 0.5, 0.77, 1.0, 0.505]); out = va.transform(pt)
    def brute(x):
        r = [IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(np.append(pc, x), np.append(yc, l)).predict([x])[0] for l in (0, 1)]
        return r[1] / (1 - r[0] + r[1])
    assert np.allclose(out, [brute(x) for x in pt], atol=1e-12)
    assert out.min() >= 0 and out.max() <= 1


@pytest.mark.parametrize("acc_0,acc_min,k", [(0.95, 0.6, 0.2), (0.9, 0.7, 0.05), (1.0, 1.0, 0.0), (0.95, 0.7, 0.1)])
def test_accuracy_curve_is_monotone_non_increasing_and_bounded(acc_0, acc_min, k):
    load = np.linspace(0, 6, 601)
    a = RV.acc_curve(load, acc_0, acc_min, k)
    assert np.all(np.diff(a) <= 1e-12) and a.max() <= acc_0 + 1e-12 and a.min() >= min(acc_min, acc_0) - 1e-12
    assert np.allclose(a[load <= 1], acc_0)                # no degradation up to capacity


def _toy(rng, n=3000, days=30):
    day_id = np.sort(rng.integers(0, days, n))
    p = rng.random(n); y = (rng.random(n) < p).astype(int)
    return day_id, p, y, days


def test_capacity_aware_rule_never_reviews_more_than_C_per_day_and_takes_the_highest_p():
    rng = np.random.default_rng(2); day_id, p, y, D = _toy(rng)
    band = np.where(p >= 0.75, 2, np.where(p >= 0.5, 1, 0)); esc = band >= 1
    for C in (1, 5, 17):
        for sel in ("fifo", "topC"):
            rev = RV.review_slots(esc, day_id, D, C, sel, p)
            per_day = np.bincount(day_id[rev], minlength=D)
            assert per_day.max() <= C and np.all(per_day == np.minimum(C, np.bincount(day_id[esc], minlength=D)))
            assert not (rev & ~esc).any()
        rev = RV.review_slots(esc, day_id, D, C, "topC", p)
        for d in range(D):
            e = np.flatnonzero(esc & (day_id == d)); r = rev[e]
            if r.any() and (~r).any(): assert p[e][r].min() >= p[e][~r].max()
        rev = RV.review_slots(esc, day_id, D, C, "fifo", p)
        for d in range(D):
            e = np.flatnonzero(esc & (day_id == d)); r = rev[e]
            if r.any() and (~r).any(): assert e[r].max() < e[~r].min()      # first arrivals


def test_perfect_reviewer_with_unlimited_capacity_equals_the_no_reviewer_error_calculation(cfg):
    rng = np.random.default_rng(3); day_id, p, y, D = _toy(rng)
    band = np.where(p >= 0.75, 2, np.where(p >= 0.5, 1, 0)); esc = band >= 1
    rev = RV.review_slots(esc, day_id, D, float("inf"), "fifo", p)
    cnt = RV.counts(band, y, day_id, D, rev, esc); q = np.bincount(day_id[esc], minlength=D).astype(float)
    perfect = {"setting": "perfect", "acc_0": 1.0, "acc_min": 1.0, "k": 0.0}
    sv, caught, unnec, _ = RV.apply_reviewer(cnt, q, float("inf"), perfect, "auto", cfg, cfg["costs"]["medium_residual_factor"])
    CL, CI = cfg["costs"]["late_cost"], cfg["costs"]["intervention_cost"]
    f = {1: cfg["costs"]["medium_residual_factor"], 2: cfg["costs"]["high_residual_factor"]}
    expected = sum(((band == b) & esc & (y == 1)).sum() * (CL * (1 - f[b]) - CI) for b in (1, 2))   # intervene exactly on the late escalated items
    assert abs(sv.sum() - expected) < 1e-9
    assert abs(caught.sum() - (esc & (y == 1)).sum()) < 1e-9 and unnec.sum() == 0


def test_over_capacity_modes_and_accuracy_loss_behave_as_defined(cfg):
    rng = np.random.default_rng(4); day_id, p, y, D = _toy(rng, n=4000, days=20)
    band = np.where(p >= 0.75, 2, np.where(p >= 0.5, 1, 0)); esc = band >= 1
    Cap = 5.0
    rev = RV.review_slots(esc, day_id, D, Cap, "fifo", p); cnt = RV.counts(band, y, day_id, D, rev, esc)
    q = np.bincount(day_id[esc], minlength=D).astype(float)
    st = {"setting": "x", "acc_0": 0.95, "acc_min": 0.6, "k": 0.2}
    sv_a, c_a, u_a, acc = RV.apply_reviewer(cnt, q, Cap, st, "auto", cfg, 0.6)
    sv_u, c_u, u_u, _ = RV.apply_reviewer(cnt, q, Cap, st, "unreviewed", cfg, 0.6)
    assert c_a.sum() >= c_u.sum() and u_a.sum() >= u_u.sum()          # auto-processing intervenes on more items
    assert acc.min() >= 0.6 and acc.max() <= 0.95
    perfect = {"setting": "perfect", "acc_0": 1.0, "acc_min": 1.0, "k": 0.0}
    assert RV.apply_reviewer(cnt, q, Cap, perfect, "unreviewed", cfg, 0.6)[2].sum() == 0     # perfect reviewer: no unnecessary intervention among reviewed


def test_reviewer_settings_grid(cfg):
    s = RV.reviewer_settings(cfg)
    assert s[0]["setting"] == "perfect" and len(s) == 1 + 2 + 2 * 2 * 3
    assert all(0 <= x["acc_min"] <= x["acc_0"] <= 1 for x in s)


def test_run_task2_smoke_writes_all_files(tmp_path, cfg):
    if not (Path(cfg["_dir"]) / cfg["data"]["path"]).resolve().exists(): pytest.skip("dataset not present")
    import run_task2
    out = tmp_path / "results" / "task2"
    run_task2.main(["--smoke", "--out", str(out)])
    for f in ["partA_calibration_methods.csv", "partA_course_study.csv", "partB_reviewer_sims.csv.gz", "partB_ranking.csv", "partB_capacity.csv",
              "partC_capacity_aware_vs_fixed.csv.gz", "run_manifest_task2.json"]:
        assert (out / f).exists(), f
    assert (tmp_path / "results" / "verification_inputs.json").exists()
    a = pd.read_csv(out / "partA_calibration_methods.csv")
    assert set(a.calibration) == {"none", "platt", "isotonic", "prior_shift", "venn_abers"}
    sims = pd.read_csv(out / "partB_reviewer_sims.csv.gz")
    assert (sims.days_over_capacity >= 0).all() and sims.mean_review_accuracy.between(0, 1).all()


def test_no_review_baseline_equals_auto_mode_with_zero_slots(cfg):
    rng = np.random.default_rng(5); day_id, p, y, D = _toy(rng, n=2500, days=15)
    band = np.where(p >= 0.75, 2, np.where(p >= 0.5, 1, 0)); esc = band >= 1
    cnt = RV.counts(band, y, day_id, D, np.zeros(len(y), bool), esc); q = np.bincount(day_id[esc], minlength=D).astype(float)
    st = {"setting": "x", "acc_0": 0.9, "acc_min": 0.6, "k": 0.1}
    sv, cg, un, _ = RV.apply_reviewer(cnt, q, 1.0, st, "auto", cfg, 0.6)
    nsv, ncg, nun = RV.no_review_daily(band, y, day_id, D, cfg, 0.6)
    assert np.allclose(sv, nsv) and np.allclose(cg, ncg) and np.allclose(un, nun)
