import numpy as np
import pytest

from src import vor as V

SYM = {"costs": {"late_cost": 100.0, "intervention_cost": 10.0, "high_residual_factor": 0.8, "medium_residual_factor": 0.8}}   # G_b = CI for both bands


def _toy(seed=0, n=1200, days=12):
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(0, days, n)); p = rng.uniform(0.5, 0.97, n); y = (rng.random(n) < p).astype(int)
    band = np.where(p >= 0.75, 2, 1); ts = day * 86400 + rng.integers(0, 86400, n)
    return dict(day=day, p=p, y=y, band=band, ts=ts, ids=rng.permutation(n), D=days)


def _sel(t, strategy, C, a, cfg=SYM, mode="auto", medium="band", perm=None):
    esc = np.ones(len(t["p"]), bool); q = np.bincount(t["day"], minlength=t["D"]).astype(float)
    st = {"acc_0": a, "acc_min": a, "k": 0.0}
    return V.select_reviews(strategy, esc, t["band"], t["p"], t["ts"], t["ids"], t["day"], q, C, st, "backlog", mode, medium, cfg, cfg["costs"]["medium_residual_factor"])


def test_value_of_review_constant_accuracy_above_every_confidence_reviews_min_C_and_all_escalated():
    t = _toy()
    for C in (3, 40, 10_000):
        s = _sel(t, "vor", C, a=0.999)
        per = np.bincount(t["day"][s], minlength=t["D"]); q = np.bincount(t["day"], minlength=t["D"])
        assert (per == np.minimum(C, q)).all()


def test_value_of_review_accuracy_below_every_confidence_reviews_nothing():
    t = _toy()
    assert not _sel(t, "vor", 50, a=0.499).any()


def test_value_of_review_never_more_than_C_reviews_per_day_for_every_strategy():
    t = _toy(seed=3)
    for strat in ("fifo", "topC_confident", "topC_uncertain", "vor", "vor_perfect_plan"):
        for a in (0.6, 0.9):
            s = _sel(t, strat, 7, a)
            assert np.bincount(t["day"][s], minlength=t["D"]).max() <= 7


@pytest.mark.parametrize("strat", ["fifo", "topC_confident", "topC_uncertain", "vor"])
def test_value_of_review_selection_is_invariant_to_row_order_within_a_day(strat):
    t = _toy(seed=4); t["p"] = np.round(t["p"], 1)                       # many ties on purpose
    t["band"] = np.where(t["p"] >= 0.75, 2, 1)
    s1 = _sel(t, strat, 5, 0.8); ids1 = set(t["ids"][s1])
    rng = np.random.default_rng(9); perm = np.arange(len(t["p"]))
    for d in range(t["D"]):                                                 # shuffle rows inside each day
        i = np.flatnonzero(t["day"] == d); perm[i] = rng.permutation(i)
    t2 = {k: (v[perm] if isinstance(v, np.ndarray) else v) for k, v in t.items()}
    s2 = _sel(t2, strat, 5, 0.8)
    assert set(t2["ids"][s2]) == ids1


def test_value_of_review_formula_matches_brute_force_expected_cost():
    CI, CL, f = 10.0, 100.0, 0.6; G = CL * (1 - f) - CI
    cfg = {"costs": {"late_cost": CL, "intervention_cost": CI, "high_residual_factor": f, "medium_residual_factor": 1.0}}
    ci, g1, g2 = V.gains(cfg, 1.0); assert (ci, g1, g2) == (CI, -CI, G)
    for p in (0.55, 0.8, 0.95):
        for a in (0.6, 0.9):
            with_rev = p * (a * G) + (1 - p) * (-(1 - a) * CI)               # late: intervene w.p. a; on-time: intervene w.p. 1-a
            without = p * G + (1 - p) * (-CI)
            v = V.value_of_review(np.array([p]), np.array([2]), a, ci, g1, g2, np.array([1.0]))[0]
            assert v == pytest.approx(with_rev - without)
    # symmetric costs: V = CI * (a - p)
    ci, g1, g2 = V.gains(SYM, 0.8)
    assert V.value_of_review(np.array([0.7]), np.array([1]), 0.85, ci, g1, g2, np.array([1.0]))[0] == pytest.approx(10 * (0.85 - 0.7))


def test_value_of_review_planned_load_never_degrades_accuracy_and_backlog_does():
    q = np.array([5.0, 20.0, 40.0]); st = {"acc_0": 0.95, "acc_min": 0.7, "k": 0.1}
    assert np.allclose(V.day_accuracy(q, 10, st, "planned"), 0.95)
    b = V.day_accuracy(q, 10, st, "backlog")
    assert b[0] == 0.95 and b[1] < 0.95 and b[2] < b[1]


def test_value_of_review_perfect_planning_reviews_the_most_likely_on_time_orders_first():
    t = _toy(seed=5)
    s = _sel(t, "vor_perfect_plan", 4, a=0.8, cfg=SYM)
    for d in range(t["D"]):
        i = np.flatnonzero(t["day"] == d)
        if len(i) > 4: assert t["p"][s & (t["day"] == d)].max() <= np.sort(t["p"][i])[3] + 1e-12   # lowest-p orders (V = CI*(1-p)) chosen


def test_value_of_review_smoke_run_writes_all_files(tmp_path):
    import run_task3
    run_task3.main(["--smoke", "--out", str(tmp_path / "t3"), "--n-jobs", "1"])
    for f in ("partT3_results.csv.gz", "partT3_capacity.csv", "run_manifest_task3.json"):
        assert (tmp_path / "t3" / f).exists(), f
