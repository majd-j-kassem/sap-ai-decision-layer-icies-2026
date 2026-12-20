"""Task 8: optional per-review cost (costs.review_cost, default 0)."""
import copy
import numpy as np
from src import vor as V

CFG = {"costs": {"late_cost": 100.0, "intervention_cost": 10.0, "high_residual_factor": 0.6, "medium_residual_factor": 1.0}}
SETTING = {"acc_0": 0.95, "acc_min": 0.7, "k": 0.0, "setting": "t"}


def toy():
    p = np.array([0.55, 0.6, 0.8, 0.9, 0.95, 0.7]); band = np.array([1, 1, 2, 2, 2, 1]); n = len(p)
    return dict(esc=np.ones(n, bool), band=band, p=p, ts=np.arange(n, dtype=float), ids=np.arange(n), day=np.zeros(n, int), q=np.array([float(n)]), C=n, y=np.array([1, 0, 1, 1, 0, 1]))


def select(cfg, **t):
    return V.select_reviews("vor", t["esc"], t["band"], t["p"], t["ts"], t["ids"], t["day"], t["q"], t["C"], SETTING, "backlog", "auto", "band", cfg, cfg["costs"]["medium_residual_factor"])


def test_default_is_no_review_cost_and_unchanged():
    t = toy(); a = select(CFG, **t); c2 = copy.deepcopy(CFG); c2["costs"]["review_cost"] = 0.0
    assert (a == select(c2, **t)).all() and a.any()


def test_rule_reviews_only_orders_whose_value_exceeds_the_review_cost():
    t = toy(); c = copy.deepcopy(CFG); sel0 = select(c, **t); c["costs"]["review_cost"] = 3.0; sel3 = select(c, **t); c["costs"]["review_cost"] = 1e6; sel_big = select(c, **t)
    assert sel3.sum() <= sel0.sum() and (sel3 <= sel0).all() and sel_big.sum() == 0


def test_evaluate_charges_every_reviewed_order():
    t = toy(); sel = select(CFG, **t); args = (sel, t["esc"], t["band"], t["y"], t["day"], 1, t["q"], t["C"], SETTING, "backlog", "auto", "band", None, 1.0)
    base = V.evaluate(*args[:12], CFG, 1.0)[0]; c = copy.deepcopy(CFG); c["costs"]["review_cost"] = 4.0; paid = V.evaluate(*args[:12], c, 1.0)[0]
    assert np.isclose(base[0] - paid[0], 4.0 * sel.sum())


# ---- Task 10: robust value-of-review rule
def _sel(strategy, delta, rc=0.0):
    t = toy(); c = copy.deepcopy(CFG); c["costs"]["review_cost"] = rc; c["robust"] = {"delta": delta}
    return V.select_reviews(strategy, t["esc"], t["band"], t["p"], t["ts"], t["ids"], t["day"], t["q"], t["C"], SETTING, "backlog", "auto", "band", c, 1.0)


def test_robust_rule_with_zero_width_interval_equals_nominal():
    for rc in (0.0, 2.0):
        assert (_sel("vor_robust", 0.0, rc) == _sel("vor", 0.0, rc)).all()


def test_robust_rule_reviews_a_subset_of_the_nominal_rule():
    nom = _sel("vor", 0.05)
    for d in (0.02, 0.05, 0.10, 0.2):
        assert (_sel("vor_robust", d) <= nom).all()
    assert _sel("vor_robust", 0.2).sum() <= _sel("vor_robust", 0.05).sum() <= nom.sum()


def test_accuracy_shift_only_lowers_the_value_of_reviews():
    t = toy(); sel = _sel("vor", 0.0); a = (sel, t["esc"], t["band"], t["y"], t["day"], 1, t["q"], t["C"], SETTING, "backlog", "auto", "band", CFG, 1.0)
    assert V.evaluate(*a)[0][0] >= V.evaluate(*a, acc_shift=0.1)[0][0]
