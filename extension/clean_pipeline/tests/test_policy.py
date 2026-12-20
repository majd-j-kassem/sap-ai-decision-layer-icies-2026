import numpy as np

from src import policy as P


def test_band_boundaries_use_inclusive_lower_thresholds():
    b = P.assign_band([0.4999, 0.5, 0.7499, 0.75, 1.0, 0.0], 0.50, 0.75)
    assert b.tolist() == [0, 1, 1, 2, 2, 0]
    assert P.escalated(b).tolist() == [False, True, True, True, True, False]


def test_row_weighted_band_rate_differs_from_the_unweighted_mean_of_icies_script_17():
    # ICIES MEDIUM band (verified in extension/REPRODUCTION.md): MONITOR_ORDER 39 rows with 23 late, REVIEW_SHIPPING_PLAN 6269 rows with 4815 late
    sizes, late = np.array([39, 6269]), np.array([23, 4815])
    rates = late / sizes
    y = np.concatenate([np.repeat([1, 0], [late[0], sizes[0] - late[0]]), np.repeat([1, 0], [late[1], sizes[1] - late[1]])])
    band = np.ones(len(y), dtype=int)
    weighted = P.band_late_rate(y, band)["MEDIUM"]
    assert abs(weighted - late.sum() / sizes.sum()) < 1e-12
    assert abs(P.weighted_mean_of_groups(rates, sizes) - weighted) < 1e-12
    unweighted = P.unweighted_mean_of_groups(rates)             # what 17_decision_effectiveness.py:31 computes
    assert abs(unweighted - rates.mean()) < 1e-12
    assert unweighted < weighted - 0.08                          # 0.679 vs 0.767: the paper value is the biased one


def test_weighted_mean_toy():
    assert abs(P.weighted_mean_of_groups([0.0, 1.0], [3, 1]) - 0.25) < 1e-12
    assert abs(P.unweighted_mean_of_groups([0.0, 1.0]) - 0.5) < 1e-12


def test_grid_contains_main_policy_and_all_combinations(cfg):
    pols = P.grid_policies(cfg)
    assert (cfg["policy"]["main"]["low"], cfg["policy"]["main"]["high"]) in pols
    assert len(pols) == len(cfg["policy"]["grid"]["low"]) * len(cfg["policy"]["grid"]["high"])


def test_effect_verdict_uses_materiality_threshold():
    from src.results_md import effect_verdict
    assert effect_verdict(0.6, 0.9, 0.5) == "raises"
    assert effect_verdict(-0.9, -0.6, 0.5) == "lowers"
    assert effect_verdict(-0.03, -0.01, 0.5) == "negligible"      # excludes 0 but is far too small to matter
    assert effect_verdict(0.1, 1.0, 0.5) == "unclear"
