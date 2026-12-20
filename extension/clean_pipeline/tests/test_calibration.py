import numpy as np

from src import calibration as C


def test_ece_matches_hand_computed_example():
    # bins of width 0.1: p=.05 (bin 0, y=0) err .05 ; p=.15 (bin 1, y=1) err .85 ; p=.95 (bin 9, y=1) err .05 ; p=.85 (bin 8, y=0) err .85
    y = np.array([0, 1, 1, 0]); p = np.array([0.05, 0.15, 0.95, 0.85])
    assert abs(C.ece(y, p, 10) - (0.05 + 0.85 + 0.05 + 0.85) / 4) < 1e-12


def test_ece_two_rows_in_one_bin_and_p_equal_one():
    # bin 9 holds p=1.0 (inclusive upper edge) and p=0.9: mean p = .95, observed rate = .5 -> |.95-.5| * 2/2 ... plus nothing else
    y = np.array([1, 0]); p = np.array([1.0, 0.9])
    assert abs(C.ece(y, p, 10) - abs(0.95 - 0.5)) < 1e-12


def test_weighted_ece_equals_replicated_rows():
    rng = np.random.default_rng(1)
    p = rng.random(50); y = (rng.random(50) < p).astype(int); w = rng.integers(0, 4, 50)
    assert abs(C.ece(y, p, 10, w=w) - C.ece(np.repeat(y, w), np.repeat(p, w), 10)) < 1e-12


def test_local_gap_hand_example():
    y = np.array([1, 0, 1, 1]); p = np.array([0.48, 0.52, 0.90, 0.30])   # window .05 around .5 -> rows 0,1
    gap, n = C.local_gap(y, p, 0.5, 0.05)
    assert n == 2 and abs(gap - abs(0.5 - 0.5)) < 1e-12


def test_calibrators_are_fitted_on_the_given_rows_only_and_ignore_everything_else():
    rng = np.random.default_rng(0)
    p_cal = rng.random(400); y_cal = (rng.random(400) < p_cal ** 2).astype(int)
    ids = np.arange(400)
    test_ids = np.arange(1000, 1200)
    for method in ("none", "platt", "isotonic"):
        c1 = C.Calibrator(method).fit(p_cal, y_cal, ids)
        assert set(c1.fit_row_ids) == set(ids) and not (set(c1.fit_row_ids) & set(test_ids))
        # the mapping depends only on the calibration arrays: refitting gives an identical mapping on any test scores
        c2 = C.Calibrator(method).fit(p_cal.copy(), y_cal.copy(), ids)
        grid = rng.random(100)
        assert np.allclose(c1.transform(grid), c2.transform(grid))


def test_calibrator_outputs_are_probabilities_and_monotone():
    rng = np.random.default_rng(3)
    p = rng.random(500); y = (rng.random(500) < p ** 2).astype(int)
    grid = np.linspace(0, 1, 101)
    for method in ("platt", "isotonic"):
        out = C.Calibrator(method).fit(p, y, np.arange(500)).transform(grid)
        assert out.min() >= 0 and out.max() <= 1 and np.all(np.diff(out) >= -1e-12)


def test_isotonic_reduces_ece_on_a_miscalibrated_model():
    rng = np.random.default_rng(5)
    true_p = rng.random(20000); y = (rng.random(20000) < true_p).astype(int); score = true_p ** 3     # over-confident low scores
    cal = C.Calibrator("isotonic").fit(score[:10000], y[:10000], np.arange(10000))
    assert C.ece(y[10000:], cal.transform(score[10000:])) < C.ece(y[10000:], score[10000:]) / 5
