import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src import costs as K, metrics as MT


def test_weighted_auc_ap_match_sklearn_including_ties():
    rng = np.random.default_rng(0)
    s = np.round(rng.random(300), 1); y = (rng.random(300) < s).astype(int)      # many ties
    auc, ap = MT.weighted_auc_ap(s, y, np.ones((1, 300)))
    assert abs(auc[0] - roc_auc_score(y, s)) < 1e-12 and abs(ap[0] - average_precision_score(y, s)) < 1e-12


def test_integer_weights_equal_replicated_rows():
    rng = np.random.default_rng(1)
    s = rng.random(100); y = (rng.random(100) < s).astype(int); w = rng.integers(0, 4, 100).astype(float)
    auc, ap = MT.weighted_auc_ap(s, y, w[None, :])
    assert abs(auc[0] - roc_auc_score(np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int)))) < 1e-12
    assert abs(ap[0] - average_precision_score(np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int)))) < 1e-12


def test_bootstrap_resamples_whole_orders():
    orders = np.repeat(np.arange(50), 3)
    b = MT.Bootstrap(orders, 20, 42)
    assert np.all(b.W[0] == 1)
    for w in b.W[1:]:
        assert np.all(w.reshape(50, 3).std(axis=1) == 0)            # every item of an order has the same weight
        assert w.sum() == len(orders)                               # 50 orders drawn, 3 items each


def test_cost_model_on_hand_computed_rows(cfg):
    p = np.array([0.2, 0.6, 0.9]); y = np.array([0, 1, 1]); band = np.array([0, 1, 2])
    exp, real = K.per_row_savings(p, y, band, cfg)
    # LOW: 0 ; MEDIUM: no residual reduction, pays C_I=10 -> -10 ; HIGH: 0.9*100*(1-0.6) - 10 = 26
    assert np.allclose(exp, [0, -10, 26]) and np.allclose(real, [0, -10, 100 * 0.4 - 10])
