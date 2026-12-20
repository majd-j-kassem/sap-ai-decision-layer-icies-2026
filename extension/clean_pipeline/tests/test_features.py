from pathlib import Path

import pytest

from src import data as D


def test_no_outcome_identifier_or_pii_column_is_a_feature(cfg):
    t = D.availability_table(cfg)
    feats = t[t.in_feature_set_B]
    assert set(feats.role) == {"feature"} and set(feats.known_at_order_time) == {"yes"}
    assert not (set(t[t.role.isin(["outcome", "target"])].column) & set(feats.column))
    num, cat = D.feature_lists(cfg, "A")
    a = set(num + cat)
    assert a <= set(feats.column) and "Delivery Status" not in a


def test_late_label_leaks_are_excluded(cfg):
    t = D.availability_table(cfg).set_index("column")
    for c in ("Days for shipping (real)", "Delivery Status", "shipping date (DateOrders)", "Order Status", "Late_delivery_risk"):
        assert t.loc[c, "known_at_order_time"] == "no" and not t.loc[c, "in_feature_set_B"]


def test_every_dataset_column_has_a_decision(cfg):
    p = (Path(cfg["_dir"]) / cfg["data"]["path"]).resolve()
    if not p.exists(): pytest.skip("dataset not present")
    import pandas as pd
    D.availability_table(cfg, pd.read_csv(p, encoding=cfg["data"]["encoding"], nrows=5).columns)
