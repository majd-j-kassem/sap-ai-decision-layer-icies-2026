import numpy as np
from sklearn.model_selection import train_test_split

from src import splits as SP


def test_order_split_has_no_shared_order_ids(toy_orders):
    parts = SP.order_split(toy_orders["Order Id"].to_numpy(), 42, {"train": 0.7, "cal": 0.1, "test": 0.2})
    ids = {k: set(toy_orders["Order Id"].to_numpy()[v]) for k, v in parts.items()}
    assert not (ids["train"] & ids["cal"]) and not (ids["train"] & ids["test"]) and not (ids["cal"] & ids["test"])
    assert sum(len(v) for v in parts.values()) == len(toy_orders)
    assert all(len(v) > 0 for v in parts.values())


def test_temporal_split_dates_are_ordered_and_orders_are_not_split(toy_orders):
    parts = SP.temporal_split(toy_orders["Order Id"].to_numpy(), toy_orders["_order_ts"].to_numpy(), {"train": 0.7, "cal": 0.1, "test": 0.2})
    t = toy_orders["_order_ts"].to_numpy()
    assert t[parts["train"]].max() <= t[parts["cal"]].min()
    assert t[parts["cal"]].max() <= t[parts["test"]].min()
    ids = {k: set(toy_orders["Order Id"].to_numpy()[v]) for k, v in parts.items()}
    assert not (ids["train"] & ids["cal"]) and not (ids["train"] & ids["test"]) and not (ids["cal"] & ids["test"])
    assert abs(len(parts["train"]) / len(toy_orders) - 0.7) < 0.05


def test_item_split_test_rows_equal_the_icies_call(toy_orders):
    y = toy_orders["Late_delivery_risk"].to_numpy()
    parts = SP.item_split(y, 42, 0.20, 0.10)
    _, icies_test = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=42)
    assert np.array_equal(np.sort(icies_test), parts["test"])
    assert len(set(parts["train"]) & set(parts["cal"])) == 0 and len(set(parts["train"]) & set(parts["test"])) == 0
    assert len(set(parts["cal"]) & set(parts["test"])) == 0


def test_every_split_is_deterministic(toy_orders):
    a = SP.order_split(toy_orders["Order Id"].to_numpy(), 42, {"train": 0.7, "cal": 0.1, "test": 0.2})
    b = SP.order_split(toy_orders["Order Id"].to_numpy(), 42, {"train": 0.7, "cal": 0.1, "test": 0.2})
    assert all(np.array_equal(a[k], b[k]) for k in a)
