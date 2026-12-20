import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def cfg():
    from src import data
    return data.load_config(ROOT / "config.yaml")


@pytest.fixture()
def toy_orders():
    """300 orders of 1-4 items each, dates spread over 3 years, label constant within an order."""
    rng = np.random.default_rng(0)
    n_items = rng.integers(1, 5, 300)
    oid = np.repeat(np.arange(1000, 1300), n_items)
    ts_order = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365 * 24 * 60, 300), unit="m")
    late = rng.integers(0, 2, 300)
    return pd.DataFrame({"Order Id": oid, "_order_ts": np.repeat(ts_order, n_items), "Late_delivery_risk": np.repeat(late, n_items)})
