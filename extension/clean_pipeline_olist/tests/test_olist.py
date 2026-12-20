import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "clean_pipeline"))
import olist_data as O  # noqa: E402
from src import data as D  # noqa: E402

REAL = (HERE.parent / "data" / "olist" / "olist_orders_dataset.csv").exists()


def toy(tmp):
    w = lambda n, rows, cols: pd.DataFrame(rows, columns=cols).to_csv(tmp / n, index=False)
    w("olist_orders_dataset.csv", [
        ["o1", "c1", "delivered", "2017-01-01 10:00:00", "2017-01-01 11:00:00", "2017-01-02 10:00:00", "2017-01-10 15:00:00", "2017-01-10 00:00:00"],   # same DATE as the estimate: not late
        ["o2", "c2", "delivered", "2017-01-02 09:00:00", "2017-01-02 10:00:00", "2017-01-03 10:00:00", "2017-01-11 08:00:00", "2017-01-10 00:00:00"],   # a day after: late
        ["o3", "c3", "canceled", "2017-01-03 09:00:00", None, None, None, "2017-01-12 00:00:00"],
        ["o4", "c4", "delivered", "2017-01-04 09:00:00", "2017-01-04 10:00:00", "2017-01-05 10:00:00", None, "2017-01-12 00:00:00"]],
      ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"])
    w("olist_customers_dataset.csv", [[f"c{i}", f"u{i}", 1000, "x", "SP" if i < 2 else "RJ"] for i in range(1, 5)], ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"])
    w("olist_order_items_dataset.csv", [["o1", 1, "p1", "s1", "2017-01-05", 10.0, 2.0], ["o1", 2, "p2", "s2", "2017-01-05", 30.0, 3.0], ["o2", 1, "p1", "s1", "2017-01-05", 10.0, 2.0],
                                       ["o3", 1, "p1", "s1", "2017-01-05", 10.0, 2.0], ["o4", 1, "p1", "s1", "2017-01-05", 10.0, 2.0]],
      ["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"])
    w("olist_products_dataset.csv", [["p1", "cat_a", 1, 1, 1, 100, 10, 10, 10], ["p2", "cat_b", 1, 1, 1, 200, 20, 10, 5]],
      ["product_id", "product_category_name", "product_name_lenght", "product_description_lenght", "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"])
    w("product_category_name_translation.csv", [["cat_a", "a_en"], ["cat_b", "b_en"]], ["product_category_name", "product_category_name_english"])
    w("olist_sellers_dataset.csv", [["s1", 1, "x", "SP"], ["s2", 2, "y", "MG"]], ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"])
    w("olist_order_payments_dataset.csv", [["o1", 1, "credit_card", 3, 45.0], ["o2", 1, "boleto", 1, 12.0], ["o3", 1, "boleto", 1, 12.0], ["o4", 1, "boleto", 1, 12.0]],
      ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"])
    w("olist_order_reviews_dataset.csv", [["r1", "o1", 5, "", "", "2017-01-12", "2017-01-13"]], ["review_id", "order_id", "review_score", "t", "m", "c", "a"])


def test_label_filter_and_features(tmp_path):
    toy(tmp_path); df = O.build(tmp_path)
    assert list(df.order_id) == ["o1", "o2"]                                    # canceled and missing-delivery orders are dropped
    assert df.set_index("order_id").late.to_dict() == {"o1": 0, "o2": 1}         # late = delivery DATE after estimate DATE
    r = df.set_index("order_id").loc["o1"]
    assert r.n_items == 2 and r.n_sellers == 2 and r.total_price == 40 and r.total_freight == 5 and r.main_category == "b_en" and r.seller_state == "MG"
    assert r.same_state == "no" and r.total_weight == 300 and r.total_volume == 1000 + 1000 and r.n_installments == 3 and r.payment_type == "credit_card"
    assert abs(r.promised_days - (9 * 24 - 10) / 24) < 1e-9


def test_cost_thresholds():
    cfg = D.load_config(str(HERE / "config.yaml"))
    lo, hi = O.cost_thresholds(cfg)
    assert (lo, hi) == (0.125, 0.25) == (cfg["policy"]["main"]["low"], cfg["policy"]["main"]["high"])


def test_availability_audit_is_complete_and_excludes_outcomes():
    cfg = D.load_config(str(HERE / "config.yaml"))
    t = D.availability_table(cfg)
    for fs in ("A", "B"):
        n, c = D.feature_lists(cfg, fs); feats = set(n + c)
        bad = set(t[(t.role != "feature") | (t.known_at_order_time == "no")].column)
        assert not (feats & bad)
        assert not feats & {"order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_status", "review_score", "late", "order_estimated_delivery_date"}


@pytest.mark.skipif(not REAL, reason="Olist data not present")
def test_real_data_properties():
    cfg = D.load_config(str(HERE / "config.yaml")); O.install(cfg)
    df = D.load_raw(cfg)
    assert df.order_id.is_unique and 0.03 < df.late.mean() < 0.12
    assert df._order_ts.is_monotonic_increasing
    D.availability_table(cfg, df.columns)                                       # raises if a column has no availability decision
    from src import splits as SP
    p = SP.make_splits(df, cfg, "temporal"); ts = df._order_ts.to_numpy()
    assert ts[p["train"]].max() <= ts[p["cal"]].min() and ts[p["cal"]].max() <= ts[p["test"]].min()
    assert len(set(p["train"]) & set(p["test"])) == 0
    assert abs(len(p["train"]) / len(df) - 0.70) < 0.01 and abs(len(p["test"]) / len(df) - 0.20) < 0.01


@pytest.mark.skipif(not REAL, reason="Olist data not present")
def test_smoke_part_a_writes_files(tmp_path):
    import run_olist as R
    R.main(["--smoke", "--steps", "partA", "--out", str(tmp_path)])
    for f in ("feature_availability.csv", "split_summary.csv", "derived_thresholds.json", "task2/partA_calibration_methods.csv", "config.generated.yaml"):
        assert (tmp_path / f).exists(), f
    A = pd.read_csv(tmp_path / "task2/partA_calibration_methods.csv")
    assert set(A.calibration) == {"none", "platt", "isotonic", "prior_shift", "venn_abers"}


def test_capacity_basis_switch_only_in_olist_config():
    ol = D.load_config(str(HERE / "config.yaml")); dc = D.load_config(str(HERE.parent / "clean_pipeline" / "config.yaml"))
    assert ol["task3"]["capacity_basis"] == "main_calibration"
    assert "capacity_basis" not in dc["task3"]                                  # DataCo keeps the raw-probability default


def test_derived_thresholds_consistent_if_present():
    import json
    f = HERE / "results" / "derived_thresholds.json"
    if not f.exists(): pytest.skip("run not done")
    d = json.loads(f.read_text())
    assert d["review_share_sensitivity"]["high"] == pytest.approx(2 * d["review_share_sensitivity"]["low"], abs=2e-4)
    assert abs(d["review_share_sensitivity"]["review_share_on_calibration_part"] - 0.35) < 0.01


def test_outputs_if_present():
    f = HERE / "results" / "T_gen.csv"
    if not f.exists(): pytest.skip("generalisation not run")
    g = pd.read_csv(f)
    assert list(g.claim.str[:3]) == ["C1 ", "C2 ", "C3a", "C3b", "C3c", "C4 "] or len(g) == 6
    assert set(g.dataco_verdict) | set(g.olist_verdict) <= {"holds", "partly", "does not hold"}
    for t in ("T1o", "T2o", "T3o", "T4o", "T5o", "T5o_val", "T_gen"):
        s = (HERE / "tables" / f"{t}.tex").read_text()
        assert "\\toprule" in s and "nan" not in s.lower().replace("financ", "")
    assert (HERE / "GENERALISATION.md").read_text().count("|") > 20


def test_no_global_patching_of_the_shared_loader():
    """Loading an Olist config must not change what the DataCo config loads in the same process."""
    from src import data as D, models as M
    ol = D.load_config(str(HERE / "config.yaml")); dc = D.load_config(str(HERE.parent / "clean_pipeline" / "config.yaml"))
    assert D.plugin(dc) is None and D.plugin(ol) is not None
    assert type(M.make_model("shipmode_rule", [], [], dc)) is M.ShipModeRule and type(M.make_model("shipmode_rule", [], [], ol)).__name__ == "RuleByColumn"
    assert D.load_raw.__module__ == "src.data"


def test_cross_dataset_outputs_if_present():
    d = HERE / "results" / "cross"
    if not (d / "h2h_counts.csv").exists(): pytest.skip("cross-dataset outputs not generated")
    H = pd.read_csv(d / "h2h_counts.csv"); assert (H.wins + H.not_significant + H.losses == H.n).all() and set(H.dataset) == {"dataco", "olist"}
    R = pd.read_csv(d / "review_cost.csv"); assert set(R.review_cost) == {0.0, 2.0, 5.0}
    Dr = pd.read_csv(d / "drift.csv"); assert Dr.kind.dropna().isin(["reweighted"]).all() and not Dr.duplicated(["model", "calibration", "kind"]).loc[Dr.kind.notna()].any()
    assert not any("k\\$" in f.read_text() for f in (HERE / "tables").glob("*.tex"))
