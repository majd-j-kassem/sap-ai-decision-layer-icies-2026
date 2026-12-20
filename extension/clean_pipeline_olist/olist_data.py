"""Olist loader for the clean pipeline. The pipeline code of extension/clean_pipeline is imported unchanged; this module only
(1) builds a one-row-per-order table with the schema the pipeline expects (order id, `_order_ts`, target, features, plus every audited column) and
(2) installs itself as `src.data.load_raw` when the config says `data.dataset: olist`.

Label: late = delivered-to-customer DATE > estimated-delivery DATE, for orders with status `delivered` and valid purchase, estimated and delivered timestamps.
Features are known at purchase only; outcome columns are kept in the table only so that the availability audit lists them."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CP = HERE.parent / "clean_pipeline"
sys.path.insert(0, str(CP))
from src import data as D, models as M  # noqa: E402

TS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"]


def cost_thresholds(cfg):
    """tau_H = break-even probability of the HIGH intervention = C_I / (C_L (1 - r_H)); tau_M = tau_H / 2."""
    c = cfg["costs"]
    tau_h = c["intervention_cost"] / (c["late_cost"] * (1 - c["high_residual_factor"]))
    return tau_h / 2, tau_h


def build(raw_dir, status="delivered"):
    r = Path(raw_dir)
    rd = lambda n, **kw: pd.read_csv(r / n, **kw)
    o = rd("olist_orders_dataset.csv", parse_dates=TS)
    o = o[o.order_status == status].dropna(subset=["order_purchase_timestamp", "order_estimated_delivery_date", "order_delivered_customer_date"]).copy()
    o["late"] = (o.order_delivered_customer_date.dt.normalize() > o.order_estimated_delivery_date.dt.normalize()).astype(int)
    ts = o.order_purchase_timestamp
    o["_order_ts"] = ts
    o["promised_days"] = (o.order_estimated_delivery_date - ts).dt.total_seconds() / 86400.0
    o["purchase_weekday"] = ts.dt.dayofweek.astype(str); o["purchase_month"] = ts.dt.month.astype(str); o["purchase_hour"] = ts.dt.hour.astype(str)

    cu = rd("olist_customers_dataset.csv")[["customer_id", "customer_unique_id", "customer_state"]]
    o = o.merge(cu, on="customer_id", how="left")

    it = rd("olist_order_items_dataset.csv")
    pr = rd("olist_products_dataset.csv")[["product_id", "product_category_name", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]]
    tr = rd("product_category_name_translation.csv")
    pr = pr.merge(tr, on="product_category_name", how="left")
    pr["category"] = pr.product_category_name_english.fillna(pr.product_category_name).fillna("unknown")
    pr["volume"] = pr.product_length_cm * pr.product_height_cm * pr.product_width_cm
    it = it.merge(pr[["product_id", "category", "product_weight_g", "volume"]], on="product_id", how="left")
    sel = rd("olist_sellers_dataset.csv")[["seller_id", "seller_state"]]
    it = it.merge(sel, on="seller_id", how="left")
    g = it.groupby("order_id")
    agg = pd.DataFrame({"n_items": g.size(), "n_sellers": g.seller_id.nunique(), "n_products": g.product_id.nunique(),
                        "total_price": g.price.sum(), "total_freight": g.freight_value.sum(),
                        "total_weight": g.product_weight_g.sum(min_count=1), "total_volume": g.volume.sum(min_count=1)})
    agg["freight_ratio"] = agg.total_freight / agg.total_price.where(agg.total_price > 0)
    main = it.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True]).drop_duplicates("order_id").set_index("order_id")
    agg["main_category"] = main.category; agg["seller_state"] = main.seller_state
    o = o.merge(agg, left_on="order_id", right_index=True, how="inner")      # orders without items are dropped (none expected)
    o["same_state"] = np.where(o.customer_state == o.seller_state, "yes", "no")

    pay = rd("olist_order_payments_dataset.csv")
    gp = pay.groupby("order_id")
    main_pay = pay.sort_values(["order_id", "payment_value"], ascending=[True, False]).drop_duplicates("order_id").set_index("order_id")
    pf = pd.DataFrame({"payment_type": main_pay.payment_type, "n_installments": gp.payment_installments.max()})
    o = o.merge(pf, left_on="order_id", right_index=True, how="left")

    rv = rd("olist_order_reviews_dataset.csv").groupby("order_id").review_score.mean().rename("review_score")
    o = o.merge(rv, left_on="order_id", right_index=True, how="left")
    return o.sort_values(["_order_ts", "order_id"]).reset_index(drop=True)


def load_raw(cfg, n_orders=None):
    d = cfg["data"]
    df = build((Path(cfg["_dir"]) / d["path"]).resolve(), d.get("keep_status", "delivered"))
    if n_orders:
        rng = np.random.default_rng(cfg["seed"])
        keep = rng.choice(df[d["order_id"]].unique(), size=min(n_orders, df[d["order_id"]].nunique()), replace=False)
        df = df[df[d["order_id"]].isin(keep)]
    return df.reset_index(drop=True)


class RuleByColumn(M.ShipModeRule):
    """The simple categorical rule baseline (late rate per category in training). Olist has no shipping mode: customer_state is used."""
    def __init__(self): super().__init__(col="customer_state")


def install(cfg):
    """Kept for the scripts that call it: no patching any more. The dataset is selected by `data.plugin` in the config (see src/data.py)."""
    assert cfg["data"].get("dataset") != "olist" or cfg["data"].get("plugin"), "Olist configs must name data.plugin"
    return cfg
