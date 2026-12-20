"""Q2 secondary proxy: human 'Create Purchase Order Item' later corrected (price/quantity change within 30 days). Same model as q2.py main."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import q2
from q2 import *

if __name__ == "__main__":
    E, C = load(); E = reversal_flags(E); H = workload(E); C = C.set_index("case_id"); vsize = C.Vendor.map(C.Vendor.value_counts())
    cr = correction_flags(E)
    X = H[(H.activity == "Create Purchase Order Item")].merge(cr[["case_id", "p0", "corrected30"]], left_on=["case_id", "pos"], right_on=["case_id", "p0"])
    X["reversed"] = X.corrected30; X["pair"] = "Create Purchase Order Item"
    X["Item Category"] = X.case_id.map(C["Item Category"]).fillna("unknown"); X["log_vendor_items"] = np.log1p(X.case_id.map(C.Vendor).map(vsize).fillna(1))
    X["weekday"] = X.ts.dt.day_of_week.astype(int); X["load_events_100"] = X.load_events / 100.0; X["load_items_100"] = X.load_items / 100.0
    top = list(H.groupby("user").size().sort_values(ascending=False).head(Q["robust_exclude_top_users"]).index)
    rows = [fit_fe(X, "load_events_100", "secondary proxy (create-PO corrected in 30 d): events/day, user FE"),
            fit_fe(X, "load_items_100", "secondary proxy: distinct items/day, user FE"),
            fit_fe(X[~X.user.isin(top)], "load_events_100", "secondary proxy: excluding top-5 users by volume")]
    out = pd.DataFrame(rows); out.to_csv(R / "q2_models_secondary_proxy.csv", index=False); print(out.round(4).to_string())
