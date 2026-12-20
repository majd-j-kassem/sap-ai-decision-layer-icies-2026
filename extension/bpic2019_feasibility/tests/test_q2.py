import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import q2


def test_reversal_flags_marks_only_the_entry_directly_followed_by_a_cancel():
    E = pd.DataFrame({"case_id": ["a"] * 5 + ["b"] * 2, "pos": [0, 1, 2, 3, 4, 0, 1],
                      "activity": ["Record Goods Receipt", "Cancel Goods Receipt", "Record Goods Receipt", "Record Invoice Receipt", "Cancel Invoice Receipt", "Record Goods Receipt", "Record Invoice Receipt"],
                      "user": ["user_001"] * 7, "utype": ["human"] * 7})
    E = q2.reversal_flags(E)
    assert list(E.reversed.fillna(-1)) == [1, -1, 0, 1, -1, 0, 0]


def test_workload_counts_events_and_distinct_items_per_user_day():
    ts = pd.to_datetime(["2018-03-05 08:00", "2018-03-05 09:00", "2018-03-05 10:00", "2018-03-06 08:00"]).tz_localize("Europe/Amsterdam")
    E = pd.DataFrame({"case_id": ["a", "a", "b", "c"], "pos": [0, 1, 0, 0], "ts": ts, "user": ["user_001"] * 4, "utype": ["human"] * 4, "activity": ["x"] * 4})
    H = q2.workload(E)
    assert list(H.load_events) == [3, 3, 3, 1] and list(H.load_items) == [2, 2, 2, 1]
    assert list(H.order_in_day) == [1, 2, 3, 1]
