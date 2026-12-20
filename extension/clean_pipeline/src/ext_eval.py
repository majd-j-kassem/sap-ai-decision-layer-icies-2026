"""Part A: one calibration method against the raw probabilities of the same model, paired on the same test rows.
Reports review share (MEDIUM+HIGH), expedite share (HIGH) and band changes as three separate quantities."""
import numpy as np

from .metrics import Cols, ratio
from .policy import BANDS, assign_band


def _put(row, name, s):
    row[name], row[name + "_lo"], row[name + "_hi"] = s


def _ece_cols(cols, tag, p, y, nb):
    b = np.minimum((p * nb).astype(int), nb - 1)
    for i in range(nb):
        m = (b == i).astype(float)
        cols.add(f"{tag}_en{i}", m); cols.add(f"{tag}_ep{i}", m * p); cols.add(f"{tag}_ey{i}", m * y)


def evaluate_pair(key, p_raw, p_cal, y, boot, cfg):
    p_raw, p_cal, y = np.asarray(p_raw, float), np.asarray(p_cal, float), np.asarray(y, float)
    cal, pol = cfg["calibration"], cfg["policy"]["main"]
    nb = cal["ece_bins"]; cols = Cols()
    cols.add("one", np.ones_like(y))
    _ece_cols(cols, "c", p_cal, y, nb); _ece_cols(cols, "r", p_raw, y, nb)
    for t in cal["local_thresholds"]:
        m = (np.abs(p_cal - t) <= cal["local_window"]).astype(float)
        cols.add(f"loc{t}_n", m); cols.add(f"loc{t}_p", m * p_cal); cols.add(f"loc{t}_y", m * y)
    bc, br = assign_band(p_cal, pol["low"], pol["high"]), assign_band(p_raw, pol["low"], pol["high"])
    for k, nm in enumerate(BANDS):
        cols.add(f"c_n_{nm}", (bc == k).astype(float)); cols.add(f"c_y_{nm}", (bc == k) * y)
        cols.add(f"r_n_{nm}", (br == k).astype(float))
    cols.add("changed", (bc != br).astype(float))
    cols.add("m2h", ((br == 1) & (bc == 2)).astype(float))
    S = boot.W @ cols.matrix(); ix = cols.index(); col = lambda n: S[:, ix[n]]
    one = col("one")
    row = {**key}
    ece_c = sum(np.abs(col(f"c_ep{i}") - col(f"c_ey{i}")) for i in range(nb)) / one
    ece_r = sum(np.abs(col(f"r_ep{i}") - col(f"r_ey{i}")) for i in range(nb)) / one
    _put(row, "ece", boot.summarize(ece_c)); _put(row, "ece_diff_vs_raw", boot.summarize(ece_c - ece_r))
    for t in cal["local_thresholds"]:
        n = col(f"loc{t}_n")
        _put(row, f"local_gap_t{t}", boot.summarize(ratio(np.abs(col(f"loc{t}_p") - col(f"loc{t}_y")), n)))
        row[f"local_n_t{t}"] = int(n[0])
    _put(row, "share_rows_changing_band", boot.summarize(col("changed") / one))
    _put(row, "share_medium_to_high", boot.summarize(col("m2h") / one))
    rev_c = (col("c_n_MEDIUM") + col("c_n_HIGH")) / one; rev_r = (col("r_n_MEDIUM") + col("r_n_HIGH")) / one
    exp_c = col("c_n_HIGH") / one; exp_r = col("r_n_HIGH") / one
    _put(row, "review_share", boot.summarize(rev_c)); _put(row, "review_share_raw", boot.summarize(rev_r)); _put(row, "review_share_diff", boot.summarize(rev_c - rev_r))
    _put(row, "expedite_share", boot.summarize(exp_c)); _put(row, "expedite_share_raw", boot.summarize(exp_r)); _put(row, "expedite_share_diff", boot.summarize(exp_c - exp_r))
    for nm in BANDS:
        _put(row, f"share_{nm}", boot.summarize(col(f"c_n_{nm}") / one))
        _put(row, f"late_rate_{nm}", boot.summarize(ratio(col(f"c_y_{nm}"), col(f"c_n_{nm}"))))
        row[f"n_{nm}"] = int(col(f"c_n_{nm}")[0])
    row["mean_p"] = float(p_cal.mean()); row["observed_rate"] = float(y.mean())
    return row
