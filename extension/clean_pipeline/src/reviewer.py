"""Parts B and C: workload-dependent reviewer on the test period, grouped by calendar day. Everything is an expectation
(no Monte Carlo): a reviewed item is judged correctly with probability acc(load), so expected interventions are exact sums.

Per day d: queue q_d = escalated items (band >= MEDIUM). Capacity C per day. load l_d = q_d / C.
acc(l) = max(acc_min, acc_0 - k * max(0, l - 1)).  Only min(q_d, C) items get a review slot.
  fifo : the first C escalated arrivals of the day are reviewed (fixed thresholds, no prioritisation)
  topC : the C escalated items with the highest (calibrated) probability are reviewed (capacity-aware rule)
A reviewed late item is confirmed for intervention with prob acc, a reviewed on-time item with prob 1 - acc.
Escalated items without a slot: mode 'auto' = band action applied without review (intervene); 'unreviewed' = no intervention.
LOW items: never intervened. Saving of an intervention on item with outcome y in band b:  y * CL * (1 - f_b) - CI."""
import numpy as np
import pandas as pd

from .policy import assign_band


def acc_curve(load, acc_0, acc_min, k):
    return np.maximum(acc_min, acc_0 - k * np.maximum(0.0, np.asarray(load, float) - 1.0))


def reviewer_settings(cfg):
    r = cfg["task2"]["reviewer"]
    out = [{"setting": "perfect", "acc_0": 1.0, "acc_min": 1.0, "k": 0.0}]
    for a0 in r["acc_0"]:
        out.append({"setting": f"acc0={a0}|k=0", "acc_0": a0, "acc_min": min(r["acc_min"]), "k": 0.0})
        for am in r["acc_min"]:
            for k in r["k"]:
                if k > 0: out.append({"setting": f"acc0={a0}|min={am}|k={k}", "acc_0": a0, "acc_min": am, "k": k})
    return out


def day_structure(timestamps):
    """Rows must be sorted by (day, time) beforehand. Returns day_id (0..D-1) and the number of days."""
    day = pd.Series(pd.to_datetime(timestamps)).dt.normalize()
    ids, uniq = pd.factorize(day, sort=True)
    return ids, len(uniq), uniq


def review_slots(esc, day_id, D, C, selection, p):
    """Boolean mask of escalated rows that receive a review slot (never more than C per day)."""
    if not np.isfinite(C): return esc.copy()
    rev = np.zeros(len(esc), bool)
    idx = np.flatnonzero(esc)
    if selection == "fifo":
        order = idx                                              # rows are already in arrival order within a day
    elif selection == "topC":
        order = idx[np.lexsort((np.arange(len(idx)), -p[idx], day_id[idx]))]   # by day, then probability descending
        order = order[np.argsort(day_id[order], kind="stable")]
    else:
        raise ValueError(selection)
    d = day_id[order]
    start = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(d)]))
    rank = np.arange(len(d)) - first
    rev[order[rank < C]] = True
    return rev


def counts(band, y, day_id, D, reviewed, esc):
    """cnt[b, y, r, d] with b in {MEDIUM, HIGH}, y in {on-time, late}, r in {unreviewed, reviewed}."""
    out = np.zeros((2, 2, 2, D))
    for bi, b in enumerate((1, 2)):
        for yi in (0, 1):
            for ri in (0, 1):
                m = esc & (band == b) & (y == yi) & (reviewed == bool(ri))
                out[bi, yi, ri] = np.bincount(day_id[m], minlength=D)
    return out


def apply_reviewer(cnt, q, C, setting, mode, cfg, medium_factor):
    """Expected per-day outcomes (arrays of length D) for one reviewer setting."""
    load = q / C if np.isfinite(C) else np.zeros_like(q, float)
    a = acc_curve(load, setting["acc_0"], setting["acc_min"], setting["k"])
    m = 1.0 if mode == "auto" else 0.0
    c = cfg["costs"]; CL, CI = c["late_cost"], c["intervention_cost"]
    fac = (medium_factor, c["high_residual_factor"])
    saving = np.zeros_like(a); caught = np.zeros_like(a); unnec = np.zeros_like(a)
    for bi in (0, 1):
        i_late = a * cnt[bi, 1, 1] + m * cnt[bi, 1, 0]
        i_on = (1 - a) * cnt[bi, 0, 1] + m * cnt[bi, 0, 0]
        saving += i_late * (CL * (1 - fac[bi]) - CI) - i_on * CI
        caught += i_late; unnec += i_on
    return saving, caught, unnec, a


def no_review_daily(band, y, day_id, D, cfg, medium_factor):
    """Baseline without any reviewer: every escalated item gets the band action (equals mode 'auto' with zero review slots).
    Returns per-day (saving, late items caught, unnecessary interventions)."""
    c = cfg["costs"]; CL, CI = c["late_cost"], c["intervention_cost"]
    fac = {1: medium_factor, 2: c["high_residual_factor"]}
    sv = np.zeros(D); cg = np.zeros(D); un = np.zeros(D)
    for b in (1, 2):
        late = np.bincount(day_id[(band == b) & (y == 1)], minlength=D); on = np.bincount(day_id[(band == b) & (y == 0)], minlength=D)
        sv += late * (CL * (1 - fac[b]) - CI) - on * CI; cg += late; un += on
    return sv, cg, un
