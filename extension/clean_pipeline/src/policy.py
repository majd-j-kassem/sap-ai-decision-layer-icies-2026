"""ONE decision policy. Thresholds always come from config. Bands: 0 = LOW, 1 = MEDIUM, 2 = HIGH."""
import numpy as np

BANDS = ["LOW", "MEDIUM", "HIGH"]


def assign_band(p, low, high):
    p = np.asarray(p, float)
    return np.where(p >= high, 2, np.where(p >= low, 1, 0))


def escalated(band):
    """MEDIUM and HIGH are sent to human review (as in ICIES 14_human_in_the_loop.py)."""
    return np.asarray(band) >= 1


def grid_policies(cfg):
    g = cfg["policy"]["grid"]
    m = cfg["policy"]["main"]
    pols = [(lo, hi) for lo in g["low"] for hi in g["high"]]
    if (m["low"], m["high"]) not in pols: pols.append((m["low"], m["high"]))
    return pols


def band_late_rate(y, band):
    """Row-weighted late rate per band: the mean over ROWS of the band (n-weighted by construction)."""
    y, band = np.asarray(y, float), np.asarray(band)
    return {BANDS[b]: (float(y[band == b].mean()) if (band == b).any() else float("nan")) for b in range(3)}


def weighted_mean_of_groups(rates, sizes):
    """Late rate of a band recomputed from sub-group rates and sizes (what ICIES 17_...py:31 should have done)."""
    rates, sizes = np.asarray(rates, float), np.asarray(sizes, float)
    return float((rates * sizes).sum() / sizes.sum())


def unweighted_mean_of_groups(rates):
    """What ICIES 17_decision_effectiveness.py:31 computes (groupby(...).mean() over sub-group rows): biased."""
    return float(np.mean(rates))
