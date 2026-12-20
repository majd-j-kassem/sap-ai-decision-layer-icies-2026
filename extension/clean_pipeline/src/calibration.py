"""Calibrators (none / Platt / isotonic) fitted on the calibration part ONLY, and ECE helpers."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class Calibrator:
    """fit(p, y, row_ids) records which rows it saw (`fit_row_ids`) so tests can prove it never saw test rows."""
    def __init__(self, method, clip=1e-6):
        self.method, self.clip = method, clip

    def fit(self, p, y, row_ids):
        p, y = np.asarray(p, float), np.asarray(y)
        self.fit_row_ids = np.asarray(row_ids).copy()
        if self.method == "platt":
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        elif self.method != "none":
            raise ValueError(self.method)
        return self

    def _logit(self, p):
        p = np.clip(p, self.clip, 1 - self.clip)
        return np.log(p / (1 - p))

    def transform(self, p):
        p = np.asarray(p, float)
        if self.method == "none": return p
        if self.method == "platt": return self.m.predict_proba(self._logit(p).reshape(-1, 1))[:, 1]
        return self.m.predict(p)


def ece(y, p, bins=10, w=None):
    """Expected calibration error with equal-width bins; the last bin includes 1.0 (as in ICIES script 18).
    Optional row weights (bootstrap)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    cnt = np.bincount(b, weights=w, minlength=bins)
    sp = np.bincount(b, weights=w * p, minlength=bins)
    sy = np.bincount(b, weights=w * y, minlength=bins)
    return float(np.abs(sp - sy).sum() / w.sum())


def local_gap(y, p, threshold, window):
    """Local calibration gap |mean(p) - mean(y)| over rows with |p - threshold| <= window; returns (gap, n)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = np.abs(p - threshold) <= window
    if not m.any(): return float("nan"), 0
    return float(abs(p[m].mean() - y[m].mean())), int(m.sum())


def reliability_table(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        m = b == i
        rows.append({"bin": i, "n": int(m.sum()), "mean_p": p[m].mean() if m.any() else np.nan,
                     "obs_rate": y[m].mean() if m.any() else np.nan})
    return rows
