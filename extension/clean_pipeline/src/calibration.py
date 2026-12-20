"""Calibrators (none / Platt / isotonic) fitted on the calibration part ONLY, and ECE helpers."""
import numpy as np
from sklearn.isotonic import IsotonicRegression, isotonic_regression
from sklearn.linear_model import LogisticRegression


class Calibrator:
    """fit(p, y, row_ids) records which rows it saw (`fit_row_ids`) so tests can prove it never saw test rows.
    Methods: none, platt, isotonic, prior_shift (no outcome data at all), venn_abers (inductive, fitted on the calibration part)."""
    def __init__(self, method, clip=1e-6, prior=None):
        self.method, self.clip, self.prior = method, clip, prior     # prior: late rate of the TRAIN part (prior_shift only)

    def fit(self, p, y, row_ids):
        p, y = np.asarray(p, float), np.asarray(y)
        self.fit_row_ids = np.asarray(row_ids).copy()
        if self.method == "platt":
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        elif self.method == "prior_shift":
            # odds * pi / (1 - pi), pi = late rate of the TRAINING part. Uses no outcome data from the calibration or test part.
            if self.prior is None: raise ValueError("prior_shift needs the training late rate")
            self.fit_row_ids = np.array([], dtype=int)
            self.k = self.prior / (1 - self.prior)
        elif self.method == "venn_abers":
            self._fit_venn_abers(p, y)
        elif self.method != "none":
            raise ValueError(self.method)
        return self

    # ---- inductive Venn-Abers (Vovk and Petej): isotonic fits with the new point added once as 0 and once as 1
    def _fit_venn_abers(self, p, y):
        order = np.argsort(p, kind="stable")
        u, inv = np.unique(p[order], return_inverse=True)
        self.u = u
        self.w = np.bincount(inv).astype(float)                              # rows per distinct calibration score
        self.s = np.bincount(inv, weights=np.asarray(y, float)[order])       # late rows per distinct calibration score
        self._cache = {}

    def _va_pair(self, x):
        """(p0, p1) for one new score x. Cached by insertion position (a tie with a calibration score uses that score's slot)."""
        j = int(np.searchsorted(self.u, x))
        tie = j < len(self.u) and self.u[j] == x
        key = (j, tie)
        if key in self._cache: return self._cache[key]
        out = []
        for label in (0.0, 1.0):
            if tie:
                w, s = self.w.copy(), self.s.copy(); w[j] += 1; s[j] += label
            else:
                w, s = np.insert(self.w, j, 1.0), np.insert(self.s, j, label)
            out.append(float(isotonic_regression(s / w, sample_weight=w, y_min=0.0, y_max=1.0)[j]))
        self._cache[key] = (out[0], out[1])
        return self._cache[key]

    def _logit(self, p):
        p = np.clip(p, self.clip, 1 - self.clip)
        return np.log(p / (1 - p))

    def transform(self, p):
        p = np.asarray(p, float)
        if self.method == "none": return p
        if self.method == "prior_shift":
            q = np.clip(p, self.clip, 1 - self.clip)
            return q * self.k / (q * self.k + 1 - q)
        if self.method == "venn_abers":
            pairs = np.array([self._va_pair(x) for x in p])
            return pairs[:, 1] / (1 - pairs[:, 0] + pairs[:, 1])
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
