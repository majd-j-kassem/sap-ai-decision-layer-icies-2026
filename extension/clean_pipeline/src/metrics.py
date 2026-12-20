"""Grouped (by order) bootstrap implemented as row weights, plus weighted ROC-AUC / PR-AUC."""
import numpy as np


def summarize(arr, ci=0.95):
    """arr has length n+1 (point estimate first, then bootstrap replicates). Returns (point, lo, hi); NaN replicates ignored."""
    arr = np.asarray(arr, float)
    rep = arr[1:]
    if np.isnan(rep).all(): return float(arr[0]), float("nan"), float("nan")
    a = (1 - ci) / 2
    lo, hi = np.nanpercentile(rep, [100 * a, 100 * (1 - a)])
    return float(arr[0]), float(lo), float(hi)


class Bootstrap:
    """Order-level resampling. W[0] is all ones (the point estimate); W[1:] are bootstrap replicate row weights
    (an order drawn k times gives weight k to each of its rows)."""
    def __init__(self, order_ids, n, seed, ci=0.95):
        uniq, inv = np.unique(np.asarray(order_ids), return_inverse=True)
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n)
        self.W = np.vstack([np.ones(len(inv)), counts[:, inv].astype(float)])
        self.n, self.ci = n, ci

    def summarize(self, arr):
        return summarize(arr, self.ci)


def _groups(score):
    u, inv = np.unique(np.asarray(score, float), return_inverse=True)
    return inv, len(u)


def weighted_auc_ap(score, y, W):
    """ROC-AUC and PR-AUC (average precision, sklearn's definition) for every weight row of W.
    Ties in the score are handled exactly (groups of equal score)."""
    y = np.asarray(y, float)
    inv, G = _groups(score)
    auc = np.empty(len(W)); ap = np.empty(len(W))
    for i, w in enumerate(W):
        pw = np.bincount(inv, weights=w * y, minlength=G)
        nw = np.bincount(inv, weights=w * (1 - y), minlength=G)
        P, N = pw.sum(), nw.sum()
        if P == 0 or N == 0:
            auc[i] = ap[i] = np.nan; continue
        below = np.cumsum(nw) - nw
        auc[i] = (pw * (below + 0.5 * nw)).sum() / (P * N)
        pr, nr = pw[::-1], nw[::-1]
        tp, fp = np.cumsum(pr), np.cumsum(nr)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap[i] = (pr / P * prec).sum()
    return auc, ap


class Cols:
    """Collects per-row vectors; the weighted sums W @ V give every statistic and its bootstrap distribution."""
    def __init__(self): self.names, self.vecs = [], []
    def add(self, name, vec):
        self.names.append(name); self.vecs.append(np.asarray(vec, float))
    def matrix(self): return np.column_stack(self.vecs)
    def index(self): return {n: i for i, n in enumerate(self.names)}


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=np.asarray(den) > 0)
