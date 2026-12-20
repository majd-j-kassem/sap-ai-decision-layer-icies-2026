"""Task 3: value-of-review rule. Unit = order. Everything is an expectation (no Monte Carlo).

Per escalated order with calibrated probability p, band b (MEDIUM/HIGH), intervention gain G_b = CL*(1-f_b) - CI:
  expected saving without review (band action alone) = d * (p*G_b - (1-p)*CI),   d = default action (1 intervene, 0 not)
  expected saving with review at accuracy a          = a*p*G_b - (1-a)*(1-p)*CI
  value of review V = with - without.   Review only orders with V > 0.
With symmetric costs (G_b = CI) and d = 1:  V = CI*(a - p), i.e. review iff accuracy a > model confidence p = max(p, 1-p) for p >= 0.5.
Selection per day: highest V first, at most C orders, only V > 0. Ties broken by order id, so selection does not depend on row order."""
import numpy as np

from .reviewer import acc_curve


def gains(cfg, medium_factor):
    c = cfg["costs"]
    return c["intervention_cost"], c["late_cost"] * (1 - medium_factor) - c["intervention_cost"], c["late_cost"] * (1 - c["high_residual_factor"]) - c["intervention_cost"]


def default_action(band, mode, medium_action):
    """What an escalated order gets WITHOUT a review slot. mode 'auto': band action (MEDIUM only if medium_action == 'band'); 'unreviewed': nothing."""
    if mode == "unreviewed": return np.zeros(len(band))
    return np.where(band == 2, 1.0, 1.0 if medium_action == "band" else 0.0)


def value_of_review(p, band, a, CI, G1, G2, d):
    G = np.where(band == 2, G2, G1)
    return (a * p * G - (1 - a) * (1 - p) * CI) - d * (p * G - (1 - p) * CI)


def rank_select(mask, day_id, key, ids, cap):
    """Rows of `mask`, at most `cap` per day, smallest `key` first, ties by `ids`. Independent of the row order."""
    sel = np.zeros(len(mask), bool)
    idx = np.flatnonzero(mask)
    if idx.size == 0 or cap <= 0: return sel
    o = np.lexsort((ids[idx], key[idx], day_id[idx])); idx = idx[o]; d = day_id[idx]
    start = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
    rank = np.arange(len(d)) - np.repeat(start, np.diff(np.r_[start, len(d)]))
    sel[idx[rank < cap]] = True
    return sel


def day_accuracy(q, C, setting, load_def):
    """Reviewer accuracy per day. 'backlog': load = escalated queue / C (task-2 definition). 'planned': load = planned reviews / C <= 1 (no degradation)."""
    load = q / C if load_def == "backlog" else np.minimum(q, C) / C
    return acc_curve(load, setting["acc_0"], setting["acc_min"], setting["k"])


def select_reviews(strategy, esc, band, p, ts_key, ids, day_id, q, C, setting, load_def, mode, medium_action, cfg, medium_factor):
    CI, G1, G2 = gains(cfg, medium_factor)
    if strategy == "none": return np.zeros(len(esc), bool)
    if strategy == "fifo": return rank_select(esc, day_id, ts_key.astype(float), ids, C)
    if strategy == "topC_confident": return rank_select(esc, day_id, -np.maximum(p, 1 - p), ids, C)
    if strategy == "topC_uncertain": return rank_select(esc, day_id, np.abs(p - 0.5), ids, C)
    if strategy in ("vor", "vor_perfect_plan"):
        a = np.ones(len(q)) if strategy == "vor_perfect_plan" else day_accuracy(q, C, setting, load_def)
        V = value_of_review(p, band, a[day_id], CI, G1, G2, default_action(band, mode, medium_action))
        return rank_select(esc & (V > cfg["costs"].get("review_cost", 0.0) + 1e-12), day_id, -V, ids, C)   # a review must pay for itself (review_cost defaults to 0: main analysis)
    if strategy == "vor_robust":
        # accuracy is only known within [acc - delta, acc + delta]; V is linear in the accuracy, so its minimum over the interval is at an end point.
        d = float(cfg.get("robust", {}).get("delta", 0.05)); nom = day_accuracy(q, C, setting, load_def); dd = default_action(band, mode, medium_action)
        Vn = value_of_review(p, band, nom[day_id], CI, G1, G2, dd)
        Vmin = np.minimum(value_of_review(p, band, np.clip(nom - d, 0, 1)[day_id], CI, G1, G2, dd), value_of_review(p, band, np.clip(nom + d, 0, 1)[day_id], CI, G1, G2, dd))
        return rank_select(esc & (Vmin > cfg["costs"].get("review_cost", 0.0) + 1e-12), day_id, -Vn, ids, C)
    raise ValueError(strategy)


def evaluate(selected, esc, band, y, day_id, D, q, C, setting, load_def, mode, medium_action, cfg, medium_factor, acc_override=None, acc_shift=0.0):
    """Expected per-day saving, late orders caught, unnecessary interventions, reviews done."""
    CI, G1, G2 = gains(cfg, medium_factor)
    a = day_accuracy(q, C, setting, load_def) if acc_override is None else np.full(D, float(acc_override))
    if acc_shift: a = np.clip(a - acc_shift, 0.0, 1.0)      # misspecification test: the true accuracy is worse than the planning curve
    ar = a[day_id]
    d = default_action(band, mode, medium_action)
    qi = np.where(selected, np.where(y == 1, ar, 1 - ar), d) * esc
    G = np.where(band == 2, G2, G1)
    sav = qi * np.where(y == 1, G, -CI) - cfg["costs"].get("review_cost", 0.0) * selected      # per-review cost, default 0
    bc = lambda w: np.bincount(day_id, weights=w, minlength=D)
    return bc(sav), bc(qi * (y == 1)), bc(qi * (y == 0)), bc(selected.astype(float)), a
