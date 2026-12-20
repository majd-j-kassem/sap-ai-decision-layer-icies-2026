"""Cost model of ICIES scripts 26/27 with all parameters from config.

Per row: expected baseline cost p*C_L (no intervention). LOW: no action. MEDIUM: pay C_I, residual factor
medium_residual_factor. HIGH: pay C_I, residual factor high_residual_factor. Saving = baseline - decision cost.
`expected` uses the predicted probability (as ICIES does), `realised` uses the observed outcome y instead of p."""
import numpy as np

from .policy import assign_band


def per_row_savings(p, y, band, cfg):
    c = cfg["costs"]
    CL, CI = c["late_cost"], c["intervention_cost"]
    factor = np.where(band == 2, c["high_residual_factor"], c["medium_residual_factor"])
    act = band >= 1
    exp = np.where(act, np.asarray(p, float) * CL * (1 - factor) - CI, 0.0)
    real = np.where(act, np.asarray(y, float) * CL * (1 - factor) - CI, 0.0)
    return exp, real


def baseline_costs(p, y, cfg):
    CL = cfg["costs"]["late_cost"]
    return np.asarray(p, float) * CL, np.asarray(y, float) * CL


def summarize_saving(p, y, low, high, cfg):
    """Point estimate of expected-cost saving (used by the ICIES-reproduction table)."""
    band = assign_band(p, low, high)
    exp, real = per_row_savings(p, y, band, cfg)
    b_exp, b_real = baseline_costs(p, y, cfg)
    out = {"n_rows": len(p), "baseline_expected_cost": b_exp.sum(), "decision_expected_cost": b_exp.sum() - exp.sum(),
           "expected_saving": exp.sum(), "expected_saving_rate": exp.sum() / b_exp.sum(),
           "realised_baseline_cost": b_real.sum(), "realised_saving": real.sum(),
           "realised_saving_rate": real.sum() / b_real.sum(),
           "escalation_share": float((band >= 1).mean())}
    for b, nm in enumerate(["LOW", "MEDIUM", "HIGH"]):
        out[f"expected_saving_{nm}"] = exp[band == b].sum()
    return out
