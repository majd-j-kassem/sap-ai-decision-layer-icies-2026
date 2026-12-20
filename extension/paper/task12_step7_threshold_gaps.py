"""Task 12 step 7: signed gap (mean p - observed late rate) in the bins next to the thresholds 0.50 and 0.75,
class-weighted LightGBM, set A, temporal test, item level, raw vs prior-shift. Cached predictions only."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as M

o = M.items(); rows = []
bins = [(0.45, 0.50), (0.50, 0.55), (0.70, 0.75), (0.75, 0.80)]
wins = [("window 0.50 +-0.05", 0.45, 0.55), ("window 0.75 +-0.05", 0.70, 0.80)]
for me in ("none", "prior_shift"):
    p = o["p_" + me].to_numpy(); y = o.y.to_numpy()
    for kind, lst in (("bin", [(f"[{a:.2f},{b:.2f})", a, b) for a, b in bins]), ("window", wins)):
        for nm, a, b in lst:
            m = (p >= a) & (p < b); n = int(m.sum())
            if n == 0: rows.append(dict(calibration=me, kind=kind, interval=nm, n=0)); continue
            mp, ob = p[m].mean(), y[m].mean(); se = np.sqrt(ob * (1 - ob) / n)
            rows.append(dict(calibration=me, kind=kind, interval=nm, n=n, mean_p=mp, observed=ob, signed_gap=mp - ob, abs_gap=abs(mp - ob), se_observed=se))
R = pd.DataFrame(rows); out = HERE / "results_extra" / "threshold_gaps.csv"; R.to_csv(out, index=False, float_format="%.4f")
print(R.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
