"""Compare re-run results/ with committed results/. Usage: compare_results.py <ORIG_results> <RERUN_results>
Tolerance: |a-b| <= 1e-9 + 1e-6*|b| counts as identical (float noise). Reports files / cells that differ."""
import sys, os, glob
import numpy as np, pandas as pd
O, N = sys.argv[1], sys.argv[2]
tot = {"same": [], "diff": [], "only_orig": [], "only_new": [], "binary/other": []}
for f in sorted(glob.glob(f"{O}/*")):
    b = os.path.basename(f)
    if not f.endswith((".csv", ".tex", ".json", ".md")): continue
    g = f"{N}/{b}"
    if not os.path.exists(g): tot["only_orig"].append(b); continue
    if f.endswith(".csv"):
        try: a, c = pd.read_csv(f), pd.read_csv(g)
        except Exception as e: tot["binary/other"].append(b); continue
        if a.shape != c.shape or list(a.columns) != list(c.columns):
            tot["diff"].append((b, f"shape/cols {a.shape} vs {c.shape}")); continue
        bad = []
        for col in a.columns:
            if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(c[col]):
                x, y = a[col].to_numpy(float), c[col].to_numpy(float)
                m = ~np.isclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True)
                if m.any(): bad.append((col, int(m.sum()), float(x[m][0]), float(y[m][0])))
            else:
                m = a[col].astype(str).to_numpy() != c[col].astype(str).to_numpy()
                if m.any(): bad.append((col, int(m.sum()), str(a[col][m.argmax()]), str(c[col][m.argmax()])))
        (tot["diff"].append((b, bad)) if bad else tot["same"].append(b))
    else:
        s, t = open(f).read(), open(g).read()
        (tot["same"] if s == t else tot["diff"]).append(b if s == t else (b, "text differs"))
for f in sorted(glob.glob(f"{N}/*")):
    b = os.path.basename(f)
    if f.endswith((".csv", ".tex", ".json", ".md")) and not os.path.exists(f"{O}/{b}"): tot["only_new"].append(b)
print("IDENTICAL:", len(tot["same"]));
print("DIFFERENT:", len(tot["diff"]))
for d in tot["diff"]: print("  ", d[0], "->", d[1])
print("ONLY IN COMMITTED:", tot["only_orig"]); print("ONLY IN RERUN:", tot["only_new"])
