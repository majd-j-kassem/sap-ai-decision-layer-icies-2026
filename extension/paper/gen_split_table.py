"""Supplementary table of split sizes (rows, orders, days) for DataCo and Olist, from the same split code as the pipeline (no retraining).
Writes results_extra/split_sizes.csv and tables/S_splits.tex."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent
sys.path.insert(0, str(EXT / "clean_pipeline"))
from src import data as D, splits as SP

rows = []
for ds, cfgp, kinds in [("DataCo", EXT / "clean_pipeline" / "config.yaml", ["item", "order", "temporal"]), ("Olist", EXT / "clean_pipeline_olist" / "config.generated.yaml", ["order", "temporal"])]:
    cfg = D.load_config(str(cfgp)); df = D.load_raw(cfg); oid = cfg["data"]["order_id"]; tgt = cfg["data"]["target"]
    for kind in kinds:
        parts = SP.make_splits(df, cfg, kind)
        for name in ("train", "cal", "test"):
            sub = df.iloc[parts[name]]
            rows.append(dict(dataset=ds, split=("random" if (ds == "Olist" and kind == "order") else kind), part=name, rows=len(sub), orders=sub[oid].nunique(), days=int(sub["_order_ts"].dt.normalize().nunique()),
                             late_rate=sub[tgt].mean(), first=str(sub["_order_ts"].min().date()), last=str(sub["_order_ts"].max().date())))
S = pd.DataFrame(rows); (HERE / "results_extra").mkdir(exist_ok=True); S.to_csv(HERE / "results_extra" / "split_sizes.csv", index=False)
fm = lambda x: f"{x:,}".replace(",", "{,}")
L = []
firstds = set()
for (ds, sp), g in S.groupby(["dataset", "split"], sort=False):
    tot = g.rows.sum(); to = g.orders.sum()
    for i, r in enumerate(g.itertuples()):
        L.append(f"{ds if (i == 0 and ds not in firstds) else ''} & {sp if i == 0 else ''} & {r.part.replace('cal', 'calibration')} & {fm(r.rows)} ({100 * r.rows / tot:.1f}\\%) & {fm(r.orders)} ({100 * r.orders / to:.1f}\\%) & {fm(r.days)} & {100 * r.late_rate:.1f} & {r.first}--{r.last} \\\\")
        if i == 0: firstds.add(ds)
    L.append("\\midrule")
t = S[(S.dataset == 'DataCo') & (S.split == 'temporal')]; TSH = '/'.join(f'{100 * x / t.orders.sum():.0f}' for x in t.orders) + '\\\\%'
tex = ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\caption{Sizes of the train, calibration and test parts: rows (items on DataCo, orders on Olist), distinct orders and distinct calendar days with at least one order, with late rate and date range. Percentages are shares of all rows and of all orders. The 70/10/20 fractions refer to \\emph{orders} in the order split, to \\emph{rows} in the item split, and to \\emph{rows} in the temporal split, which is cut at the first order boundary after each target share (so on DataCo its order shares are " + TSH + ", not 70/10/20\\%); on Olist rows and orders coincide. Order parts can share days, so the day counts do not add up.}\n\\label{tab:splits}\n"
       "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{lllrrrrl}\n\\toprule\nDataset & Split & Part & Rows & Orders & Days & Late (\\%) & Order dates \\\\\n\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
(HERE / "tables" / "S_splits.tex").write_text(tex); print(S.round(4).to_string())
