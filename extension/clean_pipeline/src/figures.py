"""Reliability plots per calibration method (static PNG). Colours: validated default categorical slots 1-3
(blue, orange, aqua) on a white surface; marker shape + line style also differ, and the legend names every series."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"none": "#257de0", "platt": "#f47230", "isotonic": "#00b894"}
STYLE = {"none": ("o", "-"), "platt": ("s", "--"), "isotonic": ("^", ":")}
INK, MUTED, GRID = "#191919", "#666666", "#efefef"


def reliability_figures(rel, cfg, fig_dir):
    thr = cfg["policy"]["main"]
    for (split, fs, model), g in rel.groupby(["split", "feature_set", "model"]):
        if model not in cfg["main_models"]: continue
        fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, label="perfect calibration")
        for t in (thr["low"], thr["high"]):
            ax.axvline(t, color=MUTED, lw=0.8, ls=(0, (1, 3)))
            ax.text(t + 0.01, 0.02, f"{t:.2f}", color=MUTED, fontsize=8)
        for m in cfg["calibration"]["methods"]:
            d = g[(g.calibration == m) & (g.n > 0)]
            mk, ls = STYLE[m]
            ax.plot(d.mean_p, d.obs_rate, color=COLORS[m], marker=mk, ls=ls, lw=2, ms=6, mfc=COLORS[m], mec="white", mew=1, label={"none": "uncalibrated"}.get(m, m))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("mean predicted probability (test rows, 10 bins)", color=INK, fontsize=9)
        ax.set_ylabel("observed late rate", color=INK, fontsize=9)
        ax.set_title(f"{model}, feature set {fs}, {split} split", color=INK, fontsize=10, loc="left")
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(fig_dir / f"reliability_{split}_{fs}_{model}.png"); plt.close(fig)
