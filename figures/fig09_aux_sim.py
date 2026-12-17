#!/usr/bin/env python
# ==========================================================
# FIGURE 9 (AuxiRes.png in the manuscript). Auxiliary-encoder figure from training/evaluate_aux.py --variant clean output (continuous labels, so no per-label violins):
#   (a) PL, (b) detuning, (c) T2*: 2D histogram of (prediction - truth) vs truth, column-normalised,
#       with the running median and the 16-84 % band;
#   (d) distribution of the normalised T2* error (T2_pred - T2_true) / T2_true  (Fig. 9c).
#   No numbers in the panels (RMSE, T2* error statistics): they are in aux_encoder_stats.{csv,tex} (training/stats_aux.py).
#   python figures/fig09_aux_sim.py     needs: <results>/eval/aux_{t2,pl,f}/eval_test/preds.npz (encoders before fine-tuning)
# ==========================================================
import argparse, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P, register_fonts, out_dir
ap = argparse.ArgumentParser()
ap.add_argument("--eval-root", default=str(P.results / "eval"))
ap.add_argument("--out", default=str(P.figures_out / "AuxRes_v2.png"))
ap.add_argument("--nx", type=int, default=40); ap.add_argument("--ny", type=int, default=60)
a = ap.parse_args()

register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "mathtext.default": "regular"})
BLUE = LinearSegmentedColormap.from_list("b", ["#f8fafb", "#d5ebf3", "#7fcbe2", "#4a9cc7", "#2f5f95"])
LINE = "#e55100"

def load(task, scale=1.0):
    z = np.load(Path(a.eval_root) / f"aux_{task}" / "eval_test" / "preds.npz"); return z["true"] * scale, z["pred"] * scale

PAN = [("pl", 1.0, "True PL baseline (%)", "Predicted − true (%)", "Fraction per true-PL value"),
       ("f", 1.0, "True detuning (MHz)", "Predicted − true (MHz)", "Fraction per true-detuning value"),
       ("t2", 1e-3, r"True $T_2^*$ ($\mu$s)", r"Predicted − true ($\mu$s)", r"Fraction per true-$T_2^*$ value")]
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.25), gridspec_kw=dict(wspace=0.75, hspace=0.5)); axs = axs.ravel()
for ax, (task, sc, xl, yl, cl), tag in zip(axs, PAN, "abc"):
    y, p = load(task, sc); e = p - y           # y range: 97th percentile of |error|; the rest is clipped into the edge rows
    lim = np.percentile(np.abs(e), 97); xe = np.linspace(y.min(), y.max(), a.nx + 1); ye = np.linspace(-lim, lim, a.ny + 1)
    print(f"({tag}) true-value bin width {(xe[1] - xe[0]):.4g}")
    H = np.histogram2d(y, np.clip(e, -lim + 1e-9, lim - 1e-9), [xe, ye])[0]; H = H / H.sum(1, keepdims=True).clip(1)
    im = ax.pcolormesh(xe, ye, H.T, cmap=BLUE, vmin=0, vmax=np.percentile(H.max(1), 90), rasterized=True)
    ib = np.clip(np.digitize(y, xe) - 1, 0, a.nx - 1); xc = 0.5 * (xe[1:] + xe[:-1])
    q = np.array([np.percentile(e[ib == i], [16, 50, 84]) for i in range(a.nx)])
    ax.plot(xc, q[:, 1], color=LINE, lw=1.2, label="median"); ax.plot(xc, q[:, 0], color=LINE, lw=0.8, ls="--", label="16–84 %"); ax.plot(xc, q[:, 2], color=LINE, lw=0.8, ls="--")
    ax.axhline(0, color="#1f2a33", lw=0.6); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_ylim(-lim, lim)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05); cb.set_label(cl, fontsize=9); cb.ax.tick_params(labelsize=9, width=0.6, length=3)
    if tag == "a": ax.legend(loc="lower left", frameon=False)
ax = axs[3]; y, p = load("t2"); r = (p - y) / y
ax.hist(np.clip(r, -1, 1), bins=np.linspace(-1, 1, 81), weights=np.full(len(r), 1 / len(r)), color="#4a9cc7", edgecolor="white", lw=0.2)
ax.axvline(0, color="#1f2a33", lw=0.6); ax.axvline(np.median(r), color=LINE, lw=1.2)
ax.set_xlabel(r"$(T_{2,pred}^* - T_{2,true}^*)\,/\,T_{2,true}^*$"); ax.set_ylabel("Fraction of traces")
ax.set_xlim(-1, 1); ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
axs[1].yaxis.set_major_locator(MultipleLocator(0.1)); axs[2].xaxis.set_major_locator(MultipleLocator(2))   # tick steps of the 20 x 15 in version
for ax, tag in zip(axs, "abcd"):
    ax.tick_params(labelsize=9, width=0.6, length=3)
    ax.text(-0.04, 1.03, f"({tag})", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, dpi=300, bbox_inches="tight"); fig.savefig(Path(a.out).with_suffix(".pdf"), bbox_inches="tight")
print("->", a.out)
