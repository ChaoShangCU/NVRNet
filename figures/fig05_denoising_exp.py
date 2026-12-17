#!/usr/bin/env python
# ==========================================================
# FIGURE 5 (denores.png in the manuscript). Experimental denoising figure for the v2 denoiser: random-K core + adapters fine-tuned on the
# training experiments (training/train_adapters.py), evaluated on the three HELD-OUT NVs of the manuscript.
#   (a-c) one K-sweep average per NV (columns), one curve per row: noisy input with its uncertainty, core alone,
#         core + adapter, fitted reference. Each column is one broken PL axis
#         (broken_axis.py): segments touch, breaks marked by slanted dashes, true-PL ticks, no offsets, the same PL span
#         for the four segments of a column. The trace shown is the K-average (K <= 10) with the --rank-th lowest
#         core+adapter RMSE of that NV.
#   (d)   per-trace RMSE distributions, K <= 10: baseline / core alone / core + adapter
#   (e)   RMSE vs number of averaged sweeps K = 5, 10, ..., 50 (linear axis), the three NVs pooled: median and min–max range
#         as one rectangle per K and curve (the three curves side by side around each K)
#   (d) and (e) share one legend above the two panels; the dashed black line is the uncertainty of the 200-sweep average
#   python figures/fig05_denoising_exp.py          needs: experimental data, weights core + adapters (GPU recommended)
# ==========================================================
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P, register_fonts, out_dir
from models.denoiser import Model
from models.adapters import WrappedModelV2
from inference.experiment_io import load_raw_experiment, k_average_raw, T_GRID
from figures.broken_axis import style_column

ap = argparse.ArgumentParser()
ap.add_argument("--adapters", default=str(P.weight("adapters")), help="adapter weights (adapters_heldout.pt or <train_adapters.py out>/best_adapters.pt)")
ap.add_argument("--raw", default=str(P.experiment_raw)); ap.add_argument("--refs", default=str(P.experiment_refs))
ap.add_argument("--core-ckpt", default=str(P.weight("core")))
ap.add_argument("--k-list", type=int, nargs="+", default=[2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])   # K <= 50: every NV has >= 59 sweeps; K = 2 is drawn (keeps the RNG
                                                                                               # stream of panels a-d) but not plotted in (e)
ap.add_argument("--k-few", type=int, default=10, help="panels (a-d) use K <= this")
ap.add_argument("--rank", type=int, nargs="+", default=[1, 1, 1], help="panels (a-c): show the rank-th best trace of each NV (1 = lowest core+adapter RMSE)")
ap.add_argument("--n-rep", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(P.figures_out / "denores_v2.png"))
a = ap.parse_args()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_NS = torch.from_numpy(T_GRID.astype(np.float32)).to(DEVICE)

core = Model(); st = torch.load(a.core_ckpt, map_location="cpu", weights_only=False); core.load_state_dict(st.get("model", st))

ck = torch.load(a.adapters, map_location="cpu", weights_only=False)
m = WrappedModelV2(core, hid_ch=16); m.front.load_state_dict(ck["model_adapters"]["front"]); m.back.load_state_dict(ck["model_adapters"]["back"])
m.to(DEVICE).eval()

def run_nv(folder):
    """-> dict of arrays over all K-averages of a held-out NV: k, noisy, u, clean, core, adapt [N,200], rmse_{base,core,adapt} [N]"""
    name = os.path.basename(os.path.normpath(folder))
    e = load_raw_experiment(os.path.join(a.raw, name), glob.glob(os.path.join(folder, "ramsey_pl_fit_curve_constrained*.txt"))[0])
    p = k_average_raw(e, a.k_list, a.n_rep, np.random.default_rng(a.seed))
    d = {k: torch.from_numpy(p[k]).to(DEVICE) for k in ("noisy", "u", "ref", "clean")}; out = {"core": [], "adapt": []}
    cmin, cmax = d["clean"].amin(-1, keepdim=True), d["clean"].amax(-1, keepdim=True); span = cmax - cmin
    with torch.no_grad():
        for i in range(0, len(p["k"]), 8192):
            s = slice(i, i + 8192); x = ((d["noisy"][s] - cmin[s]) / span[s]).unsqueeze(1); t = T_NS.expand(x.shape[0], -1)
            yc = m.core(x, t); yc = yc[0] if isinstance(yc, (tuple, list)) else yc
            ya = m(x, d["u"][s].unsqueeze(1), (d["ref"][s] - cmin[s, 0]) / span[s, 0], t)
            out["core"].append((yc[:, 0] * span[s] + cmin[s]).cpu().numpy()); out["adapt"].append((ya[:, 0] * span[s] + cmin[s]).cpu().numpy())
    r = dict(k=p["k"], noisy=p["noisy"], u=p["u"], clean=p["clean"], core=np.concatenate(out["core"]), adapt=np.concatenate(out["adapt"]), n_val=len(e["S"]))
    for key, y in (("base", r["noisy"]), ("core", r["core"]), ("adapt", r["adapt"])): r["rmse_" + key] = np.sqrt(((y - r["clean"]) ** 2).mean(-1))
    return name, r

names, R = zip(*[run_nv(f) for f in sorted(glob.glob(os.path.join(a.refs, "test", "*GHz_Ramsey*/")))])

# ---------- figure ----------
register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "mathtext.default": "regular"})
C = dict(adapt="#1f77b4", noisy="#e8474c", clean="#ff7f0e", core="#2ca02c")   # noisy red, reference orange, core green, core+adapter blue
FW, FH, H0 = 7.0, 8.3, 5.6                                       # (d)(e) keep their v1 size in inches; the 4 x 3 grid sits above them
fig = plt.figure(figsize=(FW, FH)); y_ = lambda v: v * H0 / FH  # y_: old figure fraction -> new figure fraction
gt = fig.add_gridspec(4, 3, left=0.105, right=0.985, top=1 - 0.62 / FH, bottom=3.78 / FH, wspace=0.30, hspace=0)
gb = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=y_(0.525), bottom=y_(0.085), wspace=0.22, width_ratios=[1, 1.45])
ROWS = (("noisy", "noisy input"), ("core", "core only"), ("adapt", "core + adapter"), ("clean", "reference"))   # input -> outputs -> reference, read top-down
t_us = T_GRID / 1000; print("panel  experiment                  K  rmse noisy / core / core+adapter   mean u")
for i, (n, r) in enumerate(zip(names, R)):
    few = np.flatnonzero((r["k"] <= a.k_few) & (r["k"] >= 5)); srt = few[r["rmse_adapt"][few].argsort()]; j = srt[a.rank[i] - 1]   # K = 2 only feeds panel (e)
    print(f"     {n}: best 5 (K, noisy, core, core+adapter): " + "; ".join(f"{r['k'][q]} {r['rmse_base'][q]:.2f} {r['rmse_core'][q]:.2f} {r['rmse_adapt'][q]:.3f}" for q in srt[:5]))
    col_axes, col_rng = [], []
    for row, (key, lab) in enumerate(ROWS):                     # one broken PL axis per column: true PL, no offsets, shared t axis
        ax = fig.add_subplot(gt[row, i]); y = r[key][j]
        if key == "noisy":
            ax.errorbar(t_us, y, yerr=r["u"][j], color=C["noisy"], lw=0.6, elinewidth=0.4, capsize=1.0, alpha=0.75)
            lo, hi = (y - r["u"][j]).min(), (y + r["u"][j]).max()                # error bars inside the segment
        else:
            ax.plot(t_us, y, color=C[key], lw=1.2); lo, hi = y.min(), y.max()
        col_axes.append(ax); col_rng.append((lo, hi))
        ax.set_xlim(-0.3, 10.3); ax.set_xticks([0, 5, 10])
        if row == 3: ax.set_xlabel("t (µs)")
        if i == 0: ax.set_ylabel(lab, color=C[key], fontsize=9)
        if row == 0:
            ax.set_title(f"NV {i + 1}", fontsize=10, pad=4)
            ax.text(-0.04, 1.04, f"({'abc'[i]})", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
    span = style_column(col_axes, col_rng)
    print(f"({'abc'[i]})    {n:26s} {r['k'][j]:2d}  {r['rmse_base'][j]:.3f} / {r['rmse_core'][j]:.3f} / {r['rmse_adapt'][j]:.3f}   {r['u'][j].mean():.3f}   PL span {span:.2f}")
fig.text(0.008, (1 - 0.62 / FH + 3.78 / FH) / 2, "PL (%)", rotation=90, ha="left", va="center", fontsize=11)

KEYS = (("base", C["noisy"], "noisy baseline", "s", "--"), ("adapt", C["adapt"], "core + adapter", "o", "-"), ("core", C["core"], "core only", "^", "-"))
ax = fig.add_subplot(gb[0, 0]); print("\n(d) median RMSE, K <= %d:  baseline / core / core+adapter" % a.k_few)
for i, (n, r) in enumerate(zip(names, R)):
    few = (r["k"] <= a.k_few) & (r["k"] >= 5)          # K = 2 only feeds panel (e)
    for key, col, *_ in KEYS:
        v = ax.violinplot([r["rmse_" + key][few]], positions=[i], widths=0.85, showmedians=True, showextrema=False)
        for b in v["bodies"]: b.set_facecolor(col); b.set_edgecolor(col); b.set_alpha(0.35)
        v["cmedians"].set_color(col); v["cmedians"].set_linewidth(1.4)
    print(f"    NV{i + 1} {n:26s} n={few.sum()}  " + " / ".join(f"{np.median(r['rmse_' + k][few]):.3f}" for k in ("base", "core", "adapt")))
ax.set_xticks(range(len(names))); ax.set_xticklabels([f"NV {i + 1}" for i in range(len(names))]); ax.set_ylabel("RMSE in PL (%)"); ax.set_ylim(0, 5)   # as in the v1 figure; the baseline tail (up to ~11 pp at K = 5) is cut, see (e)
ax.text(0.03, 0.96, "(d)", transform=ax.transAxes, ha="left", va="top", fontsize=12, fontweight="bold")

# (e) RMSE vs K (multiples of 5 only): median line + min-max band, pooled over the NVs that have >= K sweeps (NV3: 59, NV2: 100, NV1: 200;
#     with K <= 50 all three NVs enter every point)
ax = fig.add_subplot(gb[0, 1]); ks = [k for k in a.k_list if k % 5 == 0 and any(k <= r["n_val"] for r in R)]; print("\n(e) K: median [min, max], pooled over the NVs with >= K sweeps")
BW = 1.1                                                         # (e) rectangle width in K units; curves offset by -BW, 0, +BW
for s_, (key, col, lab, mk, ls) in enumerate(KEYS):
    q = np.array([[f(np.concatenate([r["rmse_" + key][r["k"] == k] for r in R if r["n_val"] >= k]))
                   for f in (np.median, np.min, np.max)] for k in ks])
    x = np.asarray(ks, float) + (s_ - 1) * BW
    ax.bar(x, q[:, 2] - q[:, 1], bottom=q[:, 1], width=BW, color=col, alpha=0.25, edgecolor=col, linewidth=0.6, zorder=2)
    ax.plot(x, q[:, 0], ls, zorder=3, color=col, marker=mk, ms=4.5, lw=1.2, label=lab)
    print(f"    {lab:15s} " + "  ".join(f"{k}: {m:.2f} [{lo:.2f}, {hi:.2f}]" for k, (m, lo, hi) in zip(ks, q)))
ax.axhline(0.7, color="black", ls="--", lw=1.6, zorder=4)          # reference-curve uncertainty (0.5-1.0 pp), in the shared legend
ax.set_xticks([5, 10, 20, 30, 40, 50]); ax.set_xlim(2.5, 53)
ax.set_xlabel("Averaged sweeps input per inference"); ax.set_ylabel("RMSE in PL (%)"); ax.set_ylim(0, None)
ax.text(0.98, 0.96, "(e)", transform=ax.transAxes, ha="right", va="top", fontsize=12, fontweight="bold")
# one legend for (d) and (e), centred above both panels
fig.legend(handles=[plt.Line2D([], [], ls=ls, color=c, marker=mk, ms=4.5, lw=1.2, label=l) for _, c, l, mk, ls in KEYS]
           + [Patch(facecolor="#8a9299", alpha=0.3, label="min–max range"),
              plt.Line2D([], [], ls="--", color="black", lw=1.6, label="200-averaged uncertainty")],
           loc="upper center", bbox_to_anchor=(0.53, y_(0.59)), ncol=5, frameon=False, columnspacing=0.9, handlelength=1.9, handletextpad=0.4, fontsize=8.5)
Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, dpi=300); fig.savefig(Path(a.out).with_suffix(".pdf"))
print(f"\nNV 1-3 = {names}\n-> {a.out}")
