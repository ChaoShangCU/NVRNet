#!/usr/bin/env python
# ==========================================================
# FIGURE 7 (simhfres.png in the manuscript). Combined hyperfine-prediction figure from training/evaluate_predictor.py output:
#   (a) 13C-count confusion map (row-normalised, %)
#   (b) distribution of the per-trace hyperfine MAE within each true 13C count
#   (c) distribution of the per-spin error |A_pred - A_true| for each true |A| value (full width, below)
#   python figures/fig07_hf_sim.py      needs: <results>/eval/predictor_b50_ft/eval_{test_fix,test_highn_b50} (training/evaluate_predictor.py,
#                                       clean inputs); defaults reproduce the paper figure and HF_v2_combined_rows.{md,tex}
# (a)(b) take true counts < --high-from from the main test set and counts >= --high-from (up to --max-count) from the
# supplementary high-count set (data_v2_test_highn_b50); (c) uses the main test set only.
# (b) --mae e2e: optimal one-to-one matching of predicted and true spins (matched_mae.py), an unmatched
#     spin costs its full |A|, per-trace normalisation max(n_pred, n_true);
#     --mae oracle: first n_true slots.  (c) always uses the first n_true slots.
# ==========================================================
import argparse, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P, register_fonts, out_dir
from training.matched_mae import matched_e2e

def e2e_per_trace(pred, pc, cij, cnt):
    cost, denom = matched_e2e(pred, pc, cij, cnt)
    return np.where(denom > 0, cost / np.maximum(denom, 1), np.nan)   # n_pred = n_true = 0: no error defined

ap = argparse.ArgumentParser()
EV = P.results / "eval" / "predictor_b50_ft"
ap.add_argument("--eval", default=str(EV / "eval_test_fix"))
ap.add_argument("--eval-high", default=str(EV / "eval_test_highn_b50"),
                help="eval output on the high-count supplementary set; used in (a)(b) for counts >= --high-from ('' = main set only)")
ap.add_argument("--high-from", type=int, default=4)
ap.add_argument("--max-count", type=int, default=9)
ap.add_argument("--row-label", default="configs", choices=["traces", "configs"], help="count printed right of each row of (a)")
ap.add_argument("--map-only", action=argparse.BooleanOptionalAction, default=True, help="(a) without cell values and per-row counts, with a colorbar instead (paper figure; --no-map-only prints the values)")
ap.add_argument("--row-table", default=str(P.figures_out / "HF_v2_combined_rows.md"), help="write the per-row statistics of (a) to this path (.md and .tex)")
ap.add_argument("--few-configs", type=int, default=0, help="high-n rows with fewer configurations are listed below (a) as limited statistics (0 = off; say it in the caption)")
ap.add_argument("--out", default=str(P.figures_out / "HF_v2_combined.png"))
ap.add_argument("--mae", default="e2e", choices=["e2e", "oracle"])
ap.add_argument("--mae-max", type=float, default=300.0, help="kHz; larger per-trace MAE goes into the last bin")
ap.add_argument("--bins", type=int, default=10)
ap.add_argument("--err-max", type=float, default=60.0, help="kHz; larger per-spin errors go into the last bin")
ap.add_argument("--err-bin", type=float, default=5.0)
a = ap.parse_args()

register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "mathtext.default": "regular"})
BLUE = LinearSegmentedColormap.from_list("b", ["#f8fafb", "#d5ebf3", "#7fcbe2", "#4a9cc7", "#2f5f95"])
ORANGE = LinearSegmentedColormap.from_list("o", ["#ffffff", "#fff4d9", "#ffd066", "#ffb000", "#f07c00", "#e55100"])

z = np.load(Path(a.eval) / "preds.npz")
cnt, pc, cij, pred = z["count"], z["pred_count"], z["cij10"], z["pred_cij"]
slot = np.arange(10)[None, :]
mt, mp = slot < cnt[:, None], slot < pc[:, None]
if a.mae == "e2e": mae = e2e_per_trace(pred, pc, cij, cnt)
else:              mae = (np.abs(pred - cij) * mt).sum(1) / mt.sum(1)

# (a)(b): counts < high_from from the main test set, counts >= high_from from the supplementary high-count set
cnt_ab, pc_ab, mae_ab, cid_ab = cnt, pc, mae, z["config_id"]
if a.eval_high:
    zh = np.load(Path(a.eval_high) / "preds.npz")
    ch, ph, gh, prh = zh["count"], zh["pred_count"], zh["cij10"], zh["pred_cij"]
    mth, mph = slot < ch[:, None], slot < ph[:, None]
    if a.mae == "e2e": maeh = e2e_per_trace(prh, ph, gh, ch)
    else:              maeh = (np.abs(prh - gh) * mth).sum(1) / mth.sum(1)
    lo, hi = cnt < a.high_from, ch >= a.high_from
    cnt_ab, pc_ab, mae_ab = np.concatenate([cnt[lo], ch[hi]]), np.concatenate([pc[lo], ph[hi]]), np.concatenate([mae[lo], maeh[hi]])
    cid_ab = np.concatenate([z["config_id"][lo], zh["config_id"][hi] + 10 ** 6])
keep = cnt_ab <= a.max_count
cnt_ab, pc_ab, mae_ab, cid_ab = cnt_ab[keep], pc_ab[keep], mae_ab[keep], cid_ab[keep]
rows = np.unique(cnt_ab); cols = rows              # square map; predictions outside the true-count range are not drawn
conf = np.array([[np.mean(pc_ab[cnt_ab == r] == c) for c in cols] for r in rows]) * 100
edges = np.linspace(0, a.mae_max, a.bins + 1)
hist = np.array([np.histogram(np.minimum(mae_ab[cnt_ab == r], a.mae_max - 1e-6), edges)[0] / (cnt_ab == r).sum() for r in rows])
A = np.round(cij[mt]).astype(int); E = np.abs(pred - cij)[mt]
vals = np.unique(A); eedges = np.arange(0, a.err_max + a.err_bin / 2, a.err_bin)
H = np.array([np.histogram(np.minimum(E[A == v], a.err_max - 1e-6), eedges)[0] / (A == v).sum() for v in vals]).T

if a.map_only:                                                   # explicit layout (inches): two equal square maps,
    FW, FH, SQ = 7.4, 6.05, 2.3                                  # colorbars as tall as their maps, (c) spanning both
    fig = plt.figure(figsize=(FW, FH))
    box = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    ax1, cax1 = box(0.75, 3.4, SQ, SQ), box(3.15, 3.4, 0.12, SQ)
    ax2, cax2 = box(4.35, 3.4, SQ, SQ), box(6.75, 3.4, 0.12, SQ)
    ax3, cax3 = box(0.75, 0.6, 5.9, 2.15), box(6.75, 0.6, 0.12, 2.15)
else:
    fig = plt.figure(figsize=(7.0, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 0.72], wspace=0.38, hspace=0.32)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    cax1 = cax2 = cax3 = None

im1 = ax1.imshow(conf / 100, cmap=BLUE, vmin=0, vmax=1, aspect="auto") if a.map_only else ax1.imshow(conf, cmap=BLUE, vmin=0, vmax=100, aspect="auto")
for i in (range(0) if a.map_only else range(len(rows))):
    for j in range(len(cols)):
        if conf[i, j] >= 0.05:
            ax1.text(j, i, f"{conf[i, j]:.1f}%" if len(cols) <= 7 else f"{conf[i, j]:.0f}", ha="center", va="center", fontsize=5.8 if len(cols) <= 7 else 4.6, fontweight="bold",
                     color="white" if conf[i, j] > 55 else "#1f2a33")
for i, r in ([] if a.map_only else enumerate(rows)):            # traces per row, right of the map
    lab = f"{len(np.unique(cid_ab[cnt_ab == r])):,} cfg" if a.row_label == "configs" else f"{(cnt_ab == r).sum():,}"
    ax1.text(len(cols) - 0.42, i, lab, ha="left", va="center", fontsize=6,
             color="#5f676e", clip_on=False)
ax1.set_xticks(range(len(cols)), cols); ax1.set_yticks(range(len(rows)), rows)
ax1.set_xticks(np.arange(-.5, len(cols)), minor=True); ax1.set_yticks(np.arange(-.5, len(rows)), minor=True)
ax1.grid(which="minor", color="white", lw=0.8); ax1.tick_params(which="minor", length=0)
ax1.set_xlabel(r"Predicted $^{13}$C Number"); ax1.set_ylabel(r"True $^{13}$C count" + ("" if a.map_only else " (resolvable band)"))
few = [(r, len(np.unique(cid_ab[cnt_ab == r]))) for r in rows if r >= a.high_from and len(np.unique(cid_ab[cnt_ab == r])) < a.few_configs]
note = f"Rows n=0–{a.high_from - 1}: main test set; n={a.high_from}–{rows[-1]}: high-n test set"
if few: note += "\n" + ", ".join(f"n={r}" for r, _ in few) + ": " + " / ".join(str(k) for _, k in few) + " configurations (limited statistics)"
if not a.map_only:
    ax1.text(0.5, -0.185, note, transform=ax1.transAxes, ha="center", va="top", fontsize=8, color="#5f676e")
if a.map_only:
    cb1 = fig.colorbar(im1, cax=cax1); cb1.set_label("Row fraction")
if a.row_table:
    st = [(r, len(np.unique(cid_ab[cnt_ab == r])), int((cnt_ab == r).sum()), 100 * np.mean(pc_ab[cnt_ab == r] == r),
           100 * np.mean(np.abs(pc_ab[cnt_ab == r] - r) <= 1), "main" if r < a.high_from else "high-n") for r in rows]
    md = ["| true n | test set | configurations | traces | correct count (%) | within one (%) |", "|---|---|---|---|---|---|"]
    md += [f"| {r} | {t} | {c:,} | {n:,} | {d:.1f} | {w:.1f} |" for r, c, n, d, w, t in st]
    tex = ["\\begin{tabular}{rlrrrr}", "\\toprule", "$n$ & test set & configurations & traces & correct (\\%) & within one (\\%) \\\\", "\\midrule"]
    tex += [f"{r} & {t} & {c:,} & {n:,} & {d:.1f} & {w:.1f} \\\\" .replace(",", "{,}") for r, c, n, d, w, t in st]
    tex += ["\\bottomrule", "\\end{tabular}"]
    p = Path(a.row_table); p.parent.mkdir(parents=True, exist_ok=True); open(p.with_suffix(".md"), "w").write("\n".join(md) + "\n"); open(p.with_suffix(".tex"), "w").write("\n".join(tex) + "\n")
    print("->", p.with_suffix(".md"), p.with_suffix(".tex"))

im = ax2.pcolormesh(edges, np.arange(len(rows) + 1) - .5, hist, cmap=ORANGE, vmin=0, vmax=max(0.8, hist.max()),
                    edgecolors="white", linewidth=0.4)
ax2.set_yticks(range(len(rows)), rows); ax2.set_ylim(-.5, len(rows) - .5)
xt = np.arange(0, a.mae_max + 1, 100); ax2.set_xticks(xt, [f"{v:g}" for v in xt[:-1]] + [f"≥{xt[-1]:g}"])
ax2.set_xlabel("Hyperfine MAE (kHz)"); ax2.set_ylabel(r"$^{13}$C count")
if a.map_only: cb = fig.colorbar(im, cax=cax2); cb.set_label("Row fraction")
else: cb = fig.colorbar(im, ax=ax2, pad=0.03, fraction=0.05); cb.set_label(r"Fraction within each $^{13}$C count")

v = vals.astype(float); ge = np.sqrt(v[:-1] * v[1:])             # geometric mid-point edges for the log axis
xedges = np.r_[v[0] ** 2 / ge[0], ge, v[-1] ** 2 / ge[-1]]
im3 = ax3.pcolormesh(xedges, eedges, H, cmap=ORANGE, vmin=0, vmax=max(0.8, H.max()),
                     edgecolors="white", linewidth=0.3)
ax3.set_xscale("log"); ax3.set_xlim(xedges[0], xedges[-1])
xt3 = [t for t in (50, 100, 200, 500, 1000, 2000) if xedges[0] <= t <= xedges[-1]]; ax3.set_xticks(xt3, [str(t) for t in xt3]); ax3.minorticks_off()
yt = np.arange(0, a.err_max + 1, 20); ax3.set_yticks(yt, [f"{v:g}" for v in yt[:-1]] + [f"≥{yt[-1]:g}"])
ax3.set_xlabel(r"True $|A_\parallel|$ (kHz, distinct lattice values)"); ax3.set_ylabel(r"$|A_{pred}-A_{true}|$ (kHz)")
if a.map_only: cb3 = fig.colorbar(im3, cax=cax3); cb3.set_label("Column fraction")
else: cb3 = fig.colorbar(im3, ax=ax3, pad=0.015, fraction=0.03); cb3.set_label(r"Fraction within each $|A_\parallel|$")

if a.map_only:                                                   # panel letters at fixed figure positions
    for t, x, y in (("a", 0.05, 3.4 + SQ), ("b", 3.75, 3.4 + SQ), ("c", 0.05, 2.75)):
        fig.text(x / FW, (y + 0.1) / FH, f"({t})", fontsize=12, fontweight="bold", ha="left", va="bottom")
else:
    for ax, t, dx in ((ax1, "a", -0.16), (ax2, "b", -0.16), (ax3, "c", -0.07)):  # same x in figure coordinates as (a)
        ax.text(dx, 1.03, f"({t})", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
fig.savefig(a.out, dpi=300, bbox_inches="tight"); fig.savefig(Path(a.out).with_suffix(".pdf"), bbox_inches="tight")
print("(a)(b) configurations per true count:", {int(r): int(len(np.unique(cid_ab[cnt_ab == r]))) for r in rows},
      " row sums of (a) (%):", np.round(conf.sum(1), 1).tolist())
print("->", a.out)
