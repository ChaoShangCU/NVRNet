#!/usr/bin/env python
# ==========================================================
# FIGURE 8 (hfresexp.png in the manuscript; drawn as hfresexp_v3 = Fig. 8 with the refit3 curves) + NV 4-8 supplement,
# degeneracy_nv3, t2_exp_v2, Tables II (v2, v3), S, I (tex), from the experimental pipeline (inference/run_experiments.py ->
# <results>/exp_pipeline_b50) and the refits (figures/fit_ref_t2.py, figures/refit3.py):
#   python figures/fig08_hf_exp.py            needs: experimental data, core weights, <results>/{exp_pipeline_b50, refit3.json,
#                                             ref_t2_refit.json, ref_t2_refit_fixedf.json, table_I_full.csv}
# Description of the outputs (names as in the development history):
#   hfresexp_v2      : NV 1-3 (the held-out NVs of Table I), layout of denores_v2: (a-c) time domain, one curve per panel -- all-sweep average of the raw
#                      data (+- 1 sigma, delta method) with the unified refit (figures/fit_ref_t2.py) dashed, the denoised
#                      trace and the forward reconstruction of ONE example input per NV = the K-average (of the 4000 K = 5 / 10
#                      inputs of the pipeline) whose reconstruction has the lowest RMSE_FFT; column titles K, n, couplings
#                      (weak, < 90 kHz, in parentheses); (d-f) normalised FFT magnitudes, vertically offset (reference = the raw average).
#                      (a-c) and the supp time panels: one broken PL axis per column (figures/broken_axis.py: segments
#                      touch, breaks marked by slanted dashes, true-PL ticks, the same PL span for all segments of a column).
#   hfresexp_v2_supp : NV 4-8, 5 rows x 2 cols (time: the three curves as one broken PL axis; FFT overlaid), NV 7 marked
#                      unresolved (grey dashed frame).
#   degeneracy_nv3   : FFT of the NV 3 raw average with the line positions of the two readings of its spectrum:
#                      three lines 1:1:1 (f_eff = 4.0 MHz, no 13C) and four lines 1:2:2:1 (f0 = 5.085 MHz + a 13C with
#                      |A| ~ A_N); the line at f0 + A_N + A/2 ~ 8.3 MHz only exists in the second.
#   t2_exp_v2        : network T2* (median, 16-84 %) vs unified classical refit (+- 1 sigma), y = x guides.
#   auxiresexp_v2    : Fig. 10 (no guide lines), (a) = t2_exp_v2 points with the Spearman rho, (b) network PL_inf (median [16, 84 %] over all inputs)
#                      vs measured PL_inf (all-sweep average, tau >= 8 us, mean +- std).
#   table_II_v2.csv/.tex (NV 1-3: K, n, |A|, RMSE_FFT and PL_inf of the Fig. 8 example input), table_S_v2.csv/.tex
#   (NV 4-8: modal count and median couplings over the inputs), table_I_full.tex.
# Refit values: fixed-f0 fit (ref_t2_refit_fixedf.json) except 11_40 (no clear FFT centre), 01_59 (fixing f0 = 5.5
# degrades the fit, residual 0.51 -> 1.07 pp; the free fit puts the centre at 5.38) and 12_54 / 17_09 at 2.23500 GHz
# (NV 3 / NV 6: fixing f0 at the centre of the three strong lines excludes the 13C with |A| ~ A_N that the free fit,
# the BIC and the fourth line at ~8.3 MHz require) and 17_23 (NV 2: family-G 13C, |A| ~ 2.55 MHz; the free fit has f0 = 4.70
# instead of the apparent centre 3.90, BIC -236 vs -33, lines at ~1.0, 3.15 and 7.9 / 8.4 MHz): these five use the free fit.
# ==========================================================
import argparse, csv, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P, register_fonts, out_dir
R = P.results
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(P.experiment_raw)); ap.add_argument("--refs", default=str(P.experiment_refs))
ap.add_argument("--core-ckpt", default=str(P.weight("core")))
ap.add_argument("--table-i", default=str(P.results / "table_I_full.csv"))
ap.add_argument("--k-show", type=int, default=10, help="K of the displayed denoised K-average")
ap.add_argument("--n-rep", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pipe", default="exp_pipeline_b50", help="pipeline output directory under <results>")
ap.add_argument("--refit3", default=str(P.results / "refit3.json"), help="Fig. 8 (a)-(c): draw the uniform refit (f0 free, BIC-selected n; refit3.json) instead of ref_t2_refit*.json")
ap.add_argument("--fig8-name", default="hfresexp_v3", help="file stem of Fig. 8")
ap.add_argument("--weak-khz", type=float, default=0.0, help="Fig. 8 titles: couplings below this are shown in parentheses (0 = none)")
ap.add_argument("--fig-dir", default=str(P.figures_out)); ap.add_argument("--table-dir", default=str(P.figures_out))
a = ap.parse_args()
FIGD, TABD = Path(a.fig_dir), Path(a.table_dir); FIGD.mkdir(parents=True, exist_ok=True); TABD.mkdir(parents=True, exist_ok=True)

PIPE = json.load(open(R / a.pipe / "summary.json")); S = PIPE["experiments"]; PA = PIPE["args"]
FIX = {r["experiment"]: r for r in json.load(open(R / "ref_t2_refit_fixedf.json"))}
FREE = {r["experiment"]: r for r in json.load(open(R / "ref_t2_refit.json"))}
USE_FREE = {"2.23462GHz_Ramsey11_40", "2.23506GHz_Ramsey01_59", "2.23500GHz_Ramsey12_54", "2.23500GHz_Ramsey17_09", "2.23453GHz_Ramsey17_23"}
ORDER = ["2.23303GHz_Ramsey12_38", "2.23453GHz_Ramsey17_23", "2.23500GHz_Ramsey12_54", "2.23462GHz_Ramsey11_40",
         "2.23468GHz_Ramsey17_09", "2.23500GHz_Ramsey17_09", "2.23505GHz_Ramsey23_49", "2.23506GHz_Ramsey01_59"]
S = {r["experiment"]: r for r in S}
def refit(name):
    r = (FREE if name in USE_FREE else FIX)[name]; n = r.get("used_n13", r["chosen_n13"]); f = r["fits"][n]   # used_n13: see Fit_ref_t2_v2.USE_N
    return f["t2_us"], f["t2_sigma"], n, f["A_MHz"], f["rmse"]
def refit_curve(name, t_us):
    """chosen unified refit evaluated on t_us (model of figures/fit_ref_t2.py, p = [C, T2, f0, aN, B(3), phi(3), A(nA)])"""
    r = (FREE if name in USE_FREE else FIX)[name]; p = np.asarray(r["fits"][r.get("used_n13", r["chosen_n13"])]["p"])
    env = np.exp(-(t_us / p[1]) ** 2)
    for Ai in p[10:]: env = env * np.cos(np.pi * Ai * t_us)
    return p[0] - env * sum(p[4 + m] * np.cos(2 * np.pi * (p[2] + (m - 1) * p[3]) * t_us + p[7 + m]) for m in range(3))

R3 = {v["name"]: v for v in json.load(open(a.refit3)).values()} if a.refit3 else {}
def refit_curve_fig8(name, t_us):
    """Fig. 8 refit curve: the uniform refit (--refit3, fit with n = bic_n; same model and p layout) if given, else refit_curve"""
    if name not in R3: return refit_curve(name, t_us)
    r = R3[name]; p = np.asarray(r["fits"][r["bic_n"]]["p"]); env = np.exp(-(t_us / p[1]) ** 2)
    for Ai in p[10:]: env = env * np.cos(np.pi * Ai * t_us)
    return p[0] - env * sum(p[4 + m] * np.cos(2 * np.pi * (p[2] + (m - 1) * p[3]) * t_us + p[7 + m]) for m in range(3))

register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "mathtext.default": "regular"})
C_REF, C_FIT, C_DEN, C_REC, GREY = "#ff7f0e", "#c2570a", "#2ca02c", "#1f77b4", "#8a9299"   # reference orange (refit: darker dashed), core output green, reconstruction blue

# ---------- representative denoised K-average per NV (random-K core, as in the pipeline) ----------
from simulation.ramsey_fast import ramsey_probability
from inference.experiment_io import load_raw_experiment, k_average_raw, T_GRID
from figures.broken_axis import style_column
from models.denoiser import Model
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); T = torch.from_numpy(T_GRID.astype(np.float32)).to(DEV)
core = Model()
st = torch.load(a.core_ckpt, map_location="cpu", weights_only=False); core.load_state_dict(st.get("model", st)); core.to(DEV).eval()

@torch.no_grad()
def denoised_trace(name):
    """median-RMSE denoised K-average (K = --k-show) of an experiment -> (trace [200], rmse,
    all-sweep average [200], its 1-sigma [200], number of sweeps)"""
    folder = (glob.glob(os.path.join(a.refs, "train", name)) + glob.glob(os.path.join(a.refs, "test", name)))[0]
    e = load_raw_experiment(os.path.join(a.raw, name), glob.glob(os.path.join(folder, "ramsey_pl_fit_curve_constrained*.txt"))[0])
    p = k_average_raw(e, [a.k_show], a.n_rep, np.random.default_rng(a.seed))
    x = torch.from_numpy(p["noisy"]).to(DEV); c = torch.from_numpy(p["clean"]).to(DEV)
    lo, hi = c.amin(-1, keepdim=True), c.amax(-1, keepdim=True); sp = hi - lo
    y = core(((x - lo) / sp).unsqueeze(1), T.expand(len(x), -1)); y = y[0] if isinstance(y, (tuple, list)) else y
    y = (y[:, 0] * sp + lo).cpu().numpy()
    rmse = np.sqrt(((y - p["clean"]) ** 2).mean(-1)); j = int(np.argsort(rmse)[len(rmse) // 2])
    n = len(e["S"]); full = k_average_raw(e, [n], 1, np.random.default_rng(a.seed))      # K = n: every sweep once
    return y[j], float(rmse[j]), full["noisy"][0], full["u"][0], n

DEN, AVG = {}, {}
for name in ORDER:
    DEN[name], r, *AVG[name] = denoised_trace(name)
    print(f"{name}: {AVG[name][2]} sweeps, mean 1-sigma of the average {AVG[name][1].mean():.3f} pp, refit rmse vs average "
          f"{np.sqrt(((refit_curve(name, T_GRID / 1000) - AVG[name][0]) ** 2).mean()):.3f} pp; denoised K={a.k_show} median RMSE {r:.3f} pp")

# ---------- example input per NV 1-3 (Fig. 8, Table II): the pipeline K-average with the lowest RMSE_FFT ----------
# RMSE_FFT as in inference/run_experiments.py (max-normalised FFT magnitude of the mean-removed trace vs the reference fit),
# computed for all inputs from the stored predictions; the input itself is regenerated from the pipeline's draws
# (same seed, same experiment order, k_average_raw) and denoised again, checked against the stored rmse_core.
WEAK = a.weak_khz                                                # kHz: couplings below are shown in parentheses
fftmax = lambda y: (lambda m: m / m.max())(np.abs(np.fft.rfft(y - y.mean())))
def reconstruct(pl, f_c, A_kHz, t2_ns):
    p = ramsey_probability(T_GRID / 1000, PA["f_art"], np.asarray(A_kHz) / 1000, A_N=PA["a_n"], omega=PA["rabi"],
                           t_pulse=PA["t_pulse"] / 1000, delta_c=f_c - PA["f_art"], t2=t2_ns / 1000)
    return pl + (100 - pl) * (1 - p)
@torch.no_grad()
def denoise_rows(noisy, clean):
    x = torch.from_numpy(noisy).to(DEV); c = torch.from_numpy(clean).to(DEV); lo, hi = c.amin(-1, keepdim=True), c.amax(-1, keepdim=True); sp = hi - lo
    y = core(((x - lo) / sp).unsqueeze(1), T.expand(len(x), -1)); y = y[0] if isinstance(y, (tuple, list)) else y
    return (y[:, 0] * sp + lo).cpu().numpy()
EX = {}
for name in ORDER[:3]:
    z = np.load(R / a.pipe / f"{name}.npz"); r = S[name]; fr = fftmax(z["reference"])
    recs = [reconstruct(z["pl"][i], r["f_center"], z["cij"][i][:z["count"][i]], z["t2"][i]) for i in range(len(z["k"]))]
    e = np.array([np.sqrt(((fftmax(x) - fr) ** 2).mean()) for x in recs]); i = int(e.argmin()); n = int(z["count"][i])
    EX[name] = dict(idx=i, K=int(z["k"][i]), n=n, A=[float(v) for v in z["cij"][i][:n]], pl=float(z["pl"][i]), t2=float(z["t2"][i]),
                    rmse_fft=float(e[i]), rec=recs[i], rmse_core=float(z["rmse_core"][i]))
rng = np.random.default_rng(PA["seed"])                         # replay the pipeline's K-average draws, experiment by experiment
for folder in sorted(glob.glob(os.path.join(a.refs, "train", PA["experiments"] + "/")) + glob.glob(os.path.join(a.refs, "test", PA["experiments"] + "/")),
                     key=lambda f: os.path.basename(os.path.normpath(f))):
    name = os.path.basename(os.path.normpath(folder))
    e = load_raw_experiment(os.path.join(a.raw, name), glob.glob(os.path.join(folder, "ramsey_pl_fit_curve_constrained*.txt"))[0])
    p = k_average_raw(e, PA["k_list"], PA["n_rep"], rng)
    if name in EX:
        x = EX[name]; i = x["idx"]; assert p["k"][i] == x["K"]
        x["den"] = denoise_rows(p["noisy"][i:i + 1], p["clean"][i:i + 1])[0]; d = float(np.sqrt(((x["den"] - p["clean"][i]) ** 2).mean()))
        print(f"{name}: example input {i} (K = {x['K']}), n = {x['n']}, A = {np.round(x['A'], 0).tolist()} kHz, RMSE_FFT = {x['rmse_fft']:.3f}; "
              f"denoised RMSE {d:.4f} pp (pipeline {x['rmse_core']:.4f})")
        assert abs(d - x["rmse_core"]) < 0.01
def coup(A, sep=", "): return sep.join(f"({v:.0f})" if v < WEAK else f"{v:.0f}" for v in A)

def pl_inf(name):
    """late-time (fully dephased) PL of the forward reconstruction, L + (100 - L)(1 - <P>): the baseline of the time-domain panels
    (NV 1-3: of the example input; NV 4-8: median L and couplings of the modal count)"""
    r = S[name]; z = np.load(R / a.pipe / f"{name}.npz")
    L, A = (EX[name]["pl"], EX[name]["A"]) if name in EX else (float(np.median(z["pl"][z["count"] == r["count_mode"]])), r["A_kHz"])
    P = float(ramsey_probability(np.array([50.0]), PA["f_art"], np.asarray(A) / 1000, A_N=PA["a_n"], omega=PA["rabi"],
                                 t_pulse=PA["t_pulse"] / 1000, delta_c=r["f_center"] - PA["f_art"], t2=1e-3)[0])
    return L + (100 - L) * (1 - P)
def pl_meas(name): return float(AVG[name][0][T_GRID >= 8000].mean())   # measured counterpart: all-sweep average, tau >= 8 us

# ---------- shared panel pair ----------
FREQ = np.fft.rfftfreq(200, 0.05)
BAND = (FREQ >= 0.5) & (FREQ <= 9.5)   # the raw averages carry slow drift (< 0.5 MHz) and an even/odd-point offset of 0.2-1.0 pp
fftn = lambda y: (lambda m: m / m[BAND].max())(np.abs(np.fft.rfft(y - y.mean())))   # (Nyquist bin); neither sets the scale

def ann_text(r):
    n, A = r["count_mode"], r["A_kHz"]
    s = f"$\\delta_c$ = {r['delta_c']:+.2f} MHz\nn = {n}"
    return s + (": " + ", ".join(f"{x:.0f}" for x in A) + " kHz" if n else "") + f"\n{AVG[r['experiment']][2]} sweeps" 

def draw_pair(ax_t, ax_f, name, title):
    z = np.load(R / a.pipe / f"{name}.npz"); r = S[name]
    t = z["t_ns"] / 1000; rec, den = z["reconstruction"], DEN[name]; ref, sig, _ = AVG[name]
    ax_t.fill_between(t, ref - sig, ref + sig, color=C_REF, alpha=0.3, lw=0)
    ax_t.plot(t, ref, color=C_REF, lw=0.7); ax_t.plot(t, den, color=C_DEN, lw=0.8, alpha=0.85)
    ax_t.plot(t, rec, color=C_REC, lw=1.0, alpha=0.9)
    ax_t.plot(t, refit_curve(name, t), color=C_FIT, lw=1.0, ls=(0, (3, 2)), zorder=4)
    ax_t.set_title(title, fontsize=9, pad=3)
    ax_t.text(0.03, 0.97, ann_text(r), transform=ax_t.transAxes, va="top", ha="left", fontsize=6.5, zorder=5,
              bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.2))
    ax_t.set_xlim(0, 10); ax_t.set_xticks([0, 5, 10])
    for y, c, lw, al in ((ref, C_REF, 1.2, 1.0), (den, C_DEN, 0.8, 0.85), (rec, C_REC, 1.0, 0.9)):   # reference = raw average
        ax_f.plot(FREQ, fftn(y), color=c, lw=lw, alpha=al)
    ax_f.set_xlim(0, 10); ax_f.set_xticks([0, 2, 4, 6, 8, 10]); ax_f.set_ylim(0, 1.12)
    return r

def panel_label(ax, t): ax.text(-0.08, 1.04, f"({t})", transform=ax.transAxes, fontsize=12, fontweight="bold",
                                ha="right", va="bottom")
def fig_legend(fig, y=1.0):
    from matplotlib.patches import Patch
    h = [(Patch(facecolor=C_REF, alpha=0.3, lw=0), plt.Line2D([], [], color=C_REF, lw=1.0)),
         plt.Line2D([], [], color=C_FIT, lw=1.2, ls=(0, (3, 2))), plt.Line2D([], [], color=C_DEN, lw=1.6),
         plt.Line2D([], [], color=C_REC, lw=1.6)]
    l = ["all-sweep average (±1 σ)", "experimental fit", "denoised trace", "reconstruction from prediction"]
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, y), ncol=2, frameon=False, columnspacing=1.5, fontsize=9)

# ---------- Fig. 8: NV 1-3 ----------
# layout of denores_v2 (a-c): one curve per panel, own PL axis, shared t axis per column, row names in the curve colour;
# (d-f) FFT magnitudes stacked with a vertical offset of 1.2 (same order, top to bottom)
import matplotlib.ticker
FW, FH = 7.0, 7.25
fig = plt.figure(figsize=(FW, FH))
gt = fig.add_gridspec(3, 3, left=0.105, right=0.985, top=1 - 0.80 / FH, bottom=3.05 / FH, wspace=0.30, hspace=0)
gf = fig.add_gridspec(1, 3, left=0.105, right=0.985, top=2.45 / FH, bottom=0.45 / FH, wspace=0.30)
ROWS8 = (("avg", "all-sweep average", C_REF), ("den", "denoised", C_DEN), ("rec", "reconstruction", C_REC))
for i, name in enumerate(ORDER[:3]):
    z = np.load(R / a.pipe / f"{name}.npz"); r = S[name]; t = z["t_ns"] / 1000
    ref, sig, nsw = AVG[name]; x = EX[name]; Y = dict(avg=ref, den=x["den"], rec=x["rec"]); col_axes, col_rng = [], []
    for row, (key, lab, col) in enumerate(ROWS8):
        ax = fig.add_subplot(gt[row, i]); y = Y[key]
        if key == "avg":
            ax.fill_between(t, ref - sig, ref + sig, color=C_REF, alpha=0.3, lw=0); ax.plot(t, ref, color=C_REF, lw=0.7)
            fit = refit_curve_fig8(name, t); ax.plot(t, fit, color=C_FIT, lw=1.0, ls=(0, (3, 2)), zorder=4)
            print(f"Fig. 8 NV {i + 1}: refit RMSE vs all-sweep average {np.sqrt(((fit - ref) ** 2).mean()):.4f} pp (ref_t2_refit*.json: {np.sqrt(((refit_curve(name, t) - ref) ** 2).mean()):.4f} pp)")
            lo, hi = min((ref - sig).min(), fit.min()), max((ref + sig).max(), fit.max())
        else:
            ax.plot(t, y, color=col, lw=1.2); lo, hi = y.min(), y.max()
        col_axes.append(ax); col_rng.append((lo, hi))
        ax.set_xlim(-0.3, 10.3); ax.set_xticks([0, 5, 10])
        if row == 2: ax.set_xlabel("t (µs)")
        if i == 0: ax.set_ylabel(lab, color=col, fontsize=9)
        if row == 0:
            ax.set_title(f"NV {i + 1}",
                         fontsize=9, pad=5, linespacing=1.3)      # delta_c, sweep counts, RMSE_FFT: Table II
            ax.text(-0.04, 1.06, f"({'abc'[i]})", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
    print(f"Fig. 8 NV {i + 1}: PL span {style_column(col_axes, col_rng):.2f} pp")
    ax = fig.add_subplot(gf[0, i])
    for k, (key, lab, col) in enumerate(ROWS8):
        off = 1.2 * (2 - k); ax.axhline(off, color=GREY, lw=0.5, ls=":", zorder=1)
        ax.plot(FREQ, fftn(Y[key]) + off, color=col, lw=1.0)
    ax.set_xlim(0, 10); ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_ylim(-0.05, 3.55); ax.set_yticks([]); ax.set_xlabel("f (MHz)")
    if i == 0: ax.set_ylabel("FFT mag. (norm., offset)")
    ax.text(-0.04, 1.02, f"({'def'[i]})", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
fig.text(0.008, (1 - 0.80 / FH + 3.05 / FH) / 2, "PL (%)", rotation=90, ha="left", va="center", fontsize=11)
from matplotlib.patches import Patch
fig.legend([(Patch(facecolor=C_REF, alpha=0.3, lw=0), plt.Line2D([], [], color=C_REF, lw=1.0)),
            plt.Line2D([], [], color=C_FIT, lw=1.2, ls=(0, (3, 2))), plt.Line2D([], [], color=C_DEN, lw=1.6), plt.Line2D([], [], color=C_REC, lw=1.6)],
           ["all-sweep average (±1 σ)", "experimental fit", "denoised trace", "reconstruction from prediction"],
           loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, columnspacing=1.5, handlelength=1.6, fontsize=9)
fig.savefig(FIGD / f"{a.fig8_name}.png", dpi=300); fig.savefig(FIGD / f"{a.fig8_name}.pdf"); plt.close(fig)

# ---------- Fig. S: NV 4-8 ----------
# time panel of each NV = one broken PL axis (average + refit / denoised / reconstruction, top -> bottom), FFT overlaid
SH = 13.0
fig = plt.figure(figsize=(7.0, SH))
go = fig.add_gridspec(5, 2, left=0.115, right=0.985, top=1 - 0.75 / SH, bottom=0.5 / SH, wspace=0.28, hspace=0.62, width_ratios=[1, 1])
ROWSS = (("avg", "average", C_REF), ("den", "denoised", C_DEN), ("rec", "reconstr.", C_REC))
for i, name in enumerate(ORDER[3:]):
    nv = i + 4; z = np.load(R / a.pipe / f"{name}.npz"); r = S[name]; t = z["t_ns"] / 1000
    ref, sig, nsw = AVG[name]; Y = dict(avg=ref, den=DEN[name], rec=z["reconstruction"])
    gs = go[i, 0].subgridspec(3, 1, hspace=0); col_axes, col_rng = [], []
    for row, (key, lab, col) in enumerate(ROWSS):
        ax = fig.add_subplot(gs[row, 0])
        if key == "avg":
            ax.fill_between(t, ref - sig, ref + sig, color=C_REF, alpha=0.3, lw=0); ax.plot(t, ref, color=C_REF, lw=0.7)
            fit = refit_curve(name, t); ax.plot(t, fit, color=C_FIT, lw=1.0, ls=(0, (3, 2)), zorder=4)
            lo, hi = min((ref - sig).min(), fit.min()), max((ref + sig).max(), fit.max())
        else:
            ax.plot(t, Y[key], color=col, lw=1.0); lo, hi = Y[key].min(), Y[key].max()
        col_axes.append(ax); col_rng.append((lo, hi)); ax.set_xlim(0, 10); ax.set_xticks([0, 5, 10])
        ax.set_ylabel(lab, color=col, fontsize=7, labelpad=2); ax.tick_params(axis="y", labelsize=7)
        if row == 0:
            title = f"NV {nv}" + (" (strong-flag 0.87, unresolved)" if nv == 7 else "")
            ax.set_title(title, fontsize=9, pad=4)                # delta_c, couplings and sweep counts: Table S
            panel_label(ax, "acegi"[i])
    print(f"Fig. S NV {nv}: PL span {style_column(col_axes, col_rng):.2f} pp")
    if i == 4: col_axes[-1].set_xlabel("t (µs)")
    ax_f = fig.add_subplot(go[i, 1])
    for y, c, lw, al in ((ref, C_REF, 1.2, 1.0), (Y["den"], C_DEN, 0.8, 0.85), (Y["rec"], C_REC, 1.0, 0.9)):   # reference = raw average
        ax_f.plot(FREQ, fftn(y), color=c, lw=lw, alpha=al)
    ax_f.set_xlim(0, 10); ax_f.set_xticks([0, 2, 4, 6, 8, 10]); ax_f.set_ylim(0, 1.12); ax_f.set_ylabel("FFT mag. (norm.)")
    panel_label(ax_f, "bdfhj"[i])
    if i == 4: ax_f.set_xlabel("f (MHz)")
    if nv == 7:
        for ax in col_axes + [ax_f]:
            for sp in ax.spines.values(): sp.set_color(GREY); sp.set_linestyle((0, (4, 3))); sp.set_linewidth(1.2)
fig.text(0.008, 0.5, "PL (%)", rotation=90, ha="left", va="center", fontsize=11)
fig_legend(fig, 1.0)
fig.savefig(FIGD / "hfresexp_v2_supp.png", dpi=300); fig.savefig(FIGD / "hfresexp_v2_supp.pdf"); plt.close(fig)

# ---------- Fig. 9a: network vs refit T2* ----------
net = np.array([S[n]["t2_ns"] for n in ORDER]) / 1000           # median, 16, 84
rf = np.array([refit(n)[:2] for n in ORDER])                    # t2_us, sigma
fig, ax = plt.subplots(figsize=(3.5, 3.4))
hi = max(rf[:, 0].max(), net[:, 2].max()) * 1.12; xx = np.array([0, hi])
ax.plot(xx, xx, "--", color="#4a4f54", lw=1.0, label="y = x")
klo, khi = (round(float(v), 1) for v in ((net[:, 0] / rf[:, 0]).min(), (net[:, 0] / rf[:, 0]).max()))
ax.plot(xx, klo * xx, "--", color="#b6bcc2", lw=0.9, label=f"y = {klo}x, y = {khi}x")
ax.plot(xx, khi * xx, "--", color="#b6bcc2", lw=0.9)
ax.errorbar(rf[:, 0], net[:, 0], xerr=rf[:, 1], yerr=[net[:, 0] - net[:, 1], net[:, 2] - net[:, 0]],
            fmt="o", color=C_REC, ms=4, capsize=2, lw=0.9, zorder=3)
for i in range(8):                                               # NV 1 and NV 7 nearly coincide; label NV 1 to the left
    dx, dy = (-11, 3) if i == 0 else (5, 3)
    ax.annotate(f"{i + 1}", (rf[i, 0], net[i, 0]), textcoords="offset points", xytext=(dx, dy), fontsize=7)
ratio = net[:, 0] / rf[:, 0]
ax.text(0.03, 0.97, f"network $T_2^*$ biased high by {ratio.min():.1f}–{ratio.max():.1f}×;\nordering preserved", transform=ax.transAxes,
        ha="left", va="top", fontsize=7, color="#4a4f54")
ax.set_xlim(0, hi); ax.set_ylim(0, hi)
ax.set_xlabel("unified refit $T_2^*$ (µs)"); ax.set_ylabel("network $T_2^*$ (µs, median, 16–84 %)")
ax.legend(frameon=False, loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig(FIGD / "t2_exp_v2.png", dpi=300); fig.savefig(FIGD / "t2_exp_v2.pdf"); plt.close(fig)

from scipy.stats import spearmanr
print("refit T2* (us):", np.round(rf[:, 0], 2).tolist(), "+-", np.round(rf[:, 1], 2).tolist())
print("refit n13C / A (MHz):", [(refit(n)[2], np.round(refit(n)[3], 2).tolist()) for n in ORDER])
print("network / refit T2*:", np.round(net[:, 0] / rf[:, 0], 2).tolist(), "| Spearman:", spearmanr(net[:, 0], rf[:, 0]))

# ---------- Fig. 10 (auxiresexp_v2): (a) network vs refit T2* (content of t2_exp_v2), (b) network vs measured PL_inf ----------
# (b) network: late-time PL of the reconstruction (pl_inf formula) of every pipeline input, median [16, 84 %];
#     measured: all-sweep average at tau >= 8 us, mean +- standard deviation of that segment
def pl_inf_all(name):
    r = S[name]; z = np.load(R / a.pipe / f"{name}.npz"); out = np.empty(len(z["k"]))
    for i in range(len(out)):
        P = float(ramsey_probability(np.array([50.0]), PA["f_art"], z["cij"][i][:z["count"][i]] / 1000, A_N=PA["a_n"], omega=PA["rabi"],
                                     t_pulse=PA["t_pulse"] / 1000, delta_c=r["f_center"] - PA["f_art"], t2=1e-3)[0])
        out[i] = z["pl"][i] + (100 - z["pl"][i]) * (1 - P)
    return out
NS = 3                                                           # only NV 1-3 (the NVs of Fig. 8) are shown
pln = np.array([(lambda v: np.percentile(v, [50, 16, 84]))(pl_inf_all(n)) for n in ORDER[:NS]])
plm = np.array([(lambda v: (v.mean(), v.std()))(AVG[n][0][T_GRID >= 8000]) for n in ORDER[:NS]])
rfs, nets = rf[:NS], net[:NS]
fig, axs = plt.subplots(2, 1, figsize=(3.4, 5.0), gridspec_kw=dict(hspace=0.42))   # axes limits hug the data (no y = x reference)
ax = axs[0]
ax.errorbar(rfs[:, 0], nets[:, 0], xerr=rfs[:, 1], yerr=[nets[:, 0] - nets[:, 1], nets[:, 2] - nets[:, 0]], fmt="o", color=C_REC, ms=4, capsize=2, lw=0.9, zorder=3)
for i in range(NS): ax.annotate(f"NV{i + 1}", (rfs[i, 0], nets[i, 0]), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlim(0.5, 3.5); ax.set_xticks([1, 2, 3]); ax.set_ylim(1, 6)
ax.set_xlabel("Fitted $T_2^*$ (µs)"); ax.set_ylabel("Predicted $T_2^*$ (µs)")
ax = axs[1]
ax.errorbar(plm[:, 0], pln[:, 0], xerr=plm[:, 1], yerr=[pln[:, 0] - pln[:, 1], pln[:, 2] - pln[:, 0]], fmt="o", color=C_REC, ms=4, capsize=2, lw=0.9, zorder=3)
for i in range(NS): ax.annotate(f"NV{i + 1}", (plm[i, 0], pln[i, 0]), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlim(85.5, 92.5); ax.set_ylim(86, 91)
ax.set_xlabel("Measured PL (%)"); ax.set_ylabel("Predicted PL (%)")
for ax, t in zip(axs, "ab"): ax.text(-0.27, 1.03, f"({t})", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
fig.savefig(FIGD / "auxiresexp_v2.png", dpi=300, bbox_inches="tight"); fig.savefig(FIGD / "auxiresexp_v2.pdf", bbox_inches="tight"); plt.close(fig)
print("auxiresexp_v2 (NV 1-3):")
for i, n in enumerate(ORDER[:NS]): print(f"  NV {i + 1}: PL_inf network {pln[i, 0]:.2f} [{pln[i, 1]:.2f}, {pln[i, 2]:.2f}] | measured {plm[i, 0]:.2f} +- {plm[i, 1]:.2f}")

# ---------- Fig. S: the two readings of the NV 3 spectrum ----------
name = ORDER[2]; r = S[name]; aN, A13 = PA["a_n"], r["A_kHz"][0] / 1000; f4 = r["f_center"]; f3 = f4 - aN / 2
fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.plot(FREQ[:-1], fftn(AVG[name][0])[:-1], color=C_REF, lw=1.0, label=f"all-sweep average ({AVG[name][2]} sweeps)")   # Nyquist bin (even/odd-point offset, 1.5x the main line) not drawn
x3 = np.array([f3 - aN, f3, f3 + aN])                              # three 14N lines, no 13C
x4 = np.array([f4 - aN - A13 / 2, f4 - A13 / 2, f4 + A13 / 2, f4 + aN + A13 / 2])   # the two pairs (f4 -+ aN + A/2, f4 +- A/2) merge
ax.vlines(x3 - 0.05, 0, [1, 1, 1], color=GREY, lw=1.6, label=f"3 lines, 1:1:1 ($f_{{eff}}$ = {f3:.1f} MHz)")
ax.vlines(x4 + 0.05, 0, [0.5, 1, 1, 0.5], color=C_REC, lw=1.6, label=f"4 lines, 1:2:2:1 ($f_0$ = {f4:.2f} MHz, A = {A13:.1f} MHz)")
ax.set_xlim(0, 10); ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_ylim(0, 1.6); ax.set_yticks([0, 0.5, 1.0])
ax.set_xlabel("f (MHz)"); ax.set_ylabel("FFT mag. (norm.)"); ax.legend(frameon=False, fontsize=7, loc="upper left", borderaxespad=0.2)
fig.tight_layout()
fig.savefig(FIGD / "degeneracy_nv3.png", dpi=300); fig.savefig(FIGD / "degeneracy_nv3.pdf"); plt.close(fig)
print("degeneracy_nv3: 3-line positions", np.round(x3, 2).tolist(), "| 4-line positions", np.round(x4, 2).tolist(),
      "| measured heights at the 4-line positions", np.round(np.interp(x4, FREQ, fftn(AVG[name][0])), 2).tolist())

# ---------- Tables II (NV 1-3) and S (NV 4-8) ----------
FOOT = ("* NV 7: the unified refit also needs two couplings near 1.8 and 2.1 MHz, consistent with the high strong fraction.")
def row(i, name):
    r = S[name]; x = EX.get(name)
    n, Al = (x["n"], x["A"]) if x else (r["count_mode"], r["A_kHz"])
    A = ", ".join(f"{v:.0f}" for v in Al) if n else "—"
    strong = f"{r['strong_frac']:.2f}" + ("*" if name == "2.23505GHz_Ramsey23_49" else "")
    t2 = f"{r['t2_ns'][0] / 1000:.2f} [{r['t2_ns'][1] / 1000:.2f}, {r['t2_ns'][2] / 1000:.2f}]"
    out = [f"NV {i}", f"{r['delta_c']:+.2f}", f"{r['f_center']:.2f}", n, A, f"{pl_inf(name):.1f}", f"{pl_meas(name):.1f}", t2, strong]
    return out[:1] + [x["K"]] + out[1:5] + [f"{x['rmse_fft']:.3f}"] + out[5:] if x else out   # Table II: + K, RMSE_FFT of the example
# PL columns: late-time PL of the reconstruction (pl_inf; not the encoder output L = PL at full spin flip = 2 PL_inf - 100
# to 0.2 pp) and its measured counterpart (pl_meas)
HDR = ["NV", "delta_c_MHz", "f_eff_MHz", "n13C", "A_kHz", "PL_late_pct", "PL_late_meas_pct", "T2_net_us_median_16_84", "strong_frac"]
TEXHDR = ["NV", r"$\delta_c$ (MHz)", r"$f_{\mathrm{eff}}$ (MHz)", "$n$", r"$|A_\parallel|$ (kHz)", "PL$_\\infty$ (\\%)",
          "PL$_\\infty$ meas.\\ (\\%)",
          r"$T_2^*$ net ($\mu$s, median [16, 84\,\%])", "strong frac"]
FOOT6 = "NV 6 is a repeated measurement of NV 3 (same carrier 2.23500 GHz, same day, 4 h apart)." 
def write_table(fname_csv, fname_tex, idx_names, foot):
    rows = [row(i, n) for i, n in idx_names]; ex = idx_names[0][1] in EX
    hdr = HDR[:1] + ["K"] + HDR[1:5] + ["RMSE_FFT"] + HDR[5:] if ex else HDR
    texhdr = TEXHDR[:1] + ["$K$"] + TEXHDR[1:5] + [r"RMSE$_{\mathrm{FFT}}$"] + TEXHDR[5:] if ex else TEXHDR
    with open(TABD / fname_csv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr)
        for rr in rows: w.writerow(rr)
        if foot: fh.write("# " + FOOT + "\n# " + FOOT6 + "\n")
    with open(TABD / fname_tex, "w") as fh:
        fh.write("\\begin{tabular}{" + ("lcccclccccc" if ex else "lccclcccc") + "}\n\\toprule\n" + " & ".join(texhdr) + " \\\\\n\\midrule\n")
        for rr in rows:
            tex = [str(v).replace("—", "--").replace("%", "\\%") for v in rr]
            j = 2 if ex else 1; tex[j] = f"${rr[j]}$"
            fh.write(" & ".join(tex) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
        if foot: fh.write("\\\\[2pt]{\\footnotesize " + FOOT.replace("*", "$^*$", 1) + "\\\\ " + FOOT6 + "}\n")
    print("->", TABD / fname_csv, TABD / fname_tex)
write_table("table_II_v2.csv", "table_II_v2.tex", [(i + 1, n) for i, n in enumerate(ORDER[:3])], foot=False)
write_table("table_S_v2.csv", "table_S_v2.tex", [(i + 4, n) for i, n in enumerate(ORDER[3:])], foot=True)

# ---------- Table II v3 (with --refit3): Table II v2 + T2* of the example input and the uniform refit ----------
# T2_pred = T2* predicted for the Fig. 8 example input; T2_exp = uniform refit (f0 free, n by BIC) +- 1 sigma, with its n and |A|
if R3:
    rows3 = []
    for i, name in enumerate(ORDER[:3]):
        f = R3[name]["fits"][R3[name]["bic_n"]]
        rows3.append(row(i + 1, name) + [f"{EX[name]['t2'] / 1000:.2f}", f"{f['t2']:.2f} +- {f['s']:.2f}", f["n"],
                                         ", ".join(f"{v * 1000:.0f}" for v in f["A"]) if f["n"] else "—"])
    hdr3 = HDR[:1] + ["K"] + HDR[1:5] + ["RMSE_FFT"] + HDR[5:] + ["T2_pred_us", "T2_exp_us", "n13C_refit", "A_refit_kHz"]
    tex3 = (TEXHDR[:1] + ["$K$"] + TEXHDR[1:5] + [r"RMSE$_{\mathrm{FFT}}$"] + TEXHDR[5:]
            + [r"$T_{2,\mathrm{pred}}^*$ ($\mu$s)", r"$T_{2,\mathrm{exp}}^*$ ($\mu$s)", r"$n_{\mathrm{refit}}$", r"$|A|_{\mathrm{refit}}$ (kHz)"])
    with open(TABD / "table_II_v3.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr3); [w.writerow(rr) for rr in rows3]
    with open(TABD / "table_II_v3.tex", "w") as fh:
        fh.write("\\begin{tabular}{lcccclccccccccl}\n\\toprule\n" + " & ".join(tex3) + " \\\\\n\\midrule\n")
        for rr in rows3:
            tex = [str(v).replace("—", "--").replace("%", "\\%") for v in rr]; tex[2] = f"${rr[2]}$"
            tex[12] = "$" + rr[12].replace("+-", "\\pm") + "$"
            fh.write(" & ".join(tex) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print("->", TABD / "table_II_v3.csv", TABD / "table_II_v3.tex")

# ---------- Table I (LaTeX) ----------
with open(a.table_i) as fh: rows = list(csv.DictReader(fh))
with open(TABD / "table_I_full.tex", "w") as fh:
    fh.write("\\begin{tabular}{lccccc}\n\\toprule\n"
             "NV & Sweeps & Baseline & Core & Core+adapter & Avg.\\ vs ref.\\ \\\\\n\\midrule\n")
    for r in rows:
        fh.write(f"{r['NV']} & {r['sweeps']} & {float(r['base_med']):.2f} & {float(r['core_med']):.2f} & "
                 f"{float(r['core_adapt_med']):.2f} & {float(r['avg_vs_ref_rmse']):.2f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print("->", TABD / "table_I_full.tex")
for name in ORDER:
    r = S[name]
    print(name, "| n =", r["count_mode"], "| A =", np.round(r["A_kHz"], 0), f"| delta_c = {r['delta_c']:+.3f}, f_c = {r['f_center']:.3f}")
