# FIGURE 15 (random_5sets_30subplots.png in the manuscript, supplementary; drawn as hfresexp_v2_more): NV 1-3, five pipeline
# inputs per NV at the 10/30/50/70/90th percentiles of RMSE_FFT.
#   python figures/fig15_hf_exp_more.py      needs: experimental data, core weights, <results>/exp_pipeline_b50
import glob, os, sys, json
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P, register_fonts, out_dir
R = P.results; PIPE_DIR = R / "exp_pipeline_b50"
RAW, REFS = str(P.experiment_raw), str(P.experiment_refs)
CORE = P.weight("core")
OUTS = [out_dir() / "hfresexp_v2_more"]
from simulation.ramsey_fast import ramsey_probability
from inference.experiment_io import load_raw_experiment, k_average_raw, T_GRID
from models.denoiser import Model
PIPE = json.load(open(PIPE_DIR / "summary.json")); S = {r["experiment"]: r for r in PIPE["experiments"]}; PA = PIPE["args"]
ORDER = ["2.23303GHz_Ramsey12_38", "2.23453GHz_Ramsey17_23", "2.23500GHz_Ramsey12_54"]
PCT = [10, 30, 50, 70, 90]
register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "mathtext.default": "regular"})
C_REF, C_DEN, C_REC = "#ff7f0e", "#2ca02c", "#1f77b4"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); T = torch.from_numpy(T_GRID.astype(np.float32)).to(DEV)
core = Model(); st = torch.load(CORE, map_location="cpu", weights_only=False); core.load_state_dict(st.get("model", st)); core.to(DEV).eval()
@torch.no_grad()
def denoise_rows(noisy, clean):
    x = torch.from_numpy(noisy).to(DEV); c = torch.from_numpy(clean).to(DEV); lo, hi = c.amin(-1, keepdim=True), c.amax(-1, keepdim=True); sp = hi - lo
    y = core(((x - lo) / sp).unsqueeze(1), T.expand(len(x), -1)); y = y[0] if isinstance(y, (tuple, list)) else y
    return (y[:, 0] * sp + lo).cpu().numpy()
fftmax = lambda y: (lambda m: m / m.max())(np.abs(np.fft.rfft(y - y.mean())))
FREQ = np.fft.rfftfreq(200, 0.05); BAND = (FREQ >= 0.5) & (FREQ <= 9.5)
fftn = lambda y: (lambda m: m / m[BAND].max())(np.abs(np.fft.rfft(y - y.mean())))
def reconstruct(pl, f_c, A_kHz, t2_ns):
    p = ramsey_probability(T_GRID / 1000, PA["f_art"], np.asarray(A_kHz) / 1000, A_N=PA["a_n"], omega=PA["rabi"],
                           t_pulse=PA["t_pulse"] / 1000, delta_c=f_c - PA["f_art"], t2=t2_ns / 1000)
    return pl + (100 - pl) * (1 - p)
# ---- RMSE_FFT of every input, percentile picks (nearest rank on the sorted RMSE_FFT: index ceil(p/100 * N) - 1) ----
EX = {}
for name in ORDER:
    z = np.load(PIPE_DIR / f"{name}.npz"); r = S[name]; fr = fftmax(z["reference"]); N = len(z["k"])
    recs = [reconstruct(z["pl"][i], r["f_center"], z["cij"][i][:z["count"][i]], z["t2"][i]) for i in range(N)]
    e = np.array([np.sqrt(((fftmax(x) - fr) ** 2).mean()) for x in recs]); o = np.argsort(e, kind="stable")
    EX[name] = []
    for p in PCT:
        i = int(o[int(np.ceil(p / 100 * N)) - 1]); n = int(z["count"][i])
        EX[name].append(dict(p=p, idx=i, K=int(z["k"][i]), n=n, A=[float(v) for v in z["cij"][i][:n]], rmse_fft=float(e[i]), rec=recs[i],
                             rmse_core=float(z["rmse_core"][i])))
# ---- replay the pipeline's draws; denoise the picked inputs; all-sweep averages ----
AVG = {}; rng = np.random.default_rng(PA["seed"])
folders = sorted(glob.glob(os.path.join(REFS, "train", PA["experiments"] + "/")) + glob.glob(os.path.join(REFS, "test", PA["experiments"] + "/")),
                 key=lambda f: os.path.basename(os.path.normpath(f)))
for folder in folders:
    name = os.path.basename(os.path.normpath(folder))
    e = load_raw_experiment(os.path.join(RAW, name), glob.glob(os.path.join(folder, "ramsey_pl_fit_curve_constrained*.txt"))[0])
    p = k_average_raw(e, PA["k_list"], PA["n_rep"], rng)
    if name in EX:
        for x in EX[name]:
            i = x["idx"]; assert p["k"][i] == x["K"]
            x["den"] = denoise_rows(p["noisy"][i:i + 1], p["clean"][i:i + 1])[0]; x["rmse_rep"] = float(np.sqrt(((x["den"] - p["clean"][i]) ** 2).mean()))
            assert abs(x["rmse_rep"] - x["rmse_core"]) < 0.01, (name, i, x["rmse_rep"], x["rmse_core"])
        full = k_average_raw(e, [len(e["S"])], 1, np.random.default_rng(0)); AVG[name] = (full["noisy"][0], full["u"][0], len(e["S"]))
# ---- figure: 5 rows x (time | FFT) per NV, NVs side by side ----
# time: the three curves of each example as one broken PL axis (figures/broken_axis.py, as Fig. 8 (a)-(c)), the same PL span for
# every panel of an NV; FFT: normalised magnitudes stacked with a vertical offset of 1.2, dotted zero line under each (Fig. 8 (d)-(f))
from figures.broken_axis import style_column, column_span
GREY = "#8a9299"
FW, FH = 7.0, 9.4
fig = plt.figure(figsize=(FW, FH))
go = fig.add_gridspec(1, 3, left=0.088, right=0.99, top=1 - 0.72 / FH, bottom=0.42 / FH, wspace=0.22)
t = T_GRID / 1000
for j, name in enumerate(ORDER):
    ref, sig, nsw = AVG[name]
    g = go[0, j].subgridspec(5, 2, wspace=0.14, hspace=0.30)
    rng_ = [[((ref - sig).min(), (ref + sig).max()), (x["den"].min(), x["den"].max()), (x["rec"].min(), x["rec"].max())] for x in EX[name]]
    span = column_span([r for rr in rng_ for r in rr])            # one PL span for all 15 segments of this NV
    for row, x in enumerate(EX[name]):
        gs3 = g[row, 0].subgridspec(3, 1, hspace=0); seg = [fig.add_subplot(gs3[k]) for k in range(3)]
        seg[0].fill_between(t, ref - sig, ref + sig, color=C_REF, alpha=0.3, lw=0); seg[0].plot(t, ref, color=C_REF, lw=0.6)
        seg[1].plot(t, x["den"], color=C_DEN, lw=0.8); seg[2].plot(t, x["rec"], color=C_REC, lw=0.8)
        for ax in seg: ax.set_xlim(-0.3, 10.3); ax.set_xticks([0, 5, 10]); ax.tick_params(labelsize=6, length=2, pad=1.2)
        style_column(seg, rng_[row], span=span, d=0.02, lw=0.6)
        if row < 4: seg[2].set_xticklabels([])
        else: seg[2].set_xlabel("t (µs)", fontsize=8, labelpad=1)
        seg[0].text(0.0, 1.06, f"P{x['p']}: {x['K']} sweeps, n = {x['n']}", transform=seg[0].transAxes, fontsize=6.5, ha="left", va="bottom")
        axf = fig.add_subplot(g[row, 1])
        for k, (y, c) in enumerate(((ref, C_REF), (x["den"], C_DEN), (x["rec"], C_REC))):
            off = 1.2 * (2 - k); axf.axhline(off, color=GREY, lw=0.5, ls=":", zorder=1); axf.plot(FREQ, fftn(y) + off, color=c, lw=0.8)
        axf.set_xlim(0, 10); axf.set_xticks([0, 5, 10]); axf.set_ylim(-0.05, 3.55); axf.set_yticks([])
        axf.tick_params(labelsize=6, length=2, pad=1.2)
        axf.text(0.97, 0.985, f"{x['rmse_fft']:.3f}", transform=axf.transAxes, fontsize=6.2, ha="right", va="top", color="#4a4f54",
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6))
        if row < 4: axf.set_xticklabels([])
        else: axf.set_xticklabels(["", "5", "10"]); axf.set_xlabel("f (MHz)", fontsize=8, labelpad=1)   # "0" would touch the "10" of the t axis
    print(f"NV {j + 1}: PL span {span:.2f} pp")
    bb = go[0, j].get_position(fig); fig.text(bb.x0, bb.y1 + 0.30 / FH, f"NV {j + 1} ({nsw} sweeps)", fontsize=9, ha="left", va="bottom")
fig.text(0.004, (1 - 0.72 / FH + 0.42 / FH) / 2, "PL (%)", rotation=90, ha="left", va="center", fontsize=10)
from matplotlib.patches import Patch
fig.legend([(Patch(facecolor=C_REF, alpha=0.3, lw=0), plt.Line2D([], [], color=C_REF, lw=1.0)), plt.Line2D([], [], color=C_DEN, lw=1.6),
            plt.Line2D([], [], color=C_REC, lw=1.6)],
           ["all-sweep average (±1 σ)", "denoised trace", "reconstruction from prediction"],
           loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=1.5, handlelength=1.6, fontsize=8.5)
for o in OUTS: fig.savefig(o.with_suffix(".png"), dpi=300); fig.savefig(o.with_suffix(".pdf"))
plt.close(fig)
for j, name in enumerate(ORDER):
    print(f"NV{j + 1} {name} (N = {len(np.load(PIPE_DIR / f'{name}.npz')['k'])})")
    for x in EX[name]:
        print(f"  P{x['p']:2d} idx {x['idx']:4d} K {x['K']:2d} n {x['n']} |A| {', '.join(f'{v:.0f}' for v in x['A']) or '-'} kHz  RMSE_FFT {x['rmse_fft']:.3f}  "
              f"denoised RMSE replay {x['rmse_rep']:.4f} / stored {x['rmse_core']:.4f}")
