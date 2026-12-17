#!/usr/bin/env python
# FIGURE 14 (falsepositive.png in the manuscript, supplementary): false-positive control, final (b50) weights.
#   python figures/fig14_false_positive.py      needs: weights core, adapters, aux_*_ft, predictor; experimental reference fits
# Inputs (1000 each, K = 5 for the first half, K = 10 for the second):
#   (i)  flat baseline L ~ U(70, 87) % + calibrated noise model (Sec. II C; noise_model.json, as sim_batch of training/train_adapters.py)
#   (ii) envelope only, no 13C / 14N: PL = L + (100 - L)(1 - P), P = (1 + exp(-t/T2*)) / 2 (dark at tau = 0), T2* ~ U(0.5, 10) us
#   (iii) MW-off / far-detuned experimental traces: none exist in Ramsey_data (every run has the dark tau = 0 dip) -> skipped.
# Denoising: core alone (core_randK) and core + held-out adapters (adapters_heldout); predictor: aux encoders aux_*_ft + predictor_b50_ft.
# Min-max normalisation (the networks need the clean span): (ii) clean min/max (pipeline convention); (i) the clean trace is
# flat, so lo = mean(input) - f * S, hi = lo + S with S, f = median span and median (late level - min) / span of the 10
# experimental reference fits. Sensitivity run for (i): lo, hi = min / max of the noisy input itself.
import glob, json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P as PATHS, register_fonts, out_dir
from models.loading import load_core, load_core_with_adapters, load_aux, load_predictor
from inference.experiment_io import T_GRID
REFS = str(PATHS.experiment_refs)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); T = torch.from_numpy(T_GRID.astype(np.float32)).to(DEV)
core = load_core(PATHS.weight("core"), DEV)
wrap = load_core_with_adapters(core, PATHS.weight("adapters"), DEV)
AUX = {task: load_aux(task, PATHS.weight(f"aux_{task}"), DEV) for task in ("t2", "pl", "f")}
P = load_predictor(PATHS.weight("predictor"), DEV)

@torch.no_grad()
def predict(y):
    x = torch.from_numpy(y.astype(np.float32)).to(DEV)
    t2 = AUX["t2"](x, T).float().view(-1); pl = AUX["pl"](x, T).float().view(-1)
    with torch.autocast(DEV.type, enabled=DEV.type == "cuda"): o = P(x.unsqueeze(1), pl_gt=pl, t2_ns_gt=t2)
    return dict(count=o["count_logits"].argmax(1).cpu().numpy(), cij=o["cij_pred"].float().cpu().numpy(),
                p_strong=torch.sigmoid(o["strong_logit"].float()).cpu().numpy(), t2=t2.cpu().numpy(), pl=pl.cpu().numpy())
@torch.no_grad()
def denoise(noisy, u, lo, hi):
    x = torch.from_numpy(noisy).to(DEV); uu = torch.from_numpy(u).to(DEV)
    lo = torch.from_numpy(lo.astype(np.float32)).to(DEV)[:, None]; sp = torch.from_numpy((hi - lo.cpu().numpy()[:, 0]).astype(np.float32)).to(DEV)[:, None]
    xn = ((x - lo) / sp).unsqueeze(1); tt = T.expand(len(x), -1)
    c = core(xn, tt); c = c[0] if isinstance(c, (tuple, list)) else c
    w = wrap(xn, uu.unsqueeze(1), (100.0 - lo[:, 0]) / sp[:, 0], tt)
    return (c[:, 0] * sp + lo).cpu().numpy(), (w[:, 0] * sp + lo).cpu().numpy()

# ---------- inputs ----------
NM = json.load(open(Path(__file__).resolve().parents[1] / "simulation" / "noise_model.json")); PLR = (77.077858, 98.784293)
rng = np.random.default_rng(14); N = 1000; K = np.r_[np.full(N // 2, 5), np.full(N - N // 2, 10)].astype(np.float32)
t_us = T_GRID / 1000
def add_noise(clean):
    y = np.clip(clean, *PLR); sig = np.maximum(NM["b0"] + NM["b1"] * y + NM["b2"] * y * y, 1e-6)
    noisy = clean + (rng.standard_normal(clean.shape) * sig + rng.standard_normal((len(clean), 1)) * NM["sigma_dc"]) / np.sqrt(K)[:, None]
    chi = np.maximum(1 + rng.standard_normal(clean.shape) * np.sqrt(2 / (K[:, None] - 1)), 0.05)
    u = np.sqrt((sig ** 2 + NM["sigma_dc"] ** 2) * chi / K[:, None])
    return noisy.astype(np.float32), u.astype(np.float32), np.sqrt((sig ** 2).mean(-1) / K)     # per-point white sigma (rms over tau)
L1 = rng.uniform(70, 87, N); clean1 = np.repeat(L1[:, None], 200, 1)
L2 = rng.uniform(70, 87, N); T2 = rng.uniform(0.5, 10, N); clean2 = L2[:, None] + (100 - L2[:, None]) * (1 - (1 + np.exp(-t_us[None] / T2[:, None])) / 2)
refs = [np.loadtxt(f, comments="#") for f in sorted(glob.glob(f"{REFS}/*/*/ramsey_pl_fit_curve_constrained*.txt"))]
refs = [c[(c[:, 0] >= 0) & (c[:, 0] < 10000), 1] for c in refs]
S_SPAN = float(np.median([r.max() - r.min() for r in refs])); F_LATE = float(np.median([(r[-40:].mean() - r.min()) / (r.max() - r.min()) for r in refs]))
SETS = {}
for key, clean in (("i", clean1), ("ii", clean2)):
    noisy, u, sw = add_noise(clean)
    if key == "i": lo = noisy.mean(-1) - F_LATE * S_SPAN; hi = lo + S_SPAN
    else: lo, hi = clean.min(-1), clean.max(-1)
    core_o, ad_o = denoise(noisy, u, lo, hi)
    SETS[key] = dict(clean=clean, noisy=noisy, u=u, sw=sw, out={"input": noisy, "core": core_o, "core+adapter": ad_o})
    if key == "i":
        SETS["i_selfnorm"] = dict(clean=clean, noisy=noisy, u=u, sw=sw, out=dict(zip(["input", "core", "core+adapter"], [noisy, *denoise(noisy, u, noisy.min(-1), noisy.max(-1))])))

# ---------- statistics ----------
FREQ = np.fft.rfftfreq(200, 0.05); BAND = (FREQ >= 1) & (FREQ <= 9)
R3 = np.sqrt(np.pi / 2) + 3 * np.sqrt((4 - np.pi) / 2)          # Rayleigh mean + 3 sd, in units of the scale s = sigma sqrt(N/2)
RG = np.sqrt(2 * np.log(BAND.sum() / 0.00135))                    # band-wide: P(any of the band bins) = one-sided 3 sigma
q = lambda v: f"{np.median(v):.2f} [{np.percentile(v, 16):.2f}, {np.percentile(v, 84):.2f}]"
def spec(y): return np.abs(np.fft.rfft(y - y.mean(-1, keepdims=True), axis=-1))
res = {}
print(f"normalisation (i): span {S_SPAN:.2f} pp, late level at {F_LATE:.3f} of the span; |rFFT| threshold = {R3:.3f} s per bin, band-wide {RG:.3f} s ({BAND.sum()} bins 1-9 MHz)")
for key, d in SETS.items():
    s = d["sw"] * np.sqrt(200 / 2); ref = d["noisy"].mean(-1, keepdims=True) if key != "ii" else d["clean"]
    print(f"\n=== set ({key}) ===   input white sigma per point {q(d['sw'])} pp; RMS vs {'input mean' if key != 'ii' else 'noiseless curve'}")
    for st_, y in d["out"].items():
        m = spec(y)[:, BAND]; rms = np.sqrt(((y - ref) ** 2).mean(-1))
        pk = (m > R3 * s[:, None]).any(-1); pkg = (m > RG * s[:, None]).any(-1)
        line = f"  {st_:13s} RMS {q(rms)} | peak>3sigma/bin {pk.mean():.3f}  band-wide {pkg.mean():.3f}"
        r = dict(rms=rms, pk=pk, pkg=pkg)
        if st_ != "input" or True:
            pr = predict(y); n = pr["count"]; A = np.concatenate([pr["cij"][i, :n[i]] for i in np.where(n > 0)[0]]) if (n > 0).any() else np.zeros(0)
            r.update(pr=pr, A=A)
            line += (f" | n=0 {(n == 0).mean():.3f}, hist {np.bincount(n, minlength=6)[:6].tolist()} | strong {(pr['p_strong'] > 0.5).mean():.3f}"
                     + (f" | |A| (n>0, {len(A)} lines) kHz med {np.median(A):.0f} [{np.percentile(A, 16):.0f}, {np.percentile(A, 84):.0f}], max {A.max():.0f}" if len(A) else ""))
        print(line); res[(key, st_)] = r
    for kk in (5, 10):
        sel = np.asarray(K == kk)
        print(f"  K={kk}: " + "; ".join(f"{st_} n=0 {(res[(key, st_)]['pr']['count'][sel] == 0).mean():.3f} peak {res[(key, st_)]['pk'][sel].mean():.3f}" for st_ in d["out"]))

# ---------- figure ----------
# (a) time domain: per example one column of three stacked segments (noisy input / core / core + adapter) drawn as one broken
#     PL axis as in Fig. 5 (figures/broken_axis.py: shared t axis, slanted-dash breaks, true-PL ticks, same PL span per column);
# (b) |rFFT| in units of the input white-noise scale s = sigma sqrt(N/2), the three spectra stacked with a vertical offset
#     (same order, top to bottom; dotted zero line under each, as Fig. 8 (d)-(f)), each with its own 3 sigma threshold line.
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
from figures.broken_axis import style_column
register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 8, "mathtext.default": "regular"})
C = {"input": "#e8474c", "core": "#2ca02c", "core+adapter": "#1f77b4"}; LAB = {"input": "noisy input", "core": "core", "core+adapter": "core + adapter"}
STY = {"input": dict(lw=0.6, alpha=0.55), "core": dict(lw=1.0, alpha=1), "core+adapter": dict(lw=1.0, alpha=1)}
GREY, C_THR = "#8a9299", "#4a4f54"
ex_rng = np.random.default_rng(1)                                 # 5 random examples: 3 from (i), 2 from (ii), not selected by outcome
EX = [("i", int(i)) for i in ex_rng.choice(N, 3, replace=False)] + [("ii", int(i)) for i in ex_rng.choice(N, 2, replace=False)]
FW, FH = 7.0, 5.6
fig = plt.figure(figsize=(FW, FH))
gt = fig.add_gridspec(3, 5, left=0.115, right=0.99, top=1 - 0.64 / FH, bottom=2.72 / FH, wspace=0.42, hspace=0)
gf = fig.add_gridspec(1, 5, left=0.115, right=0.99, top=2.05 / FH, bottom=0.42 / FH, wspace=0.42)
for j, (key, i) in enumerate(EX):
    d = SETS[key]; col_axes, col_rng = [], []
    s = d["sw"][i] * np.sqrt(100)                                  # spectra in units of the input white-noise scale s = sigma sqrt(N/2)
    for row, st_ in enumerate(C):
        ax = fig.add_subplot(gt[row, j]); y = d["out"][st_][i]
        ax.plot(t_us, y, color=C[st_], **STY[st_]); col_axes.append(ax); col_rng.append((y.min(), y.max()))
        ax.set_xlim(0, 10); ax.set_xticks([0, 5, 10])
        if row == 2: ax.set_xlabel("τ (µs)")
        if j == 0: ax.set_ylabel(LAB[st_], color=C[st_], fontsize=8)
        if row == 0:
            ax.set_title(f"flat, {int(K[i])} sweeps" if key == "i" else f"envelope, {int(K[i])} sweeps\n$T_2^*$ = {T2[i]:.1f} µs",
                         fontsize=7.5, pad=4, linespacing=1.25)
    print(f"example {j + 1} ({key}, {i}): PL span {style_column(col_axes, col_rng):.2f} pp")
    af = fig.add_subplot(gf[0, j]); M = {st_: spec(d["out"][st_][i][None])[0][1:] / s for st_ in C}
    D = 1.55 * max(R3, M["core"].max(), M["core+adapter"].max())  # offset step: the lower two spectra and their thresholds never overlap
    for k, st_ in enumerate(C):
        off = D * (2 - k); af.axhline(off, color=GREY, lw=0.5, ls=":", zorder=1)
        af.plot(FREQ[1:], M[st_] + off, color=C[st_], **STY[st_], zorder=3)
        af.hlines(off + R3, 1, 9, colors=C_THR, linestyles=":", lw=1.5, zorder=4)   # peak-detection threshold (noise mean + 3 SD per bin)
    # same frame for every column: top = input offset + its largest value at f >= 1 MHz (the detection band starts at 1 MHz);
    # the low-frequency envelope peak of the (ii) inputs is cut there
    F1 = FREQ[1:] >= 1; top = 2 * D + 1.12 * max(R3, M["input"][F1].max())
    af.set_xlim(0, 10); af.set_xticks([0, 5, 10]); af.set_ylim(-0.04 * top, top); af.set_yticks([]); af.set_xlabel("f (MHz)")
    if (M["input"] + 2 * D > top).any():
        kc = int(np.argmax(M["input"])); print(f"example {j + 1}: input FFT peak {M['input'][kc]:.1f} s at {FREQ[1:][kc]:.2f} MHz cut at {top - 2 * D:.1f} s")
    if j == 0: af.set_ylabel("FFT mag. (offset)")
fig.text(0.008, (1 - 0.64 / FH + 2.72 / FH) / 2, "PL (%)", rotation=90, ha="left", va="center", fontsize=9)
hd = [plt.Line2D([], [], color=C[s_], lw=1.2 if s_ != "input" else 0.8, alpha=STY[s_]["alpha"], label=LAB[s_]) for s_ in C]
hd.append(plt.Line2D([], [], color=C_THR, ls=":", lw=1.5, label="peak-detection threshold"))
fig.legend(handles=hd, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
ax0 = fig.axes[0]; ax0.text(-0.62, 1.0, "(a)", transform=ax0.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
af0 = [a for a in fig.axes if a.get_subplotspec().get_gridspec() is gf][0]
af0.text(-0.62, 1.03, "(b)", transform=af0.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
o = out_dir(); fig.savefig(o / "false_positive_v2.png", dpi=300); fig.savefig(o / "false_positive_v2.pdf")
print("examples:", EX, "->", o / "false_positive_v2.{pdf,png}")
