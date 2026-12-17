#!/usr/bin/env python
# FIGURE 2 (PCA.png in the manuscript): (a) pointwise residual distributions, (b) PCA of full traces.
#   python figures/fig02_pca.py          needs: experimental data, data_v2_5k (10 random train shards)
#   PCA_v2.{pdf,png}          : PCA of the raw single-sweep PL traces
#   PCA_v2_centered.{pdf,png} : the same with every trace minus its own mean (removes the per-sweep offset)
# Experiment: every single sweep of the 8 NVs of the paper (NV 1-8 = ORDER of figures/fig08_hf_exp.py; the two 2.377 GHz runs of
#   Ramsey_data are not among them), from the raw counts as in inference/experiment_io.py: PL(%) = 100 (S/N)[1:] / (S/N)[0], tau = 0..9950 ns.
#   Residual r^(s)(t_k) = PL^(s)(t_k) - PL_ref(t_k), PL_ref = the constrained fit to the all-sweep average (manuscript Eq. residual_def);
#   the variant with PL_ref = the all-sweep average itself is printed too.
# Synthetic: data_v2_5k train shards (3 single-sweep-level noise copies per clean trace: noisy = clean + eps + delta, no K-averaging);
#   residual = noisy - clean of its parent (noisy_clean_idx). Random subset of N_SHARDS shards (seed 0).
# PCA: fitted on the experimental single sweeps only (8 NVs pooled; sklearn centring on the experimental mean); synthetic projected.
# 95 % hull: synthetic points in (PC1, PC2) minus the 5 % with the largest Mahalanobis distance; convex hull of the rest.
import glob, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P, register_fonts, out_dir
from inference.experiment_io import load_raw_experiment
RAW, REFS = str(P.experiment_raw), str(P.experiment_refs)
NVS = ["2.23303GHz_Ramsey12_38", "2.23453GHz_Ramsey17_23", "2.23500GHz_Ramsey12_54", "2.23462GHz_Ramsey11_40",
       "2.23468GHz_Ramsey17_09", "2.23500GHz_Ramsey17_09", "2.23505GHz_Ramsey23_49", "2.23506GHz_Ramsey01_59"]
N_SHARDS = int(os.environ.get("N_SHARDS", 10)); FREQ = np.fft.rfftfreq(200, 0.05)

# ---------- experiment ----------
X, R, RA, nv_id = [], [], [], []
for i, name in enumerate(NVS):
    ref = glob.glob(f"{REFS}/*/{name}/ramsey_pl_fit_curve_constrained*.txt")[0]
    e = load_raw_experiment(f"{RAW}/{name}", ref)
    r = e["S"] / e["N"]; pl = 100 * r[:, 1:] / r[:, :1]
    ra = e["S"].mean(0) / e["N"].mean(0); avg = 100 * ra[1:] / ra[0]
    X.append(pl); R.append(pl - e["clean"][None]); RA.append(pl - avg[None]); nv_id += [i] * len(pl)
    print(f"NV{i + 1} {name}: {len(pl)} sweeps")
X = np.concatenate(X); Rm = np.concatenate(R); r_exp = Rm.ravel(); r_exp_avg = np.concatenate(RA).ravel(); nv_id = np.array(nv_id)

# ---------- synthetic ----------
rng = np.random.default_rng(0)
files = sorted(glob.glob(str(P.dataset("data_v2_5k") / "train_*.npz"))); pick = sorted(rng.choice(len(files), N_SHARDS, replace=False))
Y, RS = [], []
for j in pick:
    z = np.load(files[j]); Y.append(z["noisy"]); RS.append((z["noisy"] - z["clean"][z["noisy_clean_idx"]]).ravel())
Y = np.concatenate(Y); r_syn = np.concatenate(RS)
print(f"synthetic: {N_SHARDS}/{len(files)} train shards {pick}, {len(Y)} noisy traces")

st = lambda v: f"std {v.std(ddof=1):.2f} pp, 16-84 % [{np.percentile(v, 16):.2f}, {np.percentile(v, 84):.2f}], N = {len(v):,}"
print("(a) residuals\n  experiment (ref = fit)          :", st(r_exp))
print("  experiment (ref = all-sweep avg):", st(r_exp_avg)); print("  synthetic                       :", st(r_syn))
for i in range(len(NVS)): v = Rm[nv_id == i].ravel(); print(f"  NV{i + 1}: std {v.std(ddof=1):.2f}, 16-84 [{np.percentile(v, 16):.2f}, {np.percentile(v, 84):.2f}]")

# ---------- PCA (raw and per-trace-centred) ----------
def analyse(Xe, Ys, tag):
    p = PCA(n_components=10, random_state=0).fit(Xe); evr = p.explained_variance_ratio_
    ce, cs = p.transform(Xe)[:, :2], p.transform(Ys)[:, :2]
    print(f"\n(b) {tag}: explained variance PC1 {evr[0]:.3f}, PC2 {evr[1]:.3f} (cum {evr[:2].sum():.3f})")
    for k in range(2):
        l = p.components_[k]; m = np.abs(np.fft.rfft(l - l.mean())); top = np.argsort(m[1:])[::-1][:3] + 1
        print(f"  PC{k + 1} loading: |mean|/std {abs(l.mean()) / l.std():.2f}, cos(loading, constant) {abs(l.sum()) / np.sqrt(len(l)) / np.linalg.norm(l):.3f}, "
              f"FFT main peak {FREQ[top[0]]:.2f} MHz (next {FREQ[top[1]]:.2f}, {FREQ[top[2]]:.2f})")
    print(f"  corr(PC1 score, per-sweep mean PL): {np.corrcoef(ce[:, 0], Xe.mean(1))[0, 1]:+.4f}" if tag == "raw" else "", end="\n" if tag == "raw" else "")
    mu = cs.mean(0); ic = np.linalg.inv(np.cov(cs.T)); d2 = np.einsum("ij,jk,ik->i", cs - mu, ic, cs - mu)
    core = cs[d2 <= np.percentile(d2, 95)]; inside = Delaunay(core[ConvexHull(core).vertices]).find_simplex(ce) >= 0
    print(f"  experimental points inside the synthetic 95 % hull: {inside.mean():.3f} ({inside.sum()}/{len(inside)})")
    print("   " + "; ".join(f"NV{i + 1} {inside[nv_id == i].mean():.3f} ({inside[nv_id == i].sum()}/{(nv_id == i).sum()})" for i in range(len(NVS))))
    return ce, cs

# ---------- figure (style of the original PCA.png) ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "axes.labelsize": 20, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "legend.fontsize": 20, "axes.edgecolor": "#cccccc", "axes.linewidth": 1.25, "text.color": "#262626",
                     "axes.labelcolor": "#262626", "xtick.color": "#262626", "ytick.color": "#262626", "xtick.major.size": 0, "ytick.major.size": 0})
C_EXP, C_SYN, C_SYN_PT = "#3b75af", "#ff0000", "#e57373"
sub = np.random.default_rng(1); lo = min(np.percentile(r_exp, 0.001), np.percentile(r_syn, 0.001)); hi = max(np.percentile(r_exp, 99.999), np.percentile(r_syn, 99.999))
g = np.linspace(lo, hi, 600); KDE = [(gaussian_kde(sub.choice(v, min(len(v), 200000), replace=False))(g), c, lab)
                                     for v, c, lab in ((r_exp, C_EXP, "Experimental"), (r_syn, C_SYN, "Simulated"))]
def figure(ce, cs, stem):
    fig, axs = plt.subplots(2, 1, figsize=(6.1, 8.25), gridspec_kw=dict(hspace=0.62))
    ax = axs[0]
    for d, c, lab in KDE: ax.plot(g, d, color=c, lw=3, label=lab)
    ax.set_xlabel("Residual PL (%)"); ax.set_ylabel("Density"); ax.set_ylim(bottom=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=2.5)
    ax = axs[1]
    ax.scatter(cs[:, 0], cs[:, 1], s=8, color=C_SYN_PT, lw=0, label="Simulated", rasterized=True)
    ax.scatter(ce[:, 0], ce[:, 1], s=14, color=C_EXP, lw=0, label="Experimental", rasterized=True)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, markerscale=2.2)
    for a, t in zip(axs, "ab"): a.text(0.02, 0.97, f"({t})", transform=a.transAxes, fontsize=32, ha="left", va="top", color="black")
    o = out_dir(); fig.savefig(o / f"{stem}.png", dpi=300, bbox_inches="tight"); fig.savefig(o / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig); print("->", o / f"{stem}.{{pdf,png}}")
figure(*analyse(X, Y, "raw"), "PCA_v2")
figure(*analyse(X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True), "per-trace centred"), "PCA_v2_centered")
