# FIGURE 10 (auxiresexp.png in the manuscript), drawn as auxiresexp_v3: network vs refit T2* and network vs measured PL of NV 1-3.
# (a) x = uniform refit (<results>/refit3.json, BIC-selected n; figures/refit3.py); --old: x = ref_t2_refit*.json (figures/fit_ref_t2.py)
#   python figures/fig10_aux_exp.py [PIPE_DIR] [OUT_STEM] [--old]     defaults: exp_pipeline_b50, <figures_out>/auxiresexp_v3
#   needs: experimental data, <results>/{exp_pipeline_b50, refit3.json, ref_t2_refit.json, ref_t2_refit_fixedf.json}
import sys, os, glob, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.style import P, register_fonts, out_dir
R = P.results; RAW, REFS = str(P.experiment_raw), str(P.experiment_refs)
pos = [x for x in sys.argv[1:] if not x.startswith("--")]
PIPE_DIR = pos[0] if len(pos) > 0 else "exp_pipeline_b50"
OUT = Path(pos[1]) if len(pos) > 1 else out_dir() / "auxiresexp_v3"
OLD = "--old" in sys.argv; REFIT3 = R / "refit3.json"
from simulation.ramsey_fast import ramsey_probability
from inference.experiment_io import load_raw_experiment, k_average_raw, T_GRID
PIPE = json.load(open(R / PIPE_DIR / "summary.json")); S = {r["experiment"]: r for r in PIPE["experiments"]}; PA = PIPE["args"]
FIX = {r["experiment"]: r for r in json.load(open(R / "ref_t2_refit_fixedf.json"))}
FREE = {r["experiment"]: r for r in json.load(open(R / "ref_t2_refit.json"))}
USE_FREE = {"2.23462GHz_Ramsey11_40", "2.23506GHz_Ramsey01_59", "2.23500GHz_Ramsey12_54", "2.23500GHz_Ramsey17_09", "2.23453GHz_Ramsey17_23"}
ORDER = ["2.23303GHz_Ramsey12_38", "2.23453GHz_Ramsey17_23", "2.23500GHz_Ramsey12_54"]
R3 = {v["name"]: v for v in json.load(open(REFIT3)).values()}
def refit_old(name):
    r = (FREE if name in USE_FREE else FIX)[name]; f = r["fits"][r.get("used_n13", r["chosen_n13"])]; return f["t2_us"], f["t2_sigma"]
def refit_new(name):
    r = R3[name]; f = [x for x in r["fits"] if x["n"] == r["bic_n"]][0]; return f["t2"], f["s"]
register_fonts()
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "mathtext.default": "regular"})
C_REC = "#1f77b4"
def avg(name):
    folder = (glob.glob(os.path.join(REFS, "train", name)) + glob.glob(os.path.join(REFS, "test", name)))[0]
    e = load_raw_experiment(os.path.join(RAW, name), glob.glob(os.path.join(folder, "ramsey_pl_fit_curve_constrained*.txt"))[0])
    return k_average_raw(e, [len(e["S"])], 1, np.random.default_rng(0))["noisy"][0]
def pl_inf_all(name):
    r = S[name]; z = np.load(R / PIPE_DIR / f"{name}.npz"); out = np.empty(len(z["k"]))
    for i in range(len(out)):
        P = float(ramsey_probability(np.array([50.0]), PA["f_art"], z["cij"][i][:z["count"][i]] / 1000, A_N=PA["a_n"], omega=PA["rabi"],
                                     t_pulse=PA["t_pulse"] / 1000, delta_c=r["f_center"] - PA["f_art"], t2=1e-3)[0])
        out[i] = z["pl"][i] + (100 - z["pl"][i]) * (1 - P)
    return out
NS = 3
nets = np.array([S[n]["t2_ns"] for n in ORDER]) / 1000
rfs = np.array([(refit_old if OLD else refit_new)(n) for n in ORDER])
pln = np.array([np.percentile(pl_inf_all(n), [50, 16, 84]) for n in ORDER])
plm = np.array([(lambda v: (v.mean(), v.std()))(avg(n)[T_GRID >= 8000]) for n in ORDER])
fig, axs = plt.subplots(2, 1, figsize=(3.4, 5.0), gridspec_kw=dict(hspace=0.42))
ax = axs[0]
ax.errorbar(rfs[:, 0], nets[:, 0], xerr=rfs[:, 1], yerr=[nets[:, 0] - nets[:, 1], nets[:, 2] - nets[:, 0]], fmt="o", color=C_REC, ms=4, capsize=2, lw=0.9, zorder=3)
for i in range(NS): ax.annotate(f"NV{i + 1}", (rfs[i, 0], nets[i, 0]), textcoords="offset points", xytext=(5, 3), fontsize=8)
if OLD: ax.set_xlim(0.5, 3.5); ax.set_xticks([1, 2, 3])
else: ax.set_xlim(2.0, 4.0); ax.set_xticks([2, 2.5, 3, 3.5, 4])
ax.set_ylim(1, 6)
ax.set_xlabel("Fitted $T_2^*$ (µs)"); ax.set_ylabel("Predicted $T_2^*$ (µs)")
ax = axs[1]
ax.errorbar(plm[:, 0], pln[:, 0], xerr=plm[:, 1], yerr=[pln[:, 0] - pln[:, 1], pln[:, 2] - pln[:, 0]], fmt="o", color=C_REC, ms=4, capsize=2, lw=0.9, zorder=3)
for i in range(NS): ax.annotate(f"NV{i + 1}", (plm[i, 0], pln[i, 0]), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlim(85.5, 92.5); ax.set_ylim(86, 91)
ax.set_xlabel("Measured PL (%)"); ax.set_ylabel("Predicted PL (%)")
for ax, t in zip(axs, "ab"): ax.text(-0.27, 1.03, f"({t})", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight"); fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight"); plt.close(fig)
for i in range(NS):
    m, lo, hi = nets[i]; x, s = rfs[i]
    print(f"NV{i+1}: pred {m:.2f} [{lo:.2f}, {hi:.2f}] | fit {x:.2f} +- {s:.2f} | in = {lo <= x <= hi} | PL net {pln[i,0]:.2f} [{pln[i,1]:.2f},{pln[i,2]:.2f}] meas {plm[i,0]:.2f}+-{plm[i,1]:.2f}")
