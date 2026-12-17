#!/usr/bin/env python
# ==========================================================
# EXPERIMENTAL PIPELINE (input of Fig. 8, 10, 15 and Tables II/S): full v2 pipeline on the experimental data: K-sweep averages (K <= 10) -> random-K core (no adapters) -> auxiliary
# encoders (T2*, PL, detuning) -> hyperfine predictor (13C count, |A|, strong_flag), per experiment. Input to every
# network: the 200 points tau = 0..9950 ns (the -50 ns and 10000 ns rows are dropped).
#   python inference/run_experiments.py          -> <results>/exp_pipeline_b50/{summary.json, <experiment>.npz}  (GPU: ~minutes)
# Per experiment: medians [16-84 %] over the K-averages of T2*, PL, f; modal 13C count and its fraction; median |A| of
# the traces with the modal count; fraction flagged strong. The same networks are also applied to the fitted reference
# itself (no denoiser). Forward reconstruction (Fig. "exp_hf_recon"): ramsey_fast with the median predicted parameters
# of the modal count (f_art = predicted f, delta_c = 0, Rabi 3.57 MHz, 70 ns pulses), compared with the reference in the
# time domain (RMSE, PL pp) and on the max-normalised FFT magnitude of the mean-removed traces (RMSE_FFT).
# Data and references as in training/train_adapters.py (raw sweeps, constrained fits, manuscript K-averaging).
#
# Detuning: f_art = 5.0 MHz for all experiments; the effective fringe centre f_c = f_art + delta_c is taken from the FFT
# of the reference (DELTA_C below), NOT from the f encoder, whose output is reported but unused; 11_40 (no clear FFT
# centre) uses the encoder value. For 12_54 and 17_09 (2.23500 GHz, the same NV) the spectrum is the four-line pattern
# 1:2:2:1 of a 13C with |A| ~ A_N (lines at f_c -+ A_N -+ A/2, the fourth one at ~8.3 MHz is in the raw average), so
# f_c is the centre of the four lines = centre of the three strong ones + A_N/2. 17_23 (NV 2): a family-G 13C (|A| ~ 2.55
# MHz) shifts the apparent centre the same way; the free refit (f0 = 4.70 MHz, A = 2.57 + 0.53 MHz, BIC -236 vs -33 for
# f0 fixed at the apparent centre 3.90) and the lines at ~1.0, 3.15 and 7.9 / 8.4 MHz of the raw average give f_c = 4.70.
# The predicted couplings are used as they come from the network; there is no post-hoc filtering of the 13C list.
# ==========================================================
import argparse, csv, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import resolve_weights, repo_path, P
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(P.experiment_raw)); ap.add_argument("--refs", default=str(P.experiment_refs))
ap.add_argument("--core-ckpt", default="core", help="released weight name, .pt file or checkpoint directory")
ap.add_argument("--predictor", default="predictor"); ap.add_argument("--aux", nargs=3, default=["aux_t2", "aux_pl", "aux_f"], metavar=("T2", "PL", "F"))
ap.add_argument("--experiments", default="2.23*GHz_Ramsey*", help="glob under <refs>/{train,test}")
ap.add_argument("--k-list", type=int, nargs="+", default=[5, 10]); ap.add_argument("--n-rep", type=int, default=2000)
ap.add_argument("--rabi", type=float, default=3.57); ap.add_argument("--t-pulse", type=float, default=70.0)
ap.add_argument("--f-art", type=float, default=5.0, help="artificial detuning of all experiments (MHz)")
ap.add_argument("--a-n", type=float, default=2.17, help="nominal 14N splitting for the reconstruction (MHz)")
ap.add_argument("--n-recon", type=int, default=500, help="traces per experiment for the per-trace reconstruction");
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=str(P.results / "exp_pipeline_b50"))
a = ap.parse_args(); a.out = repo_path(a.out)
from simulation.ramsey_fast import ramsey_probability
from inference.experiment_io import load_raw_experiment, k_average_raw, T_GRID
from models.loading import load_core, load_aux, load_predictor
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); T = torch.from_numpy(T_GRID.astype(np.float32)).to(DEV)
W = lambda w: resolve_weights(w)[0]
core = load_core(W(a.core_ckpt), DEV)
AUX = {task: load_aux(task, W(w), DEV) for task, w in zip(("t2", "pl", "f"), a.aux)}
P = load_predictor(W(a.predictor), DEV)

@torch.no_grad()
def predict(y):
    """y [N,200] PL % -> dict of numpy arrays: t2 (ns), pl, f (MHz), count, cij [N,10] (kHz), p_strong"""
    out = {k: [] for k in ("t2", "pl", "f", "count", "cij", "p_strong")}
    for i in range(0, len(y), 4096):
        x = y[i:i + 4096]; t2 = AUX["t2"](x, T).float().view(-1); pl = AUX["pl"](x, T).float().view(-1); f = AUX["f"](x, T).float().view(-1)
        with torch.autocast(DEV.type, enabled=DEV.type == "cuda"): o = P(x.unsqueeze(1), pl_gt=pl, t2_ns_gt=t2)
        for k, v in (("t2", t2), ("pl", pl), ("f", f), ("count", o["count_logits"].argmax(1)), ("cij", o["cij_pred"].float()),
                     ("p_strong", torch.sigmoid(o["strong_logit"].float()))): out[k].append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}

@torch.no_grad()
def denoise(noisy, clean):
    x = torch.from_numpy(noisy).to(DEV); c = torch.from_numpy(clean).to(DEV); lo, hi = c.amin(-1, keepdim=True), c.amax(-1, keepdim=True); sp = hi - lo
    ys = []
    for i in range(0, len(x), 8192):
        o = core(((x[i:i + 8192] - lo[i:i + 8192]) / sp[i:i + 8192]).unsqueeze(1), T.expand(len(x[i:i + 8192]), -1)); o = o[0] if isinstance(o, (tuple, list)) else o
        ys.append(o[:, 0] * sp[i:i + 8192] + lo[i:i + 8192])
    return torch.cat(ys)

def fftn(y):
    m = np.abs(np.fft.rfft(y - y.mean())); return m / m.max()
FREQ = np.fft.rfftfreq(200, 0.05)                               # MHz
def peaks(y, n=6, thr=0.15):
    m = fftn(y); i = [j for j in range(1, len(m) - 1) if m[j] >= m[j - 1] and m[j] > m[j + 1] and m[j] >= thr]
    return [(FREQ[j], m[j]) for j in sorted(i, key=lambda j: -m[j])[:n]]
q = lambda v: (float(np.median(v)), float(np.percentile(v, 16)), float(np.percentile(v, 84)))

OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); rows = []; rng = np.random.default_rng(a.seed)
folders = sorted(glob.glob(os.path.join(a.refs, "train", a.experiments + "/")) + glob.glob(os.path.join(a.refs, "test", a.experiments + "/")),
                 key=lambda f: os.path.basename(os.path.normpath(f)))
DELTA_C = {"2.23303GHz_Ramsey12_38": -0.2, "2.23453GHz_Ramsey17_23": -0.3, "2.23500GHz_Ramsey12_54": -1.0 + a.a_n / 2,
           "2.23468GHz_Ramsey17_09": 0.0, "2.23500GHz_Ramsey17_09": -0.9 + a.a_n / 2, "2.23505GHz_Ramsey23_49": 0.0,
           "2.23506GHz_Ramsey01_59": 0.4, "2.23462GHz_Ramsey11_40": None}      # FFT centre - 5.0 MHz; None = unclear -> f encoder
def reconstruct(pl, f_eff, A_kHz, t2_ns):
    p = ramsey_probability(T_GRID / 1000, a.f_art, np.asarray(A_kHz) / 1000, A_N=a.a_n, omega=a.rabi,
                           t_pulse=a.t_pulse / 1000, delta_c=f_eff - a.f_art, t2=t2_ns / 1000)
    return pl + (100 - pl) * (1 - p)

for folder in folders:
    name = os.path.basename(os.path.normpath(folder)); split = Path(folder).parent.name
    e = load_raw_experiment(os.path.join(a.raw, name), glob.glob(os.path.join(folder, "ramsey_pl_fit_curve_constrained*.txt"))[0])
    p = k_average_raw(e, a.k_list, a.n_rep, rng); y = denoise(p["noisy"], p["clean"]); r = predict(y)
    ref = predict(torch.from_numpy(e["clean"][None]).to(DEV))
    n = int(np.bincount(r["count"]).argmax()); sel = r["count"] == n; A = np.median(r["cij"][sel][:, :n], 0) if n else np.zeros(0)
    t2m, plm, fm = np.median(r["t2"][sel]), np.median(r["pl"][sel]), np.median(r["f"][sel])
    fc = fm if DELTA_C.get(name) is None else a.f_art + DELTA_C[name]
    rec = reconstruct(plm, fc, A, t2m)
    # per-trace reconstruction from each trace's own prediction (a random subset), as the "representative example" of the manuscript
    sub = np.random.default_rng(a.seed).choice(len(p["k"]), min(a.n_recon, len(p["k"])), replace=False); fr = fftn(e["clean"]); pt = []
    for i in sub:
        x = reconstruct(r["pl"][i], fc, r["cij"][i][:r["count"][i]], r["t2"][i])
        pt.append((np.sqrt(((x - e["clean"]) ** 2).mean()), np.sqrt(((fftn(x) - fr) ** 2).mean()), i))
    pt = np.array(pt); ib = int(pt[pt[:, 1].argmin(), 2])
    rmse_den = np.sqrt(((y.cpu().numpy() - p["clean"]) ** 2).mean(-1))
    row = dict(experiment=name, split=split, sweeps=len(e["S"]), n=len(p["k"]), rmse_noisy=float(np.median(np.sqrt(((p["noisy"] - p["clean"]) ** 2).mean(-1)))),
               rmse_core=float(np.median(rmse_den)), f_art=a.f_art, f_center=float(fc), delta_c=float(fc - a.f_art),
               t2_ns=q(r["t2"]), pl=q(r["pl"]), f_MHz=q(r["f"]), count_mode=n, count_frac=float(sel.mean()),
               count_hist=np.bincount(r["count"], minlength=11).tolist(), A_kHz=[float(x) for x in A], strong_frac=float((r["p_strong"] > 0.5).mean()),
               p_strong_mean=float(r["p_strong"].mean()),
               ref_input=dict(t2_ns=float(ref["t2"][0]), pl=float(ref["pl"][0]), f_MHz=float(ref["f"][0]), count=int(ref["count"][0]),
                              A_kHz=[float(x) for x in ref["cij"][0][:int(ref["count"][0])]], p_strong=float(ref["p_strong"][0])),
               recon_rmse_pp=float(np.sqrt(((rec - e["clean"]) ** 2).mean())), recon_rmse_fft=float(np.sqrt(((fftn(rec) - fftn(e["clean"])) ** 2).mean())),
               trace_recon=dict(n=len(pt), rmse_pp_median=float(np.median(pt[:, 0])), rmse_fft_median=float(np.median(pt[:, 1])), rmse_fft_best=float(pt[:, 1].min()),
                                best=dict(k=int(p["k"][ib]), count=int(r["count"][ib]), A_kHz=[float(v) for v in r["cij"][ib][:r["count"][ib]]],
                                          t2_ns=float(r["t2"][ib]), pl=float(r["pl"][ib]), f_MHz=float(r["f"][ib]), rmse_pp=float(pt[pt[:, 1].argmin(), 0]))),
               ref_fft_peaks=[(round(f, 2), round(m, 2)) for f, m in peaks(e["clean"])], recon_fft_peaks=[(round(f, 2), round(m, 2)) for f, m in peaks(rec)])
    rows.append(row); np.savez_compressed(OUT / f"{name}.npz", t_ns=T_GRID, reference=e["clean"], reconstruction=rec, **{k: v for k, v in r.items()}, k=p["k"], rmse_core=rmse_den)
json.dump(dict(args={k: v for k, v in vars(a).items() if k not in ("raw", "refs", "out")}, experiments=rows), open(OUT / "summary.json", "w"), indent=1)

f3 = lambda t: f"{t[0]:.0f} [{t[1]:.0f}, {t[2]:.0f}]"; f2 = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
print(f"K = {a.k_list}, {a.n_rep} K-averages per K; medians [16 %, 84 %]\n")
print(f"{'experiment':24s} {'split':5s} | {'noisy':>5s} {'core':>5s} | {'T2* ns':>18s} | {'PL %':>19s} | {'f MHz':>17s} | n13C (frac) | strong | |A| kHz")
for r in rows:
    print(f"{r['experiment']:24s} {r['split']:5s} | {r['rmse_noisy']:5.2f} {r['rmse_core']:5.2f} | {f3(r['t2_ns']):>18s} | {f2(r['pl']):>19s} | {f2(r['f_MHz']):>17s} "
          f"dc={r['delta_c']:+.2f} | {r['count_mode']:2d} ({r['count_frac']:.2f})   | {r['strong_frac']:6.2f} | {' '.join(f'{x:.0f}' for x in r['A_kHz'])}")
print(f"\nreference curve as input (no denoiser)\n{'experiment':24s} | {'T2* ns':>6s} {'PL %':>6s} {'f MHz':>6s} | n13C | P(strong) | |A| kHz")
for r in rows:
    x = r["ref_input"]; print(f"{r['experiment']:24s} | {x['t2_ns']:6.0f} {x['pl']:6.2f} {x['f_MHz']:6.2f} | {x['count']:4d} | {x['p_strong']:9.3f} | {' '.join(f'{v:.0f}' for v in x['A_kHz'])}")
print(f"\nforward reconstruction from the median prediction vs reference; FFT peaks (MHz: relative height, >= 0.15)\n{'experiment':24s} | RMSE pp  RMSE_FFT | reference peaks | reconstruction peaks")
for r in rows:
    pk = lambda l: " ".join(f"{f:.1f}:{m:.2f}" for f, m in l)
    print(f"{r['experiment']:24s} | {r['recon_rmse_pp']:7.3f} {r['recon_rmse_fft']:9.3f} | {pk(r['ref_fft_peaks'])} | {pk(r['recon_fft_peaks'])}")
print(f"\nper-trace reconstruction ({a.n_recon} traces per experiment): median RMSE pp / RMSE_FFT; best trace by RMSE_FFT\n"
      f"{'experiment':24s} | med pp  med FFT | best FFT  pp   K  n13C  T2* ns   PL %  f MHz  |A| kHz")
for r in rows:
    t = r["trace_recon"]; b = t["best"]
    print(f"{r['experiment']:24s} | {t['rmse_pp_median']:6.3f} {t['rmse_fft_median']:8.3f} | {t['rmse_fft_best']:8.3f} {b['rmse_pp']:5.2f} {b['k']:3d} {b['count']:5d} {b['t2_ns']:7.0f} "
          f"{b['pl']:6.2f} {b['f_MHz']:6.2f}  {' '.join(f'{v:.0f}' for v in b['A_kHz'])}")
print(f"-> {OUT}")
