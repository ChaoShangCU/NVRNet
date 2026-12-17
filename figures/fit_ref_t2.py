#!/usr/bin/env python
# ==========================================================
# REF-T2 REFITS (used by Fig. 8, Fig. 10 --old, Tables II/S): unified T2* refit of the experimental reference data.
# Data: the all-sweep average of each experiment (ratio of means, PL %, 200 points tau = 0..9950 ns).
# Model: PL(t) = C - exp(-(t/T2)^2) * prod_i cos(pi A_i t) * sum_{m=-1,0,1} B_m cos(2pi (f0 + m aN) t + phi_m)
#   (unpolarized 13C: each coupling multiplies the oscillation by cos(pi A t); shared across the triplet)
# n13C = 0, 1, 2 fitted with multistart least squares; model selection by BIC. 1-sigma from the jacobian.
#   python figures/fit_ref_t2.py --config figures/configs/ref_t2_refit.yaml          -> <results>/ref_t2_refit.json (free f0)
#   python figures/fit_ref_t2.py --config figures/configs/ref_t2_refit_fixedf.yaml   -> <results>/ref_t2_refit_fixedf.json
# ==========================================================
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import parse_args, repo_path, P
from inference.experiment_io import load_raw_experiment, T_GRID

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(P.experiment_raw))
ap.add_argument("--refs", default=str(P.experiment_refs), help="defines the experiment list (train/ + test/)")
ap.add_argument("--max-c13", type=int, default=2)
ap.add_argument("--fix-f0", nargs="*", default=[], help="name=f0_MHz: fix the triplet centre of these experiments (FFT centre)")
ap.add_argument("--out", default=None, help="default: <results>/ref_t2_refit.json, or ref_t2_refit_fixedf.json with --fix-f0")
a = parse_args(ap); a.out = repo_path(a.out) if a.out else str(P.results / ("ref_t2_refit_fixedf.json" if a.fix_f0 else "ref_t2_refit.json")); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
T = T_GRID / 1000.0                                           # us
# Free fit only: number of 13C to USE where it differs from the BIC choice (chosen_n13 keeps the BIC choice).
# 12_54 (NV 3) and 17_09 (NV 6) at 2.23500 GHz are the same NV measured twice; NV 6 selects n = 1 (the 2.1 MHz 13C),
# NV 3 selects n = 2 with an extra 0.12 MHz term that trades against T2*. Both are reported with the n = 1 model.
USE_N = {"2.23500GHz_Ramsey12_54": 1}
USE_N_NOTE = ("used_n13 = 1 for consistency with the repeated measurement 2.23500GHz_Ramsey17_09 (same NV, n = 1); "
              "the BIC choice is n = {n}: BIC {bic:.1f}, T2* = {t2:.2f} +- {s:.2f} us, A = {A} MHz")
# Free fit only: remarks stored with the experiment. 17_23 (NV 2): Table II / Fig. 9a now use the free fit (family-G 13C).
NOTE = {"2.23453GHz_Ramsey17_23": "Table II / Fig. 9a use this free fit (n = 2, family-G 13C, f0 = 4.70 MHz); superseded published value = the "
                                  "fixed-f0 fit (ref_t2_refit_fixedf.json, f0 = 3.90 MHz): n = 1, A = 0.47 MHz, T2* = 1.83 +- 0.15 us, "
                                  "rmse 0.796 pp, BIC -33.2"}

def model(p, nA):
    C, T2, f0, aN = p[0], p[1], p[2], p[3]
    B, phi, A = p[4:7], p[7:10], p[10:10 + nA]
    env = np.exp(-(T / T2) ** 2)
    for Ai in A: env = env * np.cos(np.pi * Ai * T)
    osc = sum(B[m] * np.cos(2 * np.pi * (f0 + (m - 1) * aN) * T + phi[m]) for m in range(3))
    return C - env * osc

def fit_one(y, nA, f0_fix=None):
    N = len(y); fft = np.abs(np.fft.rfft(y - y.mean())); fr = np.fft.rfftfreq(N, 0.05)
    pk = [fr[j] for j in range(2, len(fr) - 1) if fft[j] >= fft[j - 1] and fft[j] > fft[j + 1]]
    cands = [f0_fix] if f0_fix else ([f for f in pk if 3.0 <= f <= 7.0][:4] or [5.0])
    amp0 = 2 * fft.max() / N
    best = None
    for f0 in cands:
        for t20 in (0.5, 1.0, 2.0):
            for A0 in ([[]] if nA == 0 else [[x] for x in (0.15, 0.3, 0.5, 0.8, 1.2)] if nA == 1
                       else [[x, z] for x in (0.15, 0.3, 0.6) for z in (0.3, 0.8, 1.5)]):
                p0 = np.r_[np.median(y), t20, f0, 2.2, [amp0] * 3, [0.0] * 3, A0]
                fl, fh = (f0_fix - 0.02, f0_fix + 0.02) if f0_fix else (3.0, 7.0)
                lo = np.r_[50.0, 0.05, fl, 2.0, [-30] * 3, [-np.pi] * 3, [0.05] * nA]
                hi = np.r_[100.0, 20.0, fh, 2.4, [30] * 3, [np.pi] * 3, [3.5] * nA]
                try: r = least_squares(lambda p: model(p, nA) - y, np.clip(p0, lo, hi), bounds=(lo, hi), max_nfev=4000)
                except Exception: continue
                if best is None or r.cost < best.cost: best = r
    rss = 2 * best.cost; k = len(best.x)
    J = best.jac; cov = np.linalg.pinv(J.T @ J) * rss / max(N - k, 1)
    return dict(p=best.x, t2_us=best.x[1], t2_sigma=float(np.sqrt(cov[1, 1])), f0=best.x[2], aN=best.x[3],
                A_MHz=[float(v) for v in best.x[10:10 + nA]], rmse=float(np.sqrt(rss / N)), bic=float(N * np.log(rss / N) + k * np.log(N)))

rows = []
for folder in sorted(glob.glob(os.path.join(a.refs, "train", "2.23*GHz_Ramsey*/")) + glob.glob(os.path.join(a.refs, "test", "2.23*GHz_Ramsey*/")),
                    key=lambda f: os.path.basename(os.path.normpath(f))):   # the 8 NVs of PL_converted; the 2.377 GHz experiments are not among them
    name = os.path.basename(os.path.normpath(folder))
    e = load_raw_experiment(os.path.join(a.raw, name), glob.glob(os.path.join(folder, "ramsey_pl_fit_curve_constrained*.txt"))[0])
    ms, mn = e["S"].mean(0), e["N"].mean(0); r = ms / mn; y = 100 * r[1:] / r[0]
    f0_fix = dict(kv.split("=") for kv in a.fix_f0).get(name)
    fits = [fit_one(y, nA, float(f0_fix) if f0_fix else None) for nA in range(a.max_c13 + 1)]
    sel = int(np.argmin([f["bic"] for f in fits])); used = USE_N.get(name, sel) if not f0_fix else sel
    extra = dict(used_n13=used, note=USE_N_NOTE.format(n=sel, bic=fits[sel]["bic"], t2=fits[sel]["t2_us"], s=fits[sel]["t2_sigma"],
                                                          A=", ".join(f"{v:.2f}" for v in fits[sel]["A_MHz"]))) if used != sel else dict(used_n13=sel)
    if not f0_fix and name in NOTE: extra["note"] = (extra["note"] + "; " if "note" in extra else "") + NOTE[name]
    rows.append(dict(experiment=name, n_sweeps=len(e["S"]), f0_fixed=float(f0_fix) if f0_fix else None, chosen_n13=sel, **extra,
                     fits=[{k: (v.tolist() if k == "p" else v) for k, v in f.items()} for f in fits]))   # p = [C, T2, f0, aN, B(3), phi(3), A(nA)]
json.dump(rows, open(a.out, "w"), indent=1, default=float)
print(f"{'experiment':24s} {'sweeps':>6s} | n=0: T2 us (rmse) | n=1: T2 us (rmse) A | n=2: T2 us (rmse) A | chosen: T2* +- sigma, f0, aN")
for r in rows:
    f = r["fits"]; c = f[r["used_n13"]]
    msg = " | ".join(f"{x['t2_us']:.3f} ({x['rmse']:.3f})" + ("" if not x["A_MHz"] else " A=" + ",".join(f"{v:.2f}" for v in x["A_MHz"])) for x in f)
    print(f"{r['experiment']:24s} {r['n_sweeps']:6d} | {msg} | n={r['used_n13']}: T2*={c['t2_us']:.3f}+-{c['t2_sigma']:.3f} us, f0={c['f0']:.2f}, aN={c['aN']:.3f}, rmse={c['rmse']:.3f} pp")
print(f"-> {a.out}")
