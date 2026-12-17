# REFIT3 (used by Fig. 8, Fig. 10 and Table II v3): uniform free-f0 least-squares refit of the all-sweep averages of NV 1-3 with the
# model / bounds / multistart of figures/fit_ref_t2.py, extended to n13C = 0..3; the BIC picks n (NV 1: 3, NV 2: 2, NV 3: 2).
#   python figures/refit3.py      needs: experimental data  ->  <results>/refit3.json
import glob, json, os, sys, numpy as np
from scipy.optimize import least_squares
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import P
from inference.experiment_io import load_raw_experiment, T_GRID
RAW, REFS = str(P.experiment_raw), str(P.experiment_refs)
T = T_GRID / 1000.0
def model(p, nA):
    C, T2, f0, aN = p[0], p[1], p[2], p[3]; B, phi, A = p[4:7], p[7:10], p[10:10 + nA]
    env = np.exp(-(T / T2) ** 2)
    for Ai in A: env = env * np.cos(np.pi * Ai * T)
    return C - env * sum(B[m] * np.cos(2 * np.pi * (f0 + (m - 1) * aN) * T + phi[m]) for m in range(3))
def grid(nA):
    if nA == 0: return [[]]
    if nA == 1: return [[x] for x in (0.15, 0.3, 0.5, 0.8, 1.2)]
    if nA == 2: return [[x, z] for x in (0.15, 0.3, 0.6) for z in (0.3, 0.8, 1.5)]
    return [[x, z, w] for x in (0.15, 0.3, 0.6) for z in (0.3, 0.8, 1.5) for w in (0.5, 1.0, 2.1)]
def fit_one(y, nA):
    N = len(y); fft = np.abs(np.fft.rfft(y - y.mean())); fr = np.fft.rfftfreq(N, 0.05)
    pk = [fr[j] for j in range(2, len(fr) - 1) if fft[j] >= fft[j - 1] and fft[j] > fft[j + 1]]
    cands = [f for f in pk if 3.0 <= f <= 7.0][:4] or [5.0]; amp0 = 2 * fft.max() / N; best = None
    for f0 in cands:
        for t20 in (0.5, 1.0, 2.0):
            for A0 in grid(nA):
                p0 = np.r_[np.median(y), t20, f0, 2.2, [amp0] * 3, [0.0] * 3, A0]
                lo = np.r_[50.0, 0.05, 3.0, 2.0, [-30] * 3, [-np.pi] * 3, [0.05] * nA]
                hi = np.r_[100.0, 20.0, 7.0, 2.4, [30] * 3, [np.pi] * 3, [3.5] * nA]
                r = least_squares(lambda p: model(p, nA) - y, np.clip(p0, lo, hi), bounds=(lo, hi), max_nfev=4000)
                if best is None or r.cost < best.cost: best = r
    rss = 2 * best.cost; k = len(best.x); J = best.jac; cov = np.linalg.pinv(J.T @ J) * rss / max(N - k, 1)
    return dict(p=best.x.tolist(), n=nA, t2=best.x[1], s=float(np.sqrt(cov[1, 1])), f0=best.x[2], aN=best.x[3], A=sorted(best.x[10:].tolist(), reverse=True),
                Asig=[float(np.sqrt(cov[10+i,10+i])) for i in range(nA)], rmse=float(np.sqrt(rss / N)), bic=float(N * np.log(rss / N) + k * np.log(N)))
out = {}
for nv, name in [("NV1", "2.23303GHz_Ramsey12_38"), ("NV2", "2.23453GHz_Ramsey17_23"), ("NV3", "2.23500GHz_Ramsey12_54")]:
    ref = glob.glob(f"{REFS}/test/{name}/ramsey_pl_fit_curve_constrained*.txt")[0]
    e = load_raw_experiment(f"{RAW}/{name}", ref); r = e["S"].mean(0) / e["N"].mean(0); y = 100 * r[1:] / r[0]
    fits = [fit_one(y, n) for n in range(4)]; out[nv] = dict(name=name, sweeps=len(e["S"]), bic_n=int(np.argmin([f["bic"] for f in fits])), fits=fits)
    for f in out[nv]["fits"]:
        print(nv, name, len(e["S"]), f"n={f['n']} T2={f['t2']:.3f}+-{f['s']:.3f} f0={f['f0']:.3f} aN={f['aN']:.3f} A={[round(a,3) for a in f['A']]} sA={[round(a,3) for a in f['Asig']]} rmse={f['rmse']:.4f} BIC={f['bic']:.1f}", flush=True)
P.results.mkdir(parents=True, exist_ok=True); json.dump(out, open(P.results / "refit3.json", "w"), indent=1)
print("->", P.results / "refit3.json")
