"""Experimental Ramsey data: raw single sweeps -> K-sweep averages with delta-method uncertainty (manuscript appendix).

Time convention of every network: the 200 points tau = 0, 50, ..., 9950 ns (T_GRID). The -50 ns bright reference row of the
raw files is used only for the normalisation PL(%) = 100 * PL(tau) / PL(-50 ns); the 10000 ns row is dropped.
"""
from __future__ import annotations
import glob, os
import numpy as np

T_GRID = np.arange(200) * 50.0          # ns
T_REF = -50.0

# ---------------- experimental data (PL_converted/<experiment>/) ----------------
def load_experiment(folder):
    """-> dict(name, sweeps [n,200] in acquisition order, sweeps_ref [n], clean [200], clean_ref)
    Single sweeps: <f>_NNN.PL.txt (time ns, PL_norm, PL %); reference: *clean*.txt (time ns, fitted PL %).
    <f>_ref.PL.txt is the average of all sweeps, not a sweep, and is skipped."""
    cf = glob.glob(os.path.join(folder, "*clean*.txt"))
    if not cf: raise FileNotFoundError(f"no *clean*.txt in {folder}")
    c = np.loadtxt(cf[0], comments="#"); need = np.concatenate([[T_REF], T_GRID])
    def pick(t, y, what):
        i = np.searchsorted(t, need)
        if i.max() >= len(t) or not np.allclose(t[i], need): raise ValueError(f"{what}: time grid does not contain -50, 0, ..., 9950 ns")
        return y[i]
    cl = pick(c[:, 0], c[:, 1], cf[0]); sw = []
    for f in sorted(glob.glob(os.path.join(folder, "*.PL.txt"))):
        if f.endswith("_ref.PL.txt"): continue
        d = np.loadtxt(f, comments="#")
        try: sw.append(pick(d[:, 0], d[:, -1], f))
        except ValueError: continue
    if not sw: raise FileNotFoundError(f"no usable *.PL.txt sweeps in {folder}")
    sw = np.asarray(sw, np.float32)
    return dict(name=os.path.basename(os.path.normpath(folder)), sweeps=sw[:, 1:], sweeps_ref=sw[:, 0],
                clean=cl[1:].astype(np.float32), clean_ref=float(cl[0]))

def reference_uncertainty(exp):
    """How well the fitted reference represents the data, in PL percentage points.
    -> (RMSE(average of all sweeps, reference), noise of that average, excess = sqrt(max(rmse^2 - noise^2, 0)))
    The noise of the all-sweep average is estimated without the reference from the difference of the averages of the
    first and the second half of the sweeps: rms(first - second) / 2."""
    sw = exp["sweeps"]; h = len(sw) // 2
    rmse = float(np.sqrt(((sw.mean(0) - exp["clean"]) ** 2).mean()))
    noise = float(np.sqrt(((sw[:h].mean(0) - sw[h:2 * h].mean(0)) ** 2).mean()) / 2)
    return rmse, noise, float(np.sqrt(max(rmse ** 2 - noise ** 2, 0.0)))

def k_average_samples(exp, k_list, n_rep, rng):
    """Random K-sweep averages (subsets without replacement, as in the manuscript).
    PL_converted stores the normalised PL of each sweep but not the raw signal / normalisation counts, so
    noisy = mean of the K PL traces and u = standard error of that mean (std over the K sweeps, ddof=1, / sqrt(K)).
    -> dict of arrays: noisy [N,200], u [N,200], ref [N], clean [N,200], k [N]"""
    sw, n = exp["sweeps"], len(exp["sweeps"]); out = dict(noisy=[], u=[], ref=[], k=[])
    for k in k_list:
        if k < 2 or k > n: continue
        for _ in range(n_rep):
            i = rng.choice(n, k, replace=False); s = sw[i]
            out["noisy"].append(s.mean(0)); out["u"].append(s.std(0, ddof=1) / np.sqrt(k)); out["ref"].append(exp["sweeps_ref"][i].mean()); out["k"].append(k)
    N = len(out["k"])
    return dict(noisy=np.asarray(out["noisy"], np.float32), u=np.asarray(out["u"], np.float32), ref=np.asarray(out["ref"], np.float32),
                clean=np.repeat(exp["clean"][None], N, 0), k=np.asarray(out["k"], np.int32))

# ---------------- raw experimental sweeps (Ramsey_data/<experiment>/*.dat), processing of the manuscript ----------------
def sweep_index(path):
    """sweep number of '<...>GHz_<NNN> Ramsey*.dat': sweeps are taken in acquisition order whatever the zero-padding
    ('_7' / '_07' / '_007'); a plain name sort puts '_100' before '_11' on unpadded files"""
    b = os.path.basename(path); return int(b.split("GHz_", 1)[1].split(" ", 1)[0])

def load_raw_experiment(folder, ref_txt):
    """Raw single sweeps '<f>GHz_NNN Ramsey*.dat' (time ns, PL ratio, normalisation counts, signal counts; 202 rows:
    -50 ns bright reference, 0..10000 ns) and the fitted reference (t_ns, PL %; -50 ns row = 100).
    -> dict(name, S [n,201], N [n,201] (column 0 = -50 ns, then tau = 0..9950 ns; acquisition order), clean [200], clean_ref)"""
    need = np.concatenate([[T_REF], T_GRID]); S, N = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*GHz_[0-9]* Ramsey*.dat")), key=sweep_index):   # not the '..._Integ01 Ramsey*.dat' average
        d = np.loadtxt(f); i = np.searchsorted(d[:, 0], need)
        if i.max() >= len(d) or not np.allclose(d[i, 0], need): continue
        N.append(d[i, 2]); S.append(d[i, 3])
    if not S: raise FileNotFoundError(f"no usable sweeps in {folder}")
    c = np.loadtxt(ref_txt, comments="#"); i = np.searchsorted(c[:, 0], need)
    if not np.allclose(c[i, 0], need): raise ValueError(f"{ref_txt}: time grid does not contain -50, 0, ..., 9950 ns")
    return dict(name=os.path.basename(os.path.normpath(folder)), S=np.asarray(S), N=np.asarray(N),
                clean=c[i[1:], 1].astype(np.float32), clean_ref=float(c[i[0], 1]))

def k_average_raw(exp, k_list, n_rep, rng, sweeps=None):
    """Random K-sweep averages as in the manuscript (appendix on resampling): ratio of means PL_j = mean(S_j) / mean(N_j),
    delta-method variance with the S-N covariance over the K sweeps, PL(%) = 100 PL_j / PL(-50 ns) with the uncertainty of
    the -50 ns point propagated. `sweeps` restricts the draw to a slice of the sweeps.
    -> dict of arrays: noisy [M,200], u [M,200] (PL %), ref [M] (= 100), clean [M,200], k [M]"""
    S, N = (exp["S"], exp["N"]) if sweeps is None else (exp["S"][sweeps], exp["N"][sweeps]); n = len(S); out = dict(noisy=[], u=[], k=[])
    for k in k_list:
        if k < 2 or k > n: continue
        for _ in range(n_rep):
            i = rng.choice(n, k, replace=False); s, m = S[i], N[i]; ms, mn = s.mean(0), m.mean(0)
            cov = ((s - ms) * (m - mn)).sum(0) / (k - 1)
            var = (s.var(0, ddof=1) / mn ** 2 + ms ** 2 * m.var(0, ddof=1) / mn ** 4 - 2 * ms * cov / mn ** 3) / k
            r, ur = ms / mn, np.sqrt(np.maximum(var, 0))
            out["noisy"].append(100 * r[1:] / r[0]); out["k"].append(k)
            out["u"].append(100 * np.sqrt((ur[1:] / r[0]) ** 2 + (r[1:] * ur[0] / r[0] ** 2) ** 2))
    M = len(out["k"])
    return dict(noisy=np.asarray(out["noisy"], np.float32), u=np.asarray(out["u"], np.float32), ref=np.full(M, 100.0, np.float32),
                clean=np.repeat(exp["clean"][None], M, 0), k=np.asarray(out["k"], np.int32))
