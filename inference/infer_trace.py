#!/usr/bin/env python
"""End-to-end NVRNet inference on one experimental Ramsey trace:
    few-sweep trace -> denoised trace -> 13C count n, couplings |A_par| (kHz), T2* (us), PL level, detuning.

Input, one of
  --sweeps DIR [--k K]   raw single sweeps '<f>GHz_NNN Ramsey*.dat' (tau ns, PL ratio, norm. counts, signal counts; the
                         -50 ns bright-reference row first). The first K sweeps are averaged as in the paper (ratio of
                         means, PL % relative to the -50 ns point, delta-method uncertainty).
  --trace CSV            an already averaged trace: columns tau_ns, PL_percent (header line optional); the 200 points
                         tau = 0, 50, ..., 9950 ns are used, other rows (-50 ns, 10000 ns) are ignored.
Normalisation of the denoiser input (see inference/pipeline.py):
  --reference TXT        fitted reference curve of the NV (tau ns, PL %): min / max of the reference, as in the paper;
  otherwise              min / max of the smoothed input ('self'; not used for the paper results).
Output: <out>/result.json, <out>/denoised.csv (tau_ns, input, denoised, reconstruction), <out>/trace.png.

  python inference/infer_trace.py --sweeps inference/example/sweeps --k 10 --reference inference/example/reference_fit.txt
  python inference/infer_trace.py --trace inference/example/trace_K10.csv
Runs on the CPU when no CUDA GPU is available (--device cpu forces it).
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from inference.experiment_io import T_GRID, T_REF, sweep_index
from inference.pipeline import NVRNet, Settings, self_minmax, FREQ


def read_trace(path):
    d = np.genfromtxt(path, delimiter=",", comments="#", invalid_raise=False)
    d = d[~np.isnan(d).any(1)]; i = np.searchsorted(d[:, 0], T_GRID)
    if i.max() >= len(d) or not np.allclose(d[i, 0], T_GRID): raise SystemExit(f"{path}: needs the 200 points tau = 0, 50, ..., 9950 ns")
    return d[i, 1].astype(np.float32)


def read_sweeps(folder, k):
    """first k sweeps -> (PL % [200], uncertainty [200]) with the estimator of experiment_io.k_average_raw, fixed subset"""
    need = np.concatenate([[T_REF], T_GRID]); S, N = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*GHz_[0-9]* Ramsey*.dat")), key=sweep_index):
        d = np.loadtxt(f); i = np.searchsorted(d[:, 0], need)
        if i.max() < len(d) and np.allclose(d[i, 0], need): N.append(d[i, 2]); S.append(d[i, 3])
        if len(S) == k: break
    if len(S) < max(k, 2): raise SystemExit(f"{folder}: {len(S)} usable sweeps, need {k} (>= 2)")
    s, m = np.asarray(S), np.asarray(N); ms, mn = s.mean(0), m.mean(0); cov = ((s - ms) * (m - mn)).sum(0) / (k - 1)
    var = (s.var(0, ddof=1) / mn ** 2 + ms ** 2 * m.var(0, ddof=1) / mn ** 4 - 2 * ms * cov / mn ** 3) / k
    r, ur = ms / mn, np.sqrt(np.maximum(var, 0))
    return (100 * r[1:] / r[0]).astype(np.float32), (100 * np.sqrt((ur[1:] / r[0]) ** 2 + (r[1:] * ur[0] / r[0] ** 2) ** 2)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sweeps", help="folder of raw single-sweep .dat files"); src.add_argument("--trace", help="CSV: tau_ns, PL_percent")
    ap.add_argument("--k", type=int, default=10, help="--sweeps: number of sweeps to average (the first K)")
    ap.add_argument("--reference", help="fitted reference curve (tau ns, PL %%) for the min-max normalisation of the paper")
    ap.add_argument("--adapters", action="store_true", help="--sweeps only: core + uncertainty adapters (Fig. 5) instead of the core alone")
    ap.add_argument("--f-center", type=float, default=None, help="fringe centre f_art + delta_c (MHz) for the reconstruction; default: detuning encoder")
    ap.add_argument("--f-art", type=float, default=5.0); ap.add_argument("--a-n", type=float, default=2.17)
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--out", default=str(ROOT / "inference" / "example" / "output"))
    a = ap.parse_args()

    u = None
    if a.sweeps: y, u = read_sweeps(a.sweeps, a.k); src = f"{a.sweeps} (first {a.k} sweeps)"
    else: y = read_trace(a.trace); src = a.trace
    if a.reference:
        ref = np.loadtxt(a.reference, comments="#"); i = np.searchsorted(ref[:, 0], T_GRID)
        if i.max() >= len(ref) or not np.allclose(ref[i, 0], T_GRID): raise SystemExit(f"{a.reference}: needs tau = 0, 50, ..., 9950 ns")
        r = ref[i, 1]; lo, hi, norm = np.array([[r.min()]], np.float32), np.array([[r.max()]], np.float32), "reference"
    else:
        lo, hi = self_minmax(y[None]); norm = "self (smoothed input)"
        print("note: no --reference given; normalising by the smoothed input (not the convention of the paper results)")
    if a.adapters and u is None: raise SystemExit("--adapters needs --sweeps (the adapters use the per-point uncertainty)")

    net = NVRNet(device=a.device, adapters=a.adapters)
    den = net.denoise(y[None], lo, hi, u=None if u is None else u[None], ref_pl=np.array([100.0], np.float32))
    r = net.predict(den)
    n = int(r["count"][0]); A = [float(v) for v in r["A_kHz"][0]]; t2 = float(r["t2_ns"][0]); pl = float(r["pl"][0]); f = float(r["f_MHz"][0])
    fc = a.f_center if a.f_center is not None else f
    rec = net.reconstruct(pl, fc, A, t2, Settings(f_art=a.f_art, a_n=a.a_n))
    res = dict(input=src, n_points=200, normalisation=norm, denoiser="core + adapters" if a.adapters else "core", device=str(net.dev),
               n_13C=n, count_probability=[round(float(p), 4) for p in r["count_prob"][0]], A_par_kHz=[round(v, 1) for v in A],
               T2_star_us=round(t2 / 1000, 3), PL_level_percent=round(pl, 3), detuning_f_eff_MHz=round(f, 3),
               p_strong_13C=round(float(r["p_strong"][0]), 3), reconstruction_f_center_MHz=round(fc, 3),
               rmse_input_vs_denoised_pp=round(float(np.sqrt(((y - den[0]) ** 2).mean())), 3))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "result.json", "w"), indent=1)
    np.savetxt(out / "denoised.csv", np.c_[T_GRID, y, den[0], rec], delimiter=",", fmt="%.6g",
               header="tau_ns,input_PL_percent,denoised_PL_percent,reconstruction_PL_percent")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(6.5, 5.2)); t = T_GRID / 1000
        ax[0].plot(t, y, color="#e8474c", lw=0.7, alpha=0.6, label="input"); ax[0].plot(t, den[0], color="#2ca02c", lw=1.1, label="denoised")
        ax[0].plot(t, rec, color="#1f77b4", lw=1.0, ls="--", label="reconstruction"); ax[0].set_xlabel("τ (µs)"); ax[0].set_ylabel("PL (%)")
        ax[0].legend(frameon=False, ncol=3, fontsize=8)
        ax[0].set_title(f"n = {n}, |A| = {', '.join(f'{v:.0f}' for v in A) or '-'} kHz, T2* = {t2 / 1000:.2f} µs", fontsize=9)
        for z, c, lab in ((y, "#e8474c", "input"), (den[0], "#2ca02c", "denoised"), (rec, "#1f77b4", "reconstruction")):
            m = np.abs(np.fft.rfft(z - z.mean())); ax[1].plot(FREQ, m / m.max(), color=c, lw=0.9, label=lab)
        ax[1].set_xlabel("f (MHz)"); ax[1].set_ylabel("|FFT| (norm.)"); fig.tight_layout(); fig.savefig(out / "trace.png", dpi=150); plt.close(fig)
    except Exception as ex:                                        # plotting is optional
        print("plot skipped:", ex)
    print(json.dumps(res, indent=1)); print("->", out)


if __name__ == "__main__":
    main()
