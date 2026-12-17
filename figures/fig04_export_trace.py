# FIGURE 4 helper: recomputes figures/assets/fig04/trace.npz, the experimental trace drawn in the Fig. 4 thumbnails.
#   python figures/fig04_export_trace.py [--out figures/assets/fig04/trace.npz] [--device cpu|cuda]
#   needs: experimental data, weights (core + adapters)
# The trace is panel (a) of Fig. 5: NV 1, K = 10, the input ranked first there (index trace_index of the K-averaged
# samples drawn with the seed, n_rep and k_list in figures/assets/fig04/trace_meta.json). It is run once through the
# core alone and once through core + adapters; all outputs in PL %.
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import resolve_weights  # noqa: E402
from config.paths import P  # noqa: E402
from inference.experiment_io import load_raw_experiment, k_average_raw, T_GRID  # noqa: E402
from models.loading import load_core, load_core_with_adapters  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets" / "fig04"
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--meta", default=str(ASSETS / "trace_meta.json"))
ap.add_argument("--out", default=str(ASSETS / "trace.npz"))
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
M = json.load(open(a.meta)); dev = torch.device(a.device)
core = load_core(resolve_weights(M["core"])[0], dev)
m = load_core_with_adapters(core, resolve_weights(M["adapters"])[0], dev)

ref = glob.glob(os.path.join(P.experiment_refs, "test", M["nv"], "ramsey_pl_fit_curve_constrained*.txt"))[0]
e = load_raw_experiment(os.path.join(P.experiment_raw, M["nv"]), ref)
p = k_average_raw(e, M["k_list"], M["n_rep"], np.random.default_rng(M["seed"]))
j = M["trace_index"]; assert p["k"][j] == M["K"]
d = {k: torch.from_numpy(p[k][j:j + 1]).to(dev) for k in ("noisy", "u", "ref", "clean")}
lo, hi = d["clean"].amin(-1, keepdim=True), d["clean"].amax(-1, keepdim=True); span = hi - lo
t = torch.from_numpy(T_GRID.astype(np.float32)).to(dev)[None]
with torch.no_grad():
    x = ((d["noisy"] - lo) / span).unsqueeze(1); r = (d["ref"] - lo[:, 0]) / span[:, 0]
    yc = m.core(x, t); yc = yc[0] if isinstance(yc, (tuple, list)) else yc
    f = m.front(x, d["u"].unsqueeze(1), r)
    ya = m(x, d["u"].unsqueeze(1), r, t)
den = lambda y: (y[0, 0] * span[0] + lo[0]).cpu().numpy()
out = dict(t_ns=T_GRID, noisy=p["noisy"][j], u=p["u"][j], clean=p["clean"][j], core=den(yc), adapt=den(ya), front=den(f))
rm = {k: float(np.sqrt(((out[k] - out["clean"]) ** 2).mean())) for k in ("noisy", "core", "adapt")}
print("RMSE vs reference (PL %):", {k: round(v, 4) for k, v in rm.items()}, " paper:", M["rmse"])
np.savez(a.out, **out)
print("->", a.out)
