#!/usr/bin/env python3
"""
Fit the experimental noise model (same model as Simulations/exp_noisegen.py and Sec. II C of the paper)
from PL_converted/<NV>/{*_clean.txt, *.PL.txt}, using only the 200 Ramsey points tau = 0..9950 ns
(the -50 ns bright reference and the 10000 ns point are excluded).

  noisy = clean + delta*1 + eps,   delta ~ N(0, sigma_dc^2) per trace,   eps_k ~ N(0, sigma(y_k)^2)
  sigma(y) = b0 + b1*y + b2*y^2   (fit to binned std of the residual AFTER removing each trace's own mean)

Writes noise_model.json.
"""
import argparse, glob, json, os
import numpy as np

def load(f):
    d = np.loadtxt(f, comments="#")
    return d[:, 0], d

ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--out", default="noise_model.json")
a = ap.parse_args()
TGRID = np.arange(200) * 50.0
ys, rs, dcs, per_nv = [], [], [], {}
for sub in sorted(glob.glob(os.path.join(a.exp, "*/"))):
    cf = glob.glob(os.path.join(sub, "*clean*.txt"))
    if not cf: continue
    tc, dc_ = load(cf[0]); clean = np.interp(TGRID, tc, dc_[:, 1])
    nfs = [f for f in sorted(glob.glob(os.path.join(sub, "*.PL.txt")))]
    dlist = []
    for nf in nfs:
        t, d = load(nf)
        if not np.all(np.isin(TGRID, np.round(t, 6))): continue
        y = d[np.isin(np.round(t, 6), TGRID), -1]
        r = y - clean; m = r.mean()
        dcs.append(m); dlist.append(m); ys.append(clean); rs.append(r - m)
    per_nv[os.path.basename(sub.rstrip("/"))] = dict(n_traces=len(dlist), sigma_dc=float(np.std(dlist, ddof=1)) if len(dlist) > 1 else None,
                                                      clean_mean=float(clean.mean()), clean_min=float(clean.min()), clean_max=float(clean.max()))
y = np.concatenate(ys); r = np.concatenate(rs)
edges = np.quantile(y, np.linspace(0, 1, 41)); idx = np.clip(np.digitize(y, edges) - 1, 0, 39)
ok = [i for i in range(40) if np.sum(idx == i) > 50]
xb = np.array([y[idx == i].mean() for i in ok]); sb = np.array([r[idx == i].std() for i in ok])
b2, b1, b0 = np.polyfit(xb, sb, 2)
res = dict(b0=float(b0), b1=float(b1), b2=float(b2), sigma_dc=float(np.std(dcs, ddof=1)),
           n_traces=len(dcs), pl_range=[float(y.min()), float(y.max())], white_sigma_median=float(np.median(sb)), per_nv=per_nv,
           note="sigma(y)=b0+b1*y+b2*y^2 in PL(%); fit on tau=0..9950 ns; per-trace mean removed before fitting sigma")
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_nv"}, indent=1))
for k, v in per_nv.items(): print(f"  {k:28s} n={v['n_traces']:3d}  sigma_dc={v['sigma_dc']:.3f}  PL mean {v['clean_mean']:.2f}  [{v['clean_min']:.2f}, {v['clean_max']:.2f}]")
