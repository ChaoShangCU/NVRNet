#!/usr/bin/env python
# ==========================================================
# Evaluate the auxiliary encoders (training/train_aux.py) on the held-out TEST shards (clean traces).
#   python training/evaluate_aux.py --variant clean        # aux_{t2,pl,f}.pt on the data_v2_5k test split (Fig. 9)
# Writes <results>/eval/aux_<task>[_ft]/eval_test/{preds.npz (true, pred, config_id), summary.json}.
# summary: bias / MAE / RMSE / median |err| over all traces, the same in equal-width bins of the true value, and for
# t2 the normalised error (pred - true) / true.
# ==========================================================
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from config.cli import parse_args, dataset, resolve_weights, P
from models.aux import build, LABEL
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_v2_5k")
ap.add_argument("--out-root", default=None, help="default: <results>/eval")
ap.add_argument("--tasks", nargs="+", default=["t2", "pl", "f"])
ap.add_argument("--which", default="best", choices=["best", "last"])
ap.add_argument("--variant", default="clean", choices=["clean", "ft"], help="clean: aux_<task>.pt (Fig. 9); ft: aux_<task>_ft.pt (pipeline)")
ap.add_argument("--weights", nargs="*", default=None, help="override: one .pt file or checkpoint directory per task")
ap.add_argument("--tag", default="", help="output goes to <out-root>/<weights>/eval_<tag>; default: the split name")
ap.add_argument("--unit", default="clean", choices=["clean", "denoised"], help="denoised: feed the 'denoised' shard field")
ap.add_argument("--split", default="test")
ap.add_argument("--batch", type=int, default=8192)
a = parse_args(ap); a.data = dataset(a.data)
OUT_ROOT = Path(a.out_root) if a.out_root else P.results / "eval"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BINS = {"t2": np.arange(500, 10001, 950.0), "pl": np.arange(70, 87.01, 1.7), "f": np.arange(3, 7.01, 0.5)}

d = {k: [] for k in ({"clean", a.unit} | {"config_id", "t2_ns", "pl_L", "f_eff"})}
for f in sorted(glob.glob(os.path.join(a.data, f"{a.split}_*.npz"))):
    z = np.load(f); t_ns = z["t_ns"]
    for k in d: d[k].append(z[k])
d = {k: np.concatenate(v) for k, v in d.items()}
X, T = torch.from_numpy(d[a.unit]), torch.from_numpy(t_ns.astype(np.float32)).to(DEVICE)
print(f"{a.split}: {len(X)} clean traces, {len(np.unique(d['config_id']))} configurations")

def stats(e, y):
    s = dict(n=int(len(e)), bias=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
             median_abs=float(np.median(np.abs(e))))
    r = e / y
    s.update(rel_bias=float(r.mean()), rel_mae=float(np.abs(r).mean()), rel_rmse=float(np.sqrt((r ** 2).mean())),
             rel_median_abs=float(np.median(np.abs(r))), rel_p16=float(np.percentile(r, 16)), rel_p84=float(np.percentile(r, 84)),
             frac_within_10pct=float(np.mean(np.abs(r) < 0.1)), frac_within_20pct=float(np.mean(np.abs(r) < 0.2)))
    return s

for j, task in enumerate(a.tasks):
    w = a.weights[j] if a.weights else (f"aux_{task}" if a.variant == "ft" else f"aux_{task}_clean")
    wfile, wname, _ = resolve_weights(w, a.which); st = torch.load(wfile, map_location=DEVICE, weights_only=False)
    model, fwd, _ = build(task); model.load_state_dict(st["model"]); model.to(DEVICE).eval()
    with torch.no_grad():
        pred = torch.cat([fwd(X[i:i + a.batch].to(DEVICE), T).float().cpu() for i in range(0, len(X), a.batch)]).numpy()
    y = d[LABEL[task]].astype(np.float64); e = pred - y
    out = dict(weights=Path(wfile).name, epoch=st["epoch"], val=st["val"], label=LABEL[task], all=stats(e, y), bins=[])
    for lo, hi in zip(BINS[task][:-1], BINS[task][1:]):
        m = (y >= lo) & (y < hi + (1e-9 if hi == BINS[task][-1] else 0))
        out["bins"].append(dict(lo=float(lo), hi=float(hi), **stats(e[m], y[m])))
    o = OUT_ROOT / wname / ("eval_" + (a.tag or a.split) + ("" if a.unit == "clean" else f"_{a.unit}")); o.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(o / "preds.npz", true=y.astype(np.float32), pred=pred, config_id=d["config_id"])
    json.dump(out, open(o / "summary.json", "w"), indent=1)
    s = out["all"]
    print(f"[{task}] epoch {st['epoch']}: bias {s['bias']:+.4g}  MAE {s['mae']:.4g}  RMSE {s['rmse']:.4g}  median|err| {s['median_abs']:.4g}  "
          f"| relative: bias {100*s['rel_bias']:+.2f} %  MAE {100*s['rel_mae']:.2f} %  median|.| {100*s['rel_median_abs']:.2f} %  "
          f"16-84 % [{100*s['rel_p16']:+.1f}, {100*s['rel_p84']:+.1f}] %  within 10 % / 20 %: {100*s['frac_within_10pct']:.1f} / {100*s['frac_within_20pct']:.1f} %")
    print("   bins  " + "  ".join(f"{b['lo']:g}-{b['hi']:g}: {b['rmse']:.3g}" for b in out["bins"]) + "   (RMSE)")
