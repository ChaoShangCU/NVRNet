#!/usr/bin/env python
# ==========================================================
# Add a 'denoised' field to every shard of a v2 dataset: for each clean trace draw K log-uniform in
# [--k-min, --k-max], form one K-sweep average with the dataset's noise model, pass it through the
# random-K core and store the output (plus the K used, field 'k_denoise'). Downstream networks are
# fine-tuned on these outputs so they see what the denoiser actually produces, not only clean traces.
#   python training/denoise_shards.py --config training/configs/denoise_shards.yaml   (adds 'denoised' to data_v2_5k_fix)
# Min-max normalisation by the clean trace, as everywhere else. Resumable: shards that already
# contain 'denoised' are skipped; shards are rewritten atomically (tmp + replace).
# ==========================================================
import argparse, glob, json, math, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import parse_args, dataset, resolve_weights, P
from models.denoiser import Model

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--core-ckpt", default="core", help="released weight name, .pt file or checkpoint directory")
ap.add_argument("--k-min", type=float, default=5.0)
ap.add_argument("--k-max", type=float, default=50.0)
ap.add_argument("--pl-range", type=float, nargs=2, default=[77.077858, 98.784293], help="PL range of the noise-model fit (sigma(y) is not extrapolated)")
ap.add_argument("--batch", type=int, default=8192)
ap.add_argument("--seed", type=int, default=0)
a = parse_args(ap); a.data = dataset(a.data); a.core_ckpt = str(resolve_weights(a.core_ckpt)[0])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NM = json.load(open(os.path.join(a.data, "meta.json")))["noise_model"]
model = Model(); st = torch.load(a.core_ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(st.get("model", st)); model.to(DEVICE).eval()

files = sorted(glob.glob(os.path.join(a.data, "train_*.npz")) + glob.glob(os.path.join(a.data, "test_*.npz")))
if not files: raise SystemExit(f"no shards in {a.data}")
done = 0
for i, f in enumerate(files):
    z = dict(np.load(f))
    if "denoised" in z: done += 1; continue
    rng = np.random.default_rng([a.seed, i])
    clean = z["clean"].astype(np.float64)
    k = np.exp(rng.uniform(math.log(a.k_min), math.log(a.k_max), len(clean)))
    yc = np.clip(clean, *a.pl_range)
    sig = np.clip(NM["b0"] + NM["b1"] * yc + NM["b2"] * yc * yc, 1e-6, None)
    noisy = clean + (rng.normal(0, 1, clean.shape) * sig + rng.normal(0, NM["sigma_dc"], (len(clean), 1))) / np.sqrt(k)[:, None]
    x = torch.from_numpy(noisy.astype(np.float32)); c = torch.from_numpy(z["clean"])
    t = torch.from_numpy(z["t_ns"].astype(np.float32)).to(DEVICE)
    out = []
    with torch.no_grad():
        for j in range(0, len(x), a.batch):
            xb, cb = x[j:j + a.batch].to(DEVICE), c[j:j + a.batch].to(DEVICE)
            lo, hi = cb.amin(-1, keepdim=True), cb.amax(-1, keepdim=True); span = (hi - lo).clamp_min(1e-12)
            y = model(((xb - lo) / span).unsqueeze(1), t.expand(len(xb), -1))
            y = y[0] if isinstance(y, (tuple, list)) else y
            out.append((y[:, 0] * span + lo).cpu())
    z["denoised"] = torch.cat(out).numpy().astype(np.float32)
    z["k_denoise"] = k.astype(np.float32)
    tmp = f + ".tmp.npz"; np.savez(tmp, **z); os.replace(tmp, f); done += 1
    if i % 20 == 0 or i == len(files) - 1: print(f"[{i + 1}/{len(files)}] {os.path.basename(f)}: {len(clean)} traces", flush=True)
print(f"{done}/{len(files)} shards have 'denoised'")
