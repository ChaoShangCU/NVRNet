#!/usr/bin/env python
# ==========================================================
# Pretrain the denoiser core (model.py, unchanged) on the v2 shards, noisy -> clean.
# Differences from train.py:
#   * data: the clean traces of the shards (200 points, tau = 0, 50, ..., 9950 ns; dark at tau = 0), held in RAM;
#     the input noise is drawn on the fly from the noise model of the dataset (meta.json) for a K-sweep average:
#     K log-uniform in [--k-min, --k-max] per trace (continuous), white noise sigma(y)/sqrt(K) and baseline offset
#     sigma_dc/sqrt(K). (A core trained on single sweeps only, K = 1, has an input-independent error floor of
#     ~0.6 pp: it returns 0.61 pp RMSE even for a noise-free input.)
#   * validation: the held-out configurations at fixed K = --val-k with a fixed noise seed; the RMSE median is logged
#     per K, model selection / early stopping use the mean validation loss over these K
#   * validation split by CONFIGURATION (--val-frac of the train configurations, same rule as training/train_predictor.py)
#   * paths / hyper-parameters on the command line; log to <ckpt>/log.csv; --resume; --max-batches
# Unchanged: min-max normalisation by the clean trace, loss MSE + 0.5 * STFT, AdamW 5e-4, plateau 5 / early stop 10.
#   python training/train_core.py --config training/configs/core_randK.yaml
# ==========================================================
import argparse, csv, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import parse_args, dataset, repo_path
from simulation.shard_loader import ShardDataset
from models.denoiser import Model

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_v2_5k", help="directory with train_*.npz shards (name under <data> or a path)")
ap.add_argument("--ckpt", default="checkpoints/core_randK", help="output directory (relative to the repository root)")
ap.add_argument("--k-min", type=float, default=1.0); ap.add_argument("--k-max", type=float, default=200.0)
ap.add_argument("--val-k", type=float, nargs="+", default=[1, 5, 10, 50, 200])
ap.add_argument("--draws", type=int, default=3, help="noise draws per clean trace and epoch (3 = epoch size of the stored noisy copies)")
ap.add_argument("--pl-range", type=float, nargs=2, default=[77.077858, 98.784293], help="PL range of the noise-model fit (sigma(y) is not extrapolated)")
ap.add_argument("--batch", type=int, default=8192)
ap.add_argument("--epochs", type=int, default=500)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--lambda-stft", type=float, default=0.5)
ap.add_argument("--lr-patience", type=int, default=5)
ap.add_argument("--es-patience", type=int, default=10)
ap.add_argument("--val-frac", type=float, default=0.1, help="fraction of TRAIN configurations held out for validation")
ap.add_argument("--max-batches", type=int, default=0, help="debug: stop each epoch after this many batches")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--resume", action="store_true", help="continue from <ckpt>/last.pt (model + optimizer; plateau counter restarts)")
a = parse_args(ap); a.data = dataset(a.data); a.ckpt = repo_path(a.ckpt)

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CK = Path(a.ckpt); CK.mkdir(parents=True, exist_ok=True)

# ---------- data: split train configurations into train / val ----------
ds = ShardDataset(a.data, "train", unit="clean")
cfg_of_clean = ds.p["config_id"]
cfg_ids = np.unique(cfg_of_clean); rng = np.random.default_rng(a.seed); rng.shuffle(cfg_ids)
val_ids = cfg_ids[:int(round(a.val_frac * len(cfg_ids)))]
np.savetxt(CK / "val_config_ids.txt", sorted(val_ids.tolist()), fmt="%d")
is_val = np.isin(cfg_of_clean, val_ids)
CLEAN = torch.from_numpy(ds.p["clean"])
TR, VA = torch.from_numpy(np.flatnonzero(~is_val)).repeat(a.draws), torch.from_numpy(np.flatnonzero(is_val))
T_NS = ds.t.float().to(DEVICE); del ds
NM = json.load(open(Path(a.data) / "meta.json"))["noise_model"]
print(f"train pairs per epoch {len(TR)}, val traces {len(VA)} x K={a.val_k} ({len(val_ids)} of {len(cfg_ids)} configurations held out); "
      f"K log-uniform [{a.k_min:g}, {a.k_max:g}]", flush=True)

def add_noise(clean, k, g):
    """clean [B,1,200] PL(%), k [B] -> K-sweep average: clean + N(0, sigma(y)^2 / K) + per-trace offset N(0, sigma_dc^2 / K)
    (same model as simulation/generate_dataset.py, which is the K = 1 case)"""
    y = clean.clamp(*a.pl_range); sig = (NM["b0"] + NM["b1"] * y + NM["b2"] * y * y).clamp_min(1e-6); r = k.rsqrt().view(-1, 1, 1)
    return clean + (torch.randn(clean.shape, device=clean.device, generator=g) * sig
                    + torch.randn((len(clean), 1, 1), device=clean.device, generator=g) * NM["sigma_dc"]) * r

def batches(sel, shuffle, gen=None, g=None, k=None):
    """k=None: K log-uniform in [k_min, k_max] per trace; else fixed K"""
    order = sel[torch.randperm(len(sel), generator=gen)] if shuffle else sel
    for i in range(0, len(order), a.batch):
        c = CLEAN[order[i:i + a.batch]].unsqueeze(1).to(DEVICE)
        kk = torch.full((len(c),), float(k), device=DEVICE) if k is not None else torch.exp(
            torch.rand(len(c), device=DEVICE, generator=g) * (math.log(a.k_max) - math.log(a.k_min)) + math.log(a.k_min))
        yield add_noise(c, kk, g), c

def minmax01_by_clean(noisy, clean):
    lo, hi = clean.amin(dim=-1, keepdim=True), clean.amax(dim=-1, keepdim=True); span = (hi - lo).clamp_min(1e-12)
    return (noisy - lo) / span, (clean - lo) / span, span

def stft_loss(pred, target, n_fft=64, hop=32, win_len=64):
    win = torch.hann_window(n_fft, device=pred.device)
    p = torch.stft(pred.squeeze(1) - pred.squeeze(1).mean(dim=-1, keepdim=True), n_fft, hop, win_len, window=win, return_complex=True)
    t = torch.stft(target.squeeze(1) - target.squeeze(1).mean(dim=-1, keepdim=True), n_fft, hop, win_len, window=win, return_complex=True)
    return (p - t).abs().mean()

def forward(noisy, clean):
    """-> loss, per-trace RMSE in PL percentage points (model, raw input)"""
    xn, cn, span = minmax01_by_clean(noisy, clean)
    pred, *_ = model(xn, T_NS.expand(len(noisy), -1))
    loss = F.mse_loss(pred, cn) + a.lambda_stft * stft_loss(pred, cn)
    rm = (((pred - cn) * span) ** 2).mean(-1).sqrt().squeeze(1); rb = ((noisy - clean) ** 2).mean(-1).sqrt().squeeze(1)
    return loss, rm.detach(), rb

# ---------- model ----------
model = Model().to(DEVICE)
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}  device={DEVICE}")
opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=a.lr_patience)

logf = open(CK / "log.csv", "a", newline=""); log = csv.writer(logf)
if logf.tell() == 0: log.writerow(["epoch", "train", "val"] + [f"val_rmse_pp_median_K{k:g}" for k in a.val_k]
                                 + [f"val_input_pp_median_K{k:g}" for k in a.val_k] + ["lr", "sec"])
gen = torch.Generator(); gen.manual_seed(a.seed); G = torch.Generator(device=DEVICE); GV = torch.Generator(device=DEVICE)
nb = (len(TR) + a.batch - 1) // a.batch
best, since, ep0 = float("inf"), 0, 0
if a.resume:
    st = torch.load(CK / "last.pt", map_location=DEVICE); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    bst = torch.load(CK / "best.pt", map_location="cpu"); ep0, best, since = st["epoch"], bst["val"], st["epoch"] - bst["epoch"]; del st, bst
    print(f"resumed from {CK/'last.pt'}: epoch {ep0}, best val {best:.6f}, no-improve {since}", flush=True)
for ep in range(ep0 + 1, a.epochs + 1):
    if since >= a.es_patience: break
    model.train(); t0 = time.time(); s = n = 0; G.manual_seed(a.seed * 100003 + ep)
    for b, (x, c) in enumerate(batches(TR, True, gen, G), 1):
        loss, _, _ = forward(x, c)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        s += loss.item() * len(x); n += len(x)
        if b == 1 or b % 100 == 0: print(f"[E{ep:03d} B{b:05d}/{nb}] loss={loss.item():.6f}", flush=True)
        if a.max_batches and b >= a.max_batches: break
    model.eval(); vs = vn = 0; rm, rb = [], []; GV.manual_seed(a.seed + 1)      # same validation noise every epoch
    with torch.no_grad():
        for k in a.val_k:
            m_k, b_k = [], []
            for b, (x, c) in enumerate(batches(VA, False, g=GV, k=k), 1):
                loss, m, bl = forward(x, c); vs += loss.item() * len(x); vn += len(x); m_k.append(m); b_k.append(bl)
                if a.max_batches and b >= a.max_batches: break
            rm.append(torch.cat(m_k).median().item()); rb.append(torch.cat(b_k).median().item())
    val = vs / vn; sched.step(val); lr = opt.param_groups[0]["lr"]; dt = time.time() - t0
    log.writerow([ep, s / n, val] + rm + rb + [lr, round(dt, 1)]); logf.flush()
    state = {"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "val": val, "args": vars(a)}
    torch.save(state, CK / "last.pt")
    if val < best - 1e-6:
        best, since = val, 0; torch.save(state, CK / "best.pt")
    else:
        since += 1
    print(f"Ep{ep:03d} | train {s/n:.6f} | val {val:.6f} | RMSE median pp, K=" + "/".join(f"{k:g}" for k in a.val_k) + ": "
          + " ".join(f"{m:.3f}" for m in rm) + " (input " + " ".join(f"{m:.2f}" for m in rb) + f") | lr {lr:.1e} | "
          f"{dt:.0f}s | no-improve {since}/{a.es_patience}", flush=True)
print(f"Finished. best val = {best:.6f}  ->  {CK/'best.pt'}")
