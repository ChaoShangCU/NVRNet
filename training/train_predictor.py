#!/usr/bin/env python
# ==========================================================
# Train the C-13 predictor on the v2 shards (simulation/generate_dataset.py).
# Differences from the original (v1) training script:
#   * data: ShardDataset (npz shards), one item per CLEAN trace
#   * validation split by CONFIGURATION (old script split traces at random, so the same
#     13C configuration appeared in train and val with different T2*/PL/detuning)
#   * targets are |A| (kHz), already sorted descending in the shards
#   * extra head: strong_flag (BCE), weight --w-strong
#   * paths / hyper-parameters on the command line; log to <ckpt>/log.csv
#   * --extra-data DIR [DIR ...]: more shard directories merged into train / val (e.g. high-count configurations),
#     optionally only the configurations with count >= --extra-min-count
# ==========================================================
import argparse, csv, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import parse_args, dataset, repo_path
from simulation.shard_loader import ShardDataset
from models.hyperfine_predictor import LightweightC13EncoderV2

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_v2_5k")
ap.add_argument("--extra-data", nargs="*", default=[], help="additional shard directories (train split) merged into the training set; "
                "each is split by configuration with the same --val-frac")
ap.add_argument("--extra-min-count", type=int, default=0, help="keep only configurations of the --extra-data directories with "
                "count >= this (count as stored in the shards, i.e. after simulation/relabel_band.py the 50 kHz band)")
ap.add_argument("--require-b50", action="store_true", help="abort unless every data directory carries relabel_b50.json "
                "(simulation/simulation/relabel_band.py has been run on it)")
ap.add_argument("--ckpt", default="checkpoints/predictor", help="output directory (relative to the repository root)")
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--epochs", type=int, default=500)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--lr-patience", type=int, default=3)
ap.add_argument("--es-patience", type=int, default=10)
ap.add_argument("--val-frac", type=float, default=0.1, help="fraction of TRAIN configurations held out for validation")
ap.add_argument("--w-count", type=float, default=1.0)
ap.add_argument("--w-cij", type=float, default=1.0)
ap.add_argument("--w-strong", type=float, default=0.5)
ap.add_argument("--workers", type=int, default=0, help="ignored (no DataLoader any more)")
ap.add_argument("--init", default="", help="optional old checkpoint to start from (loaded with strict=False)")
ap.add_argument("--mix-denoised", action="store_true", help="half of every training batch uses the 'denoised' shard field "
                "(denoise_shards.py); validation rows are doubled: once clean, once denoised")
ap.add_argument("--max-batches", type=int, default=0, help="debug: stop each epoch after this many batches")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--resume", action="store_true", help="continue from <ckpt>/last.pt (model + optimizer; plateau counter restarts)")
a = parse_args(ap); a.data = dataset(a.data); a.extra_data = [dataset(d) for d in a.extra_data]; a.ckpt = repo_path(a.ckpt); a.init = repo_path(a.init)

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CK = Path(a.ckpt); CK.mkdir(parents=True, exist_ok=True)

# ---------- data: split train configurations into train / val ----------
for root in [a.data] + a.extra_data:
    b50 = os.path.exists(os.path.join(root, "relabel_b50.json"))
    print(f"{root}: labels {'50 kHz band (relabel_b50.json)' if b50 else '90 kHz band (as generated)'}", flush=True)
    if a.require_b50 and not b50: raise SystemExit(f"{root} has not been relabelled (run simulation/relabel_band.py)")
probe = ShardDataset(a.data, "train", unit="clean", verbose=False)
cfg_ids = np.unique(probe.p["config_id"]); del probe
rng = np.random.default_rng(a.seed); rng.shuffle(cfg_ids)
n_val = int(round(a.val_frac * len(cfg_ids)))
val_ids, tr_ids = set(cfg_ids[:n_val].tolist()), set(cfg_ids[n_val:].tolist())
train_ds = ShardDataset(a.data, "train", config_ids=tr_ids, unit="clean")
val_ds = ShardDataset(a.data, "train", config_ids=val_ids, unit="clean")
np.savetxt(CK / "val_config_ids.txt", sorted(val_ids), fmt="%d")
# extra datasets have their own config_id numbering, so each gets its own split and its own id file
for k, root in enumerate(a.extra_data):
    probe = ShardDataset(root, "train", unit="clean", verbose=False)
    ids = np.unique(probe.p["config_id"][probe.p["count"] >= a.extra_min_count]); del probe
    print(f"{root}: {len(ids)} configurations with count >= {a.extra_min_count}", flush=True)
    rng.shuffle(ids); nv = int(round(a.val_frac * len(ids)))
    xv, xt = set(ids[:nv].tolist()), set(ids[nv:].tolist())
    train_ds = ConcatDataset([train_ds, ShardDataset(root, "train", config_ids=xt, unit="clean")])
    if xv: val_ds = ConcatDataset([val_ds, ShardDataset(root, "train", config_ids=xv, unit="clean")])
    np.savetxt(CK / f"val_config_ids_extra{k}.txt", sorted(xv), fmt="%d")
print(f"train items {len(train_ds)}, val items {len(val_ds)}", flush=True)

# No DataLoader: everything is in RAM already, so batches are cut straight out of flat arrays in the main process.
# The per-item path (ShardDataset.__getitem__ -> 2048 meta dicts per batch) crashed repeatedly on 2026-10-08:
# SystemError in the pin thread (epoch 3), hangs at epoch 16, and segfaults inside the Python garbage collector
# both with workers=8 and with workers=0. --workers is kept only so old command lines still parse.
COLS = ("clean", "count", "cij10", "strong_flag", "pl_L", "t2_ns")
if a.mix_denoised: COLS += ("denoised",)
def flatten(ds):
    """ShardDataset / (nested) ConcatDataset -> dict of flat tensors, one row per item, same rows as __getitem__."""
    if isinstance(ds, ConcatDataset):
        parts = [flatten(d) for d in ds.datasets]
        return {k: torch.cat([p[k] for p in parts]) for k in COLS}
    c = ds.p["idx"][ds.sel]
    return {k: torch.from_numpy(ds.p[k][c]) for k in COLS}

class Batches:
    def __init__(self, T, shuffle, gen=None): self.T, self.shuffle, self.gen, self.n = T, shuffle, gen, len(T["count"])
    def __len__(self): return (self.n + a.batch - 1) // a.batch
    def __iter__(self):
        order = torch.randperm(self.n, generator=self.gen) if self.shuffle else torch.arange(self.n)
        for i in range(0, self.n, a.batch):
            j = order[i:i + a.batch]; T = self.T
            x = T["clean"][j]
            if a.mix_denoised and self.shuffle:              # training batches: half clean, half denoised
                m = torch.rand(len(j), generator=self.gen) < 0.5
                x = torch.where(m[:, None], T["denoised"][j], x)
            yield (x.unsqueeze(1).to(DEVICE), T["count"][j].long().to(DEVICE), T["cij10"][j].abs().to(DEVICE),
                   T["strong_flag"][j].float().to(DEVICE), T["pl_L"][j].to(DEVICE), T["t2_ns"][j].to(DEVICE))

gen = torch.Generator(); gen.manual_seed(a.seed)
train_ld = Batches(flatten(train_ds), True, gen)
VT = flatten(val_ds)
if a.mix_denoised:
    VT = dict({k: torch.cat([v, v]) for k, v in VT.items() if k not in ("clean", "denoised")},
              clean=torch.cat([VT["clean"], VT["denoised"]]))
val_ld = Batches(VT, False)
del train_ds, val_ds          # drops the full shard arrays (incl. the unused noisy copies)

def loss_fn(out, cnt, cij, strong):
    ce = F.cross_entropy(out["count_logits"].float(), cnt)
    mask = (torch.arange(10, device=cij.device)[None, :] < cnt[:, None]).float()
    l1 = F.smooth_l1_loss(out["cij_pred"].float() * mask, cij * mask, reduction="sum") / mask.sum().clamp_min(1.0)
    bce = F.binary_cross_entropy_with_logits(out["strong_logit"].float(), strong)
    return a.w_count * ce + a.w_cij * l1 + a.w_strong * bce, dict(CE=ce.item(), L1=l1.item(), BCE=bce.item())

# ---------- model ----------
model = LightweightC13EncoderV2(L=200, d_model=256, nhead=8, depth=4, dim_ff=512, dropout=0.1).to(DEVICE)
if a.init:
    sd = torch.load(a.init, map_location="cpu"); sd = sd.get("model", sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"init from {a.init}: missing={missing} unexpected={unexpected}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}  device={DEVICE}")
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=a.lr_patience)
amp = DEVICE.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=amp)

logf = open(CK / "log.csv", "a", newline=""); log = csv.writer(logf)
if logf.tell() == 0: log.writerow(["epoch", "train", "val", "val_CE", "val_L1", "val_BCE", "val_count_acc", "val_strong_acc", "lr", "sec"])
best, since, ep0 = float("inf"), 0, 0
if a.resume:
    st = torch.load(CK / "last.pt", map_location=DEVICE); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    bst = torch.load(CK / "best.pt", map_location="cpu"); ep0, best, since = st["epoch"], bst["val"], st["epoch"] - bst["epoch"]; del st, bst
    print(f"resumed from {CK/'last.pt'}: epoch {ep0}, best val {best:.4f}, no-improve {since}", flush=True)
for ep in range(ep0 + 1, a.epochs + 1):
    model.train(); t0 = time.time(); s = n = 0
    for b, (x, cnt, cij, strong, pl, t2) in enumerate(train_ld, 1):
        with torch.autocast(DEVICE.type, enabled=amp):
            out = model(x, pl_gt=pl, t2_ns_gt=t2)
        loss, lg = loss_fn(out, cnt, cij, strong)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        s += loss.item() * len(x); n += len(x)
        if b == 1 or b % 100 == 0:
            print(f"[E{ep:03d} B{b:05d}/{len(train_ld)}] loss={loss.item():.4f} CE={lg['CE']:.4f} L1={lg['L1']:.2f} BCE={lg['BCE']:.4f}", flush=True)
        if a.max_batches and b >= a.max_batches: break
    model.eval(); vs = vn = 0; agg = dict(CE=0.0, L1=0.0, BCE=0.0); ok_c = ok_s = 0
    with torch.no_grad():
        for b, (x, cnt, cij, strong, pl, t2) in enumerate(val_ld, 1):
            with torch.autocast(DEVICE.type, enabled=amp):
                out = model(x, pl_gt=pl, t2_ns_gt=t2)
            loss, lg = loss_fn(out, cnt, cij, strong)
            k = len(x); vs += loss.item() * k; vn += k
            for kk in agg: agg[kk] += lg[kk] * k
            ok_c += (out["count_logits"].argmax(1) == cnt).sum().item()
            ok_s += ((out["strong_logit"] > 0).float() == strong).sum().item()
            if a.max_batches and b >= a.max_batches: break
    val = vs / vn; sched.step(val); lr = opt.param_groups[0]["lr"]; dt = time.time() - t0
    log.writerow([ep, s / n, val, agg["CE"] / vn, agg["L1"] / vn, agg["BCE"] / vn, ok_c / vn, ok_s / vn, lr, round(dt, 1)]); logf.flush()
    state = {"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "val": val, "args": vars(a)}
    torch.save(state, CK / "last.pt")
    if val < best - 1e-6:
        best, since = val, 0; torch.save(state, CK / "best.pt")
    else:
        since += 1
    print(f"Ep{ep:03d} | train {s/n:.4f} | val {val:.4f} | count acc {ok_c/vn:.3f} | strong acc {ok_s/vn:.3f} | "
          f"L1 {agg['L1']/vn:.1f} kHz | lr {lr:.1e} | {dt:.0f}s | no-improve {since}/{a.es_patience}", flush=True)
    if since >= a.es_patience: print("Early stopping."); break
print(f"Finished. best val = {best:.4f}  ->  {CK/'best.pt'}")
