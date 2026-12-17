#!/usr/bin/env python
# ==========================================================
# Train one auxiliary encoder on the v2 shards (continuous labels, reviewer 6a):
#   --task t2 : ParaEstT2TransNetV2 (models/aux_t2.py: per-trace instead of per-batch input offset),
#               target t2_ns, loss MSE(log1p)                                                   [as train_t2.py]
#   --task pl : ParaEstPLNet      (ParaEst_model.py), input (PL - 90) / 5, target pl_L (%), loss MSE [as train_pl_clean.py]
#   --task f  : FreqEstimator     (f_estimator.py),            target f_eff (MHz), SmoothL1    [as train_f_estimator.py]
# Models, losses and optimiser settings are those of the v1 scripts; what changes is
#   * data: ShardDataset (unit=clean), input = clean trace
#   * validation split by CONFIGURATION (same rule and seed as training/train_predictor.py)
#   * the output layer starts at the label mean / spread (v1 started at 0 and had to walk to ~80 % / ~5000 ns)
#   * log to <ckpt>/log.csv (epoch, train, val, val_MAE, val_RMSE, val_bias, lr, sec); --resume
#   python training/train_aux.py --config training/configs/aux_t2.yaml      (aux_{t2,pl,f}{,_ft}.yaml)
# ==========================================================
import argparse, csv, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import parse_args, dataset, repo_path
from simulation.shard_loader import ShardDataset
from models.aux import build, LABEL as LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=["t2", "pl", "f"])
ap.add_argument("--data", default="data_v2_5k")
ap.add_argument("--ckpt", default="", help="output directory; default checkpoints/aux_<task>")
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--lr", type=float, default=0.0, help="default: 1e-3 (pl, f), 3e-4 (t2)")
ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip (0 = off)")
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--lr-patience", type=int, default=3)
ap.add_argument("--es-patience", type=int, default=10)
ap.add_argument("--val-frac", type=float, default=0.1, help="fraction of TRAIN configurations held out for validation")
ap.add_argument("--max-batches", type=int, default=0, help="debug: stop each epoch after this many batches")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--init", default="", help="checkpoint to fine-tune from (skips the output-layer re-initialisation)")
ap.add_argument("--mix-denoised", action="store_true", help="half of every training batch uses the 'denoised' shard field; "
                "validation rows are doubled: once clean, once denoised")
ap.add_argument("--resume", action="store_true", help="continue from <ckpt>/last.pt (model + optimizer; plateau counter restarts)")
a = parse_args(ap); a.data = dataset(a.data); a.init = repo_path(a.init)

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CK = Path(repo_path(a.ckpt or f"checkpoints/aux_{a.task}")); CK.mkdir(parents=True, exist_ok=True)
if not a.lr: a.lr = 3e-4 if a.task == "t2" else 1e-3
LABEL = LABELS[a.task]

def loss_fn(task, pred, y):
    pred = pred.float()
    if task == "t2": return F.mse_loss(torch.log1p(pred.clamp(min=0.0)), torch.log1p(y))
    if task == "pl": return F.mse_loss(pred, y)
    return F.smooth_l1_loss(pred, y)

if __name__ == "__main__":
    # ---------- data: split train configurations into train / val (identical to training/train_predictor.py) ----------
    ds = ShardDataset(a.data, "train", unit="clean")
    c = ds.p["idx"][ds.sel]; cfg = ds.p["config_id"][c]
    cfg_ids = np.unique(cfg); rng = np.random.default_rng(a.seed); rng.shuffle(cfg_ids)
    n_val = int(round(a.val_frac * len(cfg_ids))); val_ids = cfg_ids[:n_val]
    np.savetxt(CK / "val_config_ids.txt", sorted(val_ids.tolist()), fmt="%d")
    is_val = np.isin(cfg, val_ids)
    X, Y, T_NS = torch.from_numpy(ds.p["clean"][c]), torch.from_numpy(ds.p[LABEL][c].astype(np.float32)), ds.t.float().to(DEVICE)
    Xtr, Ytr, Xva, Yva = X[~is_val], Y[~is_val], X[is_val], Y[is_val]
    Dtr = None
    if a.mix_denoised:
        D = torch.from_numpy(ds.p["denoised"][c]); Dtr = D[~is_val]
        Xva, Yva = torch.cat([Xva, D[is_val]]), torch.cat([Yva, Yva]); del D
    del ds, X, Y
    print(f"task {a.task} ({LABEL}): train items {len(Xtr)}, val items {len(Xva)}; "
          f"label range {Ytr.min():.4g} .. {Ytr.max():.4g}, mean {Ytr.mean():.4g}, std {Ytr.std():.4g}", flush=True)

    def batches(Xs, Ys, shuffle, gen=None, Ds=None):
        order = torch.randperm(len(Xs), generator=gen) if shuffle else torch.arange(len(Xs))
        for i in range(0, len(Xs), a.batch):
            j = order[i:i + a.batch]; x = Xs[j]
            if Ds is not None:                               # training batches: half clean, half denoised
                m = torch.rand(len(j), generator=gen) < 0.5
                x = torch.where(m[:, None], Ds[j], x)
            yield x.to(DEVICE), Ys[j].to(DEVICE)

    # ---------- model ----------
    model, fwd, head = build(a.task); model.to(DEVICE)
    if a.init:
        st0 = torch.load(a.init, map_location="cpu"); model.load_state_dict(st0.get("model", st0)); del st0
        print(f"init from {a.init}", flush=True)
    else:
        with torch.no_grad(): head.weight.mul_(Ytr.std().item()); head.bias.fill_(Ytr.mean().item())
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}  device={DEVICE}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=a.lr_patience)
    amp = DEVICE.type == "cuda" and a.task == "t2"       # f: half-precision rFFT needs power-of-two lengths; pl: tiny CNN
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    logf = open(CK / "log.csv", "a", newline=""); log = csv.writer(logf)
    if logf.tell() == 0: log.writerow(["epoch", "train", "val", "val_MAE", "val_RMSE", "val_bias", "lr", "sec"])
    gen = torch.Generator(); gen.manual_seed(a.seed)
    nb = (len(Xtr) + a.batch - 1) // a.batch
    best, since, ep0 = float("inf"), 0, 0
    if a.resume:
        st = torch.load(CK / "last.pt", map_location=DEVICE); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        bst = torch.load(CK / "best.pt", map_location="cpu"); ep0, best, since = st["epoch"], bst["val"], st["epoch"] - bst["epoch"]; del st, bst
        print(f"resumed from {CK/'last.pt'}: epoch {ep0}, best val {best:.6f}, no-improve {since}", flush=True)
    for ep in range(ep0 + 1, a.epochs + 1):
        if since >= a.es_patience: break
        model.train(); t0 = time.time(); s = n = 0
        for b, (x, y) in enumerate(batches(Xtr, Ytr, True, gen, Dtr), 1):
            with torch.autocast(DEVICE.type, enabled=amp):
                pred = fwd(x, T_NS)
            loss = loss_fn(a.task, pred, y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            if a.clip: scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt); scaler.update()
            s += loss.item() * len(x); n += len(x)
            if b == 1 or b % 100 == 0: print(f"[E{ep:03d} B{b:05d}/{nb}] loss={loss.item():.6f}", flush=True)
            if a.max_batches and b >= a.max_batches: break
        model.eval(); vs = vn = 0; errs = []
        with torch.no_grad():
            for b, (x, y) in enumerate(batches(Xva, Yva, False), 1):
                with torch.autocast(DEVICE.type, enabled=amp):
                    pred = fwd(x, T_NS)
                vs += loss_fn(a.task, pred, y).item() * len(x); vn += len(x); errs.append((pred.float() - y).cpu())
                if a.max_batches and b >= a.max_batches: break
        e = torch.cat(errs); mae, rmse, bias = e.abs().mean().item(), e.pow(2).mean().sqrt().item(), e.mean().item()
        val = vs / vn; sched.step(val); lr = opt.param_groups[0]["lr"]; dt = time.time() - t0
        log.writerow([ep, s / n, val, mae, rmse, bias, lr, round(dt, 1)]); logf.flush()
        state = {"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "val": val, "args": vars(a)}
        torch.save(state, CK / "last.pt")
        if val < best - 1e-9:
            best, since = val, 0; torch.save(state, CK / "best.pt")
        else:
            since += 1
        print(f"Ep{ep:03d} | train {s/n:.6f} | val {val:.6f} | MAE {mae:.4g} | RMSE {rmse:.4g} | bias {bias:+.3g} | lr {lr:.1e} | "
              f"{dt:.0f}s | no-improve {since}/{a.es_patience}", flush=True)
    print(f"Finished. best val = {best:.6f}  ->  {CK/'best.pt'}")
