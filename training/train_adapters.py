#!/usr/bin/env python
# ==========================================================
# Adapter fine-tuning with HELD-OUT NVs, the split of the manuscript (Table I, Fig. "denores"): one adapter pair is
# fine-tuned on the training experiments and tested on NVs it has never seen.
#   train: 2.23462_11_40, 2.23468_17_09, 2.23500_17_09, 2.23505_23_49, 2.23506_01_59, 2.37701_23_44, 2.37713_15_44
#   test : 2.23303_12_38 (NV 1), 2.23453_17_23 (NV 2), 2.23500_12_54 (NV 3)
#   python training/train_adapters.py --config training/configs/adapters_heldout.yaml
# Data: raw sweeps --raw/<experiment>/*.dat, K-sweep averages and uncertainties as in the manuscript (ratio of means,
# delta method, PL % relative to the -50 ns point; experiment_io.k_average_raw reproduces the original resampled files),
# target = the constrained fit --refs/{train,test}/<experiment>/ramsey_pl_fit_curve_constrained*.txt.
# Model selection: the last --val-frac of the sweeps of every TRAINING experiment (the test NVs are not used).
# Frozen core, residual zero-initialised adapters, as many simulated pairs as experimental ones in every batch
# (sim_batch / forward as in the per-NV adapter runs).
# Writes <out>/{best_adapters.pt, log.csv, table_I.csv}.
# ==========================================================
import argparse, csv, glob, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import parse_args, dataset, repo_path, resolve_weights, P
from models.denoiser import Model
from models.layers import robust_mse, weighted_mse, weighted_stft_loss, build_optimizer
from models.adapters import WrappedModelV2
from inference.experiment_io import load_raw_experiment, k_average_raw, T_GRID

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(P.experiment_raw), help="directory with one sub-folder of raw sweeps per experiment")
ap.add_argument("--refs", default=str(P.experiment_refs), help="directory with train/ and test/ (defines the split and the references)")
ap.add_argument("--core-ckpt", default="core", help="released weight name, .pt file or checkpoint directory")
ap.add_argument("--sim-data", default="data_v2_5k")
ap.add_argument("--sim-shards", type=int, default=8)
ap.add_argument("--out", default="checkpoints/adapters_heldout")
ap.add_argument("--val-frac", type=float, default=0.3)
ap.add_argument("--k-list", type=int, nargs="+", default=[5, 10, 15, 25, 30, 35, 40, 45, 50])
ap.add_argument("--k-eval", type=int, nargs="+", default=[5, 10], help="Table I: K <= 10")
ap.add_argument("--n-rep", type=int, default=2000, help="random K-averages per experiment and K (training / validation)")
ap.add_argument("--n-rep-test", type=int, default=10000, help="random K-averages per test NV and K")
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--wd", type=float, default=1e-5)
ap.add_argument("--lambda-stft", type=float, default=0.1)
ap.add_argument("--no-u-weights", action="store_true")
ap.add_argument("--pl-range", type=float, nargs=2, default=[77.077858, 98.784293])
ap.add_argument("--lr-patience", type=int, default=5)
ap.add_argument("--es-patience", type=int, default=20)
ap.add_argument("--seed", type=int, default=42)
a = parse_args(ap); a.sim_data = dataset(a.sim_data); a.out = repo_path(a.out); a.core_ckpt = str(resolve_weights(a.core_ckpt)[0])

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
T_NS = torch.from_numpy(T_GRID.astype(np.float32)).to(DEVICE); KEYS = ("noisy", "u", "ref", "clean")

def experiments(split):
    out = []
    for d in sorted(glob.glob(os.path.join(a.refs, split, "*GHz_Ramsey*/"))):
        name = os.path.basename(os.path.normpath(d)); ref = glob.glob(os.path.join(d, "ramsey_pl_fit_curve_constrained*.txt"))
        out.append(load_raw_experiment(os.path.join(a.raw, name), ref[0]))
    return out
def tens(parts): return {k: torch.from_numpy(np.concatenate([p[k] for p in parts])).to(DEVICE) for k in KEYS}

rng = np.random.default_rng(a.seed); tr, va = [], []
for e in experiments("train"):
    n = len(e["S"]); n_tr = n - int(round(a.val_frac * n))
    tr.append(k_average_raw(e, a.k_list, a.n_rep, rng, slice(0, n_tr))); va.append(k_average_raw(e, a.k_list, a.n_rep, rng, slice(n_tr, n)))
    print(f"[train] {e['name']}: {n} sweeps, train 0..{n_tr - 1} ({len(tr[-1]['k'])} K-averages), val {n_tr}..{n - 1} ({len(va[-1]['k'])})", flush=True)
TRD, VAD = tens(tr), tens(va); TEST = []
for e in experiments("test"):
    TEST.append((e["name"], len(e["S"]), tens([k_average_raw(e, a.k_eval, a.n_rep_test, rng)])))
    print(f"[test ] {e['name']}: {len(e['S'])} sweeps, {len(TEST[-1][2]['ref'])} K-averages, K = {a.k_eval}", flush=True)

# ---------- simulated regularisation pairs ----------
files = sorted(glob.glob(os.path.join(a.sim_data, "train_*.npz")))[:a.sim_shards]
SIM = torch.from_numpy(np.concatenate([np.load(f)["clean"] for f in files])).to(DEVICE)
NM = json.load(open(os.path.join(a.sim_data, "meta.json")))["noise_model"]
G = torch.Generator(device=DEVICE); G.manual_seed(a.seed); K_SIM = torch.tensor(a.k_list, dtype=torch.float32, device=DEVICE)
def sim_batch(n):
    c = SIM[torch.randint(len(SIM), (n,), device=DEVICE, generator=G)]
    k = K_SIM[torch.randint(len(K_SIM), (n,), device=DEVICE, generator=G)].view(-1, 1)
    y = c.clamp(*a.pl_range); sig = (NM["b0"] + NM["b1"] * y + NM["b2"] * y * y).clamp_min(1e-6)
    noisy = c + (torch.randn(c.shape, device=DEVICE, generator=G) * sig + torch.randn((n, 1), device=DEVICE, generator=G) * NM["sigma_dc"]) / k.sqrt()
    chi = (1 + torch.randn(c.shape, device=DEVICE, generator=G) * (2 / (k - 1)).sqrt()).clamp_min(0.05)
    return noisy, ((sig ** 2 + NM["sigma_dc"] ** 2) * chi / k).sqrt(), torch.full((n,), 100.0, device=DEVICE), c

# ---------- model ----------
core = Model(); st = torch.load(a.core_ckpt, map_location="cpu", weights_only=False); core.load_state_dict(st.get("model", st), strict=True)
model = WrappedModelV2(core, freeze_core=True, hid_ch=16).to(DEVICE)
def forward(noisy, u, ref, clean):
    lo, hi = clean.amin(-1, keepdim=True), clean.amax(-1, keepdim=True); span = (hi - lo).clamp_min(1e-6)
    y = model(((noisy - lo) / span).unsqueeze(1), u.unsqueeze(1), (ref - lo[:, 0]) / span[:, 0], T_NS.expand(len(noisy), -1))
    target = ((clean - lo) / span).unsqueeze(1)
    lm = robust_mse(y, target) if a.no_u_weights else weighted_mse(y, target, u=u.unsqueeze(1))
    return (lm + a.lambda_stft * weighted_stft_loss(y, target), (((y[:, 0] - target[:, 0]) * span) ** 2).mean(-1).sqrt().detach(),
            ((noisy - clean) ** 2).mean(-1).sqrt())
@torch.no_grad()
def evaluate(d):
    model.eval(); s = 0.0; rm, rb = [], []
    for i in range(0, len(d["ref"]), 4 * a.batch):
        loss, m, bl = forward(*(d[k][i:i + 4 * a.batch] for k in KEYS)); s += loss.item() * len(m); rm.append(m); rb.append(bl)
    return s / len(d["ref"]), torch.cat(rm), torch.cat(rb)

core_test = [evaluate(d)[1] for _, _, d in TEST]; v0, rm0, rb0 = evaluate(VAD)            # identity adapters = core alone
print(f"core {a.core_ckpt} (frozen); train {len(TRD['ref'])}, val {len(VAD['ref'])} K-averages; core alone on val: loss {v0:.5f}, "
      f"RMSE median {rm0.median():.3f} pp (input {rb0.median():.3f} pp)", flush=True)
opt = build_optimizer([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=a.lr_patience)
logf = open(OUT / "log.csv", "w", newline=""); log = csv.writer(logf)
log.writerow(["epoch", "train_exp", "train_sim", "val", "val_rmse_pp_median", "lr", "sec"]); log.writerow([0, "", "", v0, rm0.median().item(), a.lr, 0])
gen = torch.Generator(); gen.manual_seed(a.seed); best, since, best_ep = v0, 0, 0
def save(ep, val):
    torch.save({"epoch": ep, "model_adapters": {"front": model.front.state_dict(), "back": model.back.state_dict()}, "val": val, "args": vars(a),
                "convention": "v2: 200-point series tau=0..9950 ns, -50 ns reference as scalar, u channel; residual adapters, zero-init output"},
               OUT / "best_adapters.pt")
save(0, v0)
for ep in range(1, a.epochs + 1):
    model.train(); model.core.eval(); t0 = time.time(); se = ss = nb = 0
    order = torch.randperm(len(TRD["ref"]), generator=gen).to(DEVICE)
    for i in range(0, len(order), a.batch):
        j = order[i:i + a.batch]; le, _, _ = forward(*(TRD[k][j] for k in KEYS)); ls, _, _ = forward(*sim_batch(len(j)))
        opt.zero_grad(set_to_none=True); (le + ls).backward(); opt.step(); se += le.item(); ss += ls.item(); nb += 1
    val, rm, _ = evaluate(VAD); sched.step(val); lr = opt.param_groups[0]["lr"]
    log.writerow([ep, se / nb, ss / nb, val, rm.median().item(), lr, round(time.time() - t0, 1)]); logf.flush()
    if val < best - 1e-7: best, since, best_ep = val, 0, ep; save(ep, val)
    else: since += 1
    print(f"Ep{ep:03d} | train exp {se/nb:.5f} sim {ss/nb:.5f} | val {val:.5f} | RMSE median {rm.median():.3f} pp | lr {lr:.1e} | "
          f"no-improve {since}/{a.es_patience}", flush=True)
    if since >= a.es_patience: break
b = torch.load(OUT / "best_adapters.pt", map_location=DEVICE, weights_only=False)["model_adapters"]
model.front.load_state_dict(b["front"]); model.back.load_state_dict(b["back"])
print(f"\nbest epoch {best_ep} (0 = core alone), val {best:.5f}\nHeld-out NVs, median per-trace RMSE (PL pp), K = {a.k_eval}")
print(f"{'NV':5s} {'experiment':24s} {'sweeps':>6s} {'n':>6s} | {'base':>6s} {'core':>6s} {'core+ad':>7s}")
with open(OUT / "table_I.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["NV", "experiment", "sweeps", "n", "base_med", "core_med", "core_adapt_med", "best_epoch"])
    for i, ((name, ns, d), rc) in enumerate(zip(TEST, core_test), 1):
        _, rm, rb = evaluate(d); r = [rb.median().item(), rc.median().item(), rm.median().item()]
        w.writerow([f"NV {i}", name, ns, len(rb)] + [f"{x:.3f}" for x in r] + [best_ep])
        print(f"NV {i:<2d} {name:24s} {ns:6d} {len(rb):6d} | {r[0]:6.3f} {r[1]:6.3f} {r[2]:7.3f}")
print(f"-> {OUT/'table_I.csv'}")
