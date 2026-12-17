#!/usr/bin/env python
# ==========================================================
# Evaluate hyperfine-predictor weights (train_predictor.py) on the held-out TEST shards.
#   python training/evaluate_predictor.py --weights predictor --data data_v2_5k_fix --tag test_fix --unit denoised
#   python training/evaluate_predictor.py --weights predictor --data data_v2_test_highn_b50 --train-data data_v2_5k --tag test_highn_b50 --unit denoised
# --weights: a released weight name (config/paths.py), a .pt file, or a training checkpoint directory (<dir>/best.pt).
# Inputs are the same as in training: clean trace + ground-truth PL and T2*.
# Writes <results>/eval/<weights>/eval_<tag>[_<unit>]/{summary.json, summary.csv, confusion.csv, preds.npz}.
#
# Subsets: all / seen / unseen (test configurations whose |A| label set does / does not occur in any
# configuration the model was fitted on = train minus the run's validation configurations, reviewer 6a) / strong_flag 0,1 / true count.
#
# |A| errors (kHz, pooled over slots; labels and predictions sorted descending, slot k <-> k-th largest):
#   mae_oracle  : first n_true slots, whatever count was predicted (what the training loss sees)
#   mae_correct : same, restricted to traces whose count is predicted correctly
#   mae_e2e     : prediction = first n_pred slots, optimally matched one-to-one to the true spins
#                 (matched_mae.py); an unmatched (missed / spurious) 13C costs its full |A|,
#                 normalisation max(n_pred, n_true).  On count-correct traces this equals the old
#                 zero-padded definition (checked on every run, matched_check).
#   mae_e2e_pad : the old definition (slots in raw network order, shorter list zero-padded), for comparison
# ==========================================================
import argparse, csv, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from config.cli import parse_args, dataset, resolve_weights, P
from models.hyperfine_predictor import LightweightC13EncoderV2
from training.matched_mae import matched_e2e, matched_check

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_v2_5k")
ap.add_argument("--weights", nargs="+", default=["predictor"], help="released weight names, .pt files or checkpoint directories")
ap.add_argument("--out-root", default=None, help="default: <results>/eval")
ap.add_argument("--which", default="best", choices=["best", "last"])
ap.add_argument("--split", default="test")
ap.add_argument("--train-data", default="", help="dataset the checkpoint was trained on (defines seen / unseen); default: --data")
ap.add_argument("--tag", default="", help="output goes to <out-root>/<weights>/eval_<tag>; default: the split name")
ap.add_argument("--unit", default="clean", choices=["clean", "noisy", "denoised"],
                help="noisy: feed the first single-sweep noise copy of each trace (no denoiser); "
                "denoised: feed the 'denoised' shard field (core output for a K-sweep average)")
ap.add_argument("--batch", type=int, default=4096)
a = parse_args(ap); a.data = dataset(a.data); a.train_data = dataset(a.train_data)
OUT_ROOT = Path(a.out_root) if a.out_root else P.results / "eval"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- data ----------
files = sorted(glob.glob(os.path.join(a.data, f"{a.split}_*.npz")))
if not files: raise FileNotFoundError(f"no {a.split}_*.npz in {a.data}")
keys = ("clean", "cij10", "config_id", "count", "strong_flag", "t2_ns", "pl_L", "f_art", "delta_c")
d = {k: [] for k in keys}
for f in files:
    z = np.load(f)
    for k in keys: d[k].append(z[k])
    if a.unit == "noisy":
        first = np.unique(z["noisy_clean_idx"], return_index=True)[1]
        d["clean"][-1] = z["noisy"][first]
    elif a.unit == "denoised":
        d["clean"][-1] = z["denoised"]
d = {k: np.concatenate(v) for k, v in d.items()}
X, cij, cnt, strong = d["clean"], np.abs(d["cij10"]), d["count"].astype(int), d["strong_flag"].astype(int)
N = len(X)

def configs_file(root):
    """configs_b50.jsonl (labels re-split at 50 kHz by relabel_50.py) if the directory has been relabelled."""
    b50 = os.path.join(root, "configs_b50.jsonl")
    return b50 if os.path.exists(os.path.join(root, "relabel_b50.json")) else os.path.join(root, "configs.jsonl")
def label_key(c): return tuple(sorted(round(abs(l["A_kHz"]), 3) for l in c["labels"]))
configs = [json.loads(line) for line in open(configs_file(a.data))]
test_key = {c["config_id"]: label_key(c) for c in configs if c["split"] == a.split}
train_configs = [json.loads(line) for line in open(configs_file(a.train_data))] if a.train_data else configs
cfgs = np.unique(d["config_id"])
print(f"{a.split}: {N} traces ({a.unit}), {len(cfgs)} configurations")
slot = np.arange(10)[None, :]

def make_groups(vf):
    # label sets the model was actually fitted on: train configurations minus this run's validation configurations
    val_ids = set(np.loadtxt(vf, dtype=int).tolist()) if vf is not None and Path(vf).exists() else set()
    fitted = {label_key(c) for c in train_configs if c["split"] == "train" and c["config_id"] not in val_ids}
    unseen = np.isin(d["config_id"], [c for c in cfgs if test_key[int(c)] not in fitted])
    g = [("all", np.ones(N, bool)), ("seen", ~unseen), ("unseen", unseen), ("strong=0", strong == 0), ("strong=1", strong == 1)]
    return g + [(f"count={k}", cnt == k) for k in np.unique(cnt)], unseen

def metrics(m, pc, pred, ps, cost, denom):
    c, p, g, pr = cnt[m], pc[m], cij[m], pred[m]
    mt, mp = slot < c[:, None], slot < p[:, None]
    ok = p == c
    e_or = np.abs(pr - g) * mt
    e_pad = np.abs(pr * mp - g) * (mt | mp)
    s, sp = strong[m], ps[m]
    return dict(n_traces=int(m.sum()), n_configs=int(len(np.unique(d["config_id"][m]))),
                count_acc=float(ok.mean()), count_within1=float((np.abs(p - c) <= 1).mean()),
                mae_oracle=float(e_or.sum() / mt.sum()),
                mae_correct=float(e_or[ok].sum() / max(mt[ok].sum(), 1)),
                mae_e2e=float(cost[m].sum() / max(denom[m].sum(), 1)),
                mae_e2e_pad=float(e_pad.sum() / (mt | mp).sum()),
                median_oracle=float(np.median(np.abs(pr - g)[mt])),
                strong_acc=float((s == sp).mean()),
                strong_recall=float(sp[s == 1].mean()) if (s == 1).any() else float("nan"),
                strong_precision=float(s[sp == 1].mean()) if (sp == 1).any() else float("nan"))

# ---------- evaluate ----------
for w in a.weights:
    wfile, wname, vf = resolve_weights(w, a.which); st = torch.load(wfile, map_location="cpu", weights_only=False)
    model = LightweightC13EncoderV2(L=200, d_model=256, nhead=8, depth=4, dim_ff=512, dropout=0.1).to(DEVICE)
    model.load_state_dict(st["model"]); model.eval()
    pc, pred, ps = [], [], []
    with torch.no_grad():
        for i in range(0, N, a.batch):
            x = torch.from_numpy(X[i:i + a.batch]).unsqueeze(1).to(DEVICE)
            pl = torch.from_numpy(d["pl_L"][i:i + a.batch]).float().to(DEVICE)
            t2 = torch.from_numpy(d["t2_ns"][i:i + a.batch]).float().to(DEVICE)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                out = model(x, pl_gt=pl, t2_ns_gt=t2)
            pc.append(out["count_logits"].argmax(1).cpu().numpy())
            pred.append(out["cij_pred"].float().cpu().numpy())
            ps.append((out["strong_logit"] > 0).cpu().numpy().astype(int))
    pc, pred, ps = np.concatenate(pc), np.concatenate(pred), np.concatenate(ps)

    cost, denom = matched_e2e(pred, pc, cij, cnt)
    dmax = matched_check(pred, pc, cij, cnt)                      # unit test: = old definition when the count is correct
    print(f"matched_check: count-correct subset, matched == sorted zero-padded, max |diff| {dmax:.2e} kHz")
    groups, unseen = make_groups(vf)
    res = {name: metrics(m, pc, pred, ps, cost, denom) for name, m in groups if m.any()}
    conf = np.zeros((11, 11), int); np.add.at(conf, (cnt, pc), 1)
    out_dir = OUT_ROOT / wname / ("eval_" + (a.tag or a.split) + ("" if a.unit == "clean" else f"_{a.unit}")); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(dict(weights=Path(wfile).name, epoch=st["epoch"], val=st["val"], unit=a.unit, groups=res),
              open(out_dir / "summary.json", "w"), indent=1)
    cols = list(res["all"].keys())
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["group"] + cols)
        for name, r in res.items(): w.writerow([name] + [r[c] for c in cols])
    np.savetxt(out_dir / "confusion.csv", conf, fmt="%d", delimiter=",", header="rows = true count 0..10, cols = predicted")
    np.savez_compressed(out_dir / "preds.npz", pred_count=pc, pred_cij=pred, pred_strong=ps, count=cnt, cij10=cij,
                        strong_flag=strong, config_id=d["config_id"], unseen=unseen, t2_ns=d["t2_ns"], pl_L=d["pl_L"],
                        f_art=d["f_art"], delta_c=d["delta_c"])

    print(f"\n=== {wname}  (epoch {st['epoch']}, val {st['val']:.4f}) ===")
    print(f"{'group':<10}{'traces':>8}{'cfgs':>6}{'cnt acc':>9}{'|d|<=1':>8}{'MAE orac':>10}{'MAE corr':>10}{'MAE e2e':>9}"
          f"{'e2e pad':>9}{'median':>8}{'strong':>8}{'recall':>8}{'prec':>7}")
    for name, r in res.items():
        print(f"{name:<10}{r['n_traces']:>8}{r['n_configs']:>6}{r['count_acc']:>9.4f}{r['count_within1']:>8.4f}"
              f"{r['mae_oracle']:>10.2f}{r['mae_correct']:>10.2f}{r['mae_e2e']:>9.2f}{r['mae_e2e_pad']:>9.2f}{r['median_oracle']:>8.2f}"
              f"{r['strong_acc']:>8.4f}{r['strong_recall']:>8.3f}{r['strong_precision']:>7.3f}")
    print(f"-> {out_dir}")
