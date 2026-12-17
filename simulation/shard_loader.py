"""
PyTorch dataset for the v2 shards (simulation/generate_dataset.py), returning (meta, t, noisy, clean) tuples
(the item layout of the original v1 loader); pad_collate included.

    from simulation.shard_loader import ShardDataset, pad_collate
    train_ds = ShardDataset("data/data_v2_5k", split="train")

meta keys: config_id, f_MHz (= f_eff), f_art, delta_c, t2_ns, pl, c13_count, c13_cij10 (|A| kHz, descending),
           strong_flag, gauss_idx
"""
from __future__ import annotations
import glob, os
import numpy as np
import torch
from torch.utils.data import Dataset

class ShardDataset(Dataset):
    def __init__(self, root, split="train", config_ids=None, unit="noisy", verbose=True):
        """unit='noisy': one item per noisy trace (denoiser training);
           unit='clean': one item per clean trace, noisy = its first noise realisation (hyperfine predictor,
                         which is trained on clean traces, so iterating over the 3 noise copies only triples the epoch)."""
        files = sorted(glob.glob(os.path.join(root, f"{split}_*.npz")))
        if not files: raise FileNotFoundError(f"no {split}_*.npz in {root}")
        keys = ("config_id", "f_art", "delta_c", "f_eff", "t2_ns", "pl_L", "count", "strong_flag", "cij10")
        with np.load(files[0]) as z0:                        # optional per-clean fields written by newer generators / denoise_shards.py
            keys += tuple(k for k in ("a_n", "denoised", "k_denoise") if k in z0.files)
        parts = {k: [] for k in keys + ("clean", "noisy", "idx")}
        off = 0
        for f in files:
            z = np.load(f)
            for k in keys + ("clean", "noisy"): parts[k].append(z[k])
            parts["idx"].append(z["noisy_clean_idx"] + off); off += len(z["clean"]); self.t = torch.from_numpy(z["t_ns"])
        for k in parts: parts[k] = np.concatenate(parts[k])
        self.p = parts
        if unit == "clean":
            first = np.unique(parts["idx"], return_index=True)[1]          # first noisy copy of each clean trace
            self.sel = first
        else:
            self.sel = np.arange(len(parts["noisy"]))
        if config_ids is not None:
            keep = np.isin(parts["config_id"][parts["idx"][self.sel]], np.asarray(list(config_ids)))
            self.sel = self.sel[keep]
        if verbose:
            print(f"[ShardDataset] {split}: {len(files)} shards, {len(parts['clean'])} clean, {len(parts['noisy'])} noisy traces, "
                  f"{len(np.unique(parts['config_id']))} configurations; {len(self.sel)} items (unit={unit})")

    def __len__(self): return len(self.sel)

    def __getitem__(self, i):
        n = self.sel[i]; c = self.p["idx"][n]; p = self.p
        meta = dict(config_id=int(p["config_id"][c]), f_MHz=float(p["f_eff"][c]), f_art=float(p["f_art"][c]),
                    delta_c=float(p["delta_c"][c]), t2_ns=float(p["t2_ns"][c]), pl=float(p["pl_L"][c]),
                    c13_count=int(p["count"][c]), c13_cij10=p["cij10"][c].tolist(), strong_flag=int(p["strong_flag"][c]),
                    gauss_idx=int(n - np.searchsorted(p["idx"], c)))
        return meta, self.t, torch.from_numpy(p["noisy"][n]), torch.from_numpy(p["clean"][c])

def pad_collate(batch):
    meta, tt, nn, cc = zip(*batch)
    return list(meta), torch.stack(tt), torch.stack(nn), torch.stack(cc), [len(x) for x in tt]
