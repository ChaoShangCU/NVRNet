#!/usr/bin/env python
"""Maintainer script: build the GitHub Release weight files from the training checkpoints.

Keeps the state dict ("model", adapters: "model_adapters"), epoch, validation loss and the training arguments with
machine-specific paths reduced to their last component; drops the optimiser state. Writes SHA256SUMS.

  python scripts/export_release_weights.py --src-root /path/to/run/folder --out release_assets
--src-root holds the checkpoints at the relative paths of SOURCES below (layout of the original training runs).
"""
import argparse, hashlib, os, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import WEIGHTS

SOURCES = {
    "core": "denoise_v2/core_randK/best.pt",
    "adapters": "denoise_v2/adapters_heldout/best_adapters.pt",
    "aux_t2": "HFpred/ckpt_v2_t2_ft/best.pt", "aux_pl": "HFpred/ckpt_v2_pl_ft/best.pt", "aux_f": "HFpred/ckpt_v2_f_ft/best.pt",
    "aux_t2_clean": "HFpred/ckpt_v2_t2/best.pt", "aux_pl_clean": "HFpred/ckpt_v2_pl/best.pt", "aux_f_clean": "HFpred/ckpt_v2_f/best.pt",
    "predictor": "HFpred/ckpt_v2_b50_ft/best.pt",
}
PATH_ARGS = {"data", "ckpt", "init", "raw", "refs", "core_ckpt", "sim_data", "out", "extra_data"}


def clean_args(args):
    out = {}
    for k, v in (args or {}).items():
        if k in PATH_ARGS and v:
            v = [os.path.basename(os.path.normpath(x)) for x in v] if isinstance(v, list) else os.path.basename(os.path.normpath(str(v)))
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src-root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); sums = []
    for name, rel in SOURCES.items():
        st = torch.load(Path(a.src_root) / rel, map_location="cpu", weights_only=False)
        key = "model_adapters" if "model_adapters" in st else "model"
        slim = {key: st[key], "epoch": st.get("epoch"), "val": st.get("val"), "args": clean_args(st.get("args"))}
        if "convention" in st: slim["convention"] = st["convention"]
        f = out / WEIGHTS[name]; torch.save(slim, f)
        h = hashlib.sha256(f.read_bytes()).hexdigest(); sums.append(f"{h}  {f.name}")
        print(f"{f.name:28s} {f.stat().st_size / 2**20:7.2f} MiB  epoch {st.get('epoch')}  <- {rel}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
