"""Load the released weights. Every checkpoint is a dict with the state dict under "model" (adapters: "model_adapters")."""
from __future__ import annotations
from pathlib import Path
import torch

from models.denoiser import Model as DenoiserCore
from models.adapters import WrappedModelV2
from models.aux import build as build_aux
from models.hyperfine_predictor import LightweightC13EncoderV2

PREDICTOR_KW = dict(L=200, d_model=256, nhead=8, depth=4, dim_ff=512, dropout=0.1)


def _state(path, key="model"):
    st = torch.load(Path(path), map_location="cpu", weights_only=False)
    return st.get(key, st) if isinstance(st, dict) else st


def load_core(path, device):
    m = DenoiserCore(); m.load_state_dict(_state(path)); return m.to(device).eval()


def load_core_with_adapters(core, path, device, hid_ch: int = 16):
    w = WrappedModelV2(core, freeze_core=True, hid_ch=hid_ch).to(device)
    b = _state(path, "model_adapters"); w.front.load_state_dict(b["front"]); w.back.load_state_dict(b["back"])
    return w.eval()


def load_aux(task, path, device):
    """-> forward(x [B,200] PL %, t [200] ns) -> [B]"""
    m, fwd, _ = build_aux(task); m.load_state_dict(_state(path)); m.to(device).eval(); return fwd


def load_predictor(path, device):
    m = LightweightC13EncoderV2(**PREDICTOR_KW); m.load_state_dict(_state(path)); return m.to(device).eval()
