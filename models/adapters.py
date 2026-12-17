# Uncertainty adapters (front / back) around the frozen denoiser core, v2 input convention.
#
# Convention (differs from the v1 adapters in models/layers.py, which were fed all 202 experimental rows and cropped / padded inside
# the adapters):
#   * time series = the 200 points tau = 0, 50, ..., 9950 ns of an experimental trace (rows -50 ns and 10000 ns are
#     dropped), i.e. exactly the grid of the simulated shards the core is pretrained on;
#   * the -50 ns bright-reference value is a SCALAR side input (same min-max normalisation as the series), injected as
#     a per-channel offset into the adapter features; it is never part of the time series;
#   * the per-point uncertainty u (PL percentage points, not normalised) is the second input channel, as before.
#   * both adapters are RESIDUAL with a zero-initialised output layer: front = noisy + f(noisy, u, ref),
#     back = core output + g(core output, ref). At initialisation the wrapped model is exactly the frozen core, so
#     fine-tuning starts from the core-alone performance instead of from a random map (with 7 training experiments =
#     7 distinct targets, random-initialised non-residual adapters memorised the targets and did not transfer).
from __future__ import annotations
import torch
import torch.nn as nn
from models.layers import Conv1dBlock, ResidualConv1d

class FrontAdapterV2(nn.Module):
    """(noisy_n [B,1,200], u [B,1,200], ref_n [B]) -> [B,1,200]"""
    def __init__(self, hid_ch: int = 16):
        super().__init__()
        self.inp = Conv1dBlock(2, hid_ch, 5)
        self.ref = nn.Sequential(nn.Linear(1, hid_ch), nn.SiLU(), nn.Linear(hid_ch, hid_ch))
        self.res = nn.Sequential(ResidualConv1d(hid_ch, 3), ResidualConv1d(hid_ch, 3))
        self.to1 = nn.Conv1d(hid_ch, 1, kernel_size=1); nn.init.zeros_(self.to1.weight); nn.init.zeros_(self.to1.bias)
    def forward(self, noisy, u, ref):
        h = self.inp(torch.cat([noisy, u], dim=1)) + self.ref(ref.view(-1, 1)).unsqueeze(-1)
        return noisy + self.to1(self.res(h))

class BackAdapterV2(nn.Module):
    """(core output [B,1,200], ref_n [B]) -> [B,1,200]"""
    def __init__(self, hid_ch: int = 16):
        super().__init__()
        self.inp = Conv1dBlock(1, hid_ch, 5)
        self.ref = nn.Sequential(nn.Linear(1, hid_ch), nn.SiLU(), nn.Linear(hid_ch, hid_ch))
        self.res = ResidualConv1d(hid_ch, 3)
        self.to1 = nn.Conv1d(hid_ch, 1, kernel_size=1); nn.init.zeros_(self.to1.weight); nn.init.zeros_(self.to1.bias)
    def forward(self, y, ref):
        return y + self.to1(self.res(self.inp(y) + self.ref(ref.view(-1, 1)).unsqueeze(-1)))

class WrappedModelV2(nn.Module):
    def __init__(self, core_model: nn.Module, freeze_core: bool = True, hid_ch: int = 16):
        super().__init__()
        self.front, self.core, self.back = FrontAdapterV2(hid_ch), core_model, BackAdapterV2(hid_ch)
        if freeze_core:
            for p in self.core.parameters(): p.requires_grad_(False)
    def forward(self, noisy, u, ref, t_ns):
        """noisy, u: [B,1,200]; ref: [B]; t_ns: [B,200] -> [B,1,200]"""
        out = self.core(self.front(noisy, u, ref), t_ns)
        return self.back(out[0] if isinstance(out, (tuple, list)) else out, ref)
