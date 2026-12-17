# ParaEst_model.py
# ============================================================
# CNN (+ optional time channel) for PL estimation from CLEAN traces.
# Output: single scalar "pl" (contrast) per sample.
# ============================================================

from __future__ import annotations
from typing import Dict, Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_3d(x: torch.Tensor) -> torch.Tensor:
    """Ensure input is [B, 1, T]."""
    if x.dim() == 2:
        x = x.unsqueeze(1)
    return x


def _norm_time_to_01(t: torch.Tensor) -> torch.Tensor:
    """Per-sample min-max normalize time to [0, 1]. Accepts [B,T] or [B,1,T]."""
    if t.dim() == 3:
        t = t.squeeze(1)
    t_min = t.amin(dim=1, keepdim=True)
    t_max = t.amax(dim=1, keepdim=True)
    denom = (t_max - t_min).clamp_min(1e-12)
    t01 = (t - t_min) / denom
    return t01.unsqueeze(1)  # [B,1,T]


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 5, s: int = 1, p: Optional[int] = None):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, stride=s, padding=p)
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(c)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class ParaEstPLNet(nn.Module):
    """
    PL-only estimator.

    forward(clean, time=None) -> {'pl': [B]}
      clean: [B,T] or [B,1,T]  (use CLEAN trace as input)
      time : [B,T] or [B,1,T] or None (optional; normalized to [0,1] if provided)
    """
    def __init__(
        self,
        use_time_channel: bool = True,
        stem_channels: int = 32,
        hidden_channels: Tuple[int, int, int] = (64, 128, 128),
        mlp_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        in_ch = 1 + int(use_time_channel)
        c1, c2, c3 = hidden_channels

        self.stem = ConvBlock(in_ch, stem_channels, k=7, s=1, p=3)
        self.block1 = nn.Sequential(ConvBlock(stem_channels, c1, k=5, s=2, p=2), ResBlock(c1))  # /2
        self.block2 = nn.Sequential(ConvBlock(c1, c2, k=5, s=2, p=2), ResBlock(c2))              # /4
        self.block3 = nn.Sequential(ConvBlock(c2, c3, k=3, s=2, p=1), ResBlock(c3))              # /8

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            nn.Linear(c3, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.GELU(),
        )
        self.head_pl = nn.Linear(mlp_hidden, 1)

        self.use_time_channel = use_time_channel

    def forward(self, clean: torch.Tensor, time: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        x_sig = _ensure_3d(clean)  # [B,1,T]
        if self.use_time_channel and time is not None:
            t01 = _norm_time_to_01(time)   # [B,1,T]
            x = torch.cat([x_sig, t01], dim=1)
        else:
            x = x_sig

        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x).squeeze(-1)  # [B,C]
        x = self.dropout(x)
        z = self.mlp(x)
        pl = self.head_pl(z).squeeze(-1)  # [B]
        return {"pl": pl}

    @staticmethod
    def targets_from_meta(meta_list: List[dict], device: Optional[torch.device] = None) -> torch.Tensor:
        return torch.tensor([m["pl"] for m in meta_list], dtype=torch.float32, device=device)



if __name__ == "__main__":
    B, T = 8, 200
    clean = torch.randn(B, 1, T)
    time = torch.linspace(0, 1, T).repeat(B, 1)
    net = ParaEstT2Net(use_time_channel=True)
    out = net(clean, time)
    print(out["t2_ns"].shape)  # [B]
    
