# ParaEst_t2_transformer.py
# ============================================================
# CNN + 1 Transformer Encoder + MLP for T2* regression
# - Input: time series trace (clean or noisy), optional time grid
# - Output: dict {'t2_ns': [B]}
# - Drop-in replacement for previous scalar regressor
# ============================================================

from __future__ import annotations
from typing import Optional, Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- small helpers ----------
def _ensure_3d(x: torch.Tensor) -> torch.Tensor:
    """Ensure input is [B,1,T] given [B,T] or [B,1,T]."""
    if x.dim() == 2:
        x = x.unsqueeze(1)
    return x

def _norm_time_to_01(t: torch.Tensor) -> torch.Tensor:
    """Per-sample min-max normalize time to [0,1]. Accepts [B,T] or [B,1,T], returns [B,1,T]."""
    if t.dim() == 3:
        t = t.squeeze(1)
    t_min = t.amin(dim=1, keepdim=True)
    t_max = t.amax(dim=1, keepdim=True)
    t01 = (t - t_min) / (t_max - t_min + 1e-12)
    return t01.unsqueeze(1)

class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 5, s: int = 1, p: Optional[int] = None):
        super().__init__()
        if p is None: p = k // 2
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, stride=s, padding=p)
        self.bn   = nn.BatchNorm1d(c_out)
        self.act  = nn.GELU()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv1d(c, c, 3, padding=1)
        self.bn1   = nn.BatchNorm1d(c)
        self.conv2 = nn.Conv1d(c, c, 3, padding=1)
        self.bn2   = nn.BatchNorm1d(c)
        self.act   = nn.GELU()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)

# ---------- sinusoidal positional encoding (batch_first) ----------
class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # [L, C]
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # [L,1]
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)  # not saved to state dict
        self.drop = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, C]
        """
        L = x.size(1)
        x = x + self.pe[:L, :].unsqueeze(0)  # [1,L,C]
        return self.drop(x)

# ---------- model ----------
class ParaEstT2TransNet(nn.Module):
    """
    CNN -> 1×TransformerEncoderLayer -> MLP
    forward(trace, time=None) -> {'t2_ns': [B]}
      - trace: [B,T] or [B,1,T]  (clean or noisy)
      - time : [B,T] or [B,1,T] or None (optional channel for CNN)
    """
    def __init__(
        self,
        use_time_channel: bool = True,
        conv_channels: Tuple[int, int, int] = (32, 64, 128),
        strides: Tuple[int, int, int] = (2, 2, 2),  # total /8 downsample of T
        d_model: int = 128,        # transformer model dim
        nhead: int = 4,            # multi-heads
        dropout: float = 0.1,
        mlp_hidden: int = 128,
    ):
        super().__init__()
        self.use_time_channel = use_time_channel

        c1, c2, c3 = conv_channels
        in_ch = 1 + int(use_time_channel)

        # CNN stem with progressive striding
        self.stem   = ConvBlock(in_ch, c1, k=7, s=strides[0], p=3)
        self.res1   = ResBlock(c1)
        self.conv2  = ConvBlock(c1, c2, k=5, s=strides[1], p=2)
        self.res2   = ResBlock(c2)
        self.conv3  = ConvBlock(c2, c3, k=3, s=strides[2], p=1)
        self.res3   = ResBlock(c3)

        # Project conv channels -> transformer d_model
        self.proj = nn.Conv1d(c3, d_model, kernel_size=1)

        # 1× Transformer Encoder layer (batch_first)
        self.posenc = SinusoidalPE(d_model, dropout=dropout)
        self.tr_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        # (Optionally you could wrap with nn.TransformerEncoder(self.tr_layer, num_layers=1))

        # MLP head
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.GELU(),
        )
        self.head = nn.Linear(mlp_hidden, 1)  # -> t2_ns

    def forward(self, trace: torch.Tensor, time: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        x_sig = _ensure_3d(trace)                                # [B,1,T]
        if self.use_time_channel and time is not None:
            x = torch.cat([x_sig, _norm_time_to_01(time)], dim=1)  # [B,2,T]
        else:
            x = x_sig
        x = x-x.mean()
        # CNN pyramid
        x = self.res1(self.stem(x))   # [B,c1,T/2]
        x = self.res2(self.conv2(x))  # [B,c2,T/4]
        x = self.res3(self.conv3(x))  # [B,c3,T/8]

        # to transformer
        x = self.proj(x)              # [B,d_model,T/8]
        x = x.transpose(1, 2)         # [B, L, d_model]
        x = self.posenc(x)
        x = self.tr_layer(x)          # [B, L, d_model]

        # temporal pooling (mean)
        x = x.mean(dim=1)             # [B, d_model]

        # MLP head
        z = self.mlp(x)               # [B, H]
        t2 = self.head(z).squeeze(-1) # [B]
        return {"t2_ns": t2}

    # quick utility for training targets
    @staticmethod
    def targets_from_meta(meta_list: List[dict], device: Optional[torch.device] = None) -> torch.Tensor:
        return torch.tensor([m["t2_ns"] for m in meta_list], dtype=torch.float32, device=device)


# ---------- smoke test ----------
if __name__ == "__main__":
    B, T = 8, 200
    trace = torch.randn(B, 1, T)
    time  = torch.linspace(0, 1, T).repeat(B, 1)
    net = ParaEstT2TransNet(use_time_channel=True)
    out = net(trace, time)
    print(out["t2_ns"].shape)  # [B]


# ---- v2: per-trace input offset (used for all released weights) ----
# ParaEstT2TransNet with a per-trace input offset.
# The v1 forward does `x = x - x.mean()`: one scalar over the whole batch and both channels, so the prediction for a
# trace depends on what else is in the batch (same weights, eval mode, 270 600 train traces: log-MSE 0.0175 with
# shuffled batches, 0.033 with batches ordered by configuration). Here each trace has its own mean removed and the
# time channel is centred; everything else, including the state-dict keys, is unchanged.

class ParaEstT2TransNetV2(ParaEstT2TransNet):
    def forward(self, trace, time=None):
        x = _ensure_3d(trace); x = x - x.mean(dim=-1, keepdim=True)
        if self.use_time_channel and time is not None:
            x = torch.cat([x, _norm_time_to_01(time) - 0.5], dim=1)
        x = self.res1(self.stem(x)); x = self.res2(self.conv2(x)); x = self.res3(self.conv3(x))
        x = self.tr_layer(self.posenc(self.proj(x).transpose(1, 2))).mean(dim=1)
        return {"t2_ns": self.head(self.mlp(x)).squeeze(-1)}
