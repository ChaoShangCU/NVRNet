# functions.py
from __future__ import annotations

import contextlib
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Utils
# -------------------------

def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(params, lr: float = 5e-4, weight_decay: float = 1e-4):
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))


# -------------------------
# Losses & normalization
# -------------------------

def robust_mse(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Plain MSE with basic NaN guards (no weights). Accept (B,1,L) or (B,L)."""
    if y_hat.dim() == 3: y_hat = y_hat[:, 0, :]
    if y.dim()     == 3: y     = y[:, 0, :]
    diff = y_hat - y
    diff = torch.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)
    return (diff * diff).mean()


def weighted_mse(
    y_hat: torch.Tensor, y: torch.Tensor, u: Optional[torch.Tensor] = None,
    eps: float = 1e-3, w_cap: float = 1e6
) -> torch.Tensor:
    """
    MSE 仅对不确定度加权：
      w = 1 / (u^2 + eps)，防极小 u→大权重：clamp_min + clamp_max，并且 w.detach() 不回传梯度。
    允许 (B,1,L) 或 (B,L)。
    """
    if y_hat.dim() == 3: y_hat = y_hat[:, 0, :]
    if y.dim()     == 3: y     = y[:, 0, :]
    diff = y_hat - y
    if u is None:
        return (diff * diff).mean()

    if u.dim() == 3: u = u[:, 0, :]
    u = torch.nan_to_num(u, nan=1.0, posinf=1.0, neginf=1.0)
    u = u.clamp_min(eps)
    w = (1.0 / (u * u)).clamp_max(w_cap).detach()
    return (w * (diff * diff)).mean()


def weighted_stft_loss(
    y_hat: torch.Tensor, y: torch.Tensor, u: Optional[torch.Tensor] = None,
    n_fft: int = 128, hop_length: int = 32, win_length: Optional[int] = None,
    window: Optional[torch.Tensor] = None, center: bool = False,  # 更稳：不居中
    power: float = 1.0,                                            # 1.0=幅度差的 L1；2.0 类似功率差
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    频域幅度 L1（不做不确定度加权）。内部固定 float32 并禁用 autocast 以避免 AMP 下 NaN。
    接受 (B,1,L) 或 (B,L)。
    """
    if y_hat.dim() == 3: y_hat = y_hat[:, 0, :]
    if y.dim()     == 3: y     = y[:, 0, :]

    ctx = torch.autocast(device_type="cuda", enabled=False) if y_hat.is_cuda else contextlib.nullcontext()
    with ctx:
        x = y_hat.to(dtype=torch.float32)
        t = y.to(dtype=torch.float32)

        if win_length is None:
            win_length = n_fft
        if window is None:
            window = torch.hann_window(win_length, periodic=True, device=x.device, dtype=torch.float32)

        X = torch.stft(x, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                       window=window, center=center, return_complex=True)
        T = torch.stft(t, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                       window=window, center=center, return_complex=True)

        mag_X = torch.abs(X).clamp_min(eps)
        mag_T = torch.abs(T).clamp_min(eps)

        if power != 1.0:
            mag_X = mag_X.pow(power)
            mag_T = mag_T.pow(power)

        diff = (mag_X - mag_T).abs()
        loss = diff.mean()
        loss = torch.nan_to_num(loss, nan=0.0, posinf=1e4, neginf=1e4)
        loss = loss.to(dtype=y_hat.dtype)

    return loss


def minmax_norm_with_clean(
    noisy_pct: torch.Tensor, clean_pct: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    以 clean 的 (min,max) 做归一化，返回 noisy_n, clean_n 以及统计（用于反归一化显示 RMSE）。
    输入形状：(B,L)
    """
    cmin = torch.amin(clean_pct, dim=-1, keepdim=True)
    cmax = torch.amax(clean_pct, dim=-1, keepdim=True)
    span = (cmax - cmin).clamp_min(eps)
    noisy_n = (noisy_pct - cmin) / span
    clean_n = (clean_pct - cmin) / span
    return noisy_n, clean_n, {"cmin": cmin, "cmax": cmax, "span": span}


# -------------------------
# Adapters & Wrapper
# -------------------------

class Conv1dBlock(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, k: int = 3):
        super().__init__()
        p = (k - 1) // 2
        self.conv = nn.Conv1d(ch_in, ch_out, k, padding=p)
        self.bn   = nn.BatchNorm1d(ch_out)
        self.act  = nn.SiLU()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResidualConv1d(nn.Module):
    def __init__(self, ch: int, k: int = 3):
        super().__init__()
        p = (k - 1) // 2
        self.conv1 = nn.Conv1d(ch, ch, k, padding=p)
        self.bn1   = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, k, padding=p)
        self.bn2   = nn.BatchNorm1d(ch)
        self.act   = nn.SiLU()
    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + x)


class FrontAdapter(nn.Module):
    """
    接收 (B,2,202) = [noisy, u]，做一小段 CNN + MLP，将长度 202 → 200（**裁掉最后两个点**），通道投影到 1。
    """
    def __init__(self, hid_ch: int = 16):
        super().__init__()
        self.cnn = nn.Sequential(
            Conv1dBlock(2, hid_ch, 5),
            ResidualConv1d(hid_ch, 3),
            ResidualConv1d(hid_ch, 3),
        )
        # 长度投影：直接裁掉末尾两个点（更符合你的需求）
        self.to1 = nn.Conv1d(hid_ch, 1, kernel_size=1)

    def forward(self, noisy_202: torch.Tensor, u_202: torch.Tensor) -> torch.Tensor:
        # 输入：(B,1,202),(B,1,202) → (B,2,202)
        x = torch.cat([noisy_202, u_202], dim=1)
        h = self.cnn(x)                # (B,hid,202)
        h = h[:, :, :-2]               # 裁掉最后两个点 → (B,hid,200)
        y = self.to1(h)                # (B,1,200)
        return y


class BackAdapter(nn.Module):
    """
    接收 core 输出 (B,1,200)，用 MLP/CNN 将长度扩回 202（在尾部补两个点）。
    """
    def __init__(self, hid_ch: int = 16):
        super().__init__()
        self.cnn = nn.Sequential(
            Conv1dBlock(1, hid_ch, 5),
            ResidualConv1d(hid_ch, 3),
        )
        self.to1 = nn.Conv1d(hid_ch, 1, kernel_size=1)

    def forward(self, core_y200: torch.Tensor) -> torch.Tensor:
        # (B,1,200) → (B,1,202) by padding last two points replicated
        h = self.cnn(core_y200)      # (B,hid,200)
        y200 = self.to1(h)           # (B,1,200)
        last = y200[:, :, -1:]       # (B,1,1)
        y202 = torch.cat([y200, last, last], dim=-1)  # (B,1,202)
        return y202


class WrappedModel(nn.Module):
    def __init__(self, core_model: nn.Module, freeze_core: bool = True, hid_ch: int = 16):
        super().__init__()
        self.front = FrontAdapter(hid_ch=hid_ch)
        self.core  = core_model
        self.back  = BackAdapter(hid_ch=hid_ch)
        if freeze_core:
            for p in self.core.parameters():
                p.requires_grad_(False)

    def forward(self, noisy_202: torch.Tensor, u_202: torch.Tensor, t_ns: torch.Tensor):
        # (B,1,202),(B,1,202),(B,202 or B,1,202)
        x200 = self.front(noisy_202, u_202)  # (B,1,200)

        # 裁掉最后两个点：t -> (B,200)
        if t_ns.dim() == 3:
            t200 = t_ns[:, :, :-2]
        else:
            t200 = t_ns[:, :-2]

        # === 关键：解包 core 输出 ===
        core_out = self.core(x200, t200)
        if isinstance(core_out, (tuple, list)):
            y200 = core_out[0]
            aux  = core_out[1:]  # 可选：保留辅助信息
        else:
            y200 = core_out
            aux  = None

        # 继续后适配器
        y202 = self.back(y200)  # (B,1,202)
        return y202, {"t200": t200, "core_aux": aux}
