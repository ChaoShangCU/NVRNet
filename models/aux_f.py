
"""
models/aux_f.py (detuning encoder)
--------------
A compact CNN encoder that takes a clean 1‑D Ramsey signal, computes an FFT
internally, and predicts the offset frequency f_MHz as a scalar regression.

Usage (example):
    >>> import torch
    >>> from models.aux_f import build_model
    >>> model = build_model()
    >>> x = torch.randn(8, 200)           # batch of clean signals
    >>> y_hat = model(x)                  # shape: (8,) — predicted f_MHz
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------- FFT preprocessor ----------------------------- #
class FFTPreprocess(nn.Module):
    """
    Compute magnitude spectrum with rFFT.
    - Accepts (B, L) or (B, 1, L) input time series.
    - Applies a Hann window, rFFT, magnitude, then log1p normalization.
    - Returns (B, 1, F) where F = L//2 + 1.
    """
    def __init__(self, eps: float = 1e-6, use_log: bool = True):
        super().__init__()
        self.eps = eps
        self.use_log = use_log
        # window cached lazily to adapt to incoming length/device/dtype
        self.register_buffer("_hann_cache", torch.tensor([], dtype=torch.float32), persistent=False)

    def _get_hann(self, L: int, device, dtype):
        if self._hann_cache.numel() != L or self._hann_cache.device != device or self._hann_cache.dtype != dtype:
            hann = torch.hann_window(L, periodic=True, dtype=dtype, device=device)
            self._hann_cache = hann
        return self._hann_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) or (B, 1, L)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B,1,L)
        assert x.dim() == 3, f"expected (B,L) or (B,1,L), got {tuple(x.shape)}"
        B, C, L = x.shape
        assert C == 1, "FFTPreprocess expects a single channel"

        hann = self._get_hann(L, x.device, x.dtype).view(1, 1, L)
        xw = x * hann

        # real FFT along time dimension
        X = torch.fft.rfft(xw, dim=-1)                      # (B,1,F)
        mag = X.abs() + self.eps                            # magnitude spectrum
        if self.use_log:
            mag = torch.log1p(mag)                          # dynamic-range compression

        # per-sample standardization (channel-wise)
        mean = mag.mean(dim=-1, keepdim=True)
        std = mag.std(dim=-1, keepdim=True).clamp_min(1e-6)
        z = (mag - mean) / std
        return z                                            # (B,1,F)


# ------------------------------- CNN Encoder -------------------------------- #
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 5, s: int = 2, p: int | None = None, dropout: float = 0.0):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=s, padding=p)
        self.bn   = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = F.gelu(x)
        x = self.bn(x)
        x = self.drop(x)
        return x


class FreqEstimator(nn.Module):
    """
    Model:
      clean time signal  →  FFTPreprocess  →  1D CNN encoder  →  GAP → MLP → f_MHz
    """
    def __init__(self):
        super().__init__()
        self.fft = FFTPreprocess()

        # A small but expressive 1D CNN stack over frequency bins
        self.enc = nn.Sequential(
            ConvBlock(1,   32, k=7, s=2, dropout=0.05),
            ConvBlock(32,  64, k=5, s=2, dropout=0.05),
            ConvBlock(64, 128, k=3, s=2, dropout=0.05),
            ConvBlock(128, 192, k=3, s=2, dropout=0.05),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)

        # Prediction head
        self.head = nn.Sequential(
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(96, 1),
        )

        # Initialize last layer for stable start (small outputs)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.xavier_uniform_(self.head[-1].weight, gain=0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L) or (B, 1, L) clean signal in time domain.

        Returns:
            f_hat: (B,) predicted offset frequency in MHz (float32).
        """
        z = self.fft(x)            # (B,1,F)
        h = self.enc(z)            # (B,192,F')
        g = self.gap(h).squeeze(-1)  # (B,192)
        f_hat = self.head(g).squeeze(-1).float()  # (B,)
        return f_hat


# ----------------------------- Helper factories ----------------------------- #
def build_model() -> FreqEstimator:
    """
    Factory with hardcoded hyperparameters.
    """
    model = FreqEstimator()
    return model


# ------------------------------- Quick self-test ---------------------------- #
if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")  # harmless on CPU; speeds up on Ampere+
    B, L = 8, 200
    x = torch.randn(B, L)
    model = build_model()
    with torch.no_grad():
        y = model(x)
    print("✅ Forward OK — output shape:", tuple(y.shape))
