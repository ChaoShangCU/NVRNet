# ─────────────────────── model.py ───────────────────────
"""
Two‑Stage U‑Net‑Transformer 1‑D Denoiser  (for NV‑Ramsey Noise2Noise)
────────────────────────────────────────────────────────────────────
• Stage‑1   FreqDeno    : rFFT   → UNet → irFFT  先去除谱噪声
• Stage‑2   back (UNet) : 时域残差修正 + Attention bottleneck
• AnaHead              : 输出参数化物理模型 (T2*, multi‑freq)
"""

import math, torch, torch.nn as nn, torch.nn.functional as F

# ===================== 超参数（硬编码） =====================
LATENT         = 64      # bottleneck channels for Stage‑2 UNet
KERNEL         = 7       # kernel size for conv layers
N_MAX          = 10      # max # of nuclear spin lines in AnaHead
FREQ_MAX       = 5e6     # clamp frequency prediction ±5 MHz
# ===========================================================


# ─────────────────── Building Blocks ────────────────────
class SA1D(nn.Module):
    """1‑D Self‑Attention block (token=len axis)."""
    def __init__(self, c: int, h: int = 4):
        super().__init__()
        self.mha = nn.MultiheadAttention(c, h, batch_first=True)
        self.ln  = nn.LayerNorm(c)

    def forward(self, x):
        # x: (B,C,L) -> (B,L,C)   apply MHA -> (B,L,C) -> (B,C,L)
        xl, _ = self.mha(x.permute(0, 2, 1), *(2*[x.permute(0, 2, 1)]))
        return self.ln(xl + x.permute(0, 2, 1)).permute(0, 2, 1)


class UNet1D(nn.Module):
    """Tiny U‑Net with attention bottleneck for 1‑D signals."""
    def __init__(self, in_c: int = 1, out_c: int = 1,
                 lat: int = LATENT, k: int = KERNEL, heads: int = 4):
        super().__init__()
        p = k // 2
        self.e0 = nn.Sequential(nn.Conv1d(in_c, 16, k, padding=p), nn.ReLU())
        self.e1 = nn.Sequential(nn.Conv1d(16, 32, k, stride=2, padding=p), nn.ReLU())
        self.e2 = nn.Sequential(nn.Conv1d(32, 64, k, stride=2, padding=p), nn.ReLU())
        self.bot = nn.Sequential(nn.Conv1d(64, lat, k, padding=p), nn.ReLU())
        self.att = SA1D(lat, heads)

        self.u2 = nn.Sequential(nn.ConvTranspose1d(lat, 64, k, stride=2,
                                                   padding=p, output_padding=1),
                                nn.ReLU())
        self.d2 = nn.Sequential(nn.Conv1d(64 + 32, 32, k, padding=p), nn.ReLU())
        self.u1 = nn.Sequential(nn.ConvTranspose1d(32, 16, k, stride=2,
                                                   padding=p, output_padding=1),
                                nn.ReLU())
        self.d1 = nn.Sequential(nn.Conv1d(16 + 16, 16, k, padding=p), nn.ReLU())
        self.o  = nn.Conv1d(16, out_c, k, padding=p)

    @staticmethod
    def _match(a, b):
        """Center‑crop longer tensor so that len(a)==len(b)."""
        La, Lb = a.size(-1), b.size(-1)
        if La == Lb:
            return a, b
        if La > Lb:
            a = a[..., (La - Lb) // 2:(La + Lb) // 2]
        else:
            b = b[..., (Lb - La) // 2:(Lb + La) // 2]
        return a, b

    def forward(self, x, *, ret_z=False):
        e0 = self.e0(x)
        e1 = self.e1(e0)
        e2 = self.e2(e1)

        bott = self.att(self.bot(e2))          # (B,lat,L2)

        d2 = self.u2(bott)
        e1a, d2 = self._match(e1, d2)
        d2 = self.d2(torch.cat([d2, e1a], 1))

        d1 = self.u1(d2)
        e0a, d1 = self._match(e0, d1)
        d1 = self.d1(torch.cat([d1, e0a], 1))

        out = self.o(d1)
        return (out, bott.mean(-1)) if ret_z else out


# ────────────────── Stage‑1: rFFT UNet ──────────────────
class FreqDeno(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = UNet1D(in_c=2, out_c=2, lat=32, k=5)

    def forward(self, x):               # x: (B,1,L)
        B, _, L = x.shape

        # —— 1. rFFT  (强制 float32 / autocast off)
        with torch.cuda.amp.autocast(enabled=False):
            Xc = torch.fft.rfft(x.squeeze(1).float())      # complex64
        Ri = torch.view_as_real(Xc).permute(0, 2, 1)
        Ri = torch.nan_to_num(Ri)

        # —— 2. UNet (仍在 autocast 环境，可是下一层外部决定)
        Yi = self.net(Ri)                                  # 可能是 fp16

        # —— 3. irFFT  (再切回 float32、关闭 autocast)
        with torch.cuda.amp.autocast(enabled=False):
            Yc = torch.view_as_complex(
                    Yi.float().permute(0, 2, 1).contiguous())  # complex64
            y = torch.fft.irfft(Yc, n=L)                       # fp32
        y = torch.nan_to_num(y).to(x.dtype)

        return y.unsqueeze(1)


                      # (B,1,L)


# ──────────────── Stage‑2: Analytic Head ────────────────
class AnaHead(nn.Module):
    """
    Map latent vector -> analytic Ramsey curve
        params = [A, logT2*,  a_i(×N_MAX),  df_i(×N_MAX)]
    """
    def __init__(self, in_d: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_d, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 2 + 2 * N_MAX)
        )

    def forward(self, z, t):
        # z: (B,latent)   t: (B?,L)
        p  = self.fc(z)
        A  = torch.sigmoid(p[:, :1])
        T2 = torch.exp(p[:, 1:2]).clamp_min(1e-3)

        a  = torch.tanh(p[:, 2:2 + N_MAX])                  # amplitude
        df = torch.tanh(p[:, 2 + N_MAX:]) * FREQ_MAX        # detuning

        if t.ndim == 1:
            t = t.unsqueeze(0).expand(a.size(0), -1)        # (B,L)

        with torch.cuda.amp.autocast(enabled=False):
            phase = (2 * math.pi * (df.unsqueeze(-1) * t.unsqueeze(1))).fmod_(2 * math.pi).sum(1)
            env   = torch.exp(-(t / T2) ** 2)

        s_hat = A * 0.5 * (1 + torch.cos(phase)) * env      # (B,L)
        return s_hat.unsqueeze(1), a.abs()                  # (B,1,L)   (B,N_MAX)


# ──────────────────── Full Two‑Stage ────────────────────
class Model(nn.Module):
    """
    Forward returns:
        y_deno , resid , s_hat , amp , coarse
    """
    def __init__(self):
        super().__init__()
        self.freq = FreqDeno()
        self.back = UNet1D(lat=LATENT, k=KERNEL)
        self.head = AnaHead(LATENT)

    def forward(self, x, t):
        coarse      = self.freq(x)                  # (B,1,L)
        resid, zvec = self.back(coarse, ret_z=True) # (B,1,L) , (B,latent)
        s_hat, amp  = self.head(zvec, t)            # (B,1,L) , (B,N_MAX)

        return resid + s_hat, resid, s_hat, amp, coarse


# ───────────── optional quick sanity check ─────────────
if __name__ == "__masin__":
    B, L = 2, 256
    dummy_y = torch.randn(B, 1, L)
    dummy_t = torch.linspace(-50, 50 * (L - 1), L)

    net = Model()
    out, resid, s_hat, amp, coarse = net(dummy_y, dummy_t)

    print("out   :", out.shape)      # (B,1,L)
    print("resid :", resid.shape)
    print("s_hat :", s_hat.shape)
    print("amp   :", amp.shape)      # (B,N_MAX)
    print("coarse:", coarse.shape)
