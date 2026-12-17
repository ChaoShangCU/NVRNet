"""NVRNet end-to-end inference on Ramsey PL traces (200 points, tau = 0, 50, ..., 9950 ns, PL in %).

    denoiser core  ->  auxiliary encoders (T2*, PL level, detuning)  ->  hyperfine predictor (13C count, |A_par|, strong flag)

This is the chain of inference/run_experiments.py (the paper's experimental pipeline), packaged for one or a few traces.

Normalisation of the denoiser input: the core was trained on traces min-max normalised by the CLEAN trace. In the paper
(run_experiments.py, Fig. 5, 8, 10, 15) the min / max of the fitted reference curve of the NV are used. For a new trace
without a reference, `norm="self"` uses the min / max of the input smoothed with a 5-point moving average instead; this
variant was not used for the paper results.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

from config.paths import P
from inference.experiment_io import T_GRID
from models.loading import load_core, load_aux, load_predictor, load_core_with_adapters
from simulation.ramsey_fast import ramsey_probability

FREQ = np.fft.rfftfreq(200, 0.05)                                  # MHz


def self_minmax(y, w=5):
    """min / max of the moving average (window w, edges by shrinking windows) of each trace -> lo, hi [N,1]"""
    k = np.ones(w) / w; out = []
    for r in np.atleast_2d(y):
        s = np.convolve(r, k, mode="same") / np.convolve(np.ones_like(r), k, mode="same"); out.append((s.min(), s.max()))
    o = np.asarray(out, np.float32); return o[:, :1], o[:, 1:]


@dataclass
class Settings:
    f_art: float = 5.0          # artificial detuning of the measurement (MHz)
    a_n: float = 2.17           # 14N splitting used for the forward reconstruction (MHz)
    rabi: float = 3.57          # Rabi frequency (MHz)
    t_pulse: float = 70.0       # pi/2 pulse length (ns)


class NVRNet:
    def __init__(self, device=None, weights=None, adapters=False):
        """weights: optional dict overriding the files of config/paths.py WEIGHTS (keys core, aux_t2, aux_pl, aux_f, predictor, adapters)"""
        self.dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        w = {k: P.weight(k) for k in ("core", "aux_t2", "aux_pl", "aux_f", "predictor", "adapters")}; w.update(weights or {})
        self.core = load_core(w["core"], self.dev)
        self.wrap = load_core_with_adapters(self.core, w["adapters"], self.dev) if adapters else None
        self.aux = {t: load_aux(t, w[f"aux_{t}"], self.dev) for t in ("t2", "pl", "f")}
        self.pred = load_predictor(w["predictor"], self.dev)
        self.t = torch.from_numpy(T_GRID.astype(np.float32)).to(self.dev)

    @torch.no_grad()
    def denoise(self, noisy, lo, hi, u=None, ref_pl=None):
        """noisy [N,200] PL %, lo / hi [N,1] normalisation bounds -> denoised [N,200] PL %.
        With adapters (u = per-point uncertainty [N,200] in PL %, ref_pl = -50 ns reference PL [N], 100 for normalised data)
        the core + adapter output is returned instead of the core output."""
        x = torch.as_tensor(noisy, dtype=torch.float32, device=self.dev); lo = torch.as_tensor(lo, dtype=torch.float32, device=self.dev)
        sp = torch.as_tensor(hi, dtype=torch.float32, device=self.dev) - lo; xn = ((x - lo) / sp).unsqueeze(1); t = self.t.expand(len(x), -1)
        if self.wrap is not None and u is not None:
            ref = torch.as_tensor(ref_pl, dtype=torch.float32, device=self.dev)
            y = self.wrap(xn, torch.as_tensor(u, dtype=torch.float32, device=self.dev).unsqueeze(1), (ref - lo[:, 0]) / sp[:, 0], t)
        else:
            y = self.core(xn, t); y = y[0] if isinstance(y, (tuple, list)) else y
        return (y[:, 0] * sp + lo).cpu().numpy()

    @torch.no_grad()
    def predict(self, y):
        """y [N,200] PL % (denoised) -> dict: t2_ns, pl, f_MHz, count, count_prob [N,11], A_kHz (list of arrays), p_strong"""
        x = torch.as_tensor(y, dtype=torch.float32, device=self.dev)
        t2 = self.aux["t2"](x, self.t).float().view(-1); pl = self.aux["pl"](x, self.t).float().view(-1); f = self.aux["f"](x, self.t).float().view(-1)
        with torch.autocast(self.dev.type, enabled=self.dev.type == "cuda"):
            o = self.pred(x.unsqueeze(1), pl_gt=pl, t2_ns_gt=t2)
        cnt = o["count_logits"].float().argmax(1).cpu().numpy(); cij = o["cij_pred"].float().cpu().numpy()
        return dict(t2_ns=t2.cpu().numpy(), pl=pl.cpu().numpy(), f_MHz=f.cpu().numpy(), count=cnt,
                    count_prob=torch.softmax(o["count_logits"].float(), 1).cpu().numpy(),
                    A_kHz=[cij[i, :cnt[i]] for i in range(len(cnt))], p_strong=torch.sigmoid(o["strong_logit"].float()).cpu().numpy())

    @staticmethod
    def reconstruct(pl, f_center, A_kHz, t2_ns, s: Settings = Settings()):
        """forward model PL(tau) from predicted parameters (as in run_experiments.py)"""
        p = ramsey_probability(T_GRID / 1000, s.f_art, np.asarray(A_kHz, float) / 1000, A_N=s.a_n, omega=s.rabi,
                               t_pulse=s.t_pulse / 1000, delta_c=f_center - s.f_art, t2=t2_ns / 1000)
        return pl + (100 - pl) * (1 - p)
