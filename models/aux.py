"""The three auxiliary encoders (T2*, PL level, detuning) with the input conventions used in training and inference.

build(task) -> (model, forward(x [B,200] PL %, t [200] ns) -> [B], output layer)
  t2 : ParaEstT2TransNetV2, output T2* in ns
  pl : ParaEstPLNet, input scaled as (PL - 90) / 5 (fixed scaling; BatchNorm statistics lagged behind raw PL %), output PL level L (%)
  f  : FreqEstimator (FFT inside), output effective detuning f_eff (MHz)
"""
from __future__ import annotations

TASKS = ("t2", "pl", "f")
LABEL = {"t2": "t2_ns", "pl": "pl_L", "f": "f_eff"}


def build(task: str):
    if task == "t2":
        from models.aux_t2 import ParaEstT2TransNetV2
        m = ParaEstT2TransNetV2(use_time_channel=True, conv_channels=(64, 128, 256), strides=(2, 2, 2), d_model=256, nhead=8,
                                dropout=0.1, mlp_hidden=256)
        return m, lambda x, t: m(x, t.expand(len(x), -1))["t2_ns"], m.head
    if task == "pl":
        from models.aux_pl import ParaEstPLNet
        m = ParaEstPLNet(use_time_channel=True)
        return m, lambda x, t: m((x - 90.0) / 5.0, t.expand(len(x), -1))["pl"], m.head_pl
    if task == "f":
        from models.aux_f import build_model
        m = build_model()
        return m, lambda x, t: m(x), m.head[-1]
    raise ValueError(f"unknown auxiliary task {task!r}; expected one of {TASKS}")
