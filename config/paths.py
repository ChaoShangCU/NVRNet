"""Path configuration shared by all scripts (config/paths.yaml, override with $NVRNET_PATHS)."""
from __future__ import annotations
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

# file names of the released weights (GitHub Release assets) under <weights>/
WEIGHTS = {
    "core": "denoiser_core_randK.pt",          # random-K denoiser core (sim-pretrained)
    "adapters": "adapters_heldout.pt",         # uncertainty adapters fine-tuned on the 7 training experiments (Fig. 5, 14)
    "aux_t2": "aux_t2_ft.pt",                  # auxiliary encoders, fine-tuned on clean + denoised traces (pipeline)
    "aux_pl": "aux_pl_ft.pt",
    "aux_f": "aux_f_ft.pt",
    "aux_t2_clean": "aux_t2.pt",               # auxiliary encoders before fine-tuning (Fig. 9)
    "aux_pl_clean": "aux_pl.pt",
    "aux_f_clean": "aux_f.pt",
    "predictor": "predictor_b50_ft.pt",        # hyperfine predictor, 50 kHz - 3 MHz band, fine-tuned
}


class _Paths:
    def __init__(self, cfg_file: Path):
        self.cfg_file = cfg_file
        cfg = yaml.safe_load(open(cfg_file)) or {}
        def p(key, default):
            v = cfg.get(key, default)
            if not v: return None
            v = Path(os.path.expanduser(str(v)))
            return v if v.is_absolute() else ROOT / v
        self.data = p("data", "data")
        self.experiment_raw = p("experiment_raw", "data/experiment/raw")
        self.experiment_refs = p("experiment_refs", "data/experiment/refs")
        self.weights = p("weights", "weights")
        self.results = p("results", "results")
        self.figures_out = p("figures_out", "figures/out")
        self.fonts = p("fonts", "")

    def weight(self, name: str) -> Path:
        return self.weights / WEIGHTS[name]

    def dataset(self, name: str) -> Path:
        return self.data / name


P = _Paths(Path(os.environ.get("NVRNET_PATHS", ROOT / "config" / "paths.yaml")))
