"""Command-line handling shared by the simulation / training / evaluation scripts.

Hyper-parameters live in YAML files (training/configs/, simulation/configs/). `parse_args(ap)` adds `--config FILE`: the keys of the file
(long option names, '-' or '_') become the defaults of the parser, and options given on the command line still win.
Dataset arguments that are plain names (e.g. `data_v2_5k`) are looked up under the `data` folder of config/paths.yaml.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from config.paths import P  # noqa: E402


def parse_args(ap: argparse.ArgumentParser, argv=None):
    ap.add_argument("--config", default=None, help="YAML file with argument values (training/configs/, simulation/configs/)")
    acts = {x.dest: x for x in ap._actions}
    req = {k for k, x in acts.items() if x.required}
    for k in req: acts[k].required = False                 # the pre-parse only looks for --config
    pre, _ = ap.parse_known_args(argv)
    for k in req: acts[k].required = True
    if pre.config:
        cfg = yaml.safe_load(open(pre.config)) or {}
        vals = {k.replace("-", "_"): v for k, v in cfg.items()}
        bad = sorted(set(vals) - set(acts))
        if bad: ap.error(f"{pre.config}: unknown keys {bad}")
        for k in vals: acts[k].required = False
        ap.set_defaults(**vals)
    return ap.parse_args(argv)


def dataset(p):
    """'data_v2_5k' -> <data>/data_v2_5k; absolute paths and paths that exist relative to the cwd are kept."""
    if not p: return p
    q = Path(p).expanduser()
    if q.is_absolute() or q.exists(): return str(q)
    return str(P.data / q)


def repo_path(p):
    """Relative output / checkpoint paths are taken relative to the repository root."""
    if not p: return p
    q = Path(p).expanduser()
    return str(q if q.is_absolute() else ROOT / q)


def resolve_weights(w, which="best"):
    """Weights given as a released name (config/paths.py WEIGHTS), a .pt file or a training checkpoint directory.
    -> (weight file, short name used for output folders, validation-split file of the run or None)"""
    from config.paths import WEIGHTS
    if w in WEIGHTS: f = P.weight(w)
    else:
        q = Path(repo_path(w))
        if q.is_dir():
            return q / f"{which}.pt", q.name, q / "val_config_ids.txt"
        f = q
    # all released networks were trained with the same validation configurations (10 % of the train configurations, seed 42)
    vf = ROOT / "training" / "val_config_ids.txt"
    return f, f.stem, (vf if vf.exists() else None)
