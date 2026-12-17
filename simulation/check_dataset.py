#!/usr/bin/env python
"""Check a downloaded / regenerated dataset against its YAML config (simulation/configs/<dataset>.yaml):
  1. the generator arguments recorded in <dataset>/meta.json equal the config (paths excepted);
  2. the 13C configurations re-sampled from the config's seed equal <dataset>/configs.jsonl (labels, strong, weak bath).

  python simulation/check_dataset.py simulation/configs/data_v2_test_highn_b50.yaml
Datasets generated at 90 kHz and relabelled later keep a_label_min = 90 in meta.json and configs.jsonl, so the check is
made at the generation band.
"""
import json, sys
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import dataset
from simulation.hyperfine_table import build_sites
from simulation.generate_dataset import sample_configs

PATH_KEYS = {"out", "noise_model"}


def check(cfg_file):
    p = yaml.safe_load(open(cfg_file)); d = Path(dataset(p["out"]))
    meta = json.load(open(d / "meta.json"))["args"]
    defaults = {"coupling_mode": "lattice", "a_n_range": None, "max_seconds": 0}   # keys absent from older meta.json files
    bad = {k: (p.get(k), meta.get(k, defaults.get(k))) for k in (set(p) | set(meta)) - PATH_KEYS - {"max_seconds"}
           if p.get(k, defaults.get(k)) != meta.get(k, defaults.get(k))}
    print(f"{d.name}: meta.json arguments {'match the config' if not bad else 'DIFFER: ' + str(bad)}")
    if p.get("coupling_mode", "lattice") != "lattice":
        print(f"{d.name}: continuous coupling mode, configuration check skipped"); return not bad
    S = build_sites(p["r_max"])
    cfgs = sample_configs(np.random.default_rng(p["seed"]), S, p["n_configs"], p["abundance"], p["a_label_min"], p["a_band_max"],
                          p["min_labels"], p["max_labels"], p["allow_first_shell"])
    rec = [json.loads(line) for line in open(d / "configs.jsonl")]
    key = lambda r: tuple(tuple(sorted(tuple(x["xyz"]) for x in r[k])) for k in ("labels", "strong", "weak_bath"))
    xyz = lambda idx: tuple(sorted(tuple(round(float(v), 4) for v in S["xyz"][i]) for i in idx))
    got = [(xyz(c["lab"]), xyz(c["strong"]), xyz(c["weak"])) for c in cfgs]
    same = sum(g == key(r) for g, r in zip(got, rec))
    print(f"{d.name}: re-sampled configurations equal to configs.jsonl: {same} / {len(rec)}")
    return not bad and same == len(rec) == len(cfgs)


if __name__ == "__main__":
    ok = all([check(f) for f in sys.argv[1:]])
    sys.exit(0 if ok else 1)
