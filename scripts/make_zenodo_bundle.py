#!/usr/bin/env python
"""Maintainer script: pack the Zenodo upload (one tar per item + SHA256SUMS) from the original working folders.

  python scripts/make_zenodo_bundle.py --out zenodo_upload --raw RAW --refs REFS --rabi RABI.dat --pl-converted PLC \
      --results-src RESULTS --table-i TABLE_I.csv --eval-src CKPTS --data-root DATA [--sets experiment results data_v2_5k ...]

Layout inside the tars (what scripts/download_data.sh unpacks):
  nvrnet_experiment.tar   experiment/raw/<experiment>/{<f>GHz_NNN Ramsey*.dat, *Integ01*.dat}
                          experiment/refs/{train,test}/<experiment>/ramsey_pl_fit_curve_constrained*.txt
                          experiment/rabi/<Rabi scan>.dat, experiment/PL_converted/<experiment>/ (input of simulation/noise_model.py)
  nvrnet_results.tar      results/{exp_pipeline_b50/, refit3.json, ref_t2_refit.json, ref_t2_refit_fixedf.json, table_I_full.csv,
                          eval/predictor_b50_ft/eval_{test_fix,test_highn_b50}/, eval/aux_{t2,pl,f}/eval_test/}
  nvrnet_<dataset>.tar    <dataset>/{meta.json, configs*.jsonl, relabel_b50.json, train_*.npz, test_*.npz} (no meta_90band_* backups)
Machine-specific absolute paths inside JSON files are reduced to their last path component.
"""
import argparse, glob, hashlib, io, json, os, re, tarfile
from pathlib import Path

EXPERIMENTS = ["2.23303GHz_Ramsey12_38", "2.23453GHz_Ramsey17_23", "2.23462GHz_Ramsey11_40", "2.23468GHz_Ramsey17_09",
               "2.23500GHz_Ramsey12_54", "2.23500GHz_Ramsey17_09", "2.23505GHz_Ramsey23_49", "2.23506GHz_Ramsey01_59",
               "2.37701GHz_Ramsey23_44", "2.37713GHz_Ramsey15_44"]
DATASETS = ["data_v2_5k", "data_v2_5k_fix", "data_v2_train_highn", "data_v2_test_highn_b50"]
ABS = re.compile(r'(?:/home/[^"\s]+|/mnt/[a-z]/[^"\s]+|[A-Z]:\\\\[^"\s]+|/media/[^"\s]+|/tmp/[^"\s]+)')


def scrub(obj):
    if isinstance(obj, dict): return {k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, list): return [scrub(v) for v in obj]
    if isinstance(obj, str) and ABS.fullmatch(obj): return os.path.basename(os.path.normpath(obj.replace("\\\\", "/").replace("\\", "/")))
    return obj


def add(tf, src, arc):
    src = Path(src)
    if src.suffix == ".json":
        b = json.dumps(scrub(json.load(open(src))), indent=1).encode()
        ti = tarfile.TarInfo(arc); ti.size = len(b); ti.mtime = int(src.stat().st_mtime); tf.addfile(ti, io.BytesIO(b))
    else:
        tf.add(src, arcname=arc, recursive=False)


def build(out, name, items):
    f = out / f"nvrnet_{name}.tar"
    with tarfile.open(f, "w") as tf:
        for src, arc in items: add(tf, src, arc)
    print(f"{f.name}: {len(items)} files, {f.stat().st_size / 2**20:.1f} MiB", flush=True); return f


def main():
    ap = argparse.ArgumentParser()
    for k in ("out", "raw", "refs", "rabi", "pl_converted", "results_src", "table_i", "eval_src", "data_root"): ap.add_argument("--" + k.replace("_", "-"))
    ap.add_argument("--sets", nargs="+", default=["experiment", "results"] + DATASETS)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); made = []
    if "experiment" in a.sets:
        it = []
        for e in EXPERIMENTS:
            for p in sorted(glob.glob(os.path.join(a.raw, e, "*GHz_[0-9]* Ramsey*.dat")) + glob.glob(os.path.join(a.raw, e, "*Integ01 Ramsey*.dat"))):
                it.append((p, f"experiment/raw/{e}/{os.path.basename(p)}"))
            for p in glob.glob(os.path.join(a.refs, "*", e, "ramsey_pl_fit_curve_constrained*.txt")):
                it.append((p, f"experiment/refs/{Path(p).parent.parent.name}/{e}/{os.path.basename(p)}"))
            for p in sorted(glob.glob(os.path.join(a.pl_converted, e, "*"))):
                if os.path.isfile(p): it.append((p, f"experiment/PL_converted/{e}/{os.path.basename(p)}"))
        it.append((a.rabi, f"experiment/rabi/{os.path.basename(a.rabi)}"))
        made.append(build(out, "experiment", it))
    if "results" in a.sets:
        R, E = Path(a.results_src), Path(a.eval_src); it = []
        for p in sorted((R / "exp_pipeline_b50").iterdir()): it.append((p, f"results/exp_pipeline_b50/{p.name}"))
        for n in ("refit3.json", "ref_t2_refit.json", "ref_t2_refit_fixedf.json"): it.append((R / n, f"results/{n}"))
        it.append((a.table_i, "results/table_I_full.csv"))
        for tag in ("eval_test_fix", "eval_test_highn_b50"):
            for p in sorted((E / "ckpt_v2_b50_ft" / tag).iterdir()): it.append((p, f"results/eval/predictor_b50_ft/{tag}/{p.name}"))
        for t in ("t2", "pl", "f"):
            for p in sorted((E / f"ckpt_v2_{t}" / "eval_test").iterdir()): it.append((p, f"results/eval/aux_{t}/eval_test/{p.name}"))
        made.append(build(out, "results", it))
    for d in DATASETS:
        if d not in a.sets: continue
        root = Path(a.data_root) / d
        it = [(p, f"{d}/{p.name}") for p in sorted(root.iterdir()) if p.is_file() and not p.name.startswith("meta_90band_")
              and (p.suffix in (".json", ".jsonl", ".npz"))]
        made.append(build(out, d, it))
    with open(out / "SHA256SUMS", "a") as fh:
        for f in made:
            h = hashlib.sha256()
            with open(f, "rb") as g:
                for b in iter(lambda: g.read(1 << 24), b""): h.update(b)
            fh.write(f"{h.hexdigest()}  {f.name}\n")


if __name__ == "__main__":
    main()
