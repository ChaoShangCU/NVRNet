#!/usr/bin/env python3
"""
NVRNet dataset v2, end to end:  13C configuration -> Ramsey signal (finite pulses, Gaussian T2*)
-> PL(%) -> experimental noise model -> sharded .npz files.

Changes with respect to the v1 pipeline (Config_gen -> simulation_N14 -> decay -> PL_conversion -> exp_noisegen):
  * site-resolved 13C hyperfine table (experiment / DFT / NV-frame point dipole), see hyperfine_table.py
  * regression labels are |A| (sign is not observable without nuclear polarization), sorted descending
  * strong spins (|A| > a_band_max, families A-F) are simulated but flagged (strong_flag), not regressed
  * time grid = the 200 experimental Ramsey points tau = 0, 50, ..., 9950 ns (no resampling, no shift)
  * 70 ns square pi/2 pulses at Rabi 3.57 MHz, carrier offset delta_c, phase-advanced artificial detuning
  * PL = L + (100 - L) * (1 - P_flip)   ->  dark at tau = 0, as in every experimental trace
  * artificial detuning, carrier offset, T2* and PL baseline drawn from continuous distributions

Output (in --out):
  meta.json                     arguments, noise model, label definitions
  configs.jsonl                 one line per configuration: split, labels, strong / weak spins, families
  {train,test}_NNNN.npz         t_ns[200], clean[Nc,200], noisy[Nn,200], noisy_clean_idx[Nn],
                                config_id, f_art, delta_c, f_eff, t2_ns, pl_L, a_n, count, cij10 (|A| kHz), strong_flag  (per clean)
Resumable: existing shards are skipped. Use --max-seconds to stop cleanly and rerun to continue.

  python simulation/generate_dataset.py --config simulation/configs/data_v2_5k.yaml    (one YAML per dataset of the paper)
--out is a dataset name under the `data` folder of config/paths.yaml (or a path).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.hyperfine_table import build_sites
from simulation.ramsey_fast import ramsey_probability

def sample_configs(rng, S, n, abundance, a_min, a_max, min_lab, max_lab, allow_first):
    allowed = np.ones(len(S["r"]), bool) if allow_first else ~S["first_shell"]
    seen, out = set(), []
    while len(out) < n:
        occ = np.flatnonzero(allowed & (rng.random(len(S["r"])) < abundance))
        absA = np.abs(S["A_kHz"][occ])
        lab = occ[(absA >= a_min) & (absA <= a_max)]
        lab = lab[np.argsort(-np.abs(S["A_kHz"][lab]))]
        if not (min_lab <= len(lab) <= max_lab): continue
        key = tuple(sorted(occ.tolist()))
        if key in seen: continue
        seen.add(key)
        out.append(dict(lab=lab, strong=occ[absA > a_max], weak=occ[absA < a_min]))
    return out

def sample_configs_continuous(rng, n, a_min, a_max, counts=(1, 2, 3, 4), weights=(47, 33, 15, 5)):
    """Off-lattice configurations: label count drawn from `weights` (the count distribution of the main test set),
    each |A| log-uniform in [a_min, a_max] kHz, sorted descending; no strong 13C and no weak bath."""
    w = np.asarray(weights, float) / np.sum(weights); out = []
    for _ in range(n):
        k = int(rng.choice(counts, p=w))
        A = np.exp(rng.uniform(np.log(a_min), np.log(a_max), k))
        out.append(dict(A_lab=np.sort(A)[::-1]))
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise-model", default="simulation/noise_model.json", help="noise_model.json from noise_model.py")
    ap.add_argument("--n-configs", type=int, default=1450)
    ap.add_argument("--n-test", type=int, default=450, help="last n-test configurations form the test split")
    ap.add_argument("--draws", type=int, default=300, help="(f_art, delta_c, T2*, L) draws per configuration")
    ap.add_argument("--noise-per-clean", type=int, default=3)
    ap.add_argument("--configs-per-shard", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--abundance", type=float, default=0.011)
    ap.add_argument("--r-max", type=float, default=8.0)
    ap.add_argument("--a-label-min", type=float, default=90.0)
    ap.add_argument("--a-band-max", type=float, default=3000.0)
    ap.add_argument("--min-labels", type=int, default=1)
    ap.add_argument("--max-labels", type=int, default=10)
    ap.add_argument("--allow-first-shell", action="store_true")
    ap.add_argument("--coupling-mode", default="lattice", choices=["lattice", "continuous"],
                    help="continuous: |A| log-uniform in [a-label-min, a-band-max] instead of the lattice table, 1-4 labelled 13C "
                         "(47:33:15:5), no strong 13C, no weak bath (off-grid test of the hyperfine predictor)")
    ap.add_argument("--f-range", type=float, nargs=2, default=[4.0, 6.0], help="artificial detuning (MHz)")
    ap.add_argument("--delta-c-range", type=float, nargs=2, default=[-1.0, 1.0], help="carrier offset (MHz)")
    ap.add_argument("--t2-range", type=float, nargs=2, default=[0.5, 10.0], help="T2* (us), uniform")
    ap.add_argument("--pl-range", type=float, nargs=2, default=[70.0, 87.0], help="PL baseline L (%%), uniform")
    ap.add_argument("--rabi", type=float, default=3.57)
    ap.add_argument("--t-pulse", type=float, default=70.0, help="ns")
    ap.add_argument("--a-n", type=float, default=2.14)
    ap.add_argument("--a-n-range", type=float, nargs=2, default=None,
                    help="draw A_N per clean trace, uniform in this range (MHz); default: fixed --a-n")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this many seconds (0 = no limit)")
    from config.cli import parse_args, dataset, repo_path
    a = parse_args(ap); a.out = dataset(a.out); a.noise_model = repo_path(a.noise_model)
    t_start = time.time(); os.makedirs(a.out, exist_ok=True)
    nm = json.load(open(a.noise_model))
    rng = np.random.default_rng(a.seed)
    S = build_sites(a.r_max)
    if a.coupling_mode == "continuous":
        cfgs = sample_configs_continuous(rng, a.n_configs, a.a_label_min, a.a_band_max)
    else:
        cfgs = sample_configs(rng, S, a.n_configs, a.abundance, a.a_label_min, a.a_band_max, a.min_labels, a.max_labels, a.allow_first_shell)
    n_train = a.n_configs - a.n_test
    tau_ns = np.arange(200) * 50.0; tau = tau_ns * 1e-3
    rec = lambda idx: [dict(family=str(S["family"][i]), source=str(S["source"][i]), A_kHz=round(float(S["A_kHz"][i]), 3),
                            xyz=[round(float(v), 4) for v in S["xyz"][i]]) for i in idx]
    if not os.path.exists(os.path.join(a.out, "configs.jsonl")):
        with open(os.path.join(a.out, "configs.jsonl"), "w") as f:
            for cid, c in enumerate(cfgs):
                if "A_lab" in c:
                    f.write(json.dumps(dict(config_id=cid, split="train" if cid < n_train else "test", strong_flag=0, strong=[], weak_bath=[],
                                            labels=[dict(family="-", source="continuous", A_kHz=round(float(v), 3)) for v in c["A_lab"]])) + "\n")
                    continue
                f.write(json.dumps(dict(config_id=cid, split="train" if cid < n_train else "test", strong_flag=int(len(c["strong"]) > 0),
                                        labels=rec(c["lab"]), strong=rec(c["strong"]), weak_bath=rec(c["weak"]))) + "\n")
        json.dump(dict(args=vars(a), noise_model={k: nm[k] for k in ("b0", "b1", "b2", "sigma_dc")}, t_ns=tau_ns.tolist(),
                       labels=dict(cij10="|A_par| in kHz of labelled spins, descending, zero-padded to 10",
                                   count="number of labelled spins", strong_flag="1 if any spin with |A| > a_band_max",
                                   f_eff="f_art + delta_c (MHz): centre frequency of the Ramsey fringes",
                                   pl_L="PL baseline L (%): PL = L + (100-L)*(1-P_flip)")),
                  open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    b0, b1, b2, sdc = nm["b0"], nm["b1"], nm["b2"], nm["sigma_dc"]
    omega, tp = (a.rabi, a.t_pulse * 1e-3) if a.rabi > 0 else (None, None)
    shards = []
    for split, lo, hi in (("train", 0, n_train), ("test", n_train, a.n_configs)):
        for k, s0 in enumerate(range(lo, hi, a.configs_per_shard)):
            shards.append((f"{split}_{k:04d}.npz", s0, min(s0 + a.configs_per_shard, hi)))
    done = 0
    for name, c0, c1 in shards:
        path = os.path.join(a.out, name)
        if os.path.exists(path): done += 1; continue
        if a.max_seconds and time.time() - t_start > a.max_seconds: break
        srng = np.random.default_rng([a.seed, c0])          # shard-local RNG: identical output on rerun
        cols = {k: [] for k in ("config_id", "f_art", "delta_c", "t2_ns", "pl_L", "a_n", "count", "strong_flag")}
        clean, cij = [], []
        for cid in range(c0, c1):
            c = cfgs[cid]
            if "A_lab" in c:                                 # continuous mode: couplings given directly (kHz)
                exact, weak, labs = c["A_lab"] * 1e-3, np.zeros(0), c["A_lab"]; n_lab, n_strong = len(labs), 0
            else:
                exact = S["A_kHz"][np.concatenate([c["strong"], c["lab"]])] * 1e-3
                weak = S["A_kHz"][c["weak"]] * 1e-3
                labs = np.abs(S["A_kHz"][c["lab"]])[:10]; n_lab, n_strong = len(c["lab"]), len(c["strong"])
            row = np.zeros(10, np.float32); row[:len(labs)] = labs
            f = srng.uniform(*a.f_range, a.draws); dc = srng.uniform(*a.delta_c_range, a.draws)
            t2 = srng.uniform(*a.t2_range, a.draws); L = srng.uniform(*a.pl_range, a.draws)
            an = srng.uniform(*a.a_n_range, a.draws) if a.a_n_range else np.full(a.draws, a.a_n)
            for j in range(a.draws):
                p = ramsey_probability(tau, f[j], exact, A_N=an[j], omega=omega, t_pulse=tp, delta_c=dc[j], A_weak=weak, t2=t2[j])
                clean.append(L[j] + (100.0 - L[j]) * (1.0 - p))
            cols["config_id"] += [cid] * a.draws; cols["f_art"] += f.tolist(); cols["delta_c"] += dc.tolist()
            cols["t2_ns"] += (t2 * 1e3).tolist(); cols["pl_L"] += L.tolist(); cols["a_n"] += an.tolist()
            cols["count"] += [n_lab] * a.draws; cols["strong_flag"] += [int(n_strong > 0)] * a.draws
            cij += [row] * a.draws
        clean = np.asarray(clean, np.float32)
        rep = np.repeat(np.arange(len(clean)), a.noise_per_clean)
        y = clean[rep].astype(np.float64)
        yc = np.clip(y, *nm["pl_range"])                      # do not extrapolate the quadratic outside the fitted PL range
        sig = np.clip(b0 + b1 * yc + b2 * yc * yc, 1e-6, None)
        noisy = (y + srng.normal(0, 1, y.shape) * sig + srng.normal(0, sdc, (len(y), 1))).astype(np.float32)
        arr = {k: np.asarray(v, np.int32 if k in ("config_id", "count", "strong_flag") else np.float32) for k, v in cols.items()}
        arr["f_eff"] = arr["f_art"] + arr["delta_c"]
        tmp = path + ".tmp.npz"
        np.savez(tmp, t_ns=tau_ns.astype(np.float32), clean=clean, noisy=noisy, noisy_clean_idx=rep.astype(np.int32),
                 cij10=np.asarray(cij, np.float32), **arr)
        os.replace(tmp, path); done += 1
        print(f"[{time.time()-t_start:6.0f}s] {name}: configs {c0}-{c1-1}, {len(clean)} clean, {len(noisy)} noisy", flush=True)
    print(f"{done}/{len(shards)} shards complete" + ("" if done == len(shards) else " -- rerun the same command to continue"))

if __name__ == "__main__":
    main()
