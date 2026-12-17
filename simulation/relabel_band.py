#!/usr/bin/env python
# ==========================================================
# Relabel v2 shard datasets with the resolvable band lowered from 90 kHz to 50 kHz (upper edge 3 MHz unchanged).
#
#   labels (count, cij10) = 13C with 50 <= |A| <= 3000 kHz, |A| descending, zero-padded to 10
#   weak bath             = |A| < 50 kHz (envelope only)
#   strong                = |A| > 3000 kHz (unchanged; strong_flag is not touched)
#
# The occupied sites of every configuration are read from configs.jsonl (labels + strong + weak_bath records),
# matched to the lattice of hyperfine_table.build_sites by their NV-frame xyz, and the new labels are built from
# the full-precision S["A_kHz"] exactly as generate_dataset.py builds them. Before anything is written the old
# 90 kHz labels are rebuilt the same way and must reproduce the shard's count / cij10 bit for bit.
#
# Only the members count.npy and cij10.npy of each shard change; every other member (traces, denoised, meta
# columns) is copied byte for byte from the original zip. Per shard, the old count / cij10 are first saved to
# meta_90band_<shard>.npz in the same directory (rollback: --rollback). Shards are replaced atomically
# (tmp + os.replace); a shard whose backup already exists and whose count already matches is skipped, so an
# interrupted run is simply restarted.
#
#   python simulation/relabel_band.py DIR [DIR ...] --dry-run [--shards 2]   # nothing written; joint old/new count table
#   python simulation/relabel_band.py DIR [DIR ...]                           # in place, all shards
#   python simulation/relabel_band.py DIR [DIR ...] --rollback                # restore the 90 kHz labels from the backups
# DIR = dataset name under the `data` folder of config/paths.yaml, or a path. The paper relabelled data_v2_5k,
# data_v2_5k_fix and data_v2_train_highn (data_v2_test_highn_b50 was generated at 50 kHz directly).
#
# Also written on a real run: DIR/configs_b50.jsonl (configs.jsonl with labels / weak_bath re-split at 50 kHz;
# configs.jsonl itself is left untouched) and DIR/relabel_b50.json (summary, marks the directory as relabelled).
# ==========================================================
import argparse, glob, hashlib, json, os, shutil, sys, tempfile, zipfile
from math import comb
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.hyperfine_table import build_sites
from config.cli import dataset

A_MIN_NEW, A_MIN_OLD, A_MAX = 50.0, 90.0, 3000.0
LABEL_MEMBERS = ("count.npy", "cij10.npy")


def site_index(S):
    """xyz (rounded to 1e-4 A as in configs.jsonl) -> site index."""
    return {tuple(np.round(S["xyz"][i], 4)): i for i in range(len(S["xyz"]))}


def lookup(S, idx_of, rec):
    key = tuple(round(float(v), 4) for v in rec["xyz"])
    i = idx_of.get(key)
    if i is None:                                  # rounding of -0.0 / last digit: nearest site within 2e-4 A
        d = np.abs(S["xyz"] - np.asarray(rec["xyz"])).max(1); i = int(np.argmin(d))
        if d[i] > 2e-4: raise ValueError(f"site {rec['xyz']} not on the lattice")
    if abs(round(float(S["A_kHz"][i]), 3) - rec["A_kHz"]) > 1e-6:
        raise ValueError(f"A mismatch at {rec['xyz']}: table {S['A_kHz'][i]}, configs.jsonl {rec['A_kHz']}")
    return i


def band_labels(S, occ, a_min):
    """Same rule as generate_dataset.sample_configs + the shard writer."""
    absA = np.abs(S["A_kHz"][occ])
    lab = occ[(absA >= a_min) & (absA <= A_MAX)]
    lab = lab[np.argsort(-np.abs(S["A_kHz"][lab]))]
    row = np.zeros(10, np.float32); v = np.abs(S["A_kHz"][lab])[:10]; row[:len(v)] = v
    return len(lab), row, lab, occ[absA < a_min]


def load_configs(root, S):
    idx_of, out = site_index(S), {}
    for line in open(os.path.join(root, "configs.jsonl")):
        c = json.loads(line)
        if any(r.get("source") == "continuous" for r in c["labels"]):
            raise SystemExit(f"{root}: continuous-coupling dataset, nothing to relabel")
        occ = np.array([lookup(S, idx_of, r) for k in ("labels", "strong", "weak_bath") for r in c[k]], int)
        n_old, row_old, _, _ = band_labels(S, occ, A_MIN_OLD)
        n_new, row_new, lab, weak = band_labels(S, occ, A_MIN_NEW)
        out[c["config_id"]] = dict(rec=c, occ=occ, n_old=n_old, row_old=row_old, n_new=n_new, row_new=row_new, lab=lab, weak=weak)
    return out


def member_hashes(path):
    with zipfile.ZipFile(path) as z:
        return {i.filename: hashlib.sha256(z.read(i.filename)).hexdigest() for i in z.infolist()}


def npy_bytes(arr):
    import io
    b = io.BytesIO(); np.lib.format.write_array(b, np.ascontiguousarray(arr), allow_pickle=False); return b.getvalue()


def rewrite(src, dst, new):
    """Copy the zip member by member; members in `new` (name -> array) are replaced."""
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED, allowZip64=True) as zo:
        for info in zi.infolist():
            data = npy_bytes(new[info.filename]) if info.filename in new else zi.read(info.filename)
            with zo.open(info.filename, "w", force_zip64=True) as f: f.write(data)


def new_label_arrays(cfg, config_id):
    cnt = np.array([cfg[int(c)]["n_new"] for c in config_id], np.int32)
    cij = np.stack([cfg[int(c)]["row_new"] for c in config_id]).astype(np.float32)
    return cnt, cij


def check_old(cfg, z, name):
    cid = z["config_id"]
    cnt_old = np.array([cfg[int(c)]["n_old"] for c in cid], np.int32)
    cij_old = np.stack([cfg[int(c)]["row_old"] for c in cid]).astype(np.float32)
    if not (np.array_equal(cnt_old, z["count"]) and np.array_equal(cij_old, z["cij10"])):
        bad = np.flatnonzero((cnt_old != z["count"]) | (cij_old != z["cij10"]).any(1))
        raise SystemExit(f"{name}: rebuilt 90 kHz labels do not reproduce the shard ({len(bad)} rows, first config "
                         f"{cid[bad[0]]}: shard {z['count'][bad[0]]} {z['cij10'][bad[0]]}, rebuilt {cnt_old[bad[0]]} {cij_old[bad[0]]})")


def joint_table(n_old, n_new, title):
    n_old, n_new = np.asarray(n_old), np.asarray(n_new)
    ro, cn = range(n_old.max() + 1), range(n_new.max() + 1)
    print(f"\n{title}: rows = old count (90 kHz), columns = new count (50 kHz)")
    print("old\\new " + "".join(f"{j:>6d}" for j in cn) + "   total")
    for i in ro:
        r = [int(np.sum((n_old == i) & (n_new == j))) for j in cn]
        if sum(r): print(f"{i:>7d} " + "".join(f"{v:>6d}" for v in r) + f"  {sum(r):>6d}")
    d = n_new - n_old
    print(f"increment new - old: " + ", ".join(f"+{k}: {int(np.sum(d == k))}" for k in range(d.max() + 1))
          + f"   (mean +{d.mean():.3f}, max new count {n_new.max()}, configs with new count > 10: {int(np.sum(n_new > 10))})")


def marginal_vs_binomial(n_new, n_sites, p, title):
    n_new = np.asarray(n_new); N = len(n_new)
    pmf = lambda k: comb(n_sites, k) * p ** k * (1 - p) ** (n_sites - k)
    print(f"\n{title}: new count marginal vs B({n_sites}, {p})  ({N} configurations)")
    print("  n   configs   frac     B(n)   ")
    for k in range(n_new.max() + 1):
        print(f"{k:>3d}  {int(np.sum(n_new == k)):>7d}  {np.mean(n_new == k):.4f}  {pmf(k):.4f}")
    print(f"  P(n > 10) under the binomial = {1 - sum(pmf(k) for k in range(11)):.2e}")


def process(root, a, S):
    meta = json.load(open(os.path.join(root, "meta.json")))
    if meta["args"].get("coupling_mode") == "continuous": raise SystemExit(f"{root}: continuous dataset")
    shards = sorted(glob.glob(os.path.join(root, "train_*.npz"))) + sorted(glob.glob(os.path.join(root, "test_*.npz")))
    shards = [s for s in shards if not s.endswith(".tmp.npz")]
    print(f"== {root}: {len(shards)} shards, min_labels {meta['args'].get('min_labels')}")

    if a.rollback:
        for s in shards:
            bk = os.path.join(root, "meta_90band_" + os.path.basename(s))
            if not os.path.exists(bk): print(f"  {os.path.basename(s)}: no backup, skipped"); continue
            b = np.load(bk); tmp = s + ".tmp.npz"
            rewrite(s, tmp, {"count.npy": b["count"], "cij10.npy": b["cij10"]}); os.replace(tmp, s); os.remove(bk)
        for f in ("relabel_b50.json", "configs_b50.jsonl"):
            if os.path.exists(os.path.join(root, f)): os.remove(os.path.join(root, f))
        print("  rolled back"); return

    cfg = load_configs(root, S)
    ids = sorted(cfg)
    split_of = {c: cfg[c]["rec"]["split"] for c in ids}
    for sp in ("train", "test"):
        sel = [c for c in ids if split_of[c] == sp]
        if sel: joint_table([cfg[c]["n_old"] for c in sel], [cfg[c]["n_new"] for c in sel], f"{os.path.basename(root)} {sp}, all {len(sel)} configurations (configs.jsonl)")
    if a.dry_run:
        for sp in ("train", "test"):
            sel = [c for c in ids if split_of[c] == sp]
            if sel: marginal_vs_binomial([cfg[c]["n_new"] for c in sel], a.n_sites, a.abundance, f"{os.path.basename(root)} {sp}")

    if a.dry_run and a.shards:                      # dry run: alternate train / test shards
        tr, te = [x for x in shards if "/train_" in x], [x for x in shards if "/test_" in x]
        todo = [x for pair in zip(tr, te) for x in pair] + tr[len(te):] + te[len(tr):]
        todo = todo[:a.shards]
    else: todo = shards
    tmpdir = tempfile.mkdtemp(dir=a.scratch) if a.dry_run else None
    n_old_s, n_new_s, n_rows, n_changed = [], [], 0, 0
    for s in todo:
        name = os.path.basename(s); bk = os.path.join(root, "meta_90band_" + name)
        z = np.load(s); cid = z["config_id"]
        cnt, cij = new_label_arrays(cfg, cid)
        if not a.dry_run and os.path.exists(bk) and np.array_equal(z["count"], cnt) and np.array_equal(z["cij10"], cij):
            print(f"  {name}: already relabelled, skipped"); continue
        check_old(cfg, z, name)                     # also refuses a shard that is half-way between the two labelings
        n_rows += len(cnt); n_changed += int(np.sum(cnt != z["count"]))
        for c in np.unique(cid): n_old_s.append(cfg[int(c)]["n_old"]); n_new_s.append(cfg[int(c)]["n_new"])
        before = member_hashes(s)
        dst = os.path.join(tmpdir, name) if a.dry_run else s + ".tmp.npz"
        if not a.dry_run:
            np.savez(bk + ".tmp.npz", count=z["count"], cij10=z["cij10"]); os.replace(bk + ".tmp.npz", bk)
        z.close(); rewrite(s, dst, {"count.npy": cnt, "cij10.npy": cij})
        after = member_hashes(dst)
        same = [k for k in before if k not in LABEL_MEMBERS and before[k] == after[k]]
        diff = [k for k in before if k not in LABEL_MEMBERS and before[k] != after[k]]
        if diff or set(before) != set(after): raise SystemExit(f"{name}: members changed besides count/cij10: {diff}")
        y = np.load(dst)
        assert np.array_equal(y["count"], cnt) and np.array_equal(y["cij10"], cij); y.close()
        if not a.dry_run: os.replace(dst, s)
        print(f"  {name}: {len(cnt)} rows, {int(np.sum(cnt != np.load(bk if not a.dry_run else s)['count']))} with a new count, "
              f"{len(same)} other members byte-identical ({', '.join(sorted(m[:-4] for m in same))})")
    if tmpdir: shutil.rmtree(tmpdir)
    if todo and n_old_s:
        joint_table(n_old_s, n_new_s, f"{os.path.basename(root)}, the {len(todo)} processed shard(s), {len(n_old_s)} configurations")
        print(f"rows with a changed count: {n_changed} / {n_rows}")
    if a.dry_run: print("dry run: nothing written"); return

    with open(os.path.join(root, "configs_b50.jsonl.tmp"), "w") as f:
        rec = lambda idx: [dict(family=str(S["family"][i]), source=str(S["source"][i]), A_kHz=round(float(S["A_kHz"][i]), 3),
                                xyz=[round(float(v), 4) for v in S["xyz"][i]]) for i in idx]
        for c in ids:
            r = dict(cfg[c]["rec"]); r["labels"] = rec(cfg[c]["lab"]); r["weak_bath"] = rec(cfg[c]["weak"]); f.write(json.dumps(r) + "\n")
    os.replace(os.path.join(root, "configs_b50.jsonl.tmp"), os.path.join(root, "configs_b50.jsonl"))
    json.dump(dict(a_label_min_kHz=A_MIN_NEW, a_label_min_old_kHz=A_MIN_OLD, a_band_max_kHz=A_MAX, shards=len(shards),
                   backups="meta_90band_<shard>.npz (count, cij10 of the 90 kHz labelling)",
                   count_hist={int(k): int(v) for k, v in zip(*np.unique([cfg[c]["n_new"] for c in ids], return_counts=True))}),
              open(os.path.join(root, "relabel_b50.json"), "w"), indent=1)
    print(f"done: {root} relabelled (backups meta_90band_*.npz, configs_b50.jsonl, relabel_b50.json)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--dry-run", action="store_true", help="write nothing; rewrite --shards shards into a temp dir and compare members")
    ap.add_argument("--shards", type=int, default=2, help="dry run: number of shards to test (0 = all)")
    ap.add_argument("--rollback", action="store_true", help="restore count / cij10 from meta_90band_*.npz")
    ap.add_argument("--scratch", default=None, help="dry run: temp directory (default: system temp)")
    ap.add_argument("--n-sites", type=int, default=205, help="binomial comparison: sites in the 50 kHz - 3 MHz band")
    ap.add_argument("--abundance", type=float, default=0.011)
    a = ap.parse_args(); a.dirs = [dataset(d) for d in a.dirs]
    S = build_sites(8.0)
    a_abs = np.abs(S["A_kHz"][~S["first_shell"]])
    print(f"lattice: {len(a_abs)} sites, {np.sum((a_abs >= A_MIN_OLD) & (a_abs <= A_MAX))} in [90, 3000] kHz, "
          f"{np.sum((a_abs >= A_MIN_NEW) & (a_abs <= A_MAX))} in [50, 3000] kHz")
    for d in a.dirs:
        r = json.load(open(os.path.join(d, "meta.json")))["args"].get("r_max", 8.0)
        if r != 8.0: raise SystemExit(f"{d}: r_max {r} != 8")
        process(d, a, S)


if __name__ == "__main__":
    main()
