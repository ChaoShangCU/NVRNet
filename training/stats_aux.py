#!/usr/bin/env python
# ==========================================================
# Test-set statistics of the auxiliary encoders (the numbers removed from AuxRes_v2), same preds.npz as figures/fig09_aux_sim.py:
#   per encoder: RMSE, median and 16-84 % interval of (prediction - truth);
#   T2*: also the relative error (T2_pred - T2_true) / T2_true (median, 16-84 %, fraction |err| < 20 %);
#   detuning: also the RMSE on the configurations without a strong 13C (strong_flag = 0 in configs.jsonl).
#   python training/stats_aux.py      (after training/evaluate_aux.py --variant clean)
# ==========================================================
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import dataset, P
ap = argparse.ArgumentParser()
ap.add_argument("--eval-root", default=str(P.results / "eval"))
ap.add_argument("--data", default="data_v2_5k")
ap.add_argument("--out-dir", default=str(P.figures_out))
a = ap.parse_args(); a.data = dataset(a.data)

strong = {}
with open(Path(a.data) / "configs.jsonl") as fh:
    for ln in fh: c = json.loads(ln); strong[c["config_id"]] = c["strong_flag"]

ENC = [("pl", "PL baseline", "%", 1.0, r"PL baseline (\%)"),
       ("f", "detuning", "MHz", 1.0, "Detuning (MHz)"),
       ("t2", "T2*", "us", 1e-3, r"$T_2^*$ ($\mu$s)")]
rows = []
for task, name, unit, sc, tex in ENC:
    z = np.load(Path(a.eval_root) / f"aux_{task}" / "eval_test" / "preds.npz")
    y, p = z["true"].astype(np.float64) * sc, z["pred"].astype(np.float64) * sc; e = p - y
    r = dict(encoder=name, unit=unit, n=len(e), rmse=np.sqrt((e ** 2).mean()), median_err=np.median(e),
             p16_err=np.percentile(e, 16), p84_err=np.percentile(e, 84))
    if task == "t2":
        q = e / y
        r.update(rel_median_pct=100 * np.median(q), rel_p16_pct=100 * np.percentile(q, 16),
                 rel_p84_pct=100 * np.percentile(q, 84), frac_rel_lt20_pct=100 * np.mean(np.abs(q) < 0.2))
    if task == "f":
        m = np.array([strong[int(c)] == 0 for c in z["config_id"]])
        r.update(n_no_strong=int(m.sum()), rmse_no_strong=np.sqrt((e[m] ** 2).mean()))
    r["_tex"] = tex; rows.append(r)

out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
cols = ["encoder", "unit", "n", "rmse", "median_err", "p16_err", "p84_err", "rmse_no_strong", "n_no_strong",
        "rel_median_pct", "rel_p16_pct", "rel_p84_pct", "frac_rel_lt20_pct"]
with open(out / "aux_encoder_stats.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for r in rows: w.writerow([r.get(k, "") if isinstance(r.get(k, ""), (str, int)) else f"{r[k]:.6g}" for k in cols])

f3 = lambda v: f"{v:#.3g}"; sg = lambda v, d: f"${v:+.{d}f}$"; na = "--"
D = {"%": 2, "MHz": 4, "us": 3}                 # decimals of the signed entries
L = [r"\begin{tabular}{lccccccc}", r"\toprule",
     r"Encoder & RMSE & Median error & 16--84\,\% error & RMSE w/o strong $^{13}$C & Median rel.\ error & 16--84\,\% rel.\ error & $|\mathrm{rel.\ err}| < 20\,\%$ \\",
     r"\midrule"]
for r in rows:
    d = D[r["unit"]]
    L.append(" & ".join([r["_tex"], f3(r["rmse"]), sg(r["median_err"], d), f"[{sg(r['p16_err'], d)}, {sg(r['p84_err'], d)}]",
                         f3(r["rmse_no_strong"]) if "rmse_no_strong" in r else na,
                         rf"{sg(r['rel_median_pct'], 1)}\,\%" if "rel_median_pct" in r else na,
                         rf"[{sg(r['rel_p16_pct'], 1)}, {sg(r['rel_p84_pct'], 1)}]\,\%" if "rel_p16_pct" in r else na,
                         rf"{r['frac_rel_lt20_pct']:.1f}\,\%" if "frac_rel_lt20_pct" in r else na]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", ""]
(out / "aux_encoder_stats.tex").write_text("\n".join(L))
for r in rows: print({k: v for k, v in r.items() if k != "_tex"})
print("->", out / "aux_encoder_stats.csv", out / "aux_encoder_stats.tex")
