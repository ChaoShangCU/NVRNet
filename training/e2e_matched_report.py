#!/usr/bin/env python
# ==========================================================
# Matched end-to-end MAE reports from evaluate_predictor.py preds.npz (final b50 predictor):
#   band50_strata.md         - per true count, configurations split by whether they contain a true
#                              13C in the new 50-90 kHz part of the band
#   e2e_matched_vs_padded.md - old (sorted zero-padded) vs new (optimal matching) e2e MAE, overall
#                              and per true count, and the |A| of the true spins the optimal matching
#                              leaves unmatched (missed) on count-wrong traces
#   python training/e2e_matched_report.py     (reads <results>/eval/predictor_b50_ft/eval_*)
# ==========================================================
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.cli import P
from training.matched_mae import matched_e2e

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=str(P.results / "eval" / "predictor_b50_ft"), help="folder with the eval_* outputs of evaluate_predictor.py")
ap.add_argument("--out-dir", default=str(P.figures_out))
a = ap.parse_args()
slot = np.arange(10)[None, :]
INPUTS = [("main test set, clean", "eval_test_fix"), ("main test set, denoised", "eval_test_fix_denoised"),
          ("high-n test set, clean", "eval_test_highn_b50"), ("high-n test set, denoised", "eval_test_highn_b50_denoised")]
STRATA = {"eval_test_fix": [("n=0", lambda c: c == 0), ("n=1", lambda c: c == 1), ("n=2", lambda c: c == 2),
                            ("n=3", lambda c: c == 3), ("n≥4", lambda c: c >= 4)],
          "eval_test_highn_b50": [("n=4", lambda c: c == 4), ("n≥5", lambda c: c >= 5)]}
STRATA["eval_test_fix_denoised"] = STRATA["eval_test_fix"]; STRATA["eval_test_highn_b50_denoised"] = STRATA["eval_test_highn_b50"]

band, cmp_tabs, miss_rows = [], [], []
for title, tag in INPUTS:
    z = np.load(Path(a.ckpt) / tag / "preds.npz")
    cnt, pc, cij, pred, cid = (z[k] for k in ("count", "pred_count", "cij10", "pred_cij", "config_id"))
    mt, mp = slot < cnt[:, None], slot < pc[:, None]
    e_or = np.abs(pred - cij) * mt
    e_pad = np.abs(pred * mp - cij) * (mt | mp)
    cost, denom, un, T = matched_e2e(pred, pc, cij, cnt, return_unmatched=True)
    has50 = ((cij >= 50) & (cij < 90) & mt).any(1)

    def pooled(m):
        return (f"{np.mean(pc[m] == cnt[m]) * 100:.1f}",
                f"{e_or[m].sum() / mt[m].sum():.1f}" if mt[m].any() else "–",
                f"{e_pad[m].sum() / max((mt | mp)[m].sum(), 1):.1f}",
                f"{cost[m].sum() / max(denom[m].sum(), 1):.1f}")

    # ---- old vs new e2e, overall and per n ----
    rows = [("all", np.ones(len(cnt), bool))] + [(nm, f(cnt)) for nm, f in STRATA[tag]]
    tab = [f"### {title}", "", "| true count | configs | count acc (%) | MAE e2e padded (kHz) | MAE e2e matched (kHz) |", "|---|---|---|---|---|"]
    for nm, m in rows:
        if not m.any(): continue
        acc, _, pad_, new_ = pooled(m)
        tab.append(f"| {nm} | {len(np.unique(cid[m]))} | {acc} | {pad_} | {new_} |")
    cmp_tabs += tab + [""]

    # ---- missed true spins on count-wrong traces ----
    wrong = pc != cnt
    v = T[wrong][un[wrong]]
    n_under = int(np.maximum(cnt[wrong] - pc[wrong], 0).sum())
    miss_rows.append(f"| {title} | {wrong.sum():,} | {len(v):,} | {np.mean((v >= 50) & (v < 90)) * 100:.1f} | "
                     f"{np.median(v):.0f} |")
    if len(v) != n_under:   # a negative predicted slot ties match against skipping both sides; then the DP may skip
        print(f"note {tag}: {len(v):,} unmatched true spins vs sum max(n_true - n_pred, 0) = {n_under:,} (cost-equal ties)")

    # ---- 50-90 kHz band strata ----
    band += [f"### {title}", "", "| true count | 50–90 kHz spin | configs | count acc (%) | MAE oracle (kHz) | MAE e2e (kHz) |", "|---|---|---|---|---|---|"]
    for nm, f in STRATA[tag]:
        sm = f(cnt)
        for sub, m in (("without", sm & ~has50), ("with", sm & has50)):
            if not m.any(): band.append(f"| {nm} | {sub} | 0 | – | – | – |"); continue
            acc, orc, _, new_ = pooled(m)
            band.append(f"| {nm} | {sub} | {len(np.unique(cid[m]))} | {acc} | {orc} | {new_} |")
    band.append("")

out = Path(a.out_dir)
head_b = ["## Final b50 predictor: configurations with vs without a true 13C in the 50–90 kHz part of the band",
          "", "MAE in kHz, pooled over spins; e2e = optimal one-to-one matching (matched_mae.py), an unmatched",
          "spin costs its full |A|, normalisation max(n_pred, n_true). Inputs as in final_model_summary.md.", ""]
open(out / "band50_strata.md", "w").write("\n".join(head_b + band))
head_c = ["## End-to-end MAE: old sorted zero-padded alignment vs optimal matching",
          "", "padded = first n_pred network slots in their raw order against the labels over max(n_pred, n_true)",
          "slots, the shorter list zero-padded (the definition used until 2026-10-21); matched = both lists sorted",
          "by |A|, DP optimal one-to-one matching, an unmatched spin costs its full |A|, same normalisation.",
          "On count-correct traces the two agree except for the raw slot order (matched <= padded).", ""]
miss = ["### True spins left unmatched (missed) on count-wrong traces", "",
        "A missed spin = a true 13C the optimal matching pairs with no prediction (there are max(n_true − n_pred, 0) per trace).", "",
        "| input | count-wrong traces | missed spins | in 50–90 kHz (%) | median |A| (kHz) |", "|---|---|---|---|---|"] + miss_rows
open(out / "e2e_matched_vs_padded.md", "w").write("\n".join(head_c + cmp_tabs + miss + [""]))
print("\n".join(head_c + cmp_tabs + miss))
print("\n".join(head_b + band))
print("->", out / "band50_strata.md", out / "e2e_matched_vs_padded.md")
