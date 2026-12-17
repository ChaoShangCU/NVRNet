#!/usr/bin/env python
# ==========================================================
# Optimal-matching end-to-end |A| error (reviewer 5b), replacing the sorted zero-padded alignment.
# Both lists are sorted descending; a DP over the two sorted lists pairs predicted and true spins
# one-to-one, and a spin left unmatched on either side costs its full |A|.  For sorted lists the
# optimal matching is non-crossing, so the DP (match / skip-pred / skip-true) is exact.
# On traces with the correct count the optimum pairs everything slot by slot (|p - t| <= |p| + |t|),
# i.e. it equals the old definition up to the slot order of the raw network output; matched_check()
# verifies that equality and is run by training/evaluate_predictor.py on every evaluation.
# MAE of a set of traces = cost.sum() / denom.sum()  (denom = max(n_pred, n_true), the old pooling).
# ==========================================================
import numpy as np

_SLOT = np.arange(10)[None, :]


def _sorted_desc(v, n):
    """first n slots of v sorted descending (by value; |A| labels are positive), rest 0"""
    s = -np.sort(-np.where(_SLOT < n[:, None], v.astype(np.float64), -np.inf), axis=1)
    return np.where(_SLOT < n[:, None], s, 0.0)


def matched_e2e(pred, n_pred, true, n_true, return_unmatched=False, block=200_000):
    """pred, true: (N, 10) kHz, first n_pred / n_true slots valid.  Returns (cost, denom) per trace;
    with return_unmatched=True also a boolean (N, 10) mask of unmatched true spins and the sorted
    true values the mask refers to."""
    N = len(pred)
    cost = np.empty(N); denom = np.maximum(n_pred, n_true).astype(np.int64)
    if return_unmatched:
        un = np.zeros((N, 10), bool); T_all = np.empty((N, 10))
    for s in range(0, N, block):
        e = min(s + block, N)
        P, T = _sorted_desc(pred[s:e], n_pred[s:e]), _sorted_desc(true[s:e], n_true[s:e])
        B = e - s
        D = np.zeros((B, 11, 11)); ch = np.zeros((B, 11, 11), np.int8)
        D[:, 1:, 0] = np.cumsum(np.abs(P), axis=1); ch[:, 1:, 0] = 1          # all preds unmatched
        D[:, 0, 1:] = np.cumsum(T, axis=1);         ch[:, 0, 1:] = 2          # all trues unmatched
        for i in range(1, 11):
            for j in range(1, 11):
                m = D[:, i - 1, j - 1] + np.abs(P[:, i - 1] - T[:, j - 1])
                sp = D[:, i - 1, j] + np.abs(P[:, i - 1])
                st = D[:, i, j - 1] + T[:, j - 1]
                D[:, i, j] = np.minimum(np.minimum(m, sp), st)
                ch[:, i, j] = np.where(m <= D[:, i, j], 0, np.where(sp <= D[:, i, j], 1, 2))
        r = np.arange(B)
        ip, jt = n_pred[s:e].astype(np.int64).copy(), n_true[s:e].astype(np.int64).copy()
        cost[s:e] = D[r, ip, jt]
        if return_unmatched:                                                  # vectorized backtrace
            T_all[s:e] = T
            for _ in range(20):
                act = (ip > 0) | (jt > 0)
                if not act.any(): break
                c = ch[r, ip, jt]
                un[s + r[act & (c == 2)], jt[act & (c == 2)] - 1] = True
                ip -= act & (c != 2); jt -= act & (c != 1)
    if return_unmatched: return cost, denom, un, T_all
    return cost, denom


def matched_check(pred, n_pred, true, n_true, atol=1e-6):
    """Unit test: on traces with n_pred == n_true the matched cost must equal the old definition
    (sorted descending, aligned slot by slot).  Raises on failure; returns the max |difference| (kHz)."""
    eq = np.asarray(n_pred) == np.asarray(n_true)
    if not eq.any(): return 0.0
    cost, _ = matched_e2e(pred[eq], n_pred[eq], true[eq], n_true[eq])
    P, T = _sorted_desc(pred[eq], n_pred[eq]), _sorted_desc(true[eq], n_true[eq])
    old = np.abs(P - T).sum(1)
    d = float(np.abs(cost - old).max())
    assert d < atol, f"matched e2e != sorted-aligned e2e on count-correct traces (max diff {d} kHz)"
    return d
