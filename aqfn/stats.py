"""Paired statistics: exact McNemar, paired bootstrap CIs, Holm correction."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired per-image correctness (bool arrays).

    Returns dict with b (A right, B wrong), c (A wrong, B right), p-value and the
    discordant-pair odds ratio b/c (with 0.5 continuity correction when a cell is 0).
    """
    a = np.asarray(correct_a, bool)
    b_ = np.asarray(correct_b, bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5, alternative="two-sided").pvalue
    orr = (b + 0.5) / (c + 0.5) if (b == 0 or c == 0) else b / c
    return {"b_a_only": b, "c_b_only": c, "p": float(p), "odds_ratio": float(orr)}


def holm(pvals):
    """Holm step-down adjusted p-values, same order as input."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_bootstrap_diff(correct_a, correct_b, n_boot=10000, seed=0, ci=0.95):
    """Bootstrap CI of accuracy(A) - accuracy(B) over images.

    correct_* may be (N,) or (S, N) for S seeds; seeds are averaged inside each
    resample (images are the resampling unit).
    """
    a = np.atleast_2d(np.asarray(correct_a, float))
    b = np.atleast_2d(np.asarray(correct_b, float))
    da = a.mean(0) - b.mean(0)  # per-image difference averaged over seeds
    rng = np.random.default_rng(seed)
    n = da.shape[0]
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = da[rng.integers(0, n, n)].mean()
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"diff": float(da.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def bootstrap_metric_ci(fn, probs, y, n_boot=2000, seed=0, ci=0.95):
    probs, y = np.asarray(probs), np.asarray(y)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        vals.append(fn(probs[idx], y[idx]))
    lo, hi = np.quantile(vals, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(fn(probs, y)), float(lo), float(hi)


def soft_vote(prob_list):
    """Average class probabilities over seeds -> (N, C)."""
    return np.mean(np.stack(prob_list), 0)
