"""Falsifiable diagnostics for the DCN-series sampling hypothesis.

Prediction 1: in a converged DCN-series detector, learned offset
magnitudes show no meaningful monotone association with local
bandwidth. Tested with Spearman correlation, a bootstrap confidence
interval, and an equivalence bound (|rho| < bound counts as
"no meaningful association" only if the whole CI lies inside it).

Prediction 2 (size x bandwidth binned AP gain) needs detector outputs
and is specified in docs/diagnostic_protocol.md; only the binning
helper lives here, so no AP numbers are produced by this module.
"""
from __future__ import annotations

import numpy as np


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks, ties handled (scipy-free)."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    # average tied ranks
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape or x.size < 3:
        raise ValueError("x and y must have the same shape and >= 3 elements")
    rx, ry = _rankdata(x), _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def offset_bandwidth_report(
    offset_magnitudes: np.ndarray,
    bandwidth: np.ndarray,
    equivalence_bound: float = 0.1,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict:
    """Spearman association between offset magnitude and bandwidth.

    Both inputs are flattened elementwise; they must already be
    spatially aligned (same locations, same order) by the caller.
    Returns rho, a percentile bootstrap 95% CI, and whether the CI
    lies entirely inside (-bound, bound) — the pre-registered
    criterion for Prediction 1, which is stricter than "p > 0.05".
    """
    x = np.asarray(offset_magnitudes, dtype=np.float64).ravel()
    y = np.asarray(bandwidth, dtype=np.float64).ravel()
    rho = spearman(x, y)
    rng = np.random.default_rng(seed)
    n = x.size
    boot = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boot[i] = spearman(x[idx], y[idx])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {
        "n": int(n),
        "spearman_rho": rho,
        "ci95": (float(lo), float(hi)),
        "equivalence_bound": equivalence_bound,
        "equivalent_to_zero": bool(lo > -equivalence_bound and hi < equivalence_bound),
    }


def bin_indices(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Assign values to bins defined by edges; -1 for out-of-range.

    Used for the size x bandwidth 2D binning of Prediction 2. Edges
    must be fixed before looking at AP results (see protocol doc).
    """
    values = np.asarray(values, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    idx = np.digitize(values, edges) - 1
    idx[(values < edges[0]) | (values >= edges[-1])] = -1
    return idx
