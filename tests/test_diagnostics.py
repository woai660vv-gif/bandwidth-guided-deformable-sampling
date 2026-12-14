"""Synthetic sanity checks only — no experimental claims.

Run: python -m pytest tests/   (or: python tests/test_diagnostics.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bandwidth_dcn import bandwidth_map, offset_bandwidth_report, spearman


def test_flat_region_has_zero_bandwidth():
    b = bandwidth_map(np.ones((4, 16, 16)))
    assert b.shape == (8, 8)
    assert np.allclose(b, 0.0, atol=1e-6)


def test_checkerboard_has_high_bandwidth():
    yy, xx = np.mgrid[0:16, 0:16]
    checker = ((xx + yy) % 2) * 2.0 - 1.0
    b = bandwidth_map(checker[None].repeat(4, axis=0))
    assert b.min() > 0.99


def test_bandwidth_in_unit_interval():
    rng = np.random.default_rng(0)
    b = bandwidth_map(rng.normal(size=(2, 8, 32, 32)))
    assert b.shape == (2, 16, 16)
    assert b.min() >= 0.0 and b.max() <= 1.0


def test_spearman_monotone_and_independent():
    x = np.arange(100.0)
    assert spearman(x, x**2) == 1.0
    rng = np.random.default_rng(1)
    report = offset_bandwidth_report(rng.normal(size=2000), rng.uniform(size=2000), n_bootstrap=500)
    assert report["equivalent_to_zero"]


def test_spearman_detects_association():
    rng = np.random.default_rng(2)
    bw = rng.uniform(size=2000)
    offsets = 2.0 * bw + rng.normal(scale=0.05, size=2000)
    report = offset_bandwidth_report(offsets, bw, n_bootstrap=500)
    assert report["spearman_rho"] > 0.9
    assert not report["equivalent_to_zero"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
