"""Local spectral-bandwidth estimation via a single-level Haar DWT.

The bandwidth map is defined, per spatial location, as

    B(x) = E_high(x) / (E_low(x) + E_high(x) + eps)

where E_low is the energy of the LL subband and E_high is the summed
energy of the LH, HL and HH subbands, averaged over channels.

B is a property of the local signal structure, not of object geometry
or scale. High B means the local feature energy is dominated by
high-frequency content; it does *not* by itself imply target
information (dense background texture can also be high-bandwidth).
"""
from __future__ import annotations

import numpy as np


def _haar_subbands(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-level 2D Haar DWT on the last two axes.

    x: (..., H, W) with even H, W. Returns LL, LH, HL, HH, each
    (..., H/2, W/2), orthonormal scaling.
    """
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 0::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) / 2.0
    lh = (a - b + c - d) / 2.0
    hl = (a + b - c - d) / 2.0
    hh = (a - b - c + d) / 2.0
    return ll, lh, hl, hh


def bandwidth_map(features: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute the local bandwidth map of a feature tensor.

    Args:
        features: array of shape (C, H, W) or (N, C, H, W). H and W
            must be even; pad beforehand if they are not.
        eps: numerical stabiliser for flat (zero-energy) regions,
            where B is defined as 0.

    Returns:
        Array of shape (H/2, W/2) or (N, H/2, W/2) with values in
        [0, 1]. Energies are averaged over channels before the ratio,
        so channels with larger magnitude contribute proportionally
        more; normalise channels upstream if that is not intended.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim == 3:
        x = x[None]
        squeeze = True
    elif x.ndim == 4:
        squeeze = False
    else:
        raise ValueError(f"expected (C,H,W) or (N,C,H,W), got shape {x.shape}")
    _, _, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError(f"H and W must be even, got H={h}, W={w}; pad first")

    ll, lh, hl, hh = _haar_subbands(x)
    e_low = np.mean(ll**2, axis=1)
    e_high = np.mean(lh**2 + hl**2 + hh**2, axis=1)
    b = e_high / (e_low + e_high + eps)
    return b[0] if squeeze else b
