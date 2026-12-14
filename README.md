# Bandwidth-Guided Deformable Sampling for Remote Sensing Object Detection

> Work in progress — diagnostics first. No experimental results are
> claimed yet; code and protocol are released incrementally as each
> step is completed.

## Problem

Across the DCN series, sampling offsets and aggregation weights are
learned end-to-end from the detection loss. The sampling range,
spacing/density and directional distribution therefore have no
explicit, interpretable coupling or calibration to local signal
structure — in particular local spectral bandwidth, scale and texture
heterogeneity. Implicit correlations may still be learned; the open
question is whether that implicit coupling is reliable under the
strong non-stationarity of remote sensing imagery, where large
homogeneous areas (water, farmland, runways) and dense
high-frequency structures (small vehicles, harbors, storage tanks)
coexist in a single image.

This project asks: **does the local spectral bandwidth of a feature
region predict where deformable sampling helps — and can it be used
to guide it?**

## Idea

1. Estimate a **local bandwidth map** from the feature map via
   wavelet subband energy:
   B(x) = E_high(x) / (E_low(x) + E_high(x))
2. Test, before changing any architecture, whether learned sampling
   behaviour is coupled to B at all (diagnostics below).
3. Only if the diagnostics support it, use B to modulate offset range
   and sampling density.

Bandwidth is a property of the signal at the sampling location, not
of object geometry or scale. High bandwidth does not imply target
information — dense background texture is also high-bandwidth — so
any guidance mechanism has to answer that counterexample explicitly.

## Diagnostics (falsifiable, pre-registered)

Full protocol: [`docs/diagnostic_protocol.md`](docs/diagnostic_protocol.md).

1. In a converged DCN-series detector, offset magnitudes show no
   meaningful monotone association with local bandwidth (Spearman
   rho, bootstrap CI entirely inside an equivalence bound of ±0.1).
2. The DCN-series AP gain over a matched fixed-grid baseline is
   lower in high-bandwidth regions than in low-bandwidth ones
   (size × bandwidth 2D-binned ΔAP, edges fixed in advance).

If either prediction fails, the premise needs revision — that is the
point of running them first.

## Code

```python
from bandwidth_dcn import bandwidth_map, offset_bandwidth_report

B = bandwidth_map(features)          # (C,H,W) -> (H/2,W/2), values in [0,1]
report = offset_bandwidth_report(offset_magnitudes, B)
```

- `bandwidth_dcn/bandwidth.py` — Haar-DWT bandwidth map (NumPy only)
- `bandwidth_dcn/diagnostics.py` — Prediction 1 statistics, binning helper
- `tests/` — synthetic sanity checks (`python tests/test_diagnostics.py`)

## Setup (planned)

- Task: oriented object detection
- Dataset: DOTA-v1.0
- Baseline: Oriented R-CNN with a DCN-series backbone; diagnostics
  run inference-only on converged checkpoints

## Status

- [x] Research motivation and diagnostic protocol
- [x] Bandwidth map extraction (Haar DWT) + unit tests
- [x] Prediction 1 statistics implementation
- [ ] Run Prediction 1 on a converged checkpoint
- [ ] Size × bandwidth binned ΔAP analysis
- [ ] Bandwidth-guided sampling module

## Notes

Ongoing research project by a graduate student working on remote
sensing object detection. Code is released incrementally as the
diagnostics are completed.
