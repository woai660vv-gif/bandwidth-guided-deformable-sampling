# Diagnostic protocol (pre-registered before running)

## Problem framing

Across the DCN series, sampling offsets and aggregation weights are
learned end-to-end from the detection loss. The sampling range,
spacing/density and directional distribution therefore have no
explicit, interpretable coupling or calibration to local signal
structure — in particular local spectral bandwidth, scale and texture
heterogeneity. This does not claim there is *no* coupling: implicit
correlations may be learned. The question is whether that implicit
coupling is reliable under the strong non-stationarity of remote
sensing imagery, where homogeneous regions and dense high-frequency
structures coexist in one image, or whether the sampling budget is
systematically misallocated.

## Definitions

- **Local bandwidth** B(x) = E_high(x) / (E_low(x) + E_high(x)), from
  Haar wavelet subband energies of the feature map
  (`bandwidth_dcn/bandwidth.py`). B describes signal structure at a
  location, not object geometry or scale. High B does not imply
  target information: dense background texture is also high-B, and
  denser sampling there could amplify background noise. Any guidance
  mechanism must answer this counterexample, not assume it away.
- **Offset magnitude**: Euclidean norm of the learned sampling offset
  at the aligned feature location, averaged over sampling points
  (aggregation rule fixed before analysis).

## Prediction 1 — offset/bandwidth association

In a converged DCN-series detector, offset magnitudes show no
meaningful monotone association with B.

- Statistic: Spearman rho over spatially aligned (offset, B) pairs,
  inference only, converged checkpoint.
- Criterion: equivalence, not non-significance. Prediction 1 is
  supported only if the bootstrap 95% CI lies entirely inside
  (-0.1, 0.1) (`offset_bandwidth_report`).
- If rho is clearly non-zero, the premise must be revised: implicit
  coupling exists and the research question changes.

## Prediction 2 — where does deformable sampling help?

DCN-series gain over a matched fixed-grid convolution baseline
(delta AP) is lower in high-bandwidth regions than in low-bandwidth
ones, within object-size strata.

- 2D binning: object size x local bandwidth, bin edges fixed before
  computing AP; report per-bin instance counts alongside delta AP.
- Controls: same backbone capacity, schedule, pretraining and
  evaluation protocol for the DCN and fixed-grid variants; single
  scale, same slicing. Numbers from different protocols are not
  compared.
- Status: specified, not yet run. No results are claimed here.

## Status

- [x] Bandwidth map extraction (Haar DWT) + synthetic unit tests
- [x] Prediction 1 statistics (Spearman + bootstrap + equivalence)
- [ ] Run Prediction 1 on a converged checkpoint
- [ ] Prediction 2 binned delta-AP analysis
- [ ] Bandwidth-guided sampling module (only if diagnostics support it)
