# Bandwidth-Guided Deformable Sampling for Remote Sensing Object Detection

> Work in progress — research code and experiment notes. Results will be added as experiments are completed.

## Overview

Deformable convolution networks (DCN) learn sampling offsets purely from the detection loss. The offsets are therefore shaped by where the loss wants to look, with no explicit coupling to the local signal structure at each sampling location.

This project investigates a simple question: **does the local spectral bandwidth of a feature region predict where deformable sampling helps — and can it be used to guide it?**

Remote sensing imagery is a natural testbed: it mixes large homogeneous areas (water, farmland, runways) with extremely high-frequency structures (dense small vehicles, harbors, storage tanks) inside a single image.

## Idea

1. Estimate a **local bandwidth map** from the feature map, e.g. via wavelet subband energy:
   B(x) = E_high(x) / (E_low(x) + E_high(x))
2. Use the bandwidth map to modulate deformable sampling — offset magnitude range and sampling density — so that high-bandwidth regions are sampled more densely and low-bandwidth regions more sparsely.

Bandwidth is a property of the signal at the sampling location, not of object geometry or scale — this is what distinguishes the idea from scale-aware deformable sampling.

## Diagnostic plan (before any method changes)

Two falsifiable predictions, both measurable with inference only on a converged DCN detector:

1. In a converged model, offset magnitudes are **uncorrelated** with local bandwidth (Spearman correlation, with an equivalence bound and bootstrap confidence intervals).
2. DCN's AP gain over a matched fixed-grid convolution baseline is **lower in high-bandwidth regions** than in low-bandwidth ones (size × bandwidth 2D-binned ΔAP analysis).

If either prediction fails, the premise of the method needs to be revised — the diagnostics come first.

## Setup

- Task: oriented object detection
- Dataset: DOTA-v1.0
- Baseline detector: Oriented R-CNN with a DCN backbone (diagnostics run inference-only on converged checkpoints)

## Status

- [x] Research motivation and diagnostic protocol
- [ ] Bandwidth map extraction (DWT-based)
- [ ] Offset–bandwidth correlation analysis
- [ ] Size × bandwidth binned ΔAP analysis
- [ ] Bandwidth-guided sampling module

## Notes

This repository documents an ongoing research project by a graduate student working on remote sensing object detection. Code will be released incrementally as the diagnostics are completed.
