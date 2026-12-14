"""Bandwidth-guided deformable sampling: diagnostics first."""

from .bandwidth import bandwidth_map
from .diagnostics import bin_indices, offset_bandwidth_report, spearman

__all__ = ["bandwidth_map", "bin_indices", "offset_bandwidth_report", "spearman"]
