# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved.

"""Candidate threshold generation and reporting for cross-layer H search.

The search loop itself lives in ``graph_analysis.combine`` because it needs the
placement / packing / planning primitives; this module only owns the pieces
that are independent of that pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from .cross_layer_metrics import tensor_nbytes

T_FLOOR = 64 * 1024


@dataclass
class CrossLayerCandidate:
    threshold: int
    applied: int = 0
    metrics: Optional[dict] = None
    reason: str = ""


@dataclass
class CrossLayerReport:
    candidates: List[CrossLayerCandidate] = field(default_factory=list)
    baseline_metrics: Optional[dict] = None
    selected_threshold: Optional[int] = None
    rolled_back: bool = False
    trials: int = 0


def build_threshold_candidates(graph, device, config) -> List[int]:
    """Return descending threshold candidates bounded by the config limit.

    Design doc section 6.2: seeds are ``sram_size``, the effective split
    threshold, and the 64 KiB floor, joined with the ALIGN16 sizes of every
    non-constant tensor that fits in SRAM.
    """
    t_hi = device.sram_size
    t0 = config.cross_layer_split_threshold or config.shared_memory_threshold
    seeds = sorted({t_hi, t0, T_FLOOR}, reverse=True)
    sizes = {
        tensor_nbytes(entry, graph)
        for entry in graph.entries.values()
        if not entry.is_constant()
        and tensor_nbytes(entry, graph) <= device.sram_size
    }
    sizes -= set(seeds)
    ordered = seeds + sorted(sizes, reverse=True)
    limit = max(1, getattr(config, "cross_layer_threshold_limit", 8))
    return ordered[:limit]


def cross_layer_score(metrics: dict) -> tuple:
    """Ordering key: minimize spill traffic, then SRAM, then split cost.

    Mirrors design doc section 6.6 ranking.
    """
    return (metrics["psram_mid"], metrics["psram_traffic"],
            metrics["share_used"], metrics["weight_repeat_bytes"],
            metrics["node_count"])


__all__ = ["CrossLayerCandidate", "CrossLayerReport",
           "build_threshold_candidates", "cross_layer_score", "T_FLOOR"]
