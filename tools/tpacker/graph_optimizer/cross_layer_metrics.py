# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved.

"""Benefit model and runtime-memory metrics for cross-layer H splitting.

These helpers stay free of the ``combine`` pipeline so both the direct
``_apply_cross_layer_split`` path and the candidate search can rank and gate a
planned ``HeightRegion`` without importing graph analysis internals.
"""

import math
from typing import Dict

from ..xsympy import is_sympy
from ..graph import Graph, GraphEntry
from ..enum_defines import MemType, ALIGN16
from ..graph_analysis.memory import DMA_BUFFER_PREFIX, WORKSPACE_NAME


def tensor_nbytes(entry: GraphEntry, graph: Graph) -> int:
    """Return the same aligned byte size used by the memory planner."""
    size = entry.tensor.size * float(entry.tensor.bits)
    if is_sympy(size):
        size = size.subs({symbol: graph.dynamic_args_max[symbol.name]
                          for symbol in size.free_symbols
                          if symbol.name in graph.dynamic_args_max})
        if size.free_symbols:
            raise ValueError(f"Unresolved tensor size: {entry.name}: {size}")
    return ALIGN16(math.ceil(float(size)))


def runtime_memory_usage(plan) -> Dict[MemType, int]:
    """Peak bytes reserved per runtime memory type by a MemoryPlaner."""
    return {
        MemType.SHARE_MEM: sum(plan.mem_sizes.get(MemType.SHARE_MEM.value, [])),
        MemType.PSRAM: sum(plan.mem_sizes.get(MemType.PSRAM.value, [])),
    }


def compute_metrics(graph: Graph, plan, device, weight_repeat_bytes: int = 0) -> dict:
    """Score a candidate graph + plan for cross-layer ranking.

    ``psram_mid`` counts PSRAM traffic of intermediate tensors only (the
    resource the split is trying to avoid); ``psram_io`` counts public I/O.
    ``weight_repeat_bytes`` is supplied by the caller because it is a property
    of the rewrite decision, not recoverable from the final graph.
    """
    usage = runtime_memory_usage(plan)
    psram_mid = 0
    psram_io = 0
    for entry in graph.entries.values():
        if entry.is_constant():
            continue
        size = tensor_nbytes(entry, graph)
        if entry.tensor.mem_type != MemType.PSRAM:
            continue
        if entry.is_graph_input() or entry.is_graph_output():
            psram_io += size
            continue
        count = int(entry.src_node is not None) + len(entry.dst_nodes)
        psram_mid += count * size

    largest = "none"
    tensor_contexts = [
        context for context in getattr(plan, "entry_ctx_list", [])
        if not context.entry.name.startswith(DMA_BUFFER_PREFIX)
        and not context.entry.name.startswith(WORKSPACE_NAME)
    ]
    if tensor_contexts:
        lc = max(tensor_contexts, key=lambda context: context.nbytes)
        largest = (f"name:{lc.entry.name},size:{lc.nbytes},"
                   f"mem:{lc.entry.tensor.mem_type.name},"
                   f"life:{lc.life_begin}-{lc.life_end}")

    return {
        "share_used": usage[MemType.SHARE_MEM],
        "share_capacity": device.sram_size,
        "share_remaining": device.sram_size - usage[MemType.SHARE_MEM],
        "psram_mid": psram_mid,
        "psram_io": psram_io,
        "psram_traffic": psram_mid + psram_io,
        "weight_repeat_bytes": int(weight_repeat_bytes),
        "node_count": len(graph.nodes),
        "largest_tensor": largest,
    }


def region_weight_bytes(region) -> int:
    """Aligned byte size of every constant input of a planned region.

    Each tile re-fetches these parameters, so the extra DMA traffic introduced
    by splitting into ``split_num`` tiles is ``(split_num - 1) * weight``.
    """
    total = 0
    for node in region.nodes:
        if node.op_type != "Conv2dInt":
            continue
        for const in node.inputs[1:]:
            if const.is_constant() and const.tensor.data is not None:
                total += ALIGN16(len(const.tensor.data.tobytes()))
    return total


def region_benefit(region) -> dict:
    """Compute the three split-cost quantities from design doc section 8.

    DAG-aware: walks ``region.nodes`` (linear chains and residual ``iqAdd``
    joins alike), so it does not rely on the per-stage ``tile.stages`` layout.
    """
    if region.split_num < 2:
        return {"weight_repeat_bytes": 0, "halo_repeat_bytes": 0,
                "max_tile_bytes": 0}
    weight_repeat = (region.split_num - 1) * region_weight_bytes(region)

    # Halo: overlapping input rows per tile boundary from each conv's
    # receptive field (rough; the exact value is a minor correction).
    halo_rows = 0
    for node in region.nodes:
        if node.op_type != "Conv2dInt":
            continue
        kernel_h = int(node.inputs[1].tensor.shape[2])
        stride_h = int(node.attrs.get("strides", (1, 1))[0])
        halo_rows += (region.split_num - 1) * max(0, kernel_h - stride_h)
    in_tensor = region.input_entry.tensor
    row_bytes = (float(in_tensor.bits) * in_tensor.shape[1] * in_tensor.shape[3])
    halo_repeat = ALIGN16(math.ceil(halo_rows * row_bytes)) if halo_rows else 0

    # Largest tile footprint among internal tensors (excluding the region's
    # reconstructed output, which stays full size).
    max_tile_bytes = 0
    for node in region.nodes:
        if node is region.end:
            continue
        tensor = node.outputs[0].tensor
        unit = float(tensor.bits) * tensor.shape[1] * tensor.shape[3]
        rows = max(1, tensor.shape[2] // region.split_num)
        max_tile_bytes = max(max_tile_bytes,
                             ALIGN16(math.ceil(unit * rows)))

    return {"weight_repeat_bytes": weight_repeat,
            "halo_repeat_bytes": halo_repeat,
            "max_tile_bytes": max_tile_bytes}


def should_split(region, threshold: int) -> bool:
    """Apply a split only when it avoids a PSRAM spill cheaper than tiling.

    Without the split the largest internal tensor would exceed ``threshold``
    and be spilled to PSRAM at ``accesses * size`` traffic.  Splitting keeps it
    in SHARE_MEM at the cost of re-fetching weights per tile plus halo rows.
    """
    if region.split_num < 2:
        return False
    internal = [node.outputs[0] for node in region.nodes[:-1]]
    largest = max(internal, key=lambda entry: entry.tensor.nbytes)
    if largest.tensor.nbytes <= threshold:
        return False
    saved = (int(largest.src_node is not None) + len(largest.dst_nodes)) \
        * largest.tensor.nbytes
    benefit = region_benefit(region)
    cost = benefit["weight_repeat_bytes"] + benefit["halo_repeat_bytes"]
    return cost < saved


__all__ = ["tensor_nbytes", "runtime_memory_usage", "compute_metrics",
           "region_weight_bytes", "region_benefit", "should_split"]
