# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved.

"""Locate runtime memory peaks independently of MiniMalloc's sweep result."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..enum_defines import MemType
from .memory import WORKSPACE_NAME, DMA_BUFFER_PREFIX


@dataclass
class BufferUsage:
    name: str
    memory_type: MemType
    size: int
    life_begin: int
    life_end: int
    kind: str
    node_name: Optional[str] = None
    tensor_name: Optional[str] = None


@dataclass
class CrossSection:
    memory_type: MemType
    time_begin: int
    time_end: int
    demand: int
    capacity: int
    overflow: int
    active_buffers: List[BufferUsage] = field(default_factory=list)


def _classify_buffer(ctx) -> BufferUsage:
    entry = ctx.entry
    name = entry.name
    if name.startswith(WORKSPACE_NAME):
        return BufferUsage(name, entry.tensor.mem_type, int(ctx.nbytes),
                           ctx.life_begin, ctx.life_end, "workspace",
                           node_name=name[len(WORKSPACE_NAME) + 1:])
    if name.startswith(DMA_BUFFER_PREFIX):
        return BufferUsage(name, entry.tensor.mem_type, int(ctx.nbytes),
                           ctx.life_begin, ctx.life_end, "dma",
                           node_name=name[len(DMA_BUFFER_PREFIX):])
    if entry.is_graph_input():
        kind = "input"
    elif entry.is_graph_output():
        kind = "output"
    else:
        kind = "feature"
    return BufferUsage(name, entry.tensor.mem_type, int(ctx.nbytes),
                       ctx.life_begin, ctx.life_end, kind,
                       node_name=entry.src_node.name if entry.src_node else None,
                       tensor_name=name)


def export_runtime_buffers(memory_planer) -> List[BufferUsage]:
    node_count = len(getattr(memory_planer, "node_ctx_list", []))
    buffers = []
    for ctx in getattr(memory_planer, "entry_ctx_list", []):
        entry = ctx.entry
        if entry.tensor.mem_type not in (MemType.SHARE_MEM, MemType.PSRAM):
            continue
        if ctx.share_id != entry.index or ctx.life_end > node_count:
            continue
        buffers.append(_classify_buffer(ctx))
    return buffers


def analyze_cross_sections(buffers: List[BufferUsage], capacities: Dict[MemType, int]):
    by_type = {}
    for buffer in buffers:
        by_type.setdefault(buffer.memory_type, []).append(buffer)
    result = {}
    for memory_type, type_buffers in by_type.items():
        capacity = capacities.get(memory_type)
        if capacity is None:
            continue
        points = sorted({point for buffer in type_buffers
                         for point in (buffer.life_begin, buffer.life_end + 1)})
        sections = []
        for begin, end in zip(points, points[1:]):
            active = [buffer for buffer in type_buffers
                      if buffer.life_begin <= begin and buffer.life_end >= end - 1]
            demand = sum(buffer.size for buffer in active)
            if demand > capacity:
                sections.append(CrossSection(memory_type, begin, end, demand,
                                             capacity, demand - capacity, active))
        if sections:
            result[memory_type] = sections
    return result


def peak_section(sections):
    return max((section for values in sections.values() for section in values),
               key=lambda section: section.overflow, default=None)


__all__ = ["BufferUsage", "CrossSection", "analyze_cross_sections",
           "export_runtime_buffers", "peak_section"]
