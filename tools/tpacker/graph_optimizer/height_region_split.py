"""Planning primitives for static Conv2d H-local regions.

P1 supports Conv2d chains with shape-preserving Relu/Clip nodes.
Rewriting is only performed on isolated candidate graphs.
H may be smaller than W: legality depends on the actual tile/halo footprint,
not the aspect ratio. No implicit H/W transpose is performed.
"""

import copy
import math
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..graph import Graph, GraphEntry, GraphNode, Tensor
from ..enum_defines import Layout, ALIGN16, TensorType
from ..xsympy import is_sympy


@dataclass(frozen=True)
class HeightTile:
    output_begin: int
    output_end: int
    input_begin: int
    input_end: int
    pad_top: int
    pad_bottom: int
    stages: tuple = ()


@dataclass(frozen=True)
class HeightRegion:
    start: GraphNode
    end: GraphNode
    input_entry: GraphEntry
    output_entry: GraphEntry
    nodes: Tuple[GraphNode, ...]
    output_height: int
    output_width: int
    split_num: int
    tiles: Tuple[HeightTile, ...]
    reason: str = ""


_LOCAL_UNARY = frozenset(("Relu", "Clip", "Requant"))


def _static_int(value, name: str) -> int:
    if is_sympy(value):
        raise ValueError(f"dynamic {name} is not supported")
    return int(value)


def _conv_input_range(node: GraphNode, output_begin: int, output_end: int):
    attrs = node.attrs
    kernel_h = _static_int(node.inputs[1].tensor.shape[2], "kernel height")
    stride_h = _static_int(attrs["strides"][0], "stride")
    dilation_h = _static_int(attrs.get("dilations", [1, 1])[0], "dilation")
    pad_top = _static_int(attrs.get("pads", [0, 0, 0, 0])[0], "padding")
    effective_kernel = dilation_h * (kernel_h - 1) + 1
    raw_begin = output_begin * stride_h - pad_top
    raw_end = (output_end - 1) * stride_h - pad_top + effective_kernel
    input_height = _static_int(node.inputs[0].tensor.shape[2], "input height")
    input_begin = max(raw_begin, 0)
    input_end = min(raw_end, input_height)
    return input_begin, input_end, max(0, -raw_begin), max(0, raw_end - input_height)


def _tile_ranges(region_nodes, output_height: int, split_num: int) -> List[HeightTile]:
    tiles = []
    for index in range(split_num):
        begin = output_height * index // split_num
        end = output_height * (index + 1) // split_num
        if end <= begin:
            continue
        lo, hi = begin, end
        stages = []
        for node in reversed(region_nodes):
            if node.op_type == "Conv2dInt":
                ib, ie, pt, pb = _conv_input_range(node, lo, hi)
            else:
                ib, ie, pt, pb = lo, hi, 0, 0
            if ie <= ib:
                raise ValueError("Tile has no physical input rows")
            stages.append(HeightTile(lo, hi, ib, ie, pt, pb))
            lo, hi = ib, ie
        stages.reverse()
        tiles.append(HeightTile(begin, end, lo, hi, stages[0].pad_top,
                                stages[0].pad_bottom, tuple(stages)))
    return tiles


def _legal_conv(start):
    if start.op_type != "Conv2dInt" or len(start.inputs) < 2 or len(start.outputs) != 1:
        return None
    data = start.inputs[0].tensor
    output = start.outputs[0].tensor
    if len(data.shape) != 4 or len(output.shape) != 4:
        return None
    if any(is_sympy(x) for x in tuple(data.shape) + tuple(output.shape)) or data.shape[0] != 1:
        return None
    if data.layout != Layout.NCHW or output.layout != Layout.NCHW or start.attrs.get("group", 1) != 1:
        return None
    if str(start.attrs.get("platform", "")).lower() not in {"venus", "venusa"}:
        return None
    if not all(e.is_constant() for e in start.inputs[1:]):
        return None
    if len(start.attrs.get("pads", ())) != 4:
        return None
    return True


def _is_broadcast_height(entry: GraphEntry) -> bool:
    shape = entry.tensor.shape
    return len(shape) < 4 or _static_int(shape[2], "height") == 1


def _legal_unary(node: GraphNode) -> bool:
    if node.op_type not in _LOCAL_UNARY or len(node.outputs) != 1:
        return False
    if node.outputs[0].layout != Layout.NCHW:
        return False
    if any(not e.is_constant() or e.tensor.size != 1 for e in node.inputs[1:]):
        return False
    return node.outputs[0].tensor.shape == node.inputs[0].tensor.shape


def _legal_end(node: GraphNode) -> bool:
    """Whether ``node`` can terminate a splittable H-local interval."""
    if node is None or len(node.outputs) != 1:
        return False
    if node.op_type == "Conv2dInt":
        return _legal_conv(node) is not None
    if node.op_type in _LOCAL_UNARY:
        return _legal_unary(node)
    if node.op_type == "iqAdd":
        if len(node.inputs) != 2:
            return False
        lhs = node.inputs[0].tensor
        rhs = node.inputs[1].tensor
        if _is_broadcast_height(node.inputs[0]) and _is_broadcast_height(node.inputs[1]):
            return False
        return lhs.dtype == rhs.dtype and lhs.shape == rhs.shape
    return False


def _output_ranges(output_height: int, split_num: int) -> List[Tuple[int, int]]:
    ranges = []
    for index in range(split_num):
        begin = output_height * index // split_num
        end = output_height * (index + 1) // split_num
        if end > begin:
            ranges.append((begin, end))
    return ranges


def _equivalent_boundary_successors(node: GraphNode) -> GraphNode:
    """Extend the endop through single-consumer shape-preserving unary ops."""
    current = node
    while len(current.outputs[0].dst_nodes) == 1:
        successor = current.outputs[0].dst_nodes[0]
        if not _legal_unary(successor) or successor.inputs[0] != current.outputs[0]:
            break
        current = successor
    return current


def _find_linear_thin_closure(graph: Graph, source_node: GraphNode,
                              max_steps: int = 32) -> GraphNode:
    """Extend the interval end downstream to the size valley of the
    single-consumer corridor (Moss ``_find_linear_thin_closure``).

    Walks conv/unary ops while tensor sizes are non-increasing; returns the
    node producing the smallest strictly-smaller tensor, stopping at a branch,
    a non-materializable op, or a residual ``iqAdd`` join (which itself is a
    valid endop when it closes the corridor).
    """
    source_size = source_node.outputs[0].tensor.nbytes
    current = source_node
    thin_floor = source_size
    best = None
    steps = 0
    while steps < max_steps:
        out = current.outputs[0]
        if out.is_graph_output() or len(out.dst_nodes) != 1:
            break
        successor = out.dst_nodes[0]
        if successor.op_type == "iqAdd":
            # Residual join: a valid endop that closes the corridor. It wins
            # over the valley only when its output is no larger than the
            # running minimum (Moss ``_find_linear_thin_closure``).
            if (out is successor.inputs[0] or out is successor.inputs[1]) and _legal_end(successor):
                size = successor.outputs[0].tensor.nbytes
                if 0 < size <= thin_floor:
                    best = successor
            break
        if successor.inputs[0] != out:
            break
        if not _legal_end(successor):
            break
        current = successor
        steps += 1
        size = current.outputs[0].tensor.nbytes
        if size > thin_floor:
            break
        if 0 < size < thin_floor:
            thin_floor = size
        if thin_floor < source_size and size == thin_floor:
            best = current
    return best if best is not None else source_node


def _reachable_roots(end_node: GraphNode, graph: Graph) -> List[GraphEntry]:
    """Boundary entries (graph inputs or non-materializable producers) that
    reach ``end_node`` through materializable ops.

    Constants are skipped; the ``src_node``-based walk (rather than
    ``is_constant()``) keeps graph inputs reachable even after constant folding
    marks data-bearing entries as constant.
    """
    roots = []
    seen = set()
    stack = [end_node]
    while stack:
        node = stack.pop()
        if node.name in seen:
            continue
        seen.add(node.name)
        for entry in node.inputs:
            src = entry.src_node
            if src is not None and _legal_end(src):
                stack.append(src)
            elif entry.tensor_type == TensorType.Input:
                roots.append(entry)
            elif src is not None:
                roots.append(entry)
    return roots


def _preferred_root_reaching(end_node: GraphNode, graph: Graph) -> Optional[GraphEntry]:
    """Prefer the graph input that reaches ``end_node``, else the first
    deterministic boundary root (Moss ``_preferred_root_reaching``)."""
    roots = _reachable_roots(end_node, graph)
    if not roots:
        return None
    root_names = {root.name for root in roots}
    for entry in graph.inputs:
        if entry.name in root_names:
            return entry
    return sorted(roots, key=lambda entry: entry.name)[0]


def _find_strict_upstream_start(anchor_entry: GraphEntry) -> GraphNode:
    """The immediate materializable producer of the overflowing tensor."""
    return anchor_entry.src_node if anchor_entry.src_node and _legal_end(anchor_entry.src_node) else None


def _collect_region_nodes(graph: Graph, start_entry: GraphEntry,
                          end_node: GraphNode) -> Tuple[GraphNode, ...]:
    """Collect every materializable op from the boundary to ``end_node``.

    Walks the region as a DAG backward from ``end_node``, recursing into both
    branches of a residual ``iqAdd`` join, stopping at constants, graph inputs
    and non-materializable producers (which become Slices). Mirrors the
    recursive materializer's traversal so deletion covers exactly the ops that
    get cloned.
    """
    nodes = []
    seen = set()
    stack = [end_node]
    while stack:
        node = stack.pop()
        if node.name in seen:
            continue
        seen.add(node.name)
        nodes.append(node)
        for entry in node.inputs:
            if entry.is_constant():
                continue
            src = entry.src_node
            if src is not None and _legal_end(src):
                stack.append(src)
    return tuple(nodes)


def region_from_overflow(graph: Graph, anchor_entry: GraphEntry) -> Optional[HeightRegion]:
    """Build a splittable interval around an overflowing intermediate tensor.

    The endop is the farthest shape-preserving unary boundary downstream of the
    anchor's producer; the start is the nearest graph input / boundary root
    reaching it (Moss's start/end selection).
    """
    end_node = _find_strict_upstream_start(anchor_entry)
    if end_node is None:
        return None
    end_node = _equivalent_boundary_successors(end_node)
    end_node = _find_linear_thin_closure(graph, end_node)
    start_entry = _preferred_root_reaching(end_node, graph)
    if start_entry is None:
        return None
    nodes = _collect_region_nodes(graph, start_entry, end_node)
    if not nodes:
        return None
    output_entry = end_node.outputs[0]
    output_height = int(output_entry.tensor.shape[2])
    output_width = int(output_entry.tensor.shape[3])
    return HeightRegion(nodes[0], end_node, start_entry, output_entry, nodes,
                        output_height, output_width, 1, tuple())


def _region_from_start(graph: Graph, start: GraphNode) -> Optional[HeightRegion]:
    if not _legal_conv(start):
        return None

    nodes = [start]
    current = start
    while len(current.outputs[0].dst_nodes) == 1:
        if current.outputs[0].is_graph_output():
            break
        successor = current.outputs[0].dst_nodes[0]
        if len(successor.outputs) != 1 or successor.inputs[0] != current.outputs[0]:
            break
        if successor.op_type == "Conv2dInt":
            if not _legal_conv(successor):
                break
        elif successor.op_type in _LOCAL_UNARY:
            if (any(not e.is_constant() or e.tensor.size != 1 for e in successor.inputs[1:])
                    or successor.outputs[0].layout != Layout.NCHW
                    or successor.outputs[0].tensor.shape != current.outputs[0].tensor.shape):
                break
        else:
            break
        nodes.append(successor)
        current = successor
    end = nodes[-1]
    output_entry = end.outputs[0]
    if len(nodes) < 2:
        return None
    output_height = int(output_entry.tensor.shape[2])
    output_width = int(output_entry.tensor.shape[3])
    return HeightRegion(start, end, start.inputs[0], output_entry, tuple(nodes),
                        output_height, output_width, 1, tuple())


def find_height_regions(graph: Graph) -> List[HeightRegion]:
    """Find maximal, static, single-consumer Conv2d/unary chains."""
    regions = []
    covered = set()
    for node in graph.nodes.values():
        if node.name in covered or node.op_type != "Conv2dInt":
            continue
        region = _region_from_start(graph, node)
        if region is None:
            continue
        regions.append(region)
        covered.update(item.name for item in region.nodes)
    return regions


def plan_height_region(region: HeightRegion, threshold: int, max_split_num: int) -> HeightRegion:
    """Choose a bounded tile count from the largest region output tensor."""
    if threshold <= 0:
        raise ValueError("height split threshold must be positive")
    internal = [node.outputs[0].tensor for node in region.nodes[:-1]]
    if max(t.nbytes for t in internal) <= threshold:
        return region
    tiles = None
    source = region.input_entry.tensor
    input_row_bytes = float(source.bits) * source.shape[1] * source.shape[3]
    for split_num in range(2, min(max_split_num, region.output_height) + 1):
        candidate = _tile_ranges(region.nodes, region.output_height, split_num)
        if all(tile.input_end > tile.input_begin and
               ALIGN16(math.ceil(input_row_bytes * (tile.input_end - tile.input_begin))) <= threshold and
                all(ALIGN16(math.ceil(float(t.bits) * t.shape[1] * t.shape[3] *
                                      (stage.output_end - stage.output_begin))) <= threshold
                    for t, stage in zip(internal, tile.stages)) for tile in candidate):
            tiles = candidate
            break
    if tiles is None:
        raise ValueError("No legal tile count fits the internal tensor threshold")
    return HeightRegion(region.start, region.end, region.input_entry, region.output_entry,
                        region.nodes, region.output_height, region.output_width,
                        len(tiles), tuple(tiles))


def plan_height_region_count(region: HeightRegion, split_num: int) -> HeightRegion:
    """Plan an explicit tile count, splitting into exactly ``split_num`` rows.

    Tiles are the plain output ranges; the recursive rewriter derives the
    per-operator receptive fields on the fly, so this works for linear chains
    and residual ``iqAdd`` DAGs alike.
    """
    if split_num < 2:
        return region
    if split_num > region.output_height:
        raise ValueError("split_num exceeds the region output height")
    tiles = tuple(
        HeightTile(begin, end, begin, end, 0, 0)
        for begin, end in _output_ranges(region.output_height, split_num)
    )
    return HeightRegion(region.start, region.end, region.input_entry, region.output_entry,
                        region.nodes, region.output_height, region.output_width,
                        split_num, tiles)


class _RegionRewriter:
    """Recursively materialize each H tile of a splittable interval.

    Mirrors Moss's ``SplitGraphBuilder.materialize``: walk backward from the
    endop, slicing at boundaries and cloning every materializable op with the
    tile-adjusted receptive field. Residual ``iqAdd`` joins recurse into both
    branches; height-broadcast branches are reused unchanged.
    """

    def __init__(self, graph: Graph, region: HeightRegion):
        self.graph = graph
        self.region = region
        self.prefix = region.end.name
        self.cache = {}
        self._slice_index = 0

    def materialize(self, entry: GraphEntry, begin: int, end: int,
                    chunk: int) -> GraphEntry:
        key = (entry.name, begin, end)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        src = entry.src_node
        if src is not None and _legal_end(src):
            result = self._materialize_node(src, begin, end, chunk)
        else:
            result = self._slice(entry, begin, end, chunk)
        self.cache[key] = result
        return result

    def _clone_const(self, entry: GraphEntry, chunk: int,
                     owner_name: str) -> GraphEntry:
        cloned = entry.clone()
        cloned.name = f"{self.prefix}__height_{chunk}_{owner_name}_{entry.name}"
        self.graph.add_entry(cloned)
        return cloned

    def _slice(self, entry: GraphEntry, begin: int, end: int,
               chunk: int) -> GraphEntry:
        self._slice_index += 1
        prefix = f"{self.prefix}__height_{chunk}_{self._slice_index}"
        params = []
        for label, value in (("begin", begin), ("end", end), ("axis", 2)):
            param = GraphEntry(prefix + "_" + label,
                               Tensor.from_numpy(np.array([value], dtype=np.int64)), True)
            self.graph.add_entry(param)
            params.append(param)
        sliced = GraphEntry(prefix + "_input", entry.tensor.clone())
        sliced.tensor.shape = (*sliced.tensor.shape[:2], end - begin, sliced.tensor.shape[3])
        sliced.tensor.mem_type = None
        self.graph.add_entry(sliced)
        self.graph.add_node(GraphNode("Slice", prefix + "_slice", {"platform": self.graph.platform},
                                      [entry] + params, [sliced]))
        return sliced

    def _materialize_node(self, node: GraphNode, begin: int, end: int,
                          chunk: int) -> GraphEntry:
        if node.op_type == "Conv2dInt":
            ib, ie, pt, pb = _conv_input_range(node, begin, end)
            data = self.materialize(node.inputs[0], ib, ie, chunk)
            constants = [self._clone_const(const, chunk, node.name)
                         for const in node.inputs[1:]]
            inputs = [data] + constants
            pads = list(node.attrs["pads"])
            pads[0], pads[2] = pt, pb
            attrs = copy.deepcopy(node.attrs)
            attrs["pads"] = tuple(pads)
        elif node.op_type in _LOCAL_UNARY:
            data = self.materialize(node.inputs[0], begin, end, chunk)
            constants = [self._clone_const(const, chunk, node.name)
                         for const in node.inputs[1:]]
            inputs = [data] + constants
            attrs = copy.deepcopy(node.attrs)
        elif node.op_type == "iqAdd":
            lhs = (node.inputs[0] if _is_broadcast_height(node.inputs[0])
                   else self.materialize(node.inputs[0], begin, end, chunk))
            rhs = (node.inputs[1] if _is_broadcast_height(node.inputs[1])
                   else self.materialize(node.inputs[1], begin, end, chunk))
            inputs = [lhs, rhs]
            attrs = copy.deepcopy(node.attrs)
        else:
            raise ValueError(f"unsupported cross-layer op: {node.op_type}")

        clone = node.clone()
        clone.name = f"{self.prefix}__height_{chunk}_{node.name}"
        clone.attrs = attrs
        clone.op = None
        clone.inputs = inputs
        result = GraphEntry(clone.name + "_output", node.outputs[0].tensor.clone())
        result.tensor.shape = (*result.tensor.shape[:2], end - begin, result.tensor.shape[3])
        result.tensor.mem_type = None
        self.graph.add_entry(result)
        clone.outputs = [result]
        self.graph.add_node(clone)
        return result

    def run(self) -> Graph:
        ranges = _output_ranges(self.region.output_height, self.region.split_num)
        outputs = [self.materialize(self.region.output_entry, begin, end, chunk)
                   for chunk, (begin, end) in enumerate(ranges)]
        scale = float(2 ** float(self.region.output_entry.tensor.scale))
        attrs = {"axis": 2, "platform": self.graph.platform, "scale_o": scale,
                 "o_bits": self.region.output_entry.tensor.dtype.itemsize * 8}
        attrs.update({f"scale_x_{i}": scale for i in range(len(outputs))})
        for node in self.region.nodes:
            del self.graph.nodes[node.name]
        self.graph.add_node(GraphNode("iqCat", self.region.start.name + "__height_concat",
                                      attrs, outputs, [self.region.output_entry]))
        self.graph.update()
        self.graph.init_tensor()
        return self.graph


def rewrite_height_region(graph: Graph, region: HeightRegion) -> Graph:
    """Rewrite a planned interval in an isolated caller-owned graph."""
    if region.split_num < 2:
        return graph
    return _RegionRewriter(graph, region).run()


__all__ = ["HeightTile", "HeightRegion", "find_height_regions",
           "plan_height_region", "plan_height_region_count", "rewrite_height_region"]


def deduplicate_packed_constants(graph):
    """Share byte-identical immutable tensors only after every op has packed.

    Include physical shape, dtype, quantization, layout and placement in the
    key: equal bytes alone do not imply interchangeable packed parameters.
    Do not run init_tensor/pack_params again on the resulting shared tensors.
    """
    canonical = {}
    replacements = {}
    for entry in graph.entries.values():
        t = entry.tensor
        if not entry.is_constant() or t.data is None or t.is_dynamic_data:
            continue
        key = (tuple(t.shape), t.dtype.str, float(t.bits), t.scale, t.zero,
               t.layout, t.mem_type, t.data.dtype.str, tuple(t.data.shape), t.data.tobytes())
        if key in canonical:
            replacements[entry.name] = canonical[key]
        else:
            canonical[key] = entry
    for node in graph.nodes.values():
        node.inputs = [replacements.get(e.name, e) for e in node.inputs]
    for name in replacements:
        del graph.entries[name]
    graph.update()
    return graph
