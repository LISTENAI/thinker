import numpy as np
from typing import Dict, List

from ..xsympy import is_sympy
from ..graph import Tensor
from ..graph import Graph, GraphEntry
from ..enum_defines import DevType, MemType, ALIGN4, ALIGN16
from .ops.utils.rnn_workspace import rnn_full_parameter_bytes, rnn_tile_dma_bytes

WORKSPACE_NAME = "workspace"
DMA_BUFFER_PREFIX = "dma_buffer_"

# Operators whose constant inputs (weights / biases) can be prefetched into
# shared memory through the runtime DMA list.
DMA_OP_TYPES = {"Conv1dInt", "Conv2dInt", "ConvTranspose2dInt", "LinearInt",
                "LSTMInt", "GRUInt", "LayerNormInt"}


# Buffers that require the stricter 16 byte alignment.  Workspace and DMA
# buffers are named "<WORKSPACE_NAME>_<node>" / "<DMA_BUFFER_PREFIX><node>"
# after being turned into per-node entries, so they are matched by prefix.
def _is_align16_buffer(name: str) -> bool:
    return name.startswith(WORKSPACE_NAME) or name.startswith(DMA_BUFFER_PREFIX)


def dma_weight_size(node) -> int:
    """Bytes transferred by one DMA entry: aligned constant inputs of a node."""
    size = 0
    for x in node.inputs:
        if (x.tensor.mem_type != MemType.SHARE_MEM and x.is_constant()
                and x.tensor.data is not None):
            size += ALIGN16(len(x.tensor.data.tobytes()))
    return size


def rnn_sequence_length(node):
    """Return the statically known sequence length for an RNN node."""
    if node.op_type not in {'GRUInt', 'LSTMInt'} or not node.inputs:
        return None
    shape = node.inputs[0].tensor.shape
    if len(shape) != 3:
        return None
    layout = node.attrs.get('batch_first', node.attrs.get('layout', 0))
    return shape[1] if layout else shape[0]


def prefetch_inputs(node):
    """Return parameters eligible for one-shot graph-level RNN prefetch."""
    if node.op_type in {'GRUInt', 'LSTMInt'}:
        # A single-step RNN consumes its parameters once, so reuse the full
        # graph DMA buffer. Multi-step RNNs keep one operator-local ping/pong
        # allocation for the complete recurrent loop.
        if rnn_sequence_length(node) != 1:
            return []
        if node.op_type == 'GRUInt':
            start = 2 if len(node.inputs) == 6 else 1
        else:
            start = {5: 1, 6: 2, 7: 3, 8: 4}.get(len(node.inputs), 1)
        return node.inputs[start:start + 4]
    return node.inputs


def rnn_prefetch_size(node):
    """Return full or tile-sized graph DMA allocation for a weight node.

    Static single-step RNNs reuse the graph DMA buffer (full or tile-sized);
    multi-step RNNs return 0 so they keep the operator-local ping/pong staging
    instead of a whole-parameter graph-level DMA entry.
    """
    params = prefetch_inputs(node)
    params = [x for x in params if x.tensor.mem_type != MemType.SHARE_MEM and
              x.is_constant() and x.tensor.data is not None]
    if not params:
        return 0
    if node.op_type not in {'GRUInt', 'LSTMInt'} or rnn_sequence_length(node) != 1:
        return sum(ALIGN16(len(x.tensor.data.tobytes())) for x in params)
    full = rnn_full_parameter_bytes([x.tensor for x in params])
    if full <= 64 * 1024:
        return full
    gate_count = 3 if node.op_type == 'GRUInt' else 4
    scratch = node.op.get_workspace()[0].nbytes if node.op.get_workspace() else 0
    return rnn_tile_dma_bytes([x.tensor for x in params], node.attrs['input_size'],
                              node.attrs['hidden_size'], node.attrs.get('platform', 'venus'),
                              gate_count, scratch)


class EntryContext(object):
    def __init__(self, entry, life_begin=0, life_end=1000000000):
        self.entry = entry
        self.life_begin = life_begin
        self.life_end = life_end
        self.offset = 0       # Absolute offset inside the runtime memory pool.
        self.share_id = -1
        self.nbytes = 0
        self.is_runtime = False  # True when assigned by the MiniMalloc solver.

class NodeContext(object):
    def __init__(self, node):
        self.node = node
        self.alive_tensors = list()
        self.total_size = 0

class MemoryPlaner(object):
    def __init__(self, graph, dma_prefetch: bool = True):
        self.node_ctx_list = [NodeContext(x) for x in graph.nodes.values()]
        self.entry_ctx_list = [EntryContext(e) for e in graph.entries.values()]
        self.entries = graph.entries
        # add workspace
        self.get_workspace(graph)
        if dma_prefetch:
            self.get_dma_buffer(graph)

        for x in self.entry_ctx_list:
            x.nbytes = x.entry.tensor.nbytes
            if is_sympy(x.nbytes):
                x.nbytes = x.nbytes.subs()
            x.nbytes = ALIGN4(int(x.nbytes))

        self.update_share_id()
        self.get_life_period()
        self.plan_memory()
        self.update_share_offset()

    def get_workspace(self, graph):
        for node in graph.nodes.values():
            workspace = node.op.get_workspace()
            if workspace == None or len(workspace) == 0:
                continue
            tensor = workspace[0]
            entry = GraphEntry(
                f"{WORKSPACE_NAME}_{node.name}", tensor
            )
            entry.tensor.mem_type = tensor.mem_type
            entry.index = len(self.entry_ctx_list)
            ctx = EntryContext(entry)
            ctx.life_begin = node.index
            ctx.life_end = node.index
            self.entry_ctx_list.append(ctx)

    def get_dma_buffer(self, graph):
        # One shared-memory buffer per DMA entry (i.e., per weight node).  The
        # buffer for entry i is written starting at the previous weight node's
        # forward (the first one is started in tForward before the node loop)
        # and read until node i finishes, so it is alive on
        # [prev_weight_idx, node.index] (the first one on [0, first weight
        # node]).  Adjacent entries overlap on their shared node, which forces
        # the solver to keep double buffering; entries two apart may share
        # addresses, and gaps can be reused by other tensors.
        prev_weight_idx = None
        for node in graph.nodes.values():
            if node.op_type not in DMA_OP_TYPES:
                continue
            dma_size = rnn_prefetch_size(node)
            if dma_size == 0:
                continue
            entry = GraphEntry(
                f"{DMA_BUFFER_PREFIX}{node.name}",
                Tensor.from_shape([dma_size], np.int8, MemType.SHARE_MEM)
            )
            entry.tensor.mem_type = MemType.SHARE_MEM
            entry.index = len(self.entry_ctx_list)
            ctx = EntryContext(entry)
            ctx.life_begin = 0 if prev_weight_idx is None else prev_weight_idx
            ctx.life_end = node.index
            self.entry_ctx_list.append(ctx)
            prev_weight_idx = node.index

    def update_share_id(self):
        for s in self.entry_ctx_list:
            s.share_id = s.entry.index
            node = s.entry.src_node
            if node and node.op.is_inplace():  # reshape, squeeze, unsqueeze
                input_name = node.inputs[0]
                src_tensor_id = self.entries.keys().index(input_name)
                s.share_id = src_tensor_id                

    def get_life_period(self):
        for _, s in enumerate(self.entry_ctx_list):
            # params
            if s.entry.is_constant():
                s.life_begin = 0
                s.life_end  = 100000000000
            # input
            elif s.entry.is_graph_input():
                s.life_begin = 0
                s.life_end  = max([x.index for x in s.entry.dst_nodes])
            # outputs
            elif s.entry.is_graph_output():
                s.life_begin = s.entry.src_node.index
                s.life_end = len(self.node_ctx_list) - 1
            elif s.entry.name.startswith(WORKSPACE_NAME):
                pass
            elif s.entry.name.startswith(DMA_BUFFER_PREFIX):
                pass
            else:
                s.life_begin = s.entry.src_node.index
                if len(s.entry.dst_nodes) == 0:  # unused tensor
                    s.life_end = s.life_begin
                else:
                    s.life_end = max([x.index for x in s.entry.dst_nodes])

        # update inplace alive status
        for i, _t in enumerate(self.entry_ctx_list):
            _t_prev = _t
            _t_same = [_t]
            while (_t_prev.share_id != _t_prev.entry.index and \
                _t_prev.entry.tensor.mem_type == self.entry_ctx_list[_t_prev.share_id].entry.tensor.mem_type):  
                # shared from other tensor
                _t_prev = self.entry_ctx_list[_t_prev.share_id]
                _t_same.append(_t_prev)

            # update life_period
            life_begin = _t.life_begin
            life_end = _t.life_end
            for _t_index in _t_same:
                life_begin  = min(life_begin, _t_index.life_begin)
                life_end    = max(life_end, _t_index.life_end)

            for _t_index in _t_same:
                _t_index.life_begin = life_begin
                _t_index.life_end   = life_end
                _t.share_id         = _t_prev.share_id

        for i, _t in enumerate(self.entry_ctx_list):
            if _t.life_end > len(self.node_ctx_list):
                continue
            if _t.share_id != _t.entry.index:
                continue
            for j in range(_t.life_begin, _t.life_end + 1):
                if _t not in self.node_ctx_list[j].alive_tensors:
                    self.node_ctx_list[j].alive_tensors.append(_t)

    def update_share_offset(self):
        for i, tensor in enumerate(self.entry_ctx_list):
            share_id = tensor.share_id
            if share_id != i:
                tensor.offset = self.entry_ctx_list[share_id].offset
                tensor.is_runtime = self.entry_ctx_list[share_id].is_runtime

    def plan_memory(self):
        raise NotImplementedError

class MemoryMinimalloc(MemoryPlaner):
    """Memory planner that delegates buffer placement to the MiniMalloc solver.

    One solver run is performed per memory type.  Each entry whose share group
    root is itself (i.e., non-inplace tensors) becomes one solver buffer; the
    resulting absolute offsets are stored on EntryContext.offset, and inplace
    children inherit the offset of their share group root afterwards.
    """

    def plan_memory(self):
        from ..minimalloc import Buffer as MmBuffer
        from ..minimalloc import Interval, Problem, Solver, SolverParams

        self.mem_sizes = {}
        node_list = self.node_ctx_list
        memory_list = []
        for entry in self.entry_ctx_list:
            if entry.entry.tensor.mem_type is None:
                continue
            if entry.entry.tensor.mem_type not in memory_list:
                memory_list.append(entry.entry.tensor.mem_type)

        for mem_type in memory_list:
            # One buffer per inplace-share group root.  Entries whose lifetime
            # exceeds the node list are parameters (constants), which are
            # handled by the parameter packer instead.
            group_roots = [
                entry for entry in self.entry_ctx_list
                if entry.entry.tensor.mem_type == mem_type
                and entry.share_id == entry.entry.index
                and entry.life_end <= len(node_list)
            ]
            if not group_roots:
                continue

            buffers = []
            for ctx in group_roots:
                alignment = (
                    16 if _is_align16_buffer(ctx.entry.name) else 4
                )
                buffers.append(MmBuffer(
                    id=ctx.entry.name,
                    # tpacker uses inclusive [life_begin, life_end] while
                    # MiniMalloc expects a half-open [lower, upper) interval.
                    lifespan=Interval(ctx.life_begin, ctx.life_end + 1),
                    size=ctx.nbytes,
                    alignment=alignment,
                ))

            # The capacity only needs to be a provably feasible packing (stack
            # every buffer on top of each other).  The solver minimizes the
            # height via binary search over the capacity.
            total_size = sum(buffer.size for buffer in buffers)
            problem = Problem(buffers=buffers, capacity=total_size)
            solver_params = SolverParams()
            solver_params.minimize_capacity = True
            solver_params.timeout = 5.0
            solver = Solver(solver_params)
            solution = solver.solve(problem)
            if solution is None:
                raise MemoryError(
                    f"MiniMalloc could not find an allocation for "
                    f"{mem_type.name} ({len(buffers)} buffers)"
                )

            for ctx, offset in zip(group_roots, solution.offsets):
                ctx.offset = int(offset)
                ctx.is_runtime = True
            self.mem_sizes[mem_type.value] = [int(solution.height)]

def memory_plan(graph: Graph, dma_prefetch_on: bool) -> Dict[int, List[int]]:
    plan = MemoryMinimalloc(graph, dma_prefetch_on)
    for memory_type, sizes in plan.mem_sizes.items():
        if memory_type not in (MemType.SHARE_MEM.value,
                               MemType.PSRAM.value,
                               MemType.FLASH.value):
            raise ValueError(f"Unsupported memory type in plan: {memory_type}")
        plan.mem_sizes[memory_type] = list(map(int, sizes))
    return plan

def get_memory_size(memory_plan: Dict[int, List[int]], memory_type: MemType) -> int:
    return sum(memory_plan.mem_sizes[memory_type.value])

__all__ = ["WORKSPACE_NAME", "DMA_BUFFER_PREFIX", "DMA_OP_TYPES", "dma_weight_size", "memory_plan", "get_memory_size",]
