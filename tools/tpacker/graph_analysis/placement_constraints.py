# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved.

"""Operator constraints used when selecting PSRAM spill candidates."""

from typing import Dict

_SHARE_MEM_ONLY_INPUT_OPS = {
    "Conv1dInt": {"venus", "venusA", "arcs"},
    "LayerNormInt": {"venusA"},
    "LogSoftmaxInt": {"venus", "venusA"},
    "QGelu": {"venusA"},
    "GluInt": {"venus", "arcs"},
    "BatchNorm1dInt": {"venus", "arcs", "venusA"},
    "BatchNorm2dInt": {"venus", "arcs", "mars", "venusA"},
    "LSTMInt": {"venus", "arcs", "venusA"},
    "GRUInt": {"venus", "venusA", "arcs"},
    "iqTanh": {"venus", "arcs", "venusA"},
    "iqSigmoid": {"venus"},
    "Requant": {"venusA"},
    "Tile": {"venusA"},
    "iqPad": {"venus"},
    "ConvTranspose2dInt": {"venus"},
}

# Operators whose *output* must live in SHARE_MEM on the given platforms.
# RNN/activation families assert SHARE_MEM output (and hidden/cell state) in
# their workspace check, so a spilled output fails at runtime.  venusA's deconv
# writes to a workspace and splits the input along the height dimension when
# its output is PSRAM; that split is only valid for a limited input shape, so a
# spilled output can fail too (see executor/core/ops/venusA/deconv2dint.h).
_SHARE_MEM_ONLY_OUTPUT_OPS = {
    "ConvTranspose2dInt": {"venusA"},
    "GRUInt": {"venus", "venusA", "arcs"},
    "LSTMInt": {"venus", "arcs", "venusA"},
    "LogSoftmaxInt": {"venus", "venusA"},
    "LayerNormInt": {"venusA"},
    "GluInt": {"venus", "arcs"},
    "iqSigmoid": {"venus"},
    "iqPad": {"venus"},
    "BatchNorm1dInt": {"venus", "arcs", "venusA"},
    "BatchNorm2dInt": {"venus", "arcs", "mars", "venusA"},
}


def op_supports_psram_input(op_type: str, platform: str) -> bool:
    platforms = _SHARE_MEM_ONLY_INPUT_OPS.get(op_type)
    return platforms is None or platform not in platforms


def op_supports_psram_output(op_type: str, platform: str) -> bool:
    platforms = _SHARE_MEM_ONLY_OUTPUT_OPS.get(op_type)
    return platforms is None or platform not in platforms


# Operators that HARD-assert SHARE_MEM input/output in their get_workspace()
# (i.e. the tensor must live in SHARE_MEM or tpacker raises AssertionError).
# Unlike the *_SHARE_MEM_ONLY_* tables above -- which mix in soft/conditional
# preferences used by detect_forced_placements and memory repair -- these lists
# contain only genuinely-required placements.  In particular ConvTranspose2dInt
# is omitted: its PSRAM input/output path is only conditionally invalid (deconv
# height-split edge case), so the threshold-spill path must still be allowed to
# spill it instead of overflowing SHARE_MEM.
_HARD_SHARE_MEM_INPUT_OPS = {
    "Conv1dInt": {"venus", "venusA", "arcs"},
    "LayerNormInt": {"venusA"},
    "LogSoftmaxInt": {"venus", "venusA"},
    "QGelu": {"venusA"},
    "GluInt": {"venus", "arcs"},
    "BatchNorm1dInt": {"venus", "arcs", "venusA"},
    "BatchNorm2dInt": {"venus", "arcs", "mars", "venusA"},
    "LSTMInt": {"venus", "arcs", "venusA"},
    "GRUInt": {"venus", "venusA", "arcs"},
    "iqTanh": {"venus", "arcs", "venusA"},
    "iqSigmoid": {"venus"},
    "Requant": {"venusA"},
    "Tile": {"venusA"},
    "iqPad": {"venus"},
}

_HARD_SHARE_MEM_OUTPUT_OPS = {
    "GRUInt": {"venus", "venusA", "arcs"},
    "LSTMInt": {"venus", "arcs", "venusA"},
    "LogSoftmaxInt": {"venus", "venusA"},
    "LayerNormInt": {"venusA"},
    "GluInt": {"venus", "arcs"},
    "iqSigmoid": {"venus"},
    "iqPad": {"venus"},
    "BatchNorm1dInt": {"venus", "arcs", "venusA"},
    "BatchNorm2dInt": {"venus", "arcs", "mars", "venusA"},
}


def op_hard_supports_psram_input(op_type: str, platform: str) -> bool:
    platforms = _HARD_SHARE_MEM_INPUT_OPS.get(op_type)
    return platforms is None or platform not in platforms


def op_hard_supports_psram_output(op_type: str, platform: str) -> bool:
    platforms = _HARD_SHARE_MEM_OUTPUT_OPS.get(op_type)
    return platforms is None or platform not in platforms


def detect_forced_placements(graph, device) -> Dict[str, str]:
    """Intentionally disabled.

    Forcing graph inputs/outputs into PSRAM (mirroring Moss's
    ``AddrSpaceAdjustPass``) caused runtime ``T_ERR_NO_WORKSPACE`` failures on
    venusA Transpose and SHARE_MEM capacity overflows, so public I/O is left in
    its default placement (SHARE_MEM unless spilled by size).
    """
    return {}


# Operators whose input[0] and output[0] alias the same buffer (inplace), so the
# whole aliased group must be placed in a single memory type.
INPLACE_OP_TYPES = {"Reshape", "Squeeze", "Unsqueeze"}


def inplace_group(graph, name):
    """Return the set of tensor names sharing a buffer with ``name`` via inplace ops.

    Reshape/Squeeze/Unsqueeze alias their input and output to one buffer, so all
    members of a chain must live in the same memory type.  ``graph`` may be None.
    """
    if name is None:
        return set()
    members = {name}
    if graph is None:
        return members
    changed = True
    while changed:
        changed = False
        for node in graph.nodes.values():
            if node.op_type not in INPLACE_OP_TYPES:
                continue
            if not node.inputs or not node.outputs:
                continue
            in_name = node.inputs[0].name
            out_name = node.outputs[0].name
            has_in = in_name in members
            has_out = out_name in members
            if has_in and not has_out:
                members.add(out_name)
                changed = True
            elif has_out and not has_in:
                members.add(in_name)
                changed = True
    return members


__all__ = ["detect_forced_placements", "op_supports_psram_input",
           "op_supports_psram_output", "op_hard_supports_psram_input",
           "op_hard_supports_psram_output", "INPLACE_OP_TYPES",
           "inplace_group"]
