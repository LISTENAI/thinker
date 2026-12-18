"""Private RNN ping/pong slots; keep in sync with executor/core/ops/rnn_stream.h."""
from ....enum_defines import MemType, ALIGN16


PLATFORM_TILES = {
    "venus": (64 * 1024, 32 * 1024),
    "arcs": (8 * 1024, 16 * 1024),
    "venusa": (64 * 1024, 64 * 1024),
}


def rnn_tile_rows(k, total_rows, platform):
    left_limit, right_limit = PLATFORM_TILES[platform.lower()]
    # The staged weight is the left operand on ARCS/VenusA and the right
    # operand after Venus' transposed packing.
    limit = right_limit if platform.lower() == "venus" else left_limit
    rows = limit // (((k + 7) // 8) * 8)
    rows = min(max(1, rows), total_rows)
    return max(1, (rows // 4) * 4) if rows >= 4 else 1


def rnn_stage_bytes(parameters, input_size, hidden_size, platform="venus", gate_count=4):
    if all(t.mem_type == MemType.SHARE_MEM for t in parameters):
        return 0
    total_rows = gate_count * hidden_size
    input_rows = rnn_tile_rows(input_size, total_rows, platform)
    hidden_rows = rnn_tile_rows(hidden_size, total_rows, platform)
    input_slot = ALIGN16(input_rows * input_size) + ALIGN16(input_rows * 4)
    hidden_slot = ALIGN16(hidden_rows * hidden_size) + ALIGN16(hidden_rows * 4)
    return 2 * max(input_slot, hidden_slot)


def rnn_full_parameter_bytes(parameters):
    return sum(ALIGN16(t.nbytes) for t in parameters)


def rnn_tile_dma_bytes(parameters, input_size, hidden_size, platform,
                       gate_count, scratch_bytes):
    """Size of one seq_len>1-equivalent staging workspace used for seq_len=1."""
    stage = rnn_stage_bytes(parameters, input_size, hidden_size, platform, gate_count)
    return ALIGN16(scratch_bytes) + stage


def rnn_initial_dma_bytes(first_weight, input_size, hidden_size, platform,
                          gate_count):
    rows = rnn_tile_rows(input_size, gate_count * hidden_size, platform)
    return min(ALIGN16(rows * input_size), ALIGN16(first_weight.nbytes))
