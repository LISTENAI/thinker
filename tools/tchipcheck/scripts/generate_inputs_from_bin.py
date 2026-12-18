#!/usr/bin/env python3
"""Generate random inputs for a model.bin, driven entirely by its embedded
input metadata (name/order/dtype/shape).

For each input (in model order):
  - write a compact per-input `<safe_name>.bin` (host runner feeds these one
    per file)
  - append its bytes, 16-byte aligned, to `input_all.bin` (the firmware loads
    a single contiguous block and derives per-input offsets from the runtime)

Random values are chosen by dtype:
  signed ints  -> [-128, 128)
  uint         -> [0, 256)
  float        -> [-128, 128)
  bool         -> {0, 1}
Reproducible via --seed.

Semantic integer inputs are constrained by their first consumer op, mirroring
the rules in tools/tvalidator/utils.py (generate_input):
  Gather indices -> uniform in [0, vocab) where vocab is the data table dim
                    at the Gather axis (int16/int32/int64 inputs only)
  LSTMInt lengths -> filled with the data tensor's sequence dimension
                     (int16/int32/int64 inputs only)

Float inputs consumed by a Quant op are generated as quant-representable
values: uniform int8 q in [-128, 127) mapped back through the op's
power-of-2 scale (q / 2**scale), so the quantized data never saturates.

Also prints (to stdout) a TSV of `name<TAB>nbytes` per input, in order, so the
caller can compute firmware input addresses.
"""
import argparse
import os
import re
import struct
import sys

import numpy as np

import parse_model_bin

ALIGN = 16

GATHER_INDEX_DTYPES = ("int16", "int32", "int64")
FLOAT_DTYPES = ("float16", "float32", "float64")


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def align_up(n, a):
    return (n + a - 1) // a * a


def gen_array(dtype, shape, rng):
    if dtype in ("int8", "int16", "int32", "int64"):
        a = rng.integers(-128, 128, size=shape, dtype=np.int64)
        return a.astype({"int8": np.int8, "int16": np.int16,
                         "int32": np.int32, "int64": np.int64}[dtype])
    if dtype in ("uint8", "uint16", "uint32", "uint64"):
        a = rng.integers(0, 256, size=shape, dtype=np.int64)
        return a.astype({"uint8": np.uint8, "uint16": np.uint16,
                         "uint32": np.uint32, "uint64": np.uint64}[dtype])
    if dtype in ("float16", "float32", "float64"):
        a = rng.uniform(-128.0, 128.0, size=shape)
        return a.astype({"float16": np.float16, "float32": np.float32,
                         "float64": np.float64}[dtype])
    if dtype == "bool":
        return rng.integers(0, 2, size=shape, dtype=np.bool_)
    # fallback (unknown dtype): fill with bytes
    return rng.integers(-128, 128, size=shape, dtype=np.int8)


def gather_index_vocab(graph, tensor_id, dtype):
    """Upper bound of the valid range [0, vocab) for a model input consumed as
    the indices of a Gather op, or None if the input has no such role."""
    consumer = graph.get("input_consumers", {}).get(tensor_id)
    if not consumer or consumer["type"] != "Gather" or consumer["index"] != 1:
        return None
    dims = graph["tensors"][consumer["inputs"][0]]["shape"]
    vocab = int(dims[consumer["axis"]])
    bits = {"int16": 15, "int32": 31, "int64": 63}[dtype]
    return vocab if 0 < vocab < (1 << bits) else None


def lstm_seq_length(graph, tensor_id):
    """Sequence length for a model input consumed as the sequence-lengths
    input (position 1) of an LSTMInt op, or None if the input has no such
    role."""
    consumer = graph.get("input_consumers", {}).get(tensor_id)
    if not consumer or consumer["type"] != "LSTMInt" or consumer["index"] != 1:
        return None
    dims = graph["tensors"][consumer["inputs"][0]]["shape"]
    seq_axis = 0 if consumer.get("layout", 0) == 0 else 1
    return int(dims[seq_axis])


def quant_scale(graph, tensor_id):
    """Power-of-2 scale exponent of a Quant op consuming a float model input
    (input position 0), or None if the input has no such role."""
    consumer = graph.get("input_consumers", {}).get(tensor_id)
    if not consumer or consumer["type"] != "Quant" or consumer["index"] != 0:
        return None
    return int(graph["tensors"][consumer["outputs"][0]]["scale"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="path to model.bin")
    ap.add_argument("--outdir", "-o", required=True,
                    help="directory to write inputs into")
    ap.add_argument("--seed", type=int, default=None,
                    help="random seed for reproducibility")
    args = ap.parse_args()

    info = parse_model_bin.parse(args.model)
    try:
        graph = parse_model_bin.parse_graph(args.model)
    except (ValueError, struct.error, IndexError, KeyError) as exc:
        print(f"warning: graph parse failed ({exc}); "
              f"using unconstrained random inputs", file=sys.stderr)
        graph = {}
    inputs = info["inputs"]
    if not inputs:
        print("error: model has no inputs", file=sys.stderr)
        return 1

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    all_bytes = bytearray()
    for inp in inputs:
        name = inp["name"]
        dtype = inp["dtype"]
        shape = inp["shape"]
        vocab = gather_index_vocab(graph, inp["tensor_id"], dtype) \
            if dtype in GATHER_INDEX_DTYPES else None
        if vocab is not None:
            arr = rng.integers(0, vocab, size=shape, dtype=np.int64).astype(dtype)
        else:
            seq_len = lstm_seq_length(graph, inp["tensor_id"]) \
                if dtype in GATHER_INDEX_DTYPES else None
            scale = quant_scale(graph, inp["tensor_id"]) \
                if dtype in FLOAT_DTYPES else None
            if seq_len is not None:
                arr = np.full(shape, seq_len, dtype=np.int64).astype(dtype)
            elif scale is not None:
                q = rng.integers(-128, 128, size=shape, dtype=np.int64)
                arr = (q.astype(np.float64) / (2.0 ** scale)).astype(dtype)
            else:
                arr = gen_array(dtype, shape, rng)
        raw = arr.tobytes()

        per_file = os.path.join(args.outdir, safe_name(name) + ".bin")
        with open(per_file, "wb") as fh:
            fh.write(raw)

        # 16-byte aligned append into the combined block
        pad = align_up(len(all_bytes), ALIGN) - len(all_bytes)
        all_bytes += b"\x00" * pad + raw
        print(f"{name}\t{len(raw)}")

    combined = os.path.join(args.outdir, "input_all.bin")
    with open(combined, "wb") as fh:
        fh.write(bytes(all_bytes))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
