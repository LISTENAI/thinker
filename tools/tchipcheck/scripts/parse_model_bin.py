#!/usr/bin/env python3
"""Parse a thinker10 model.bin and report its inputs (name, order, dtype, shape).

Reads only the serialized structures, matching the C runtime layouts in
executor/c_api/thinker_define.h and executor/include/thinker/thinker_type.h:

  tModelHeader  72 bytes  label_[16] crc32_ + 11 u32 offsets + reserved + u64 total_size
  tIOHeader     16 bytes  num_input_/num_output_/num_state_/name_length_ (u16 x4)
                          tensor_offset_/name_offset_ (u32 x2)
  tTensor       64 bytes  mem_(2) dtype_(2) mem_id_(4) scale_(4) zero_(4)
                          shape_(32) dptr_(8) layout_(1) reserved_(4)  [packed]

Input order is the tensor_id array order (io_offset + tensor_offset, num_input
int32s). Dynamic dims are already frozen to their packed max values.
"""
import argparse
import json
import struct
import sys

DtypeMap = {
    0x6602: ("float16", 2), 0x6604: ("float32", 4), 0x6608: ("float64", 8),
    0x6900: ("int4", 0.5), 0x6901: ("int8", 1), 0x6902: ("int16", 2),
    0x6904: ("int32", 4), 0x6908: ("int64", 8),
    0x7501: ("uint8", 1), 0x7502: ("uint16", 2), 0x7504: ("uint32", 4),
    0x7508: ("uint64", 8), 0x6201: ("bool", 1),
}


def parse(path):
    with open(path, "rb") as fh:
        d = fh.read()

    if len(d) < 72:
        raise ValueError(f"file too small for tModelHeader: {len(d)} bytes")
    if d[:9] != b"thinker10":
        raise ValueError("not a thinker10 model (bad label)")

    # tModelHeader
    (crc32_, memory_offset, tensor_offset, scalar_offset, op_offset,
     io_offset, state_offset, debug_offset, shape_infer_offset, param_offset,
     dma_offset, reserved, total_size) = struct.unpack_from("<IIIIIIIIIIIIQ", d, 16)

    # tIOHeader
    num_input, num_output, num_state, name_length, tensor_off, name_off = \
        struct.unpack_from("<HHHHII", d, io_offset)

    # input tensor ids (order = input order)
    ids = struct.unpack_from(f"<{num_input}i", d, io_offset + tensor_off)

    # names
    names = []
    for i in range(num_input):
        base = io_offset + name_off + i * name_length
        names.append(d[base:base + name_length].split(b"\0", 1)[0].decode("utf-8", "replace"))

    # tensor list header
    t_count, t_elem_size, t_header_size, t_offset = \
        struct.unpack_from("<IIII", d, tensor_offset)
    tensor_base = tensor_offset + t_offset

    inputs = []
    for i, tid in enumerate(ids):
        base = tensor_base + tid * t_elem_size
        dtype = struct.unpack_from("<H", d, base + 2)[0]
        ndim = struct.unpack_from("<I", d, base + 16)[0]
        dims = list(struct.unpack_from("<7I", d, base + 20))[:ndim]
        name, elem_size = DtypeMap.get(dtype, ("unknown", 1))
        numel = 1
        for x in dims:
            numel *= x
        nbytes = numel * elem_size
        if name == "int4":
            nbytes = numel // 2
        inputs.append({
            "name": names[i],
            "tensor_id": tid,
            "dtype": name,
            "dtype_code": dtype,
            "elem_size": elem_size,
            "shape": dims,
            "numel": numel,
            "nbytes": int(nbytes),
        })

    return {
        "label": d[:9].decode(),
        "crc32": crc32_,
        "total_size": total_size,
        "num_input": num_input,
        "num_output": num_output,
        "reserved": reserved,
        "inputs": inputs,
    }


def parse_graph(path):
    """Parse the serialized operator graph of a thinker10 model.bin.

    Layouts mirror the C structs in executor/include/thinker/thinker_type.h
    and executor/core/operator_attrs.h (tTensorList, tOperatorList,
    tOperator, GatherAttrs{i8 axis}).

    Returns a dict:
      tensors: dict[tensor_id] -> {"shape": [...], "dtype_code": int,
                                    "scale": float}
      input_consumers: dict[input_tensor_id] -> {
          "type": op type name,
          "index": position of the input within the op inputs,
          "inputs": [op input tensor ids],
          "outputs": [op output tensor ids],
          "axis": Gather axis resolved to >= 0 (Gather consumers only),
          "layout": LSTMInt data layout (LSTMInt consumers only),
      }
    where the consumer is the first op (in serialized order) that consumes
    each model input.
    """
    with open(path, "rb") as fh:
        d = fh.read()

    if len(d) < 72:
        raise ValueError(f"file too small for tModelHeader: {len(d)} bytes")
    if d[:9] != b"thinker10":
        raise ValueError("not a thinker10 model (bad label)")

    (crc32_, memory_offset, tensor_offset, scalar_offset, op_offset,
     io_offset, state_offset, debug_offset, shape_infer_offset, param_offset,
     dma_offset, reserved, total_size) = struct.unpack_from("<IIIIIIIIIIIIQ", d, 16)

    t_count, t_elem_size, t_header_size, t_offset = \
        struct.unpack_from("<IIII", d, tensor_offset)
    tensor_base = tensor_offset + t_offset

    (op_count, type_count, type_length, header_size, type_off, op_off,
     op_size) = struct.unpack_from("<HHBBHII", d, op_offset)
    op_base = op_offset + op_off
    type_base = op_offset + type_off

    types = [d[type_base + i * type_length: type_base + (i + 1) * type_length]
             .split(b"\0", 1)[0].decode("utf-8", "replace")
             for i in range(type_count)]

    num_input, num_output, num_state, name_length, io_tensor_off, io_name_off = \
        struct.unpack_from("<HHHHII", d, io_offset)
    input_ids = struct.unpack_from(f"<{num_input}i", d, io_offset + io_tensor_off)

    tensors = {}
    for tid in range(t_count):
        base = tensor_base + tid * t_elem_size
        ndim = struct.unpack_from("<I", d, base + 16)[0]
        tensors[tid] = {
            "shape": list(struct.unpack_from("<7I", d, base + 20))[:ndim],
            "dtype_code": struct.unpack_from("<H", d, base + 2)[0],
            "scale": struct.unpack_from("<f", d, base + 8)[0],
        }

    input_consumers = {}
    p = 0
    visited = 0
    while p < op_size and visited < op_count:
        base = op_base + p
        (op_id, attr_off, tens_off, sc_off, total, ni, no, nt, ns) = \
            struct.unpack_from("<HHHHHHHBB", d, base)
        tids = struct.unpack_from(f"<{ni + no}i", d, base + tens_off)
        ins = tids[:ni]
        outs = list(tids[ni:])
        for pos, t in enumerate(ins):
            if t in input_ids and t not in input_consumers:
                entry = {"type": types[op_id], "index": pos,
                         "inputs": list(ins), "outputs": outs}
                if types[op_id] == "Gather":
                    axis = struct.unpack_from("<b", d, base + attr_off)[0]
                    if axis < 0:
                        axis += len(tensors[ins[0]]["shape"])
                    entry["axis"] = axis
                elif types[op_id] == "LSTMInt":
                    # LstmIntAttrs: u16 direction, u16 hidden_size,
                    # u16 input_size, u8 layout (0: seq axis 0, 1: seq axis 1)
                    entry["layout"] = struct.unpack_from(
                        "<B", d, base + attr_off + 6)[0]
                input_consumers[t] = entry
        if total <= 0:
            break
        p += total
        visited += 1

    return {"tensors": tensors, "input_consumers": input_consumers}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="path to model.bin")
    ap.add_argument("--output", "-o", help="write JSON to file (default: stdout)")
    args = ap.parse_args()

    try:
        info = parse(args.model)
    except (ValueError, struct.error, IndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(info, indent=2)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
