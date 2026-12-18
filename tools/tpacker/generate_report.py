# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved.
# Created by leifang on 2022.09.31

import os
import getpass
import datetime
import math
import hashlib
from typing import Dict
from glob import glob
from .enum_defines import MemType, ALIGN16, Colors

def clean_invalid_files():
    """Clean up invalid files in the temporary directory."""
    temp_dir = os.path.join(os.getcwd(), 'model.ignore')
    if os.path.exists(temp_dir):
        for file_path in glob(os.path.join(temp_dir, '*')):
            if os.path.isfile(file_path):
                os.unlink(file_path)


def _tensor_color(name):
    h = hashlib.md5(str(name).encode()).hexdigest()
    return (0.35 + 0.65 * int(h[0:2], 16) / 255.0,
            0.35 + 0.65 * int(h[2:4], 16) / 255.0,
            0.35 + 0.65 * int(h[4:6], 16) / 255.0)


def _entry_abbr_map(memory_plan):
    """Unified abbreviations shared by the layout plot and the text report.

    Inputs are "IN_<n>", outputs "OU_<n>", workspace buffers "W_<n>", DMA
    buffers "D_<n>" (same index as the runtime tDMA list) and every other
    entry a plain increasing number, all assigned in entry_ctx_list order.
    """
    from .graph_analysis.memory import DMA_BUFFER_PREFIX, WORKSPACE_NAME

    abbr = {}
    ws_idx = 0
    dma_idx = 0
    in_idx = 0
    out_idx = 0
    other_idx = 0
    for ctx in memory_plan.entry_ctx_list:
        name = ctx.entry.name
        if name.startswith(DMA_BUFFER_PREFIX):
            abbr[name] = f"D_{dma_idx}"
            dma_idx += 1
        elif name.startswith(f"{WORKSPACE_NAME}_"):
            abbr[name] = f"W_{ws_idx}"
            ws_idx += 1
        elif ctx.entry.is_graph_input():
            abbr[name] = f"IN_{in_idx}"
            in_idx += 1
        elif ctx.entry.is_graph_output():
            abbr[name] = f"OU_{out_idx}"
            out_idx += 1
        else:
            abbr[name] = str(other_idx)
            other_idx += 1
    return abbr


def _draw_block_labels(ax, labels):
    """Label every block: when the block is taller than it is wide (in
    display pixels) the text is rotated 90 degrees, otherwise it is drawn
    horizontally."""
    renderer = ax.get_figure().canvas.get_renderer()

    # Data units per display pixel for each axis (x and y scales differ).
    xlim0, xlim1 = ax.get_xlim()
    ylim0, ylim1 = ax.get_ylim()
    axes_bbox = ax.get_window_extent(renderer=renderer)
    x_scale = (xlim1 - xlim0) / axes_bbox.width
    y_scale = (ylim1 - ylim0) / axes_bbox.height

    for x0, w, y0, h, label in labels:
        rotation = 90 if (h / y_scale) > (w / x_scale) else 0
        ax.text(x0 + w / 2, y0 + h / 2, label, ha="center", va="center",
                fontsize=6, rotation=rotation)


def _draw_runtime_blocks(ax, memory_plan, mem_type_value, mem_type_name):
    """Draw the runtime tensor layout of one memory type onto an axis.

    Each runtime tensor is drawn at its solver-assigned absolute offset,
    spanning its [life_begin, life_end] (inclusive) along the x axis.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection

    total_height = sum(memory_plan.mem_sizes.get(mem_type_value, []))
    if total_height == 0:
        return None

    abbr_map = _entry_abbr_map(memory_plan)

    # Collect runtime tensors (non-constant, solver-assigned), dedup
    # in-place aliases by (offset, life_begin, life_end, nbytes).
    seen = set()
    rects = []
    for ctx in memory_plan.entry_ctx_list:
        tensor = ctx.entry.tensor
        if tensor is None or tensor.data is not None:
            continue
        if tensor.mem_type.value != mem_type_value:
            continue
        if not ctx.is_runtime:
            continue
        key = (ctx.offset, ctx.life_begin, ctx.life_end, ctx.nbytes)
        if key in seen:
            continue
        seen.add(key)
        name = ctx.entry.name
        label = abbr_map.get(name, "")
        rects.append((ctx.life_begin, ctx.life_end - ctx.life_begin + 1,
                      ctx.offset, ctx.nbytes, name, label))

    patches = []
    facecolors = []
    labels = []
    for x0, w, y0, h, name, label in rects:
        patches.append(Rectangle((x0, y0), w, h))
        facecolors.append(_tensor_color(name))
        labels.append((x0, w, y0, h, label))
    pc = PatchCollection(patches, facecolors=facecolors, edgecolors="black",
                         linewidths=0.4)
    ax.add_collection(pc)

    # Axis limits must be set before label placement so that text sizes
    # measured in data coordinates are meaningful.
    life_max = max((r[0] + r[1] for r in rects), default=1)
    ax.set_ylim(0, max(total_height, 1))
    ax.set_xlim(0, life_max)

    _draw_block_labels(ax, labels)

    ax.set_ylabel(f"{mem_type_name} offset")

    ax.grid(axis="y", linestyle=":", alpha=0.6)

    return total_height


def _generate_memory_layout(memory_plan, png_path, memory_limits=None):
    """Render the block layout of the memory plan to a PNG image.

    When memory_limits (a mapping of MemType.value -> capacity) is provided, a
    red dashed line marking the capacity is drawn on any subplot whose total
    block size exceeds its limit.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.transforms as transforms

    psram_blocks = memory_plan.mem_sizes.get(MemType.PSRAM.value, [])
    sram_blocks = memory_plan.mem_sizes.get(MemType.SHARE_MEM.value, [])

    has_psram = bool(psram_blocks)
    has_sram = bool(sram_blocks)
    nrows = (1 if has_psram else 0) + (1 if has_sram else 0)
    if nrows == 0:
        return

    memory_limits = memory_limits or {}

    fig, axes = plt.subplots(nrows, 1, figsize=(16, 6 * nrows),
                             sharex=True, squeeze=False)
    axes = [a for row in axes for a in row]

    row = 0
    max_upper = 1
    if has_psram:
        _draw_runtime_blocks(axes[row], memory_plan, MemType.PSRAM.value,
                             "PSRAM")
        axes[row].set_title(f"PSRAM  total = {sum(psram_blocks)} bytes")
        limit = memory_limits.get(MemType.PSRAM)
        if limit is not None and sum(psram_blocks) > limit:
            axes[row].axhline(limit, color="red", linestyle="--", linewidth=1.5)
            trans = transforms.blended_transform_factory(
                axes[row].transAxes, axes[row].transData)
            axes[row].text(0.5, limit, str(limit), color="red", fontsize=8,
                           ha="center", va="center", transform=trans,
                           bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                           zorder=3)
        max_upper = max(max_upper, _max_life_end(memory_plan, MemType.PSRAM.value))
        row += 1
    if has_sram:
        _draw_runtime_blocks(axes[row], memory_plan, MemType.SHARE_MEM.value,
                             "SHARE_MEM")
        axes[row].set_title(f"SHARE_MEM  total = {sum(sram_blocks)} bytes")
        limit = memory_limits.get(MemType.SHARE_MEM)
        if limit is not None and sum(sram_blocks) > limit:
            axes[row].axhline(limit, color="red", linestyle="--", linewidth=1.5)
            trans = transforms.blended_transform_factory(
                axes[row].transAxes, axes[row].transData)
            axes[row].text(0.5, limit, str(limit), color="red", fontsize=8,
                           ha="center", va="center", transform=trans,
                           bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                           zorder=3)
        axes[row].set_xlabel("lifecycle")
        max_upper = max(max_upper, _max_life_end(memory_plan, MemType.SHARE_MEM.value))
        row += 1

    axes[-1].set_xlim(0, max_upper)
    fig.subplots_adjust(left=0.08, right=0.92, top=0.94, bottom=0.08,
                        hspace=0.4)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)


def _max_life_end(memory_plan, mem_type_value):
    mx = 1
    for ctx in memory_plan.entry_ctx_list:
        tensor = ctx.entry.tensor
        if tensor is None or tensor.data is not None:
            continue
        if tensor.mem_type.value != mem_type_value:
            continue
        if not ctx.is_runtime:
            continue
        mx = max(mx, ctx.life_end + 1)
    return mx


def generate_memory_report(model: str, memory_plan: Dict, memory_limits=None):
    """Generate a memory usage report for the model.
    
    Args:
        model (str): Model basename (with or without the .onnx suffix)
        memory_plan (Dict): Memory allocation plan containing tensor contexts
        memory_limits (Dict): Optional MemType.value -> capacity mapping used to
            draw capacity lines on the layout plot.
    """
    file_name = model.split('/')[-1]
    if file_name.endswith(".onnx"):
        file_name = file_name[:-5]
    report_file = f"./workspace/{file_name}/{file_name}_memory_report.txt"

    abbr_map = _entry_abbr_map(memory_plan)
    
    with open(report_file, "w") as fp:
        fp.write(f"Generated by {getpass.getuser()} in {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        fp.write("=" * 126 + "\n")
        fp.write(f"|{'*' * 52} memory plan result {'*' * 52}|\n")
        fp.write("=" * 126 + "\n\n")
        
        memory_types = set()
        for ctx in memory_plan.entry_ctx_list:
            tensor = ctx.entry.tensor
            if tensor and tensor.data is not None:
                memory_types.add(tensor.mem_type)
        
        for mem_type in memory_types:
            params_buff = b""
            for ctx in memory_plan.entry_ctx_list:
                tensor = ctx.entry.tensor
                if tensor and tensor.data is not None and tensor.mem_type == mem_type:
                    t = tensor.data
                    offset = ALIGN16(len(t.tobytes()))
                    params_buff += t.tobytes() + b"\0" * (offset - len(t.tobytes()))
            
            fp.write(f"|{mem_type:<48} total size: {len(params_buff):<64}|\n")
            fp.write("-" * 126 + "\n")
            fp.write(f"|{len(params_buff)} (-1) " + " " * 3 + "|\n")
            fp.write("-" * 126 + "\n")
            fp.write("|tensor name" + " " * 38 + "abbr" + " " * 7 +
                     "offset" + " " * 9 + 
                     "life begin" + " " * 6 + "life end" + " " * 13 + 
                     "tensor size" + " " * 9 + "|\n")
            fp.write("-" * 126 + "\n")
            
            for ctx in memory_plan.entry_ctx_list:
                tensor = ctx.entry.tensor
                if tensor and tensor.data is not None and tensor.mem_type == mem_type:
                    life_end = "INF" if math.isinf(ctx.life_end) else ctx.life_end
                    fp.write(f"|{ctx.entry.name:<48} {abbr_map.get(ctx.entry.name, ''):<12} {ctx.offset:<15} {ctx.life_begin:<15} {life_end:<20} {ctx.nbytes:<20}|\n")
            fp.write("-" * 126 + "\n\n")
        
        for k, v in memory_plan.mem_sizes.items():
            runtime_size = sum(v)
            fp.write("-" * 126 + "\n")
            fp.write(f"|MemType.{MemType(k).name:<50} total size: {runtime_size:<54}|\n")
            fp.write("-" * 126 + "\n")
            fp.write(" | ".join([f"{size} ({i})" for i, size in enumerate(v)]) + " |\n")
            fp.write("-" * 126 + "\n")
            fp.write("|tensor name" + " " * 38 + "abbr" + " " * 7 +
                     "offset" + " " * 9 + 
                     "life begin" + " " * 6 + "life end" + " " * 13 + 
                     "tensor size" + " " * 9 + "|\n")
            fp.write("-" * 126 + "\n")
            
            for ctx in memory_plan.entry_ctx_list:
                tensor = ctx.entry.tensor
                if tensor.mem_type.value == k and tensor.data is None:
                    fp.write(f"|{ctx.entry.name:<48} {abbr_map.get(ctx.entry.name, ''):<12} {ctx.offset:<15} {ctx.life_begin:<15} {ctx.life_end:<20} {ctx.nbytes:<20}|\n")
            fp.write("-" * 126 + "\n")
    
    try:
        _generate_memory_layout(
            memory_plan,
            f"./workspace/{file_name}/{file_name}_memory_layout.png",
            memory_limits=memory_limits)
    except Exception as e:
        print(f"{Colors.YELLOW}memory layout plot skipped: {e}{Colors.RESET}")

__all__ = ["clean_invalid_files", "generate_memory_report"]
