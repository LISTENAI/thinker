# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved. 
# Created by leifang on 2022.09.31

import math
import time
import copy
from typing import List, Dict, Tuple, Optional

from ..devices import Device
from ..xsympy import is_sympy
from ..graph import Graph, GraphEntry
from ..graph_optimizer import op_split
from ..graph_optimizer.height_region_split import (
    deduplicate_packed_constants, find_height_regions, plan_height_region,
    plan_height_region_count, region_from_overflow, rewrite_height_region,
)
from ..graph_optimizer.cross_layer_metrics import (
    compute_metrics, region_benefit, should_split,
)
from ..graph_optimizer.cross_layer_search import (
    CrossLayerReport,
)
from ..enum_defines import MemType, DevType, Colors, MemoryConfig, ALIGN16
from ..generate_report import generate_memory_report
from ..save_model import save_to_onnx_model
from .memory import DMA_BUFFER_PREFIX, WORKSPACE_NAME, dma_weight_size, memory_plan
from .memory_cross_section import analyze_cross_sections, export_runtime_buffers
from .placement_constraints import (
    INPLACE_OP_TYPES, detect_forced_placements, inplace_group,
    op_hard_supports_psram_input, op_hard_supports_psram_output,
)

AUTO_LARGE_SHARED_MEMORY_THRESHOLD = 640 * 1024
AUTO_FALLBACK_SHARED_MEMORY_THRESHOLD = 64 * 1024
AUTO_PLACEMENT_LIMIT = 12


def _log_hardware_stage(stage: str, status: str, **fields) -> None:
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    suffix = f" {details}" if details else ""
    print(f"[HARDWARE_ADAPT] stage={stage} status={status}{suffix}")


def _validate_hardware_config(device: Device, memory_config: MemoryConfig) -> None:
    positive_values = {
        "conv_tile_activate": device.conv_tile_activate,
        "conv_tile_weight": device.conv_tile_weight,
        "matmul_tile_left": device.matmul_tile_left,
        "matmul_tile_right": device.matmul_tile_right,
    }
    non_negative_values = {
        "sram_size": device.sram_size,
        "psram_size": device.psram_size,
    }
    if not memory_config.auto_tune_thresholds:
        non_negative_values.update({
            "conv_weight_threshold": memory_config.conv_weight_threshold,
            "conv_activate_threshold": memory_config.conv_activate_threshold,
            "matmul_threshold": memory_config.matmul_threshold,
            "shared_memory_threshold": memory_config.shared_memory_threshold,
        })
    for name, value in positive_values.items():
        if not isinstance(value, int) or value <= 0:
            raise ValueError(
                "Hardware adaptation configuration invalid: "
                f"platform={device.name} parameter={name} value={value} "
                "requirement=value > 0 stage=configuration_validation"
            )
    for name, value in non_negative_values.items():
        if not isinstance(value, int) or value < 0:
            raise ValueError(
                "Hardware adaptation configuration invalid: "
                f"platform={device.name} parameter={name} value={value} "
                "requirement=value >= 0 stage=configuration_validation"
            )


def _runtime_memory_usage(memory_planer) -> Dict[MemType, int]:
    return {
        MemType.SHARE_MEM: sum(
            memory_planer.mem_sizes.get(MemType.SHARE_MEM.value, [])
        ),
        MemType.PSRAM: sum(
            memory_planer.mem_sizes.get(MemType.PSRAM.value, [])
        ),
    }


def _special_memory_sizes(memory_planer) -> Dict[str, int]:
    sizes = {WORKSPACE_NAME: 0, DMA_BUFFER_PREFIX: 0}
    for context in getattr(memory_planer, "entry_ctx_list", []):
        if context.entry.name.startswith(DMA_BUFFER_PREFIX):
            sizes[DMA_BUFFER_PREFIX] += int(context.nbytes)
        elif context.entry.name.startswith(WORKSPACE_NAME):
            sizes[WORKSPACE_NAME] += int(context.nbytes)
    return sizes


def _memory_plan_summary(memory_planer) -> Dict[str, object]:
    summary = {
        "share_mem_peak": sum(memory_planer.mem_sizes.get(MemType.SHARE_MEM.value, [])),
        "psram_peak": sum(memory_planer.mem_sizes.get(MemType.PSRAM.value, [])),
        "largest_tensor": "none",
    }
    tensor_contexts = [
        context for context in getattr(memory_planer, "entry_ctx_list", [])
        if not context.entry.name.startswith(DMA_BUFFER_PREFIX)
        and not context.entry.name.startswith(WORKSPACE_NAME)
    ]
    if tensor_contexts:
        largest = max(tensor_contexts, key=lambda context: context.nbytes)
        summary["largest_tensor"] = (
            f"name:{largest.entry.name},size:{largest.nbytes},"
            f"mem:{largest.entry.tensor.mem_type.name},"
            f"life:{largest.life_begin}-{largest.life_end}"
        )
    return summary


def _analyze_graph_structure(graph: Graph, large_threshold: int) -> Dict[str, object]:
    """Collect operator pressure before threshold search starts."""
    summary = {
        "has_conv": False,
        "large_conv_weights": [],
        "large_conv_io": [],
        "has_matmul": False,
        "large_matmul_left": [],
        "large_matmul_right": [],
        "large_intermediates": [],
    }
    conv_types = {"Conv1dInt", "Conv2dInt", "ConvTranspose2dInt"}
    matmul_types = {"LinearInt", "BmmInt"}
    for node in graph.nodes.values():
        input_sizes = [_tensor_nbytes(entry, graph) for entry in node.inputs]
        output_sizes = [_tensor_nbytes(entry, graph) for entry in node.outputs]
        if node.op_type in conv_types:
            summary["has_conv"] = True
            if len(input_sizes) > 1 and input_sizes[1] > large_threshold:
                summary["large_conv_weights"].append((node.name, input_sizes[1]))
            if any(size > large_threshold for size in input_sizes[:1] + output_sizes):
                summary["large_conv_io"].append((node.name, max(input_sizes[:1] + output_sizes)))
        if node.op_type in matmul_types:
            summary["has_matmul"] = True
            if input_sizes and input_sizes[0] > large_threshold:
                summary["large_matmul_left"].append((node.name, input_sizes[0]))
            if len(input_sizes) > 1 and input_sizes[1] > large_threshold:
                summary["large_matmul_right"].append((node.name, input_sizes[1]))
        for entry, size in zip(node.outputs, output_sizes):
            if size > large_threshold:
                summary["large_intermediates"].append((entry.name, size))
    return summary


def _parse_memory(s:str) -> Dict[str, Tuple[int]]:
    dynamic_memory = dict()
    if s is None:
        return dynamic_memory
    s1 = s.split(",")
    for i in range(len(s1)):
      s2 = s1[i].split(":")
      assert len(s2) == 2, f"{s1[i]}"
      assert s2[1].lower() in {'psram', 'share-mem', 'flash'}, f"{s1[i]}"
      dynamic_memory[s2[0]] = s2[1]
    return dynamic_memory

def _get_next_id(threshold: List[int]) -> int:
    begin = len(threshold)
    end = 0
    for i in range(len(threshold) - 1):
        if (threshold[i] != 0) and (threshold[i + 1] == 0):
            begin = i
        elif (threshold[i] == 0) and (threshold[i + 1] != 0):
            end = i + 1
            break
    if begin >= end:
        return None
    else:
        return (end + begin) // 2

def _judge_end(threshold: List[int]) -> int:
    for i in range(len(threshold) - 1):
        if threshold[i] == 1 and threshold[i + 1] == -1:
            return i
    return None


def _tensor_nbytes(entry: GraphEntry, graph: Graph) -> int:
    """Return the same aligned size used by MemoryPlaner for an entry."""
    size = entry.tensor.size * float(entry.tensor.bits)
    if is_sympy(size):
        size = size.subs({symbol: graph.dynamic_args_max[symbol.name]
                          for symbol in size.free_symbols
                          if symbol.name in graph.dynamic_args_max})
        if size.free_symbols:
            raise ValueError(f"Unresolved tensor size: {entry.name}: {size}")
    return ALIGN16(math.ceil(float(size)))

def _split_graph(graph: Graph, device: Device, memory_config: MemoryConfig, is_dump: bool,
                 split_policy: Dict[str, Dict[str, int]] = None) -> Tuple[Graph, bool]:
    return op_split(
        graph, False, is_dump, memory_config.conv_weight_threshold,
        memory_config.conv_activate_threshold, memory_config.matmul_threshold,
        device.conv_tile_activate,
        device.conv_tile_weight,
        device.matmul_tile_left,
        device.matmul_tile_right,
        split_policy,
    )


def _prepare_graph(graph: Graph) -> Graph:
    graph.init_tensor()
    graph.update()
    return graph


def _bind_graph_memory(graph: Graph, device: Device, memory_config: MemoryConfig) -> Graph:
    storage_location = dict(memory_config.storage_location)
    for name, location in detect_forced_placements(graph, device).items():
        storage_location.setdefault(name, location)
    return _graph_bind_device(
        graph,
        device,
        storage_location,
        memory_config.shared_memory_threshold,
    )


def _pack_graph(graph: Graph) -> Graph:
    graph.acquire_dynamic_shape()
    graph.pack_params()
    return graph


def _build_memory_plan(graph: Graph, dma_prefetch: bool):
    return memory_plan(graph, dma_prefetch)


def _tile_candidates(tile: int, capacity: int) -> List[int]:
    """Generate bounded integer multiples of one NPU tile capability."""
    upper = max(tile, capacity)
    return sorted({tile * multiple for multiple in (1, 2, 4) if tile * multiple <= upper})


def _auto_tune_configs(device: Device, memory_config: MemoryConfig, structure: Dict[str, object]) -> List[MemoryConfig]:
    candidates = []
    tile_values = {}
    if structure["has_conv"]:
        tile_values["conv_weight_threshold"] = _tile_candidates(device.conv_tile_weight, device.sram_size)
    if structure["has_conv"]:
        tile_values["conv_activate_threshold"] = _tile_candidates(device.conv_tile_activate, device.sram_size)
    if structure["has_matmul"]:
        tile_values["matmul_threshold"] = _tile_candidates(device.matmul_tile_left, device.sram_size)
    if not tile_values:
        tile_values["shared_memory_threshold"] = [AUTO_FALLBACK_SHARED_MEMORY_THRESHOLD]
    # Evaluate one threshold family at a time; this keeps the search bounded and
    # makes the selected change attributable to a single hardware capability.
    baseline = {
        "conv_weight_threshold": device.conv_tile_weight,
        "conv_activate_threshold": device.conv_tile_activate,
        "matmul_threshold": device.matmul_tile_left,
        "shared_memory_threshold": AUTO_FALLBACK_SHARED_MEMORY_THRESHOLD,
    }
    for name, values in tile_values.items():
        for value in values:
            config = MemoryConfig(
                dma_prefetch=True,
                memory=dict(memory_config.storage_location),
                conv_weight_threshold=baseline["conv_weight_threshold"],
                conv_activate_threshold=baseline["conv_activate_threshold"],
                matmul_threshold=baseline["matmul_threshold"],
                shared_memory_threshold=baseline["shared_memory_threshold"],
                auto_tune_thresholds=False,
            )
            setattr(config, name, value)
            candidates.append(config)
    return candidates


def _clone_search_graph(graph):
    # Avoid recursively copying the linked graph; recreate operators so packing
    # cannot mutate operator attributes or parameter arrays in the search input.
    candidate = graph.clone()
    for name in ("dynamic_args_max", "dynamic_args_opt", "dynamic_shape"):
        setattr(candidate, name, copy.deepcopy(getattr(graph, name)))
    for entry in candidate.entries.values():
        entry.tensor = copy.deepcopy(graph.entries[entry.name].tensor)
    for node in candidate.nodes.values():
        node.attrs = copy.deepcopy(node.attrs)
        node.op = None
    candidate.update()
    return candidate


def _placement_thresholds(graph, device, config):
    sizes = sorted({_tensor_nbytes(entry, graph) for entry in graph.entries.values()
                    if not entry.is_constant()
                    and entry.name not in config.storage_location
                    and _tensor_nbytes(entry, graph) <= device.sram_size})
    seeds = [AUTO_LARGE_SHARED_MEMORY_THRESHOLD,
             AUTO_FALLBACK_SHARED_MEMORY_THRESHOLD, 0]
    sizes = [size for size in sizes if size not in seeds]
    slots = AUTO_PLACEMENT_LIMIT - len(seeds)
    if len(sizes) > slots:
        sizes = [sizes[i * (len(sizes) - 1) // (slots - 1)] for i in range(slots)]
    return seeds + sizes


def _candidate_score(graph, plan, config):
    # Intermediate traffic and public I/O placement are separate priorities.
    # This estimates traffic, not execution time.
    accesses = total_bytes = 0
    io_bytes = resident_bytes = 0
    contexts = {ctx.entry.name: ctx for ctx in getattr(plan, "entry_ctx_list", [])}
    resident_storage = {}
    for entry in graph.entries.values():
        if entry.is_constant():
            continue
        size = _tensor_nbytes(entry, graph)
        if entry.tensor.mem_type == MemType.SHARE_MEM:
            ctx = contexts.get(entry.name)
            storage = ctx.share_id if ctx is not None else entry.name
            resident_storage[storage] = max(resident_storage.get(storage, 0), size)
        if entry.is_graph_input() or entry.is_graph_output():
            if entry.tensor.mem_type == MemType.PSRAM:
                io_bytes += size
            continue
        if entry.tensor.mem_type != MemType.PSRAM:
            continue
        count = int(entry.src_node is not None) + len(entry.dst_nodes)
        accesses += count
        total_bytes += count * _tensor_nbytes(entry, graph)
    prefetched_bytes = 0
    if config.dma_prefetch:
        for node in graph.nodes.values():
            if node.op_type in {"Conv1dInt", "Conv2dInt", "ConvTranspose2dInt", "LinearInt",
                                "LSTMInt", "GRUInt", "LayerNormInt"}:
                prefetched_bytes += sum(ALIGN16(entry.tensor.data.nbytes) for entry in node.inputs
                                        if entry.is_constant() and entry.tensor.mem_type != MemType.SHARE_MEM)
    usage = _runtime_memory_usage(plan)
    resident_bytes = sum(resident_storage.values())
    # Reward useful tensor residence, not scratch buffers or inflated pool blocks.
    return (len(graph.nodes), accesses, total_bytes, io_bytes, -resident_bytes, -prefetched_bytes,
             usage[MemType.SHARE_MEM], usage[MemType.PSRAM])


def _auto_tune_adaptation(graph, device, memory_config, is_dump):
    best = None
    require_dma_prefetch = (str(device.name).upper() == "VENUS"
                            and any(node.op_type == "LSTMInt" for node in graph.nodes.values()))
    base_threshold = max(device.conv_tile_activate, device.conv_tile_weight,
                         device.matmul_tile_left, device.matmul_tile_right)
    large_config = MemoryConfig(
        dma_prefetch=True, memory=dict(memory_config.storage_location),
        conv_weight_threshold=device.conv_tile_weight * 10,
        conv_activate_threshold=device.conv_tile_activate * 10,
        matmul_threshold=device.matmul_tile_left * 10,
        shared_memory_threshold=AUTO_LARGE_SHARED_MEMORY_THRESHOLD,
        auto_tune_thresholds=False,
    )
    structure = _analyze_graph_structure(graph, base_threshold * 10)
    _log_hardware_stage(
        "threshold_search", "analysis", has_conv=structure["has_conv"],
        has_matmul=structure["has_matmul"], venus_lstm=require_dma_prefetch,
    )
    # Automatic tuning remains fully usable with no manual fields.  When the
    # user did provide any memory setting, retain the complete manual
    # combination as a standalone baseline candidate; do not expand it into
    # placement/DMA variants and accidentally lose its exact semantics.
    manual_configs = []
    if memory_config.has_explicit_manual_config():
        manual_config = copy.deepcopy(memory_config)
        manual_config.auto_tune_thresholds = False
        manual_configs.append(manual_config)

    configs = [large_config] + _auto_tune_configs(device, memory_config, structure)
    seen = set()
    candidates = []
    for config in manual_configs:
        try:
            candidate_graph, candidate_plan, _ = _get_memory_plan(
                _clone_search_graph(graph), device, config, False
            )
            _validate_runtime_memory(candidate_plan, device)
            candidates.append(("evaluated", candidate_graph, candidate_plan, config))
        except Exception as exc:
            _log_hardware_stage(
                "threshold_search", "manual_baseline_failed", reason=repr(str(exc))
            )
    for config in configs:
        split_key = (config.conv_weight_threshold, config.conv_activate_threshold, config.matmul_threshold)
        if split_key in seen:
            continue
        seen.add(split_key)
        try:
            split_graph, _ = _split_graph(_clone_search_graph(graph), device, config, False)
            split_graph = _prepare_graph(split_graph)
        except Exception as exc:
            _log_hardware_stage("threshold_search", "split_failed", thresholds=split_key, reason=repr(str(exc)))
            continue
        for threshold in _placement_thresholds(split_graph, device, config):
            dma_options = (True,) if require_dma_prefetch else (True, False)
            for dma in dma_options:
                candidate = copy.deepcopy(config)
                candidate.shared_memory_threshold = threshold
                candidate.dma_prefetch = dma
                candidates.append(candidate)
    _log_hardware_stage("threshold_search", "budget", candidates=len(candidates),
                        placement_limit=AUTO_PLACEMENT_LIMIT)
    # Manual baseline entries already contain their evaluated graph/plan.
    for candidate_entry in candidates:
        if (isinstance(candidate_entry, tuple)
                and candidate_entry
                and candidate_entry[0] == "evaluated"):
            _, candidate_graph, candidate_plan, config = candidate_entry
            score = _candidate_score(candidate_graph, candidate_plan, config)
            if best is None or score < best[0]:
                best = (score, config, candidate_graph, candidate_plan)
            continue
        config = candidate_entry
        candidate_plan = None
        try:
            candidate_graph, candidate_plan, _ = _get_memory_plan(
                _clone_search_graph(graph), device, config, False
            )
            _validate_runtime_memory(candidate_plan, device)
        except Exception as exc:
            continue
        score = _candidate_score(candidate_graph, candidate_plan, config)
        if best is None or score < best[0]:
            best = (score, config, candidate_graph, candidate_plan)
    if best is None:
        raise RuntimeError("Automatic threshold search found no feasible configuration")
    _log_hardware_stage("threshold_search", "selected", score=best[0],
                        conv_weight=best[1].conv_weight_threshold,
                        conv_activate=best[1].conv_activate_threshold,
                        matmul=best[1].matmul_threshold,
                        shared_memory=best[1].shared_memory_threshold,
                        dma_prefetch=best[1].dma_prefetch)
    selected_graph, selected_plan = best[2:]
    if is_dump:
        selected_graph, selected_plan, _ = _get_memory_plan(
            _clone_search_graph(graph), device, best[1], True)
        _validate_runtime_memory(selected_plan, device)
        if _candidate_score(selected_graph, selected_plan, best[1]) != best[0]:
            raise RuntimeError("Automatic threshold selection did not reproduce")
    selected_plan.effective_memory_config = copy.deepcopy(best[1])
    return selected_graph, selected_plan


def _apply_cross_layer_split(graph: Graph, memory_config: MemoryConfig) -> Graph:
    """Split every splittable H-local chain by an explicit count or threshold.

    Runs before placement so the rewritten Slice/iqCat sub-graphs take part in
    memory binding and planning. Regions that cannot be legally tiled are left
    untouched.  Threshold-based decisions are gated on the benefit model.
    """
    regions = find_height_regions(graph)
    if not regions:
        _log_hardware_stage("cross_layer_split", "skipped", regions=0)
        return graph
    split_num = getattr(memory_config, "cross_layer_split_num", 0)
    threshold = (getattr(memory_config, "cross_layer_split_threshold", 0)
                 or memory_config.shared_memory_threshold)
    max_split_num = memory_config.cross_layer_max_split_num
    applied = 0
    for region in regions:
        try:
            if split_num > 0:
                spec = plan_height_region_count(region, split_num)
            else:
                spec = plan_height_region(region, threshold, max_split_num)
        except ValueError:
            continue
        if spec.split_num < 2:
            continue
        if split_num == 0 and not should_split(spec, threshold):
            continue
        graph = rewrite_height_region(graph, spec)
        applied += 1
    if applied:
        graph = deduplicate_packed_constants(graph)
        _log_hardware_stage("cross_layer_split", "applied", regions=len(regions),
                            split_regions=applied, split_num=split_num, threshold=threshold)
    else:
        _log_hardware_stage("cross_layer_split", "skipped", regions=len(regions))
    return graph


def _use_cross_layer_search(memory_config: MemoryConfig) -> bool:
    """Search thresholds unless the user fixed an explicit per-chain count."""
    return (memory_config.cross_layer_split_num == 0
            and memory_config.cross_layer_threshold_limit > 1)


def _feedback_evaluate(graph: Graph, device: Device, memory_config: MemoryConfig):
    """Place, pack and plan one candidate graph on an isolated clone."""
    candidate = _prepare_graph(_clone_search_graph(graph))
    candidate = _bind_graph_memory(candidate, device, memory_config)
    candidate = _pack_graph(candidate)
    plan = _build_memory_plan(candidate, memory_config.dma_prefetch)
    buffers = export_runtime_buffers(plan)
    metrics = compute_metrics(candidate, plan, device)
    return candidate, plan, buffers, metrics


def _overflow_anchor(buffers, sram_size):
    """Return ``(section, anchor_buffer)`` for the largest overflowing feature.

    The anchor is the biggest intermediate (``kind == "feature"``) tensor alive
    in the worst SHARE_MEM cross-section; workspace/dma/io buffers are skipped
    because they cannot be reduced by cross-layer H splitting.
    """
    sections = analyze_cross_sections(
        buffers, {MemType.SHARE_MEM: sram_size}).get(MemType.SHARE_MEM, [])
    if not sections:
        return None
    section = max(sections, key=lambda s: s.overflow)
    features = [buffer for buffer in section.active_buffers
                if buffer.kind == "feature" and buffer.tensor_name]
    if not features:
        return None
    anchor = max(features, key=lambda buffer: buffer.size)
    return section, anchor


def _reverse_split_num(anchor, section, sram_size, max_split_num):
    """``ceil(anchor / (sram - other_active))`` from the cross-section overflow."""
    other = section.demand - anchor.size
    room = sram_size - other
    if room <= 0 or anchor.size <= room:
        return 0
    split_num = math.ceil(anchor.size / room)
    return max(2, min(split_num, max_split_num))


def _search_cross_layer(graph: Graph, device: Device, memory_config: MemoryConfig,
                        is_dump: bool) -> Tuple[Graph, object]:
    """Pressure-feedback cross-layer search.

    The unsplit graph is measured first; if it already fits SRAM it is returned
    unchanged (rollback anchor). Otherwise the loop locates the worst SHARE_MEM
    cross-section, picks its largest feature tensor, reverse-computes a split
    count from the overflow, splits that interval, and re-plans until it fits or
    the trial/time budget is exhausted. Mirrors Moss's AutoSplit feedback loop.
    """
    report = CrossLayerReport()
    deadline = time.time() + memory_config.cross_layer_max_seconds

    def metrics_summary(metrics):
        return (f"share={metrics['share_used']}/{metrics['share_capacity']} "
                f"psram_mid={metrics['psram_mid']} "
                f"traffic={metrics['psram_traffic']} "
                f"repeat={metrics['weight_repeat_bytes']} nodes={metrics['node_count']}")

    baseline_graph, baseline_plan, _, baseline_metrics = _feedback_evaluate(
        graph, device, memory_config)
    report.baseline_metrics = baseline_metrics
    baseline_fits = baseline_metrics["share_used"] <= device.sram_size
    _log_hardware_stage("cross_layer_search", "baseline",
                        metrics=metrics_summary(baseline_metrics),
                        fits=baseline_fits)
    if baseline_fits:
        _log_hardware_stage("cross_layer_search", "selected", trials=0,
                            rolled_back=True, metrics=metrics_summary(baseline_metrics))
        return baseline_graph, baseline_plan

    incumbent = (baseline_metrics, baseline_graph, baseline_plan)
    current_graph = graph
    applied = 0
    trials = 0
    stop_reason = "budget"
    while trials < memory_config.cross_layer_max_trials and time.time() < deadline:
        trials += 1
        cand_graph, cand_plan, cand_buffers, cand_metrics = _feedback_evaluate(
            current_graph, device, memory_config)
        _log_hardware_stage("cross_layer_search", "eval", trial=trials,
                            metrics=metrics_summary(cand_metrics))
        if cand_metrics["share_used"] <= device.sram_size:
            incumbent = (cand_metrics, cand_graph, cand_plan)
            stop_reason = "fits"
            break
        overflow = _overflow_anchor(cand_buffers, device.sram_size)
        if overflow is None:
            stop_reason = "no_splittable_feature"
            break
        section, anchor = overflow
        anchor_entry = current_graph.entries.get(anchor.tensor_name)
        if anchor_entry is None:
            stop_reason = "anchor_not_found"
            break
        region = region_from_overflow(current_graph, anchor_entry)
        if region is None or region.output_height < 2:
            stop_reason = "no_region"
            break
        split_num = _reverse_split_num(anchor, section, device.sram_size,
                                       memory_config.cross_layer_max_split_num)
        if split_num < 2:
            stop_reason = "split_ineffective"
            break
        try:
            spec = plan_height_region_count(region, split_num)
        except ValueError:
            stop_reason = "plan_failed"
            break
        current_graph = rewrite_height_region(current_graph, spec)
        current_graph = deduplicate_packed_constants(current_graph)
        applied += 1
        _log_hardware_stage("cross_layer_search", "split", trial=trials,
                            anchor=anchor.tensor_name, split_num=split_num,
                            region_nodes=len(region.nodes),
                            anchor_bytes=anchor.size, overflow=section.overflow)
        if cand_metrics["share_used"] < incumbent[0]["share_used"]:
            incumbent = (cand_metrics, cand_graph, cand_plan)

    if incumbent is None or incumbent[0]["share_used"] > device.sram_size:
        raise MemoryError(
            f"{device.name} cross-layer search stopped ({stop_reason}) without "
            f"fitting SRAM ({baseline_metrics['share_used']} > {device.sram_size})")

    selected = incumbent
    report.trials = trials
    report.rolled_back = False
    _log_hardware_stage("cross_layer_search", "selected", trials=trials,
                        applied=applied, rolled_back=False,
                        metrics=metrics_summary(selected[0]))
    if is_dump:
        save_to_onnx_model(
            selected[1],
            f"./workspace/{selected[1].name}/model.ignore/8_graph_cross_layer_split.onnx")
    return selected[1], selected[2]


def _get_memory_plan(graph: Graph, device: Device, memory_config: MemoryConfig, is_dump: bool,
                     split_policy: Dict[str, Dict[str, int]] = None) \
    -> Tuple[Graph, Dict[int, List[int]], bool]:
    new_graph, is_linearint = _split_graph(graph, device, memory_config, is_dump, split_policy)
    new_graph = _prepare_graph(new_graph)
    if memory_config.cross_layer_split:
        if _use_cross_layer_search(memory_config):
            new_graph, memory_planer = _search_cross_layer(
                new_graph, device, memory_config, is_dump)
            return new_graph, memory_planer, is_linearint
        new_graph = _apply_cross_layer_split(new_graph, memory_config)
        if is_dump:
            save_to_onnx_model(
                new_graph,
                f"./workspace/{new_graph.name}/model.ignore/8_graph_cross_layer_split.onnx")
    new_graph = _bind_graph_memory(new_graph, device, memory_config)
    new_graph = _pack_graph(new_graph)
    memory_planer = _build_memory_plan(new_graph, memory_config.dma_prefetch)
    return new_graph, memory_planer, is_linearint


def _entry_group_supports_psram(graph: Graph, entry, platform) -> bool:
    """True when a tensor (and its inplace-aliased group) may live in PSRAM.

    A threshold spill only moves a tensor to PSRAM when every consumer can read
    PSRAM input and the producer (if any) can write PSRAM output.  This keeps
    tensors feeding hard SHARE_MEM-only operators (iqPad/LSTMInt/Gelu/...) in
    shared memory even when they exceed the shared-memory threshold, while still
    allowing soft/conditional spill candidates (e.g. ConvTranspose2dInt) to move
    to PSRAM so SHARE_MEM is not over-committed.
    """
    group = inplace_group(graph, entry.name)
    for name in group:
        member = graph.entries.get(name)
        if member is None:
            continue
        if not all(op_hard_supports_psram_input(node.op_type, platform)
                   for node in member.dst_nodes):
            return False
        if member.src_node is not None and not op_hard_supports_psram_output(
                member.src_node.op_type, platform):
            return False
    return True


def _graph_bind_device(graph: Graph, device: Device, dy_memory: Dict[str, Tuple[int]], threshold: int) -> Graph:

    platform = getattr(graph, "platform", None)
    for node in graph.nodes.values():
        if node.op_type not in device.supported_operators:
            raise ImportError(f"platform:{device._name} do not support {node.op_type}!")

        for i in range(len(node.inputs)):
            data_size = _tensor_nbytes(node.inputs[i], graph)
            if node.inputs[i].is_constant():
                if 'params' in dy_memory:
                    node.inputs[i].tensor.mem_type = MemType.from_str(MemType, dy_memory['params'])
                else:
                    node.inputs[i].tensor.mem_type = MemType.PSRAM
            elif node.inputs[i].name in dy_memory:
                node.inputs[i].tensor.mem_type = MemType.from_str(MemType, dy_memory[node.inputs[i].name])
            elif data_size > threshold and _entry_group_supports_psram(
                    graph, node.inputs[i], platform):
                node.inputs[i].tensor.mem_type = MemType.PSRAM
            elif node.inputs[i].tensor.mem_type == None:
                node.inputs[i].tensor.mem_type = MemType.SHARE_MEM

        for i in range(len(node.outputs)):
            data_size = _tensor_nbytes(node.outputs[i], graph)
            if node.outputs[i].name in dy_memory:
                node.outputs[i].tensor.mem_type = MemType.from_str(MemType, dy_memory[node.outputs[i].name])
            elif data_size > threshold and _entry_group_supports_psram(
                    graph, node.outputs[i], platform):
                node.outputs[i].tensor.mem_type = MemType.PSRAM
            elif node.outputs[i].tensor.mem_type == None:
                node.outputs[i].tensor.mem_type = MemType.SHARE_MEM

    _propagate_inplace_memory(graph)
    return graph


def _propagate_inplace_memory(graph: Graph) -> None:
    """Keep inplace ops' aliased input/output in a single memory type.

    A forced placement (memory repair spill, storage_location config, etc.) may
    move only one side of an inplace op (Reshape/Squeeze/Unsqueeze) to PSRAM,
    while the other stays SHARE_MEM.  Since the two share one buffer they must
    agree; the spilled (PSRAM) side wins.
    """
    changed = True
    while changed:
        changed = False
        for node in graph.nodes.values():
            if node.op_type not in INPLACE_OP_TYPES:
                continue
            if not node.inputs or not node.outputs:
                continue
            in_tensor = node.inputs[0].tensor
            out_tensor = node.outputs[0].tensor
            if in_tensor.mem_type == out_tensor.mem_type:
                continue
            target = MemType.PSRAM if (
                in_tensor.mem_type == MemType.PSRAM
                or out_tensor.mem_type == MemType.PSRAM) else in_tensor.mem_type
            in_tensor.mem_type = target
            out_tensor.mem_type = target
            changed = True


def _validate_runtime_memory(memory_plan, device: Device) -> None:
    """Validate only runtime pools; FLASH is immutable parameter storage."""
    usage = _runtime_memory_usage(memory_plan)
    limits = {
        MemType.SHARE_MEM: device.sram_size,
        MemType.PSRAM: device.psram_size,
    }
    overflow = [
        f"{memory_type.name} required={usage[memory_type]} "
        f"capacity={limits[memory_type]}"
        for memory_type in (MemType.SHARE_MEM, MemType.PSRAM)
        if usage[memory_type] > limits[memory_type]
    ]
    if overflow:
        raise MemoryError(
            f"{device.name} runtime memory capacity exceeded: "
            + "; ".join(overflow)
        )


def _runtime_memory_overflow(memory_plan, device: Device) -> List[str]:
    """Return the list of overflow descriptions without raising.

    Reuses the same usage/limit computation as _validate_runtime_memory so the
    caller can persist the report before surfacing the error.
    """
    usage = _runtime_memory_usage(memory_plan)
    limits = {
        MemType.SHARE_MEM: device.sram_size,
        MemType.PSRAM: device.psram_size,
    }
    return [
        f"{memory_type.name} required={usage[memory_type]} "
        f"capacity={limits[memory_type]}"
        for memory_type in (MemType.SHARE_MEM, MemType.PSRAM)
        if usage[memory_type] > limits[memory_type]
    ]

def adapt_graph_to_hardware(graph: Graph, device: Device, memory_config: MemoryConfig, is_dump: bool) \
    -> Tuple[Graph, Dict[int, List[int]]]:

    try:
        _validate_hardware_config(device, memory_config)
    except Exception as exc:
        _log_hardware_stage("configuration_validation", "failed", error=type(exc).__name__)
        raise
    if memory_config.auto_tune_thresholds:
        _log_hardware_stage("hardware_adapt", "auto", platform=device.name)
        new_graph, memory_planer = _auto_tune_adaptation(
            graph, device, memory_config, is_dump
        )
    else:
        _log_hardware_stage(
            "hardware_adapt", "specified", conv_weight=memory_config.conv_weight_threshold,
            conv_activate=memory_config.conv_activate_threshold,
            matmul=memory_config.matmul_threshold,
            shared_memory=memory_config.shared_memory_threshold,
            dma_prefetch=memory_config.dma_prefetch,
        )
        new_graph, memory_planer, _ = _get_memory_plan(graph, device, memory_config, is_dump)
    usage = _runtime_memory_usage(memory_planer)
    limits = {MemType.SHARE_MEM: device.sram_size, MemType.PSRAM: device.psram_size}
    special = _special_memory_sizes(memory_planer)
    summary = _memory_plan_summary(memory_planer)
    _log_hardware_stage(
        "runtime_memory_validation", "usage",
        share_mem=usage[MemType.SHARE_MEM],
        share_capacity=limits[MemType.SHARE_MEM],
        share_remaining=limits[MemType.SHARE_MEM] - usage[MemType.SHARE_MEM],
        psram=usage[MemType.PSRAM],
        psram_capacity=limits[MemType.PSRAM],
        psram_remaining=limits[MemType.PSRAM] - usage[MemType.PSRAM],
        workspace=special[WORKSPACE_NAME],
        dma_buffer=special[DMA_BUFFER_PREFIX],
        largest_tensor=summary["largest_tensor"],
    )
    print(f"{Colors.GREEN}5.1 adapt the computation graph to hardware passed{Colors.RESET}")

    if is_dump:
        try:
            generate_memory_report(
                graph.name, memory_planer,
                memory_limits={MemType.SHARE_MEM: device.sram_size,
                               MemType.PSRAM: device.psram_size})
            print(f"{Colors.GREEN}5.2 memory report generated{Colors.RESET}")
        except Exception as exc:
            print(f"{Colors.YELLOW}5.2 memory report generated skipped: {exc}{Colors.RESET}")

    overflow = _runtime_memory_overflow(memory_planer, device)
    if overflow:
        _log_hardware_stage("runtime_memory_validation", "failed", error="MemoryError")
        print(f"{Colors.YELLOW}5.3 memory capacity check failed: "
              + "; ".join(overflow) + f"{Colors.RESET}")
        raise MemoryError(
            f"{device.name} runtime memory capacity exceeded: "
            + "; ".join(overflow))
    print(f"{Colors.GREEN}5.3 memory capacity check passed{Colors.RESET}")
    return new_graph, memory_planer


__all__ = ["adapt_graph_to_hardware"]
