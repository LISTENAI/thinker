#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved.
# Created by leifang on 2025.09.31

import os
import json
import argparse
import sys
from typing import Dict, Optional, Tuple, List
from .enum_defines import MemType, Colors, MemoryConfig, ModelConfig, DeviceConfig
from .platform_utils import normalize_platform_name

def parse_boolean(value: str) -> bool:
    """Parse a string to a boolean value."""
    if isinstance(value, bool):
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif value.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def get_platform_list() -> List[str]:
    """获取所有支持的平台列表."""
    return ['venus', 'mars', 'arcs', 'venusA', 'venusa', 'VENUS', 'MARS', 'ARCS', 'VENUSA']

def parse_shape_config(s: str) -> Dict[str, Tuple[int]]:
    """Parse dynamic shapes configuration string into a dictionary."""
    dynamic_shape = {}
    if not s:
        return dynamic_shape
    for item in s.split(","):
        key, shape_str = item.split("=")
        shape = tuple(int(x) for x in shape_str.split(":"))
        if len(shape) == 1:
            shape = (1, shape[0], 1)
        elif len(shape) == 2:
            shape = (shape[0], shape[1], 1)
        dynamic_shape[key] = shape
    return dynamic_shape

def split_csv_string(s: str) -> List[str]:
    """Split a comma-separated string into a list of strings."""
    return s.split(",") if s else []

def _parse_memory(s:str) -> Dict[str, Tuple[int]]:
    dynamic_memory = dict()
    if s == "":
        return dynamic_memory
    s1 = s.split(",")
    for i in range(len(s1)):
      s2 = s1[i].split(":")
      assert len(s2) == 2, f"{s1[i]}"
      assert s2[1].lower() in {'psram', 'share-mem', 'flash'}, f"{s1[i]}"
      dynamic_memory[s2[0]] = s2[1]
    return dynamic_memory

def read_config_file(args, parameter_source, parameter_comments):
    """读取配置文件并更新参数."""
    try:
        with open(args.config_file, 'r') as f:
            config = json.load(f)

            # Accept configuration files written before threshold names were
            # changed to describe the operator and memory they control.
            legacy_keys = {
                "threshold1": "conv_weight_threshold",
                "threshold2": "conv_activate_threshold",
                "threshold3": "matmul_threshold",
                "threshold4": "shared_memory_threshold",
            }

            # 更新参数
            for section in config:
                for key, value in config[section].items():
                    parameter = legacy_keys.get(key, key)
                    if parameter not in parameter_source:
                        continue
                    if parameter_source[parameter] == "default":
                        if isinstance(value, dict) and 'value' in value:
                            setattr(args, parameter, value['value'])
                        else:
                            setattr(args, parameter, value)
                        parameter_source[parameter] = "config_file"
            return True
    except FileNotFoundError:
        print(f"{Colors.RED}Error: Configuration file not found{Colors.RESET}")
        return False
    except json.JSONDecodeError:
        print(f"{Colors.RED}Error: Invalid JSON format in configuration file{Colors.RESET}")
        return False

def _get_command_line_parameters(parser, argv):
    """Return parameters explicitly provided on the command line."""
    command_line_parameters = set()
    for action in parser._actions:
        for option in action.option_strings:
            if any(arg == option or arg.startswith(option + "=") for arg in argv):
                command_line_parameters.add(action.dest)
                break
    return command_line_parameters

def export_configuration(args, model_config, device_config, memory_config, parameter_comments, config_file):
    """保存当前参数到配置文件."""
    try:
        config = {
            "Basic Configuration": {
                "graph_path": {
                    "value": args.graph_path,
                    "comment": parameter_comments["graph_path"]
                },
                "output_path": {
                    "value": args.output_path,
                    "comment": parameter_comments["output_path"]
                },
                "dump": {
                    "value": args.dump,
                    "comment": parameter_comments["dump"]
                }
            },
            "Model Configuration": {
                "inputs": {
                    "value": ",".join(model_config.inputs) if model_config.inputs else "",
                    "comment": parameter_comments["inputs"]
                },
                "outputs": {
                    "value": ",".join(model_config.outputs) if model_config.outputs else "",
                    "comment": parameter_comments["outputs"]
                },
                "strategy": {
                    "value": ",".join(model_config.strategy) if model_config.strategy else "",
                    "comment": parameter_comments["strategy"]
                },
                "dynamic_shape": {
                    "value": ",".join(
                        f"{name}={':'.join(str(value) for value in shape)}"
                        for name, shape in model_config.dynamic_shape.items()
                    ),
                    "comment": parameter_comments["dynamic_shape"]
                },
                "isstream": {
                    "value": model_config.isstream,
                    "comment": parameter_comments["isstream"]
                }
            },
            "Device Configuration": {
                "platform": {
                    "value": device_config.platform,
                    "comment": parameter_comments["platform"]
                },
                "ramsize": {
                    "value": device_config.ramsize,
                    "comment": parameter_comments["ramsize"]
                },
                "psramsize": {
                    "value": device_config.psramsize,
                    "comment": parameter_comments["psramsize"]
                }
            },
            "Memory Preallocate Configuration": {
                "dma_prefetch": {
                    "value": memory_config.dma_prefetch,
                    "comment": parameter_comments["dma_prefetch"]
                },
                "memory": {
                    "value": ",".join(f"{k}:{v}" for k, v in memory_config.storage_location.items()),
                    "comment": parameter_comments["memory"]
                },
                "conv_weight_threshold": {
                    "value": memory_config.conv_weight_threshold,
                    "comment": parameter_comments["conv_weight_threshold"]
                },
                "conv_activate_threshold": {
                    "value": memory_config.conv_activate_threshold,
                    "comment": parameter_comments["conv_activate_threshold"]
                },
                "matmul_threshold": {
                    "value": memory_config.matmul_threshold,
                    "comment": parameter_comments["matmul_threshold"]
                },
                "shared_memory_threshold": {
                    "value": memory_config.shared_memory_threshold,
                    "comment": parameter_comments["shared_memory_threshold"]
                },
                "cross_layer_split": {
                    "value": memory_config.cross_layer_split,
                    "comment": parameter_comments["cross_layer_split"]
                },
                "cross_layer_max_split_num": {
                    "value": memory_config.cross_layer_max_split_num,
                    "comment": parameter_comments["cross_layer_max_split_num"]
                },
                "cross_layer_split_num": {
                    "value": memory_config.cross_layer_split_num,
                    "comment": parameter_comments["cross_layer_split_num"]
                },
                "cross_layer_split_threshold": {
                    "value": memory_config.cross_layer_split_threshold,
                    "comment": parameter_comments["cross_layer_split_threshold"]
                },
                "cross_layer_threshold_limit": {
                    "value": memory_config.cross_layer_threshold_limit,
                    "comment": parameter_comments["cross_layer_threshold_limit"]
                },
            }
        }

        for name in ('cross_layer_region_limit', 'cross_layer_max_trials', 'cross_layer_max_seconds'):
            config['Memory Preallocate Configuration'][name] = {
                'value': getattr(memory_config, name), 'comment': parameter_comments[name]}
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=4)
        return True
    except Exception as e:
        print(f"{Colors.RED}Error saving configuration file: {str(e)}{Colors.RESET}")
        return False

def parse_arguments(argv=None) -> Tuple[argparse.Namespace, Dict]:
    """解析命令行参数."""
    print("=" * 83)
    print(f"{Colors.BLUE}1. Parse input information{Colors.RESET}")
    parser = argparse.ArgumentParser(
        description="Welcome to use tpacker",
        add_help=True,
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Basic Configuration
    parser.add_argument(
        "-g", "--graph_path", required=False, type=str, help="Path of ONNX graph file"
    )
    parser.add_argument(
        "-o", "--output_path", default="model.pkg", type=str,
        help="Output file path"
    )
    parser.add_argument(
        "-d", "--dump", default='False', type=parse_boolean,
        help="Switch for print intermediate information"
    )

    # Model Configuration
    model_config = parser.add_argument_group("Model Configuration")
    model_config.add_argument(
        "--inputs", default='', type=str,
        help="Comma-separated list of input node names"
    )
    model_config.add_argument(
        "--outputs", default='', type=str,
        help="Comma-separated list of output node names"
    )
    model_config.add_argument(
        "-c", "--dynamic_shape", default="", type=str,
        help="Dynamic shape configuration (e.g. name1=min:max:factor)"
    )
    model_config.add_argument(
        "-s", "--strategy", default=None, type=str,
        help="ignore methods of op fusion", choices=["Remove_QuantDequant"]
    )
    model_config.add_argument(
        "--isstream", default=None, type=str, choices=[None, "split_h", "split_w"],
        help="Enable stream processing"
    )

    # Device Configuration
    device_config = parser.add_argument_group("Device Configuration")
    device_config.add_argument(
        "-p", "--platform", type=str, choices=get_platform_list(),
        help="Target platform"
    )
    device_config.add_argument(
        "-r", "--ramsize", default=None, type=int,
        help="Maximum valid Share-Memory size (default: platform maximum)"
    )
    device_config.add_argument(
        "--psramsize", default=None, type=int,
        help="Maximum valid PSRAM size (default: platform maximum)"
    )

    # Memory Preallocate Configuration
    memory_config = parser.add_argument_group("Memory Preallocate Configuration")
    memory_config.add_argument(
        "--dma_prefetch", default='True', type=parse_boolean,
        help="DMA prefetching function switch"
    )
    memory_config.add_argument(
        "--auto_tune_thresholds", action="store_true",
        help="Automatically select split thresholds and DMA prefetch in hardware adaptation"
    )
    memory_config.add_argument(
        "-m", "--memory", default='', type=str,
        help="Specify the storage location of node data as either PSRAM or shared memory.(e.g. inputs[0]:share-memory)"
    )
    memory_config.add_argument(
        "--conv_weight_threshold", default=655360, type=int,
        help="Set the maximum weight size for convolutional operators."
    )
    memory_config.add_argument(
        "--conv_activate_threshold", default=655360, type=int,
        help="Set the maximum output size for convolutional operators."
    )
    memory_config.add_argument(
        "--matmul_threshold", default=655360, type=int,
        help="Set the maximum output size for linearint operators."
    )
    memory_config.add_argument(
        "--shared_memory_threshold", default=655360, type=int,
        help="Set the maximum size for nodes in shared memory."
    )
    memory_config.add_argument(
        "--cross_layer_split", nargs="?", const=True, default=False, type=parse_boolean,
        help="Evaluate experimental VenusA Conv2d/Relu/Clip H-local candidates."
    )
    memory_config.add_argument(
        "--cross_layer_max_split_num", default=4, type=int,
        help="Maximum tile count reserved for cross-layer planning."
    )
    memory_config.add_argument(
        "--cross_layer_split_num", default=0, type=int,
        help="Split each splittable chain into exactly this many tiles (0 = use threshold)."
    )
    memory_config.add_argument(
        "--cross_layer_split_threshold", default=0, type=int,
        help="Split so each tile's internal tensor stays below this many bytes (0 = use shared_memory_threshold)."
    )
    memory_config.add_argument(
        "--cross_layer_threshold_limit", default=8, type=int,
        help="Maximum cross-layer threshold candidates per search."
    )

    for name, default, help_text in (
        ('cross_layer_region_limit', 8, 'Maximum pressure regions considered per threshold'),
        ('cross_layer_max_trials', 64, 'Maximum cross-layer candidate attempts'),
        ('cross_layer_max_seconds', 300, 'Search time budget checked between candidates (seconds)'),
    ):
        memory_config.add_argument('--' + name, default=default, type=int, help=help_text)

    # 配置文件相关参数
    parser.add_argument(
        "--config_file", type=str,
        help="Path to configuration file (JSON format)"
    )
    parser.add_argument(
        "--export_config", type=str,
        help="Export current configuration to a JSON file"
    )

    if argv is None:
        argv = sys.argv[1:]
    args = parser.parse_args(argv)
    command_line_parameters = _get_command_line_parameters(parser, argv)

    # 确保至少提供了--graph或--config-file
    if not args.graph_path and not args.config_file:
        parser.error("Either --graph_path or --config-file must be provided.")

    # 记录每个参数的来源
    parameter_source = {}

    # 创建参数注释字典
    parameter_comments = {}

    for action in parser._actions:
        if action.dest != 'help':
            param_name = action.dest
            # 获取参数的注释（help信息）
            comment = action.help if action.help else "No comment provided"
            parameter_comments[param_name] = comment

            parameter_source[param_name] = (
                "command_line"
                if param_name in command_line_parameters
                else "default"
            )
    print(f"{Colors.GREEN}1.1 Parse command line input passed{Colors.RESET}")

    # 读取配置文件
    if args.config_file:
        if not read_config_file(args, parameter_source, parameter_comments):
            parser.error(f"Failed to read configuration file: {args.config_file}")
        print(f"{Colors.GREEN}1.2 Parse config file input passed{Colors.RESET}")
    else:
        print(f"{Colors.YELLOW}1.2 Parse config file input skipped{Colors.RESET}")
    # Keep the source information available to parse_parameters.  argparse
    # values alone cannot distinguish a user supplied False/0 from a default.
    args.parameter_source = parameter_source

    try:
        args.cross_layer_split = parse_boolean(args.cross_layer_split)
        for name, minimum in (("cross_layer_max_split_num", 2), ("cross_layer_threshold_limit", 1),
                              ("cross_layer_region_limit", 1), ("cross_layer_max_trials", 1),
                              ("cross_layer_max_seconds", 1), ("cross_layer_split_num", 0),
                              ("cross_layer_split_threshold", 0)):
            value = getattr(args, name)
            if type(value) is not int or value < minimum:
                parser.error(f"{name} must be an integer >= {minimum}")
        if args.cross_layer_split_num == 1:
            parser.error("cross_layer_split_num must be 0 (disabled) or an integer >= 2")
    except (argparse.ArgumentTypeError, AttributeError):
        parser.error("cross_layer_split must be a boolean")

    return args, parameter_comments

def parse_parameters(args) -> Tuple[ModelConfig, DeviceConfig, MemoryConfig]:
    """解析参数并返回配置对象."""
    model_config = ModelConfig(
        inputs=split_csv_string(args.inputs),
        outputs=split_csv_string(args.outputs),
        strategy=split_csv_string(args.strategy),
        dynamic_shape=parse_shape_config(args.dynamic_shape),
        isstream=args.isstream
    )

    device_config = DeviceConfig(
        platform=normalize_platform_name(args.platform),
        ramsize=args.ramsize,
        psramsize=args.psramsize
    )

    memory_config = MemoryConfig(
        dma_prefetch=args.dma_prefetch,
        memory=_parse_memory(args.memory),
        conv_weight_threshold=args.conv_weight_threshold,
        conv_activate_threshold=args.conv_activate_threshold,
        matmul_threshold=args.matmul_threshold,
        shared_memory_threshold=args.shared_memory_threshold,
        auto_tune_thresholds=args.auto_tune_thresholds,
        cross_layer_split=args.cross_layer_split,
        cross_layer_split_num=args.cross_layer_split_num,
        cross_layer_split_threshold=args.cross_layer_split_threshold,
        cross_layer_max_split_num=args.cross_layer_max_split_num,
        cross_layer_threshold_limit=args.cross_layer_threshold_limit,
        cross_layer_region_limit=args.cross_layer_region_limit,
        cross_layer_max_trials=args.cross_layer_max_trials,
        cross_layer_max_seconds=args.cross_layer_max_seconds,
        explicit_fields={
            name for name, source in getattr(args, "parameter_source", {}).items()
            if source in {"command_line", "config_file"}
        },
    )

    print(f"{Colors.GREEN}1.3 Parse parameter all passed{Colors.RESET}")
    return model_config, device_config, memory_config

__all__ = ["parse_arguments", "parse_parameters", "export_configuration"]
