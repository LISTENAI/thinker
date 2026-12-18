# Copyright (C) 2025 listenai Co.Ltd
# All rights reserved.
# Created by leifang on 2022.09.31

from enum import Enum
from typing import List, Tuple, Optional, Dict

# Alignment functions
def ALIGN(size: int, alignment: int) -> int:
    """Align the given size to the specified alignment boundary."""
    return (size + alignment - 1) // alignment * alignment

ALIGN2 = lambda x: ALIGN(x, 2)
ALIGN4 = lambda x: ALIGN(x, 4)
ALIGN8 = lambda x: ALIGN(x, 8)
ALIGN16 = lambda x: ALIGN(x, 16)
ALIGN32 = lambda x: ALIGN(x, 32)

# Color constants for terminal output
class Colors:
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    CYAN = '\033[96m'
    RED = '\033[91m'
    RESET = '\033[0m'

# Base class for enums with string conversion
class EnumBase(Enum):
    @staticmethod
    def from_str(cls: type, value: str) -> Enum:
        """Convert a string to the corresponding enum value."""
        value = value.upper().replace('-', '_')
        for member in cls:
            if member.name == value:
                return member
        raise ValueError(f"Invalid value '{value}' for enum '{cls.__name__}'")

# Device types
class DevType(EnumBase):
    HIFI = 0
    LUNA = 1
    RISC_V = 2

# Memory types
class MemType(EnumBase):
    FLASH = 0
    PSRAM = 1
    SHARE_MEM = 2

# Tensor layouts
class Layout(EnumBase):
    NCHW = 0
    NHWC = 1
    NCWH = 2
    NHWC8 = 3
    NWHC8 = 4
    NHWC16 = 5
    WHCN = 6

# Tensor types
class TensorType(EnumBase):
    Normal = 0
    Input = 2
    Output = 3
    Empty = 4

# Model configuration
class ModelConfig:
    """Configuration parameters for the model."""
    def __init__(self, inputs: List[str], outputs: List[str], strategy: List[str], dynamic_shape: Dict[str, Tuple[int]], isstream: Optional[str]):
        """
        Initialize the model configuration.

        Args:
            inputs: List of input node names.
            outputs: List of output node names.
            dynamic_shape: Dictionary mapping node names to their dynamic shapes.
            isstream: Stream processing mode, optional.
        """
        self.inputs = inputs
        self.outputs = outputs
        self.strategy = strategy
        self.dynamic_shape = dynamic_shape
        self.isstream = isstream

# Device configuration
class DeviceConfig:
    """Configuration parameters for the target device."""
    def __init__(self, platform: str, ramsize: int, psramsize: int):
        """
        Initialize the device configuration.

        Args:
            platform: Target platform identifier.
            ramsize: Maximum size of shared memory.
            psramsize: Maximum size of PSRAM.
        """
        self.platform = platform
        self.ramsize = ramsize
        self.psramsize = psramsize

# Memory allocation configuration
class MemoryConfig:
    """Configuration parameters for memory pre-allocation."""
    def __init__(self, dma_prefetch: bool, memory: Dict[str, Tuple[int]],
                 conv_weight_threshold: int, conv_activate_threshold: int,
                 matmul_threshold: int, shared_memory_threshold: int,
                 auto_tune_thresholds: bool = False,
                 explicit_fields=None,
                 cross_layer_split: bool = False,
                 cross_layer_split_num: int = 0,
                 cross_layer_split_threshold: int = 0,
                 cross_layer_max_split_num: int = 4,
                 cross_layer_threshold_limit: int = 8,
                 cross_layer_region_limit: int = 8,
                 cross_layer_max_trials: int = 64,
                 cross_layer_max_seconds: int = 300):
        """
        Initialize the memory configuration.

        Args:
            dma_prefetch: Enable DMA prefetch functionality.
            storage_location: Dictionary specifying memory locations for data nodes.
             conv_weight_threshold: Maximum size for convolution weights.
             conv_activate_threshold: Maximum size for convolution activations.
             matmul_threshold: Maximum size for matrix multiplication tiles.
             shared_memory_threshold: Maximum size for shared memory nodes.
        """
        self.dma_prefetch = dma_prefetch
        self.storage_location = memory
        self.conv_weight_threshold = conv_weight_threshold
        self.conv_activate_threshold = conv_activate_threshold
        self.matmul_threshold = matmul_threshold
        self.shared_memory_threshold = shared_memory_threshold
        self.auto_tune_thresholds = auto_tune_thresholds
        self.cross_layer_split = cross_layer_split
        self.cross_layer_split_num = cross_layer_split_num
        self.cross_layer_split_threshold = cross_layer_split_threshold
        self.cross_layer_max_split_num = cross_layer_max_split_num
        self.cross_layer_threshold_limit = cross_layer_threshold_limit
        self.cross_layer_region_limit = cross_layer_region_limit
        self.cross_layer_max_trials = cross_layer_max_trials
        self.cross_layer_max_seconds = cross_layer_max_seconds
        # Fields explicitly supplied by the user (CLI or config file).  This
        # is intentionally separate from values populated by argparse
        # defaults, so auto tuning can use a complete manual configuration as
        # a baseline without requiring one to be present.
        self.explicit_fields = frozenset(explicit_fields or ())

    def has_explicit_manual_config(self) -> bool:
        return bool(self.explicit_fields & {
            "dma_prefetch", "memory", "conv_weight_threshold",
            "conv_activate_threshold", "matmul_threshold",
            "shared_memory_threshold",
        })

__all__ = [
    "ALIGN2", "ALIGN4", "ALIGN8", "ALIGN16", "ALIGN32",
    "Colors", "DevType", "MemType", "Layout", "TensorType",
    "ModelConfig", "DeviceConfig", "MemoryConfig"
]
