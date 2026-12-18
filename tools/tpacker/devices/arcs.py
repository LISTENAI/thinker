from .device_info import Device

ARCS_CONFIGS = {
    "name": "ARCS",
    "sram_size": 384 * 1024,  # 384 KB
    "psram_size": 8192 * 1024,  # 8192 KB
    "dma_support": True,
    "conv_tile_activate": 16 * 1024,
    "conv_tile_weight": 8 * 1024,
    "matmul_tile_left": 8 * 1024,
    "matmul_tile_right": 16 * 1024,
    "supported_operators": [
        "ArgMax", "Conv1dInt", "Conv2dInt", "ConvTranspose2dInt",
        "Relu", "PRelu", "Clip", "MaxPool", "AvgPool2dInt",
        "LinearInt", "GRUInt", "LSTMInt", "BmmInt",
        "iqSigmoid", "iqTanh", "Relux",
        "iqCat", "iqPad", "Transpose", "Reshape",
        "Squeeze", "Unsqueeze", "Flatten", "Slice",
        "iqSum", "iqSub", "iqAdd", "iqMul", "iqDiv",
        "Gather", "Quant", "Dequant",
        "SoftmaxInt", "LogSoftmaxInt",
        "Split", "BatchNorm1dInt", "BatchNorm2dInt",
        "Requant", "LayerNormInt", "iqVar",
        "Cast", "Expand", "Tile", "topN", "topN2",
        "Shape", "Packing", "GluInt"
    ],
    "supported_precision":["INT8", "INT32"]
}

# 创建ARCS设备实例
arcs_device = Device(
    name=ARCS_CONFIGS["name"],
    sram_size=ARCS_CONFIGS["sram_size"],
    psram_size=ARCS_CONFIGS["psram_size"],
    dma_support=ARCS_CONFIGS["dma_support"],
    conv_tile_activate=ARCS_CONFIGS["conv_tile_activate"],
    conv_tile_weight=ARCS_CONFIGS["conv_tile_weight"],
    matmul_tile_left=ARCS_CONFIGS["matmul_tile_left"],
    matmul_tile_right=ARCS_CONFIGS["matmul_tile_right"]
)

# 添加支持的算子
for op in ARCS_CONFIGS["supported_operators"]:
    arcs_device.add_supported_operator(op)

# 添加支持的精度
for precision in ARCS_CONFIGS["supported_precision"]:
    arcs_device.add_supported_precision(precision)

__all__ = ["arcs_device"]
