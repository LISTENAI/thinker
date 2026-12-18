from .device_info import Device

MARS_CONFIGS = {
    "name": "ARCS",
    "sram_size": 384 * 1024,  # 4096 KB
    "psram_size": 8192 * 1024,  # 32768 KB
    "dma_support": True,
    "conv_tile_activate": 16 * 1024,
    "conv_tile_weight": 8 * 1024,
    "matmul_tile_left": 8 * 1024,
    "matmul_tile_right": 16 * 1024,
    "supported_operators": [
        "ArgMax", "Conv1dInt", "Conv2dInt", "ConvTranspose2dInt",
        "Relu", "PRelu", "Clip", "MaxPool", "AvgPool2dInt",
        "LinearInt", "GRUInt", "LSTMInt", "BmmInt",
        "iqSigmoid", "iqTanh",
        "iqCat", "iqPad", "Transpose", "Reshape",
        "Squeeze", "Unsqueeze", "Flatten", "Slice",
        "iqSum", "iqSub", "iqAdd", "iqMul", "iqDiv",
        "Gather", "Quant", "Dequant",
        "SoftmaxInt", "LogSoftmaxInt",
        "Split", "BatchNorm2dInt", "ReduceMean",
        "Requant", "LayerNormInt", "iqVar",
        "Cast", "Expand", "Tile", "topN", "topN2",
        "Shape", "Packing", "GluInt"
    ],
    "supported_precision": ["INT8", "INT32"]
}

# 创建ARCS设备实例
mars_device = Device(
    name=MARS_CONFIGS["name"],
    sram_size=MARS_CONFIGS["sram_size"],
    psram_size=MARS_CONFIGS["psram_size"],
    dma_support=MARS_CONFIGS["dma_support"],
    conv_tile_activate=MARS_CONFIGS["conv_tile_activate"],
    conv_tile_weight=MARS_CONFIGS["conv_tile_weight"],
    matmul_tile_left=MARS_CONFIGS["matmul_tile_left"],
    matmul_tile_right=MARS_CONFIGS["matmul_tile_right"]
)

# 添加支持的算子
for op in MARS_CONFIGS["supported_operators"]:
    mars_device.add_supported_operator(op)

# 添加支持的精度
for precision in MARS_CONFIGS["supported_precision"]:
    mars_device.add_supported_precision(precision)

__all__ = ["mars_device"]
