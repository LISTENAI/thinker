from .device_info import Device

VENUSA_CONFIGS = {
    "name": "VENUSA",
    "sram_size": 384 * 1024,  # 384 KB
    "psram_size": 8192 * 1024,  # 8 MB
    "dma_support": True,
    "conv_tile_activate": 64 * 1024,
    "conv_tile_weight": 32 * 1024,
    "matmul_tile_left": 64 * 1024,
    "matmul_tile_right": 64 * 1024,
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
        "Split", "BatchNorm2dInt",
        "Requant", "LayerNormInt", "iqVar",
        "Cast", "Expand", "Tile", "topN", "topN2",
        "Shape", "Packing", "GluInt", "QGelu", "QSwish",
        "BatchNorm1dInt"
    ],
    "supported_precision": ["INT8", "INT16", "INT32"]
}

# 创建ARCS设备实例
venusa_device = Device(
    name=VENUSA_CONFIGS["name"],
    sram_size=VENUSA_CONFIGS["sram_size"],
    psram_size=VENUSA_CONFIGS["psram_size"],
    dma_support=VENUSA_CONFIGS["dma_support"],
    conv_tile_activate=VENUSA_CONFIGS["conv_tile_activate"],
    conv_tile_weight=VENUSA_CONFIGS["conv_tile_weight"],
    matmul_tile_left=VENUSA_CONFIGS["matmul_tile_left"],
    matmul_tile_right=VENUSA_CONFIGS["matmul_tile_right"]
)

# 添加支持的算子
for op in VENUSA_CONFIGS["supported_operators"]:
    venusa_device.add_supported_operator(op)

# 添加支持的精度
for precision in VENUSA_CONFIGS["supported_precision"]:
    venusa_device.add_supported_precision(precision)

__all__ = ["venusa_device"]
