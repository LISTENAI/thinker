# Thinker 发布说明

本文档按版本倒序记录 Thinker 的主要功能更新、工具链变化与文档调整。

## 当前开发版本 · v3.1.1 · 2026-12-18

- 版本升级至 `3.1.1`，同步 C API 头文件与 Python 包版本；资源头 `reserved` 字段低 7 位继续表示平台标记，新增 `THINKER_RESOURCE_FLAG_RNN_TILE_DMA` 特性位，用于标记打包了 RNN 分块流式 DMA 的资源。
- 新增 `tchipcheck` / `tchipchecker` 芯片 CRC 一致性校验工具：从 `model.bin` 解析输入名称、顺序、dtype 与 shape 并自动识别目标平台，串联固件构建、Flash 镜像打包、烧录采集日志与主机仿真推理，按顺序对比两侧 `crc32_calc` 以定位首个不一致张量；新增 `docs/thinker_chipcheck.md`。
- 新增 RNN 权重分块流式加载：`tpacker` 按平台 tile 预算推导 ping/pong 暂存区用量（`graph_analysis/ops/utils/rnn_workspace.py`），执行器新增 `core/ops/rnn_stream.h` 复用私有 DMA 通道分块搬运 GRU / LSTM 权重，单步 RNN 复用整图 DMA 缓冲，多步 RNN 在本算子内复用 ping/pong 空间。
- 重构 `tpacker` 内存规划：引入 MiniMalloc 分配器（`tpacker/minimalloc`）、运行时内存峰值横截面分析（`memory_cross_section.py`）和 PSRAM 溢出候选的算子放置约束（`placement_constraints.py`）；DMA 缓冲改为按节点命名（`dma_buffer_<node>`），workspace 与 DMA 缓冲强制 16 字节对齐，并补充按节点计算一次性 DMA 传输量。
- 新增跨层 H 维切分搜索：增加 `height_region_split.py`、`cross_layer_search.py`、`cross_layer_metrics.py`，支持在 Conv2d / Relu / Clip 链上按实际 tile 与 halo 占用判断合法性并生成 H 局部区域，再结合内存收益自动搜索切分阈值与 DMA prefetch 策略。
- 重命名并扩展 `tpacker` 内存参数：`threshold1~4` 改为 `conv_weight_threshold`、`conv_activate_threshold`、`matmul_threshold`、`shared_memory_threshold`，新增 `--auto_tune_thresholds`、`--cross_layer_*` 系列参数和 `--export_config` 配置导出，设备配置补充卷积 / 矩阵乘 tile 预算。
- 简化执行器构建：删除 MOSS 相关构建分支与顶层 `executor/Makefile`，统一由 `executor/CMakeLists.txt` 依据 `THINKER_USE_VENUS` / `THINKER_USE_ARCS` / `THINKER_USE_VENUSA` 选择平台头文件与库目录，支持 `ARCS_LUNA_VALIDATE_ROOT` 和 `THINKER_LIBRARY_OUTPUT_DIR`；平台宏由数值比较改为条件编译，动态库统一使用 version script 导出符号。
- 更新 `scripts/x86_linux.sh` / `x86_win.bat`：默认 `Release` 构建与 Venus 平台，支持通过 `KEY=VALUE` 命令行覆盖 `THINKER_TARGET_PLATFORM`、参数 / 运行时检查开关、`BUILD_DIR`、`BUILD_TYPE`、`BUILD_JOBS`，并移除 MOSS 模型相关参数；`demo/test_thinker` 增加 `thinker_crc.h` CRC 输出、文件读写错误处理及 README。
- 优化执行器算子：完善 Arcs、Venus、VenusA 的 `GRUInt`、`LstmInt`、`MultiHeadAttentionInt`、`LinearInt`、`BmmInt`、`Conv2dInt`、`MaxPool`、`Relu`、`Reshape`、`Split`、`Tile`、`Expand` 实现，并在公共工具层补充 DMA 传输忙碌状态跟踪（`thinker_dma_cpy_async` / `thinker_dma_wait`），避免空传输时 `dma_wait_complete` 挂起。
- 强化 `tvalidator`：整数输出改为严格逐位一致比较（不再容忍 1 LSB 误差），为旧版 Linger 显式处理 ONNX 非对称 `Conv` padding，并将仿真库输出目录固定为 `executor/bin`。
- 扩展 `tprofile` 板端实测：命令行入口统一为 `tprofile_cli`，支持只做板端实测、逐算子耗时实测以及实测与离线估算对比，并从芯片日志读取 `tForward` 实测耗时。
- 更新 Venus、Arcs、VenusA 芯片侧与 Linux64 仿真静态库、Luna / NNBLAS 运行库及芯片校验依赖；同步更新自动化测试、编译、打包（IR 编译 API）、环境、性能、profile 与 validator 文档。

## v3.1.0 · 2026-08-20

- 上游基线：本节内容对应 GitHub [`LISTENAI/thinker`](https://github.com/LISTENAI/thinker) 3.1.0 版本，作为 v3.1.1 的比较基准。
- 新增 MOSS 模型适配能力：增加 MOSS 运行时头文件、C API 适配层、资源打包工具和按模型生成 host 代码的构建配置，支持将 MOSS 模型编译进 Thinker x86 仿真库。
- 统一三平台构建入口：CMake、Linux / Windows 构建脚本和编译文档支持通过 `THINKER_TARGET_PLATFORM` 切换 Venus、Arcs、VenusA，并增加 `THINKER_PARAM_CHECK` 与 `THINKER_RUNTIME_CHECK` 独立检查开关。
- 重构执行器参数与运行时校验：将检查逻辑改为传统条件编译方式，支持按文件合并参数检查主体；完善指针、shape、dtype、workspace、内存位置和运行时资源校验，并修复检查关闭时的条件编译、控制流和默认分支问题。
- 优化 Venus、Arcs、VenusA 算子实现：更新 `ArgMax`、`AvgPool2dInt`、`BatchNorm1dInt`、`BatchNorm2dInt`、`BmmInt`、`Concat`、`Conv1dInt`、`Conv2dInt`、`ConvTranspose2dInt`、`Dequant`、`Expand`、`Gelu`、`GLUInt`、`GRUInt`、`Gather`、`LayerNormInt`、`LinearInt`、`LstmInt`、`Pool`、`Requant`、`Slice`、`SoftmaxInt`、`Split`、`Swish`、`Tile`、`TopN`、`Transpose` 及 IQ 系列算子，补充多平台数据类型、量化、workspace、PSRAM 和分块处理路径。
- 优化 Venus 二维转置退化路径：当二维矩阵任一维度为 1 时直接使用 `luna_memcpy`，避免调用矩阵转置接口；同步修复 `luna_memcpy` 的源地址 `const` 类型声明和相关地址转换。
- 完善参数检查基础设施：`CHECK_EQ`、`CHECK_GE` 等检查宏受 `THINKER_PARAM_CHECK` 控制并采用安全的 `do { ... } while (0)` 形式；修复 Venus `iqPad` padding 参数初始化及多个平台算子检查边界问题。
- 更新 `tpacker` / `tvalidator`：扩展三平台算子图分析、量化参数和 workspace 推导，增加平台工具映射及 MOSS 资源处理，并增强模型导出、验证和运行参数配置。
- 更新 Venus、Arcs、VenusA 芯片侧和 Linux 仿真依赖库，补充 MOSS、NNBLAS、Luna 运行库及相关平台驱动资源。
- 更新编译、打包、量化算子支持和工具链文档，补充平台切换、检查开关、MOSS 模型编译及资源目录配置说明。

## v3.0.14 · 2026-08-08

- 版本升级至 `3.0.14`，同步 C API、Python 包和多平台 Thinker 静态库版本。
- 扩展 VenusA `LinearInt` 类型支持：支持 INT8 输入与 INT16 权重的计算路径，并补充 INT16 输入、INT16 权重到 INT8 / INT16 / INT32 输出的执行器实现和 workspace 估算。
- 修复 VenusA `LayerNormInt` 的 INT16 输出处理，补充输入、权重、偏置、输出和 workspace 参数校验，完善 INT8 / INT16 输出的临时缓冲区及写回逻辑。
- 扩展 VenusA `Transpose` 的数据类型分发，支持 INT8、INT16 和 INT32 张量的轴变换。
- 修复 VenusA INT32 `Concat` 在不同分块尺寸下的输出偏移计算，改用累计分块大小避免拼接数据错位。
- 修复 Arcs `Conv2dInt` 在输出切分后继续执行完整卷积并覆盖切分结果的问题，调整普通卷积和深度可分离卷积的 workspace 及输出处理逻辑。
- 完善 `tpacker` 量化图分析：更新 VenusA `LinearInt`、`LayerNormInt`、`SoftmaxInt` 的输出 dtype / bits 和 workspace 推导，扩展 Arcs `Conv2dInt` 的 INT4 workspace 规划，并在 `op_split` 生成的分支和 `iqCat` 节点中传递 `o_bits` 与输入 bits 属性。
- 修正 `tpacker` 导出 ONNX graph output 时缺失 dtype 和 shape 的问题，输出元数据改为完整的 `ValueInfo` 定义。
- 增强 `tvalidator` 的 dtype 推导和整数量化误差容差传播，支持从 `o_bits` 推导未定义输出类型，并根据整数输入误差传播计算一致性比较容差。

## v3.0.13 · 2026-07-23

- 版本升级至 `3.0.13`，同步 C API 与 Python 包版本。
- 统一 CMake 构建参数命名，修正 `THINKER_TARGET_PLATFORM`、`THINKER_TARGET_CHECK`、`THINKER_RESULT_CRC_PRINT` 和 `THINKER_RESOUCR_CRC_CHECK` 中多余的 `D` 前缀，并同步 Linux / Windows 构建脚本及编译、性能文档。
- 调整目标平台资源校验宏及平台版本选择逻辑，继续支持 Venus、Arcs、VenusA 资源兼容性检查。
- 修复 Venus `LstmInt` cell state 的定点缩放顺序和 `q_c` 量化处理，并更新 Venus、Arcs、VenusA 芯片侧 release / log 静态库。
- 增强 `tvalidator` 输入生成：正确传递 Quant 前浮点输入，为 LSTM 生成合法序列长度，为普通动态输入提供回退路径，并保持 ctypes 输入数组生命周期。
- 增强 `tvalidator` dump 对比：支持浮点结果、Dequant 缩放、动态张量 padding 裁剪及动态 `iqCat` 分块布局比较，提高动态模型一致性验证的准确性。

## v3.0.12 · 2026-06-29

- 版本升级至 `3.0.12`，同步 C API 与 Python 包版本；统一目标平台配置入口，补充 `DTHINKER_TARGET_PLATFORM` / `DTHINKER_TARGET_CHECK` 相关构建脚本、头文件定义和验证工具适配。
- 新增多资源与流式仿真示例：增加 `demo/test_multi_resource` 与 `demo/test_stream_graph`，支持按 YAML 描述资源连接关系、KV cache 输入输出映射和逐 step 输出保存。
- 增强 C API 健壮性与资源检查：`tGetMemoryPlan`、`tModelInit`、`tCreateExecutor`、`tUpdateShape`、`tSetInput`、`tGetOutput` 等接口补充空指针、越界、shape infer 缺失与执行器内存校验，并修正参数区遍历和 DMA list 相关处理。
- 优化 Arcs / Venus / VenusA 算子实现：修复 `AvgPool2dInt`、`Concat`、`Conv2dInt`、`iqAdd`、`Split` 的 PSRAM 与 cache flush 处理，更新 `LayerNormInt` 的量化归一化逻辑，并补充 `LstmInt` 的 cell state 量化 `q_c` 支持。
- 更新 `tpacker` / `tvalidator`：修正内存参数解析，增强 `GLUInt`、`SoftmaxInt`、`LogSoftmaxInt` 的 `axis` 兼容和 `LstmInt` 的 `scale_c` 校验；`tvalidator` 改为按平台映射生成构建参数、清理工作目录并简化输入 dump 产物管理。
- 系统整理文档：同步 `README.md` 与 `README_EN.md`，重写/润色 `thinker_environment.md`、`thinker_build.md`、`thinker_compile.md`、`thinker_packer.md`、`thinker_run.md`、`thinker_validator.md`、`thinker_profile.md`、`thinker_performance.md`；将原 Docker 独立文档内容并入 `thinker_environment.md`，统一说明 x86/Linux 推理属于目标平台仿真验证，Thinker 上层代码在仿真平台与真实芯片平台通用，迁移时通常只需替换底层 `luna` 库和固件/BSP 库。

## v3.0.11 · 2026-05-30

- 版本升级至 `3.0.11`，同步 C API 与 Python 包版本；C API 内存规划改为按 DMA 条目数动态计算 `tDMA_List` 大小，并修正 CRC 调试输出的地址对齐。
- 优化 Arcs 执行器算子：`Conv2dInt` 改为在 luna 接口外部按 H 维拆分并根据 workspace 确定拆分颗粒度，`AvgPool2dInt` 支持通道拆分和 PSRAM 输出，`iqMul` / `iqSigmoid` 增强 PSRAM 输出拆分与 workspace 校验，`iqSigmoid` 保证 `opi_psram_cpy_out` 拷贝大小按 4 字节对齐。
- 优化 VenusA 执行器算子：重构 `iqMul` 标量 / 逐元素 / broadcast 路径的输入输出 PSRAM 处理和拆分计算，补充 `BmmInt` PSRAM 输出写回，并修正 `iqAdd`、`LayerNormInt`、`LstmInt`、`GRUInt` 等实现细节。
- 完善 `tpacker` 图分析与 workspace 估算：更新 Arcs `Conv2dInt`、`iqMul`、`iqSigmoid` 拆分场景的 workspace 计算，调整 `BmmInt`、`Clip`、`GLUInt`、`LstmInt`、`Pool`、`iqCat` 等算子分析逻辑，并清理 / 简化 `op_split` 中旧的拆分路径。
- 改进工具链兼容性与验证流程：`load_model` 兼容新版 ONNX mapping，内存报告改用 `getpass.getuser()`，`tvalidator` 每次运行清理 dump 目录，补充 `QGelu` 量化输入配置并修正 LSTM cell 输入数据类型生成。
- 更新 Arcs、Venus、VenusA 平台 luna / opi / thinker 静态库与 Linux64 运行库，补充 chip 侧 BSP / driver / debug / release 库文件。

## v3.0.10 · 2026-05-16

- 版本升级至 `3.0.10`，同步 C API 与 Python 包版本；安装脚本调整为卸载 / 安装 `thinker` sdist 包，并默认关闭 `tpacker` dump。
- 新增 `BatchNorm1dInt` 执行器、VenusA 内核和 `tpacker` 图分析支持；将 `BatchNormInt` 文件 / 注册梳理为 `BatchNorm2dInt`，并补充 VenusA 设备支持列表。
- 调整算子命名与映射：执行器注册改用 `QGelu`、`QSwish`，ONNX 加载保留 `QGelu` / `QSwish` 原始算子类型并新增 `QBatchNorm1d` 到 `BatchNorm1dInt` 的转换。
- 优化 VenusA 算子实现：增强 `Conv1dInt` 参数 / 类型校验和 `Int16` 输出，重构 `GLUInt` / `SoftmaxInt` 工作区拆分和 PSRAM 输出处理，修复 / 扩展 `GRUInt`、`LinearInt`、`iqAdd`、`LayerNormInt` 等实现。
- 完善 `tpacker` 图分析：统一 `Conv1dInt` / `Conv2dInt` / `ConvTranspose2dInt` / `LinearInt` 等量化参数序列化，补充 `GLUInt` / `GRUInt` / `LinearInt` 工作区与数据类型约束，增强 `Quant` / `Requant` / `LogSoftmaxInt` / `Split` / `Tile` / `Unsqueeze` 等算子处理。
- 大幅增强图优化与流式处理：`op_split` 支持 `Conv1dInt` / `Conv2dInt` / `ConvTranspose2dInt` / `LinearInt` 按硬件阈值拆分，增加 `LinearInt` 右维度拆分、`TopN` / `ArgMax` 融合路径和分支卷积 pad 处理。
- 改进 `tvalidator`：为模型创建独立 `workspace/<model>` 目录，保存 Linger / Thinker 输入与 dump，支持 `Gather` indices 普通输入、`QGRU` 量化输入配置，并修正 LSTM / GRU stream hidden / cell 输入处理。
- 更新 README、量化算子支持说明、环境文档和精度支持表，新增 `operator_support_list.png` 与 `operator_precision_support.xlsx`；删除 Venus / VenusA debug 静态库文件，减小发布内容。

## v3.0.9 · 2026-04-30

- 来源提交：`b58e741`
- 新增 `Gelu`、`Swish` 算子支持，包含执行器 C 实现、算子注册、VenusA 内核以及 `tpacker` 图分析支持。
- 优化 VenusA 平台 `LinearInt`、`GRUInt`、`iqSigmoid`、`SoftmaxInt`、`AvgPool`、`Concat`、`Conv1dInt` 等算子实现。
- 调整 Arcs `GRUInt`、Venus `Conv1dInt` / `GRUInt` 相关实现，修复已知执行问题。
- 完善 `tpacker` 对 `Conv1dInt`、`Conv2dInt`、`ConvTranspose2dInt`、`GRUInt`、`LinearInt`、`LstmInt`、`Quant`、`Requant`、`Slice`、`SoftmaxInt`、`iqMul`、`iqSigmoid` 等算子的分析与替换逻辑。
- 修复 `Expand`、shape infer、`load_model`、`remove_slice`、`tvalidator` 等模块的已知问题。
- 清理生成的 `tools/thinker.egg-info` 目录，版本升级至 `3.0.9`。

## v3.0.8 · 2026-04-17

- 来源提交：`caaa4ff`
- 优化 `LinearInt` 内存分配，覆盖 VenusA 执行器实现和 `tpacker` 图分析逻辑。
- 修复 `Slice`、`Transpose`、`Unsqueeze` 算子相关问题。
- 增强 `split_conv2d` 对分支场景的处理能力。

## v3.0.7 · 2026-04-03

- 来源提交：`adcc27f`
- 修复 Venus 与 Arcs 平台 `iqAdd` 运行时内存不足问题。
- 支持全局 layout 优化策略，更新 `OperatorLayout` 与 `layout_convert` 相关逻辑。
- 修复 `LinearInt`、`LstmInt` 已知问题。
- 完善 `tpacker` 中 `iqAdd`、layout 转换和工具函数处理逻辑。

## v3.0.6 · 2026-03-26

- 来源提交：`4c5c3ad`、`78377f0`
- 更新开发环境配置文档，补充 CUDA、nvcc、NVIDIA 驱动等环境说明和截图。
- 更新 `thinker_packer`、`thinker_validator` 等文档。
- 修复 / 优化 VenusA 平台 `BatchNormInt`、`Conv2dInt`、`DeConv2dInt`、`GRUInt`、`iqAdd`、`iqDiv`、`iqMul`、`iqPad`、`LayerNormInt`、`LinearInt`、`LstmInt` 等算子。
- 修复 Arcs / Venus / VenusA 平台 `BatchNormInt`、`iqSigmoid`、`PReLU`、`ReLU`、`ReluX`、`Transpose` 等算子相关问题。
- 更新 VenusA `libluna` 运行库，并新增 / 调整 release 版本库文件。
- 更新 `tpacker` 激活函数、池化、卷积转置、LSTM 等图分析逻辑及设备配置。

## v3.0.5 · 2026-02-06

- 来源提交：`145fc9c`
- 优化 C API 函数返回值处理，调整 `thinker_api`、公共头文件与状态定义。
- 批量规范执行器算子的返回值与错误处理逻辑，覆盖 Arcs、Venus、VenusA 多平台实现。
- 修复 / 优化 `ArgMax`、`AvgPool2dInt`、`BatchNormInt`、`BmmInt`、`Concat`、`Conv1dInt`、`Conv2dInt`、`ConvTranspose2dInt`、`FFNInt`、`GRUInt`、`LstmInt`、`LinearInt`、`Resize`、`Transpose` 等算子。
- 更新 shape infer、设备配置、`tpacker` 图分析和 `tvalidator` 相关逻辑。

## v3.0.4 · 2026-01-14

- 来源提交：`a5ca271`、`8160682`、`509c1e5`、`c2ae8f3`
- 标签：`v3.0.4`
- 修复 / 优化 `iqAdd`、`Transpose`、`LstmInt`、`LinearInt`、layout 转换、`tvalidator` 等模块。
- 更新开发环境与验证器说明文档。
- 调整 demo、测试和构建配置。
- 删除生成的 `tools/thinker.egg-info` 目录并更新 README。

## v3.0.3 · 2025-12-26

- 来源提交：`aa222f5`
- 修复 / 调整核心执行器、Arcs、Venus、VenusA 平台的 `Transpose` 相关实现。
- 优化 `LinearInt`、`Pool`、`Conv1dInt`、`Conv2dInt`、`Cast`、`iqSigmoid` 等算子或图分析逻辑。
- 更新 `op_split`、layout 相关处理和 `tvalidator` 工具逻辑。
- 删除旧的 `tools/image_preprocess.py`，更新 `README.md` 与 `README_EN.md`。

## v3.0.2 · 2025-12-19

- 来源提交：`1d76a05`
- 同步版本至 `3.0.2`。
- 完成 3.x 目录结构同步，将工程内容整理到根级 `docs`、`executor`、`tools`、`demo`、`scripts` 等目录。
- 新增 / 刷新文档：算子说明、量化算子支持列表、API、自动测试、构建、编译、Docker、环境配置、打包、性能、profile、运行、技术亮点、validator 等。
- 新增 / 同步执行器 C API、算子注册、shape infer、公共头文件，以及 Arcs、Venus、VenusA 多平台算子实现和运行库。
- 新增 / 同步 `tpacker`、`tprofile`、`tvalidator` 工具链及安装、打包配置。
- 新增动态库调用 demo、`test_thinker` demo 和 x86 Linux 构建 / 测试脚本。
