# Thinker `tpacker` 使用指南

`tpacker` 是 Thinker 的核心离线工具，用于加载 ONNX 计算图、执行图优化与硬件适配、分析内存需求，并最终序列化生成可供 Thinker 运行时加载的资源文件。

> 说明
>
> - `tpacker` 生成的资源既可用于 x86/Linux 仿真验证，也可用于真实目标平台集成。
> - x86/Linux 侧的推理执行本质上是目标平台行为仿真，但资源格式、上层接口和主体流程可直接复用于芯片工程。
> - 迁移到真实目标平台时，通常只需要替换底层 `luna` 库和固件/BSP 库，并按实际 SDK 工程接入资源加载与内存管理逻辑。

## 1. 使用前准备

建议先完成以下准备工作：

- 已完成开发环境搭建：参考 `./thinker_environment.md`
- 已安装 Thinker Python 工具链：参考 `./thinker_build.md`
- 输入模型为 ONNX 格式

## 2. 快速开始

最常见的打包方式如下：

```bash
tpacker -g model.onnx -o model.pkg
```

该命令会完成：

- ONNX 模型加载与解析
- 计算图优化
- 目标平台适配与内存规划
- 资源文件序列化输出

如果希望同时导出中间图和内存分析结果，可开启 `dump`：

```bash
tpacker -g model.onnx -d True -o model.pkg
```


```bash
```

## 3. 命令格式

```bash
tpacker [options]
```

至少需要提供以下参数之一：

- `-g, --graph_path`：输入 ONNX 模型路径
- `--config_file`：配置文件路径（JSON 格式）

## 4. 常用参数说明

### 4.1 基本参数

| 选项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `-g, --graph_path` | 字符串 | 无 | 输入 ONNX 模型路径 |
| `-d, --dump` | 布尔值 | `False` | 是否导出中间图和分析信息 |
| `--config_file` | 字符串 | 无 | 从 JSON 配置文件读取参数 |
| `--export_config` | 字符串 | 无 | 将当前参数导出为 JSON 配置文件 |

说明：

- `graph_path` 与 `config_file` 二选一至少提供一个。
- `dump=False` 时，工具仍会正常输出打包阶段日志和最终资源文件，只是不额外导出中间图与分析报告。

### 4.2 计算图相关参数

| 选项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--inputs` | 字符串 | 空 | 切分子图时指定输入节点，多个节点以逗号分隔 |
| `--outputs` | 字符串 | 空 | 切分子图时指定输出节点，多个节点以逗号分隔 |
| `-c, --dynamic_shape` | 字符串 | 空 | 动态 shape 配置，格式如 `name=min:max:factor` |
| `-s, --strategy` | 字符串 | 无 | 图优化策略，目前支持 `Remove_QuantDequant` |
| `--isstream` | 字符串 | 无 | 流式切图配置，可选 `split_h` 或 `split_w` |

说明：

- `--inputs` / `--outputs` 常用于将大图拆分为多个资源，或仅导出其中一段子图。
- `--dynamic_shape` 支持一个或多个动态轴配置，例如 `seq_len=32:384:32`。
- `--isstream` 常用于流式模型或超大图拆分场景。

### 4.3 目标平台与设备参数

| 选项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `-p, --platform` | 字符串 | 无 | 目标平台，可选 `venus`、`mars`、`arcs`、`venusa` |
| `-r, --ramsize` | 整数 | 芯片最大值 | 最大可用共享内存大小，单位为字节 |
| `--psramsize` | 整数 | 芯片最大值 | 最大可用 PSRAM 大小，单位为字节 |

说明：

- 如果显式指定 `--platform`，其取值必须与图中目标平台信息一致，否则会报错。
- 未指定容量时使用模型目标芯片定义的最大 SRAM 和 PSRAM 容量。
- 当前 Venus 的 SRAM 最大值为 `655360` 字节，Mars、ARCS 和 VenusA 为 `393216` 字节；各平台 PSRAM 最大值为 `8388608` 字节。

### 4.4 内存预分配参数

| 选项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--dma_prefetch` | 布尔值 | `True` | 是否启用 DMA 预取 |
| `-m, --memory` | 字符串 | 空 | 手动指定节点存储位置，格式为 `node:psram`、`node:share-mem` 或 `node:flash` |
| `--conv_weight_threshold` | 整数 | `655360` | 卷积类算子的最大权重块阈值 |
| `--conv_activate_threshold` | 整数 | `655360` | 卷积类算子的最大激活块阈值 |
| `--matmul_threshold` | 整数 | `655360` | 矩阵乘法算子的最大计算块阈值 |
| `--shared_memory_threshold` | 整数 | `655360` | 共享内存节点的最大尺寸阈值 |

说明：

- `-m, --memory` 中的共享内存关键字必须写为 `share-mem`，不是 `share-memory`。
- 这些阈值均以字节为单位。
- 大多数情况下，内存调优需要结合 `dma_prefetch`、四类阈值与 `memory` 一起综合调整。


| 选项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |

说明：

- 详细用法与联调流程见第 8 节。

## 5. 常见使用示例

### 5.1 最简单的资源打包

```bash
tpacker -g model.onnx -o model.pkg
```

### 5.2 导出配置文件

```bash
tpacker -g model.onnx --export_config config.json
```

该方式适合先跑通默认配置，再导出成配置文件做后续复用。

### 5.3 基于配置文件执行打包

```bash
tpacker --config_file config.json
```

### 5.4 动态 shape 模型打包

```bash
tpacker -g model.onnx -c seq_len=32:384:32,yinsu_len=1:80:1 -o model.pkg
```

### 5.5 Python API

可通过 `pack_model` 在 Python 中完成打包。接口会写入 `output_path`，并返回内容相同的资源文件字节；打包失败时直接抛出异常，不会终止调用进程。

```python
from tpacker import pack_model

packed_bytes = pack_model(
    graph_path="model.onnx",
    output_path="model.pkg",
    dump=False,
    inputs=["input"],
    dynamic_shape={"seq_len": (32, 384, 32)},
    memory={"params": "psram"},
)
```

Python API 也支持读取和导出配置。显式传入的 Python 参数优先于 `config_file` 中的同名参数：

```python
packed_bytes = pack_model(
    config_file="config.json",
    output_path="model.pkg",
    dma_prefetch=False,
    export_config="effective_config.json",
)
```

`effective_config.json` 中的 SRAM 和 PSRAM 是设备校正后的实际生效容量。


```python
packed_bytes = pack_model(
    graph_path="model.onnx",
)
```

### 5.6 切分子图

```bash
tpacker -g model.onnx --inputs=input1,input2 --outputs=output1 -o subgraph.pkg
```

### 5.7 流式切图

```bash
tpacker -g model.onnx --isstream split_h -o stream_model.pkg
```

### 5.8 手动指定部分节点存储位置

```bash
tpacker -g model.onnx -m encoder_out:psram,cache:share-mem -o model.pkg
```

### 5.9 使用量化去除策略

```bash
tpacker -g model.onnx -s Remove_QuantDequant -o model.pkg
```

## 6. 工具输出说明

### 6.1 终端阶段日志

`tpacker` 会按阶段输出处理进度，例如：

1. 解析输入参数
2. 加载 ONNX 并转换为内部 IR
3. 图优化
4. 读取目标平台信息
5. 图与硬件联合适配
6. 生成内存分析报告（仅在 `dump=True` 时）
7. 计算量统计
8. 序列化资源
9. 保存资源文件
10. 导出配置文件（可选）

示例界面：

![tpacker output](images/tpacker.png)

### 6.2 资源文件

- 默认输出为当前目录下的 `model.pkg`
- 可通过 `-o` 指定输出路径和文件名

### 6.3 中间计算图

当 `-d True` 时，会导出每个关键阶段的中间 ONNX：

```text
./workspace/<model_name>/model.ignore/*.onnx
```

例如：

- `1_graph_constant_fold.onnx`
- `4_graph_op_fusion.onnx`
- `6_graph_layout_convert.onnx`
- `7_graph_op_split.onnx`

这类文件适合用于定位图优化、切图和布局转换问题。

### 6.4 内存分析报告

当 `-d True` 时，会生成内存分析报告：

```text
./workspace/<model_name>/<model_name>_memory_report.txt
```

报告中会列出：

- 参数区内存占用
- 运行时内存块分配
- 每个张量的生命周期与所属内存块

相关示意图：

- 参数内存分配示意图  
  ![memory plan 1](images/memory_plan1.png)

- 运行内存规划示意图  
  ![memory plan 2](images/memory_plan2.png)

### 6.5 计算量统计

打包过程中会在终端输出模型总计算量，便于做粗粒度性能评估。

## 7. 调试与内存调优建议

### 7.1 建议先用默认参数跑通

```bash
tpacker -g model.onnx -d True -o model.pkg
```

如果打包成功，再根据报告决定是否需要继续优化；如果出现内存超限，再重点查看 `workspace` 和内存报告。

### 7.2 常见调优思路

- **`dma_buffer` 占用较大**  
  优先尝试调整 `conv_weight_threshold`、`matmul_threshold`，必要时关闭 `dma_prefetch`。

- **`workspace` 占用较大**  
  优先尝试调整 `conv_activate_threshold`，限制卷积类算子的单次激活块规模。

- **中间节点输出占用较大**  
  可结合 `matmul_threshold` 与 `-m, --memory` 将部分中间结果放入 `psram`，但需要权衡访存开销。

### 7.3 调优原则

调优的总体目标不是单纯降低某一项峰值，而是尽量减少数据在 `share-mem` 和 `psram` 之间的来回搬运，从而在满足内存约束的前提下获得更好的整体执行效率。


### 8.1 功能说明


```text
ONNX
  -> 加载并转换为内部 Graph
  -> 普通模式: optimize_graph（fusion / op divide / layout convert）
  -> 普通模式: Thinker 硬件适配与资源序列化
  -> host.c / kernel.ll / PackedWeights_* / 清单
```


### 8.2 输出位置与产物



其余中间产物（`host.c`、`kernel.ll`、`PackedWeights_*`、`<model>_host.mlir`、清单文件等）统一写入 `workspace/<model>/model.ignore/`（与主流程的中间图目录一致），默认在编译与打包完成后自动清理（空目录一并移除）；开启 `-d True` 时全部保留，并额外 dump 各阶段 IR 到同一目录。因此 `-o` 目录在两种模式下都只有上述 3 个最终文件。

`-d True` 时的完整产物列表（位于 `workspace/<model>/model.ignore/`）：

| 文件 | 说明 |
| --- | --- |
| `kernel.ll` | Device 路径 LLVM IR |
| `PackedWeights_<model>.h/.bin` | 打包权重（头文件与原始二进制） |
| `<model>_host.mlir` | 最终 Host MLIR（调试/溯源用） |
| `<model>_perf_manifest.json`、`<model>_op_debug_map.tsv` | 节点映射与性能清单 |

开启 `-d True` 时会同时 dump 各阶段 IR（`<model>_dnnx.mlir`、`<model>_linalg_tensor.mlir`、`<model>_memref.mlir` 等）。




```json
{"opt_level": 1, "convert_float_to_int8": true, "streaming_chunk_size": 256}
```

可用键：`opt_level`、`convert_float_to_int8`、`dynamic_symbols`、`streaming_chunk_size`、`op_split_opts`、`graph_split_opts`、`dwconv_strategy`。


```json
{
  "graph": {"opt_level": 1},
  "instrument": {"enabled": true, "ops": "linalg.*", "after": true},
  "dma": {"mode": "on"},
  "streaming": {"chunk_size": 0}
}
```

参数优先级与约束：

- 混用两种写法、出现未知键、JSON 解析失败都会给出明确报错。
- VenusA 默认目标为 `shared_mem_size=384 KiB`；要让编译阶段按 SRAM
  约束进行 memory planning，应使用 `opt_level=1` 或 `opt_level=2`。
  `opt_level=0` 保留手工切分/调试语义，当前表示 shared memory 不限，
  生成结果仍需在运行时检查实际 SRAM 容量。

### 8.4 使用示例

```bash

# 2) 扁平参数

# 3) 结构化参数

# 4) 从 JSON 文件读取

# 5) DWConv 策略

# 6) 动态 shape

# 7) VenusA 按默认 384 KiB SRAM 约束编译（推荐）
```



   ```bash
   ```



   ```bash
   THINKER_TARGET_PLATFORM=VENUSA \
   sh scripts/x86_linux.sh

   LD_LIBRARY_PATH="$PWD/bin:$PWD/executor/libs/venusa/linux64" \
   ```

   `test_thinker` 按 `<model_file> <input_files...> [<output_files...>]` 传参：输入文件按资源中声明的形状与类型读取；给出输出文件时会写出推理结果，便于与参考输出逐字节对比。

### 8.6 注意事项

- 平台支持 `venus`、`venusa`、`mars`；`arcs` 不支持该后端。



### 9.1 安装与导入


```bash
```

```python
```

环境变量（编译期生效）：

| 变量 | 说明 | 默认值 |
| --- | --- | --- |

### 9.2 端到端编译

```python

    "model.onnx",
    target=target,
    model_name="my_model",
    output_dir="output",
    dynamic_symbols={"H": (3, 192, 1)},  # 可选：min/max/step
    opt_level=0,                         # 0=不拆分；1/2=自动 GraphSplit 搜索
    convert_float_to_int8=True,          # 去掉 Quant/Dequant 并把 FLOAT I/O 转 INT8
)
cm.save("output")                        # host.c / kernel.ll / PackedWeights_*.h/.bin / 清单
print(cm.shared_peak, cm.global_peak, cm.psram_total)
```


| 参数 | 说明 |
| --- | --- |
| `model_name` | 默认取 ONNX 文件名 |
| `output_dir` | 产物目录；`None` 时使用临时目录 |
| `dynamic_symbols` | 动态维取值或 `(min, max, step)` 元组 |
| `opt_level` | `0` 无 AutoSplit，`1`/`2` 自动 GraphSplit |
| `streaming_chunk_size` | `>0` 时按时间维切块生成 streaming 图 |
| `graph_split_opts` | 手动 GraphSplit（仅 `opt_level=0`）；`op_split_opts` 为废弃别名 |
| `dwconv_strategy` | `"transpose"`（默认）或 `"channel-split"` |
| `options` | `CompileOptions` 结构化选项，不能与非默认的上述 legacy 参数混用 |

返回的 `CompiledModel` 常用字段/方法：

| 字段 / 方法 | 说明 |
| --- | --- |
| `host_c` / `kernel_ll` | Host C 与 kernel LLVM IR 文本 |
| `output_dir` / `model_name` | 产物目录 / 模型名 |
| `shared_peak` / `global_peak` / `psram_total` / `packed_weight_bytes` / `input_bytes` / `output_bytes` | 内存统计 |
| `weight_h` / `weight_bin` | 权重头文件内容 / 权重原始字节 |
| `optimization_summary` | AutoSplit 结果（O0 为 `None`） |
| `effective_options` | 归一化后的 `CompileOptions` |
| `save(output_dir)` | 写出 host.c / kernel.ll / PackedWeights / 清单 |

### 9.3 Target

```python

t = venusa()                                          # Arch.VENUSA
t = venusa(shared_mem_size=512*1024, psram_size=8*1024*1024)
t = Target(Arch.VENUSA, shared_mem_size=393216, psram_size=14*1024*1024)
t = t.replace(dynamic_symbols={"H": 192})             # 也可用 dynamic_symbols 参数
```

### 9.4 结构化编译选项（`CompileOptions`）

```python
                  DmaOptions, StreamingOptions)

options = CompileOptions(
    graph=GraphOptions(
        opt_level=1,
        auto_split_time_budget_sec=300,      # 仅 O1/O2
        dynamic_symbols={"H": (3, 192, 1)},
        convert_float_to_int8=True),
    instrument=InstrumentOptions(            # memory plan 之后插入插桩
        enabled=True, ops="linalg.*,linalg_ext.*,memref.copy",
        before=True, after=True, report_time=True),
    dma=DmaOptions(mode="auto"),             # auto 在 VenusA 视为关闭
    streaming=StreamingOptions(chunk_size=0, axis=2, min_input_frames=0),
)
```

主要字段与约束：

| dataclass | 字段（默认值） | 约束 |
| --- | --- | --- |
| `GraphOptions` | `opt_level=0`、`auto_split_time_budget_sec=None`、`manual_split=None`、`dynamic_symbols=None`、`convert_float_to_int8=True` | `manual_split` 仅 `opt_level=0`；时间预算仅 O1/O2 |
| `InstrumentOptions` | `enabled=False`、`ops="linalg.*,linalg_ext.*,memref.copy"`、`before=False`、`after=True`、`report_time=False`、`dump_output_data=False` | `report_time` 需 `before` 与 `after` 均为 True；`dump_output_data` 需 `after=True` |
| `DmaOptions` | `mode="auto"`、`dma_prefetch_threshold=0` | `mode` 为 `auto/on/off`；DMA 关闭时阈值必须为 0 |
| `StreamingOptions` | `chunk_size=0`、`axis=2`、`min_input_frames=0` | `axis`/`min_input_frames` 仅在 `chunk_size>0` 时生效 |

### 9.5 分阶段编译与自定义 Pipeline


```python
    dnnx_to_linalg, fusion_opt, tensor_to_memref,
    memref_opt, memory_plan, split_host_kernel,
)

mod = IRModule.from_dnnx_file("model_dnnx.mlir")
dnnx_to_linalg(mod)
fusion_opt(mod, target)
tensor_to_memref(mod, target)
memref_opt(mod, target)
memory_plan(mod, target)
host_mod, kernel_mod = split_host_kernel(mod)
host_codegen(host_mod, target)
print(host_mod.translate_to_c())
print(kernel_mod.translate_to_llvm_ir())
```

也可用 `Pipeline` / `Pass` 组合 pass：

```python

pipe = (Pipeline("my_pipe")
        .canonicalize()
        .cse()
        .add(Pass.layer_fusion())
        .add(Pass.memory_plan(shared_mem_limit=393216)))
pipe.apply(mod)
print(pipe.dump())
```

### 9.6 命令行入口

```bash
  --model_name=mymodel --model_def=mymodel.onnx --mlir=mymodel_dnnx.mlir

# 性能归因（PERF-REPORT -> 文本/JSON/XLSX）
```


| --- | --- |
| `-c, --dynamic_shape` | `dynamic_symbols` |
