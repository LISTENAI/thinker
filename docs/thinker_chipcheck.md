# Thinker 芯片 CRC 一致性检验指南（tchipcheck）

`tchipcheck` 用于验证同一个 Thinker 模型在芯片端和 Thinker 主机仿真端的中间结果是否一致。目前支持 ARCS 和 VenusA；Venus 仅预留板级适配接口，尚未具备可直接运行的固件及烧录配置。

> 说明
>
> - `tchipcheck` 的目标是逐层对齐芯片端与主机仿真端的 `crc32_calc`，用于快速定位首个数值不一致的张量，与 `tvalidator`（训练端 vs 仿真端）和 `tprofile`（离线性能估算）互补。
> - 目标平台由 `model.bin` 头部的平台标记自动识别，无需手动指定。
> - 芯片构建、烧录和仿真仍需要本仓库源码及对应工具链。

## 1. 工作原理

输入只有一个已打包的 `model.bin`（Thinker 资源头）。工具从 `model.bin` 自身解析输入的名称、顺序、dtype、shape（动态维度使用打包时固化的最大值），按 dtype 生成随机输入，然后依次执行：

构建固件 → 打包 Flash 镜像 → 烧录并采集芯片日志 → 主机仿真推理 → 按顺序逐个比较两侧 `crc32_calc`。

## 2. 使用前准备

建议先完成以下准备工作：

- 已按 `./thinker_build.md` 安装 `tchipchecker` 命令行工具。
- 已完成模型资源打包，得到 `model.bin`：参考 `./thinker_packer.md`。
- 已接入待校验芯片的烧录/日志串口，且配置了对应平台的 `chipcheck.env`。

## 3. 命令格式

安装 Python 工具包后，可从仓库根目录运行 Python 入口（芯片构建、烧录和仿真仍需要本仓库源码及对应工具链）：

```bash
python -m tchipcheck --model /path/to/model.bin -b /dev/ttyACM0 --seed 1234
# 或使用安装后生成的命令：
tchipchecker --model /path/to/model.bin -b /dev/ttyACM0 --seed 1234
```

也可从 Python 调用：

```python
from tchipcheck import check

matched = check("/path/to/model.bin", platform="arcs", port="/dev/ttyACM0", seed=1234)
```

在仓库外运行时设置 `THINKER_ROOT=/path/to/thinker`。返回码 0 表示 CRC 全部匹配，非 0 表示失败；详细日志保存到 `output_chipcheck/<model_name>/logs/`。Python 入口会直接处理输入生成、镜像拼装与 CRC 比对；固件构建、烧录和主机仿真继续使用 `scripts/` 中的平台脚本。

### 3.1 参数说明

| 参数 | 说明 |
| --- | --- |
| `--model` | 已打包的 `model.bin`（唯一输入源，无需 ONNX） |
| `--seed` | 随机输入种子，用于复现（缺省则每次随机） |
| `-b` | 烧录/日志串口 |
| `-t` | 日志采集时长（秒，默认 15） |

## 4. 配置说明

芯片相关的 Flash 布局由 `deps/<platform>/chipcheck.json` 定义，烧录器路径及串口波特率由 `deps/arcs/chipcheck.env` 和 `deps/venusa/chipcheck.env` 定义。Venus 的 SDK 固件构建及烧录适配接口见 [`deps/venus/README.md`](../deps/venus/README.md)；未填入真实板级布局和适配程序时会提前报错，不会烧录。

## 5. 执行流程

1. `scripts/parse_model_bin.py`：解析 `model.bin` 的 `tModelHeader` / `tIOHeader` / `tTensor`，得到输入名称、顺序、dtype、shape（与 C 运行时布局一致）；
2. `scripts/generate_inputs_from_bin.py`：按输入顺序生成随机数据（整数 `[-128,128)`、浮点 `[-128,128)`、bool `{0,1}`），每个输入写一个紧凑 `.bin`，并按 16 字节对齐拼接成 `input_all.bin`；
3. `scripts/build_firmware.sh`：构建 arcs/venusa 固件（模型地址、输入块地址/大小编译进固件宏），输出到 `output_chipcheck/build/<platform>/test_thinker.bin`；Venus 由 `deps/venus/chipcheck/` 的板级接口负责；
4. Python 入口的 `checker.py`：将固件 + 模型 + 输入块按地址拼成完整 Flash 镜像（基址 `0x30000000`，空隙 `0xff`）；
5. `scripts/burn.sh`：从 `deps/<platform>/chipcheck.env` 读取烧录器与波特率，`capture_serial.py` 采集芯片运行日志（成功标志 `test_<platform> forward success`）；
6. `scripts/thinker.sh`：主机 `test_thinker` 用同一模型和输入跑仿真（缺失时自动 `build_thinker_libs.sh`）；
7. Python 入口的 `checker.py`：按顺序比较两侧 `crc32_calc`，逐条打印 `PASS/FAIL`，最终输出 `PASS` / `FAIL`（失败返回非零退出码）。

### Flash 布局

```text
0x30000000      固件
0x30300000      arcs 模型（venusa 为 0x30060000；以 deps/<platform>/chipcheck.json 为准）
模型末尾对齐0x1000  input_all.bin（单个连续输入块）
```

芯片固件运行时通过 `tGetInputInfo` 得到每个输入的 dtype/shape，按 16 字节对齐从输入块内依次取偏移，与 `input_all.bin` 的填充方式一致。

## 6. 目录结构

```text
tools/tchipcheck/
├── __init__.py / __main__.py        # Python 导入及命令行入口
├── checker.py                       # Python 校验流程与 CRC 比对
├── src/                             # 统一测试固件源码（arcs/venusa 共用，#ifdef 区分）
│   ├── main.c
│   ├── test_thinker.c / .h
│   └── flash.ld
└── scripts/
    ├── build_firmware.sh            # 统一固件构建（-p arcs|venusa）
    ├── build_thinker_libs.sh        # 主机仿真库/runner 构建
    ├── burn.sh                      # 烧录 + 日志采集
    ├── thinker.sh                   # 主机仿真推理
    ├── parse_model_bin.py           # model.bin 输入元数据解析
    ├── generate_inputs_from_bin.py  # 随机输入生成
    └── capture_serial.py            # 串口日志采集
```

- 固件构建参数和头文件路径来自 `deps/<platform>/chipcheck_build.env`；复用各平台的构建接线（`deps/arcs/{rules.mk,arch/platform.mk}`、`deps/venusa/{rules.mk,chip/venusa/arch/platform.mk}`）来编译 `libthinker.a`。
- 烧录工具 `cskburn` 位于 `deps/arcs/tools/` 与 `deps/venusa/tools/uart_burn_tool/`。

## 7. 产物目录

```text
output_chipcheck/<model_name>/
├── inputs/               # 各输入 <name>.bin + input_all.bin
├── model.bin
├── flash_image.bin       # 完整烧录镜像
├── chip_output_log/<model_name>.txt      # 芯片 CRC 日志
├── simulation_output_log/<model_name>.txt # 仿真 CRC 日志
└── logs/                 # parse/build/burn/thinker/compare 日志
```

## 8. 环境要求

- `bash`、`python3`（`numpy`、`pyserial`；运行 `tools/install.sh` 安装）
- `NUCLEI_TOOLCHAIN_PATH`：ARCS/VenusA 使用的 `riscv64-unknown-elf-gcc` 工具链
- `deps/<platform>` 与 `executor/libs/<platform>/chip`：芯片 HAL/BSP 与预编译 NPU 库
- 烧录/日志串口（烧录 3000000 波特率，日志 115200 波特率）
- 主机仿真 `test_thinker` 缺失时会自动构建（`scripts/build_thinker_libs.sh`）

## 9. 与自动测试的关系

自动化测试中，`arcs_test.sh` 和 `venusa_test.sh` 会在每个用例的 tpacker、tvalidator 成功后，探测对应芯片并用刚生成的 `.bin` 运行 `tchipchecker`。相关流程、串口覆盖（`ARCS_PORT`/`VENUSA_PORT`）及随机种子/超时控制见 [`./thinker_auto_test.md`](./thinker_auto_test.md)。
